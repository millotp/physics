//! Runs the solver natively (no browser needed) and checks that it is stable and
//! reproducible.

use physics::gizmo::Handle;
use physics::obstacles::Obstacle;
use physics::sim::{Input, Mouse, Sim};

const DT: f32 = 1.0 / 600.0;

fn gpu_sim() -> Sim {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    // Default limits are what browsers guarantee.
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    Sim::new(device, queue, wgpu::TextureFormat::Bgra8Unorm)
}

fn wait(sim: &Sim) {
    sim.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

fn run_gpu(sim: &mut Sim, frames: usize) {
    for i in 0..frames {
        let mut encoder = sim.device().create_command_encoder(&Default::default());
        sim.advance(&mut encoder, 1, 5, DT, Input::default(), None);
        sim.queue().submit([encoder.finish()]);
        if i % 50 == 49 {
            wait(sim);
        }
    }
    wait(sim);
}

/// Positions, ordered by particle id.
fn read_gpu(sim: &Sim) -> Vec<[f32; 2]> {
    let size = sim.nb_particles() as u64 * 16;
    let staging = sim.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = sim.device().create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(sim.positions(), 0, &staging, 0, size);
    sim.queue().submit([encoder.finish()]);
    staging.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    wait(sim);
    let bytes = staging.get_mapped_range(..).unwrap();
    let raw: Vec<[u32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
    let mut out = vec![[f32::NAN; 2]; raw.len()];
    for p in raw {
        out[(p[3] & 0xfffff) as usize] = [f32::from_bits(p[0]), f32::from_bits(p[1])];
    }
    out
}

#[test]
fn replay_is_deterministic() {
    let mut sim = gpu_sim();
    run_gpu(&mut sim, 1500);
    let first = read_gpu(&sim);
    for p in &first {
        assert!(
            p[0] >= 0.0 && p[0] <= 1200.0 && p[1] >= 0.0 && p[1] <= 1200.0,
            "lost or escaped particle: {p:?}"
        );
    }
    sim.restart();
    run_gpu(&mut sim, 1500);
    assert!(first == read_gpu(&sim), "replay differs");
}

#[test]
fn mouse_pushes_particles_away() {
    let mut sim = gpu_sim();
    run_gpu(&mut sim, 1700);
    let mouse = Mouse {
        pos: glam::vec2(249.0, 1068.0),
        radius: 73.0,
    };
    let inside = |sim: &Sim| {
        read_gpu(sim)
            .iter()
            .filter(|p| glam::vec2(p[0], p[1]).distance(mouse.pos) < mouse.radius * 0.7)
            .count()
    };
    let input = Input {
        push: Some(mouse),
        ..Default::default()
    };
    let before = inside(&sim);
    for _ in 0..140 {
        let mut encoder = sim.device().create_command_encoder(&Default::default());
        sim.advance(&mut encoder, 1, 5, DT, input, None);
        sim.queue().submit([encoder.finish()]);
    }
    let after = inside(&sim);
    println!("inside the cursor: {before} before, {after} after");
    assert!(after * 10 < before, "{before} before, {after} after");
}

/// Edit obstacles in the middle of a pile: it must give way without exploding,
/// and the edited scene must replay like any other.
#[test]
fn obstacles_can_be_edited() {
    let mut sim = gpu_sim();
    run_gpu(&mut sim, 1700);
    let world = sim.world();
    let to = glam::vec2(300.0, 1100.0);
    sim.obstacles
        .add(Obstacle::circle(glam::vec2(0.0, 1000.0), 80.0));
    sim.obstacles.selected_mut().unwrap().move_to(to, world);
    let mut fastest = 0.0f32;
    let mut before = read_gpu(&sim);
    for i in 0..150 {
        if i == 60 {
            // Yank it across the pile and back.
            let away = glam::vec2(900.0, 1100.0);
            sim.obstacles.selected_mut().unwrap().move_to(away, world);
        } else if i == 63 {
            sim.obstacles.selected_mut().unwrap().move_to(to, world);
        }
        run_gpu(&mut sim, 1);
        let o = sim.obstacles.selected().unwrap();
        let lag = o.placed(world).center.distance(o.destination(world).center);
        assert!(lag < 0.01, "{lag} behind after a frame");
        let after = read_gpu(&sim);
        for (a, b) in before.iter().zip(&after) {
            fastest = fastest.max(glam::Vec2::from(*a).distance((*b).into()));
        }
        before = after;
    }
    let inside = before
        .iter()
        .filter(|p| glam::Vec2::from(**p).distance(to) < 70.0)
        .count();
    println!("{inside} left inside, fastest particle moved {fastest} in a frame");
    check_inside(&sim);
    assert!(inside < 20, "{inside} particles left inside");
    assert!(fastest < 60.0, "explosion: {fastest} units in a frame");

    sim.obstacles.add(Obstacle::bar(
        glam::vec2(-200.0, 700.0),
        glam::vec2(90.0, 10.0),
        0.3,
        2.0,
    ));
    let count = sim.obstacles.list().len();
    sim.restart();
    run_gpu(&mut sim, 600);
    let first = read_gpu(&sim);
    sim.restart();
    run_gpu(&mut sim, 600);
    assert!(first == read_gpu(&sim), "replay differs");

    sim.obstacles.remove_selected();
    assert_eq!(sim.obstacles.list().len(), count - 1);
}

/// A dragged handle must end up under the pointer.
#[test]
fn handles_follow_the_pointer() {
    let mut sim = gpu_sim();
    let view = glam::vec2(1600.0, 900.0);
    sim.fit_world(view);
    sim.restart();
    let check = |sim: &mut Sim, handle, offset: glam::Vec2| {
        let gizmo = sim.gizmo(view).unwrap();
        let to = gizmo.center + offset;
        gizmo.drag(handle, to, sim.obstacles.selected_mut().unwrap());
        let at = sim.gizmo(view).unwrap().position(handle).unwrap();
        assert!(at.distance(to) < 0.1, "{handle:?}: {at} instead of {to}");
        assert_eq!(sim.gizmo(view).unwrap().hit(to), Some(handle));
        sim.obstacles.selected().unwrap().speed()
    };
    sim.obstacles.add(Obstacle::bar(
        glam::vec2(0.0, 600.0),
        glam::vec2(100.0, 10.0),
        0.0,
        0.0,
    ));
    check(&mut sim, Handle::Size, glam::vec2(-120.0, 90.0));
    check(&mut sim, Handle::Size, glam::vec2(130.0, 0.0));
    check(&mut sim, Handle::Thickness, glam::vec2(0.0, 30.0));
    let dial = |degrees: f32| glam::Vec2::from_angle((degrees - 90.0).to_radians()) * 48.0;
    assert!(check(&mut sim, Handle::Spin, dial(75.0)) > 0.0);
    check(&mut sim, Handle::Size, glam::vec2(200.0, 0.0));
    assert!(check(&mut sim, Handle::Spin, dial(-140.0)) < 0.0);
    assert_eq!(check(&mut sim, Handle::Spin, dial(0.0)), 0.0);
}

/// Every particle must be inside the walls. NaN fails too.
fn check_inside(sim: &Sim) {
    let world = sim.world();
    for p in read_gpu(sim) {
        assert!(
            p[0] >= 0.0 && p[0] <= world.x && p[1] >= 0.0 && p[1] <= world.y,
            "lost or escaped particle: {p:?}"
        );
    }
}

/// Fill up to the maximum, then shrink the page.
#[test]
fn a_million_particles_and_resizing_are_stable() {
    let mut sim = gpu_sim();
    sim.fit_world(glam::vec2(1600.0, 900.0));
    sim.set_streams(32);
    sim.set_limit(1_000_000);
    run_gpu(&mut sim, 1000);
    assert_eq!(sim.nb_particles(), 1_000_000);
    check_inside(&sim);
    sim.fit_world(glam::vec2(1200.0, 900.0));
    run_gpu(&mut sim, 400);
    check_inside(&sim);
}

/// Extreme page shapes must stay within the bin grid.
#[test]
fn extreme_shapes_fit() {
    let mut sim = gpu_sim();
    sim.set_limit(1_000_000);
    for size in [
        (100.0, 4000.0),
        (4000.0, 100.0),
        (1000.0, 1000.0),
        (2670.0, 1000.0),
    ] {
        sim.fit_world(size.into());
        sim.restart();
        run_gpu(&mut sim, 5);
        let inner = sim.world() - 30.0;
        println!("{size:?}: world {}", sim.world());
        assert!(inner.x * inner.y > 1_000_000.0 * 4.19, "too small");
        check_inside(&sim);
    }
}

/// Milliseconds to draw one frame at the size of a 1600x900 HiDPI page.
fn time_draw(sim: &Sim) -> f64 {
    let (width, height) = (3200, 1800);
    let view = sim
        .device()
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let size = glam::vec2(width as f32, height as f32);
    (0..6)
        .map(|_| {
            let start = std::time::Instant::now();
            for _ in 0..50 {
                let mut encoder = sim.device().create_command_encoder(&Default::default());
                sim.draw(&mut encoder, &view, size, None);
                sim.queue().submit([encoder.finish()]);
            }
            wait(sim);
            start.elapsed().as_secs_f64() * 1000.0 / 50.0
        })
        .fold(f64::MAX, f64::min)
}

/// `cargo test --release bench -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn bench() {
    let mut sim = gpu_sim();
    sim.fit_world(glam::vec2(1600.0, 900.0));
    sim.set_streams(32);
    for n in [150_000, 600_000, 1_000_000] {
        sim.set_limit(n);
        while sim.nb_particles() < n {
            run_gpu(&mut sim, 50);
        }
        run_gpu(&mut sim, 600);
        // Best of several, since GPU clocks ramp up and down.
        let ms = (0..6)
            .map(|_| {
                let start = std::time::Instant::now();
                run_gpu(&mut sim, 100);
                start.elapsed().as_secs_f64() * 10.0
            })
            .fold(f64::MAX, f64::min);
        println!(
            "{n} particles: simulate {ms:.2} ms, draw {:.2} ms",
            time_draw(&sim)
        );
    }
}
