//! Owns the GPU buffers and pipelines, and records simulation and draw passes.
//! Platform independent: the browser shell is in `web.rs`, and
//! `tests/replay.rs` drives it natively.

use glam::{vec2, Vec2};
use wgpu::util::DeviceExt;

use crate::emit;
use crate::gizmo::Gizmo;
use crate::obstacles::{self, Obstacles, Placed, MAX_OBSTACLES, OBSTACLE_SCENE};
use crate::physics::*;
use crate::timer::GpuTimer;
use crate::{BASE_HEIGHT, DEFAULT_WIDTH, MAX_WIDTH, MIN_WIDTH};

/// Upper bound on substeps recorded into one command encoder.
pub const MAX_SUBSTEPS: usize = 64;
/// Uniform slot for drawing and painting, after the substeps' own.
const DRAW_SLOT: usize = MAX_SUBSTEPS;
/// Bins are prefix-summed in blocks, whose totals must fit in one workgroup.
const BLOCK: usize = 2048;
const MAX_BLOCKS: usize = 256;
/// Share of the world the particles may take up. The world grows beyond its
/// base size to stay under this.
const MAX_FILL: f32 = 0.75;
/// How fast the walls follow the page when it is resized, in world units per
/// simulation frame. Slow enough not to crush the particles.
const WALL_SPEED: f32 = 3.0;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuObstacle {
    center: [f32; 2],
    axis: [f32; 2],
    extent: [f32; 2],
    is_rect: u32,
    selected: u32,
}

fn gpu_obstacle(o: Placed, selected: bool) -> GpuObstacle {
    GpuObstacle {
        center: o.center.to_array(),
        axis: o.axis.to_array(),
        extent: o.size.to_array(),
        is_rect: o.is_bar as u32,
        selected: selected as u32,
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Step {
    acc: [f32; 2],
    count: u32,
    obstacle_count: u32,
    mouse: [f32; 2],
    mouse_radius: f32,
    viscosity: f32,
    world: [f32; 2],
    bins: [u32; 2],
    obstacles: [GpuObstacle; MAX_OBSTACLES],
}

/// Dynamic uniform offsets must be multiples of 256.
const STEP_STRIDE: usize = std::mem::size_of::<Step>().next_multiple_of(256);

#[derive(Copy, Clone)]
pub struct Mouse {
    pub pos: Vec2,
    pub radius: f32,
}

/// What the user is doing with the pointer.
#[derive(Copy, Clone, Default)]
pub struct Input {
    pub push: Option<Mouse>,
    /// Add particles around this point.
    pub add: Option<Vec2>,
}

#[derive(Copy, Clone)]
pub enum Paint {
    Picture,
    Bins,
}

pub struct Sim {
    device: wgpu::Device,
    queue: wgpu::Queue,
    spawner: Physics,
    pub obstacles: Obstacles,
    emit_count: u32,
    /// Shape of the view, as width over height.
    aspect: f32,

    pos: wgpu::Buffer,
    last: wgpu::Buffer,
    steps: wgpu::Buffer,

    sim_group: wgpu::BindGroup,
    integrate: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    downsweep: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    collide: wgpu::ComputePipeline,
    collide_viscous: wgpu::ComputePipeline,
    repel_mouse: wgpu::ComputePipeline,

    paint_group: wgpu::BindGroup,
    paint_picture: wgpu::ComputePipeline,
    paint_bins: wgpu::ComputePipeline,

    draw_group: wgpu::BindGroup,
    draw_particles: wgpu::RenderPipeline,
    draw_obstacles: wgpu::RenderPipeline,
}

fn wgsl_constants() -> String {
    format!(
        "const BIN_SIZE: f32 = {BIN_SIZE}.0;
const ID_BITS: u32 = {ID_BITS}u;
const MIN_RADIUS: f32 = {:?};
const RADIUS_RANGE: f32 = {:?};
const MAX_OBSTACLES: u32 = {MAX_OBSTACLES}u;
const BORDER_PADDING: f32 = {BORDER_PADDING:?};
const WALL_DAMPING: f32 = {WALL_DAMPING:?};
const COLLISION_RESPONSE: f32 = {COLLISION_RESPONSE:?};
const SMOOTH_H: f32 = {SMOOTH_H:?};
const OBSTACLE_PUSH: f32 = {:?};
const MAX_THROW: f32 = {:?};
",
        RADII[0],
        RADII[1] - RADII[0],
        obstacles::OBSTACLE_PUSH,
        obstacles::MAX_THROW
    )
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    let uniform = ty == wgpu::BufferBindingType::Uniform;
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: uniform,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Bind group whose binding 0 is the per-substep uniform (dynamic offset) and
/// whose remaining bindings are whole storage buffers.
fn make_group(
    device: &wgpu::Device,
    label: &str,
    visibility: wgpu::ShaderStages,
    steps: &wgpu::Buffer,
    storage: &[(u32, bool, &wgpu::Buffer)],
) -> (wgpu::PipelineLayout, wgpu::BindGroup) {
    let mut layout = vec![layout_entry(
        0,
        visibility,
        wgpu::BufferBindingType::Uniform,
    )];
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: steps,
            offset: 0,
            size: wgpu::BufferSize::new(std::mem::size_of::<Step>() as u64),
        }),
    }];
    for &(binding, read_only, buffer) in storage {
        layout.push(layout_entry(
            binding,
            visibility,
            wgpu::BufferBindingType::Storage { read_only },
        ));
        entries.push(wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        });
    }
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &layout,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &bgl,
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    (pipeline_layout, group)
}

/// `[width, height, rgba8 pixels...]`, as read by `paint_picture`.
fn load_picture() -> Vec<u32> {
    let img = image::load_from_memory(include_bytes!("../anime.jpg"))
        .expect("embedded anime.jpg is a valid image")
        .to_rgba8();
    let mut out = vec![img.width(), img.height()];
    out.extend(img.pixels().map(|p| u32::from_le_bytes(p.0)));
    out
}

impl Sim {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Sim {
        // Fixed seed: replays must be reproducible.
        quad_rand::srand(1);
        let spawner = Physics::new();
        let colors: Vec<u32> = (0..MAX_PARTICLES)
            .map(|_| {
                let c = || (quad_rand::gen_range(0.0f32, 1.0) * 255.0) as u8;
                u32::from_le_bytes([c(), c(), c(), 255])
            })
            .collect();

        let storage = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let pos = storage("pos_a", MAX_PARTICLES * 16);
        let last = storage("last_a", MAX_PARTICLES * 8);
        let xy_b = storage("xy_b", MAX_PARTICLES * 8);
        let info_b = storage("info_b", MAX_PARTICLES * 8);
        let last_b = storage("last_b", MAX_PARTICLES * 8);
        let counts = storage("counts", MAX_BLOCKS * BLOCK * 4);
        let bin_start = storage("bin_start", MAX_BLOCKS * BLOCK * 4);
        let block_sums = storage("block_sums", MAX_BLOCKS * 4);
        let steps = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("steps"),
            size: (STEP_STRIDE * (MAX_SUBSTEPS + 1)) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init = |label, data: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let colors = init("colors", &colors);
        let picture = init("picture", &load_picture());

        let shader = |label, source: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl((wgsl_constants() + source).into()),
            })
        };
        let sim_module = shader("sim", include_str!("sim.wgsl"));
        let render_module = shader("render", include_str!("render.wgsl"));

        let compute = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let (sim_layout, sim_group) = make_group(
            &device,
            "sim",
            wgpu::ShaderStages::COMPUTE,
            &steps,
            &[
                (1, false, &pos),
                (2, false, &last),
                (3, false, &xy_b),
                (4, false, &last_b),
                (5, false, &counts),
                (6, false, &bin_start),
                (7, false, &block_sums),
                (8, false, &info_b),
            ],
        );
        let (paint_layout, paint_group) = make_group(
            &device,
            "paint",
            wgpu::ShaderStages::COMPUTE,
            &steps,
            &[(1, true, &pos), (3, false, &colors), (4, true, &picture)],
        );
        let (draw_layout, draw_group) = make_group(
            &device,
            "draw",
            wgpu::ShaderStages::VERTEX,
            &steps,
            &[(1, true, &pos), (2, true, &colors)],
        );

        let render = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState {
                    module: &render_module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &render_module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        Sim {
            integrate: compute(&sim_layout, &sim_module, "integrate"),
            reduce: compute(&sim_layout, &sim_module, "reduce"),
            scan_blocks: compute(&sim_layout, &sim_module, "scan_blocks"),
            downsweep: compute(&sim_layout, &sim_module, "downsweep"),
            scatter: compute(&sim_layout, &sim_module, "scatter"),
            collide: compute(&sim_layout, &sim_module, "collide"),
            collide_viscous: compute(&sim_layout, &sim_module, "collide_viscous"),
            repel_mouse: compute(&sim_layout, &sim_module, "repel_mouse"),
            paint_picture: compute(&paint_layout, &render_module, "paint_picture"),
            paint_bins: compute(&paint_layout, &render_module, "paint_bins"),
            draw_particles: render("vs_particle"),
            draw_obstacles: render("vs_obstacle"),
            sim_group,
            paint_group,
            draw_group,
            pos,
            last,
            steps,
            aspect: DEFAULT_WIDTH / BASE_HEIGHT,
            spawner,
            obstacles: Obstacles::new(OBSTACLE_SCENE),
            emit_count: 0,
            device,
            queue,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn nb_particles(&self) -> usize {
        self.spawner.len
    }

    /// Current positions: `[x, y, unused, meta]`, in no particular order.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.pos
    }

    /// Start over with an empty world. Colours are kept, and the simulation is
    /// deterministic, so a painted picture re-forms on replay.
    pub fn restart(&mut self) {
        self.spawner.len = 0;
        self.obstacles.restart();
        self.emit_count = 0;
        self.spawner.world = self.target_world();
    }

    /// Current world size.
    pub fn world(&self) -> Vec2 {
        self.spawner.world
    }

    /// Particle count at which emission stops.
    pub fn limit(&self) -> usize {
        self.spawner.limit
    }

    pub fn set_limit(&mut self, limit: usize) {
        self.spawner.limit = limit;
    }

    pub fn streams(&self) -> u32 {
        self.spawner.streams
    }

    pub fn set_streams(&mut self, streams: u32) {
        self.spawner.streams = streams.max(1);
    }

    /// Shape the world to fill a `size` view. The walls glide to their new
    /// place as the simulation runs.
    pub fn fit_world(&mut self, size: Vec2) {
        self.aspect = size.x / size.y;
    }

    /// World size that fits the view and has room for all the particles. Views
    /// too narrow or wide for the scenes are letterboxed.
    fn target_world(&self) -> Vec2 {
        let count = self.spawner.limit.max(self.spawner.len) as f32;
        let area = count * particle_area() / MAX_FILL;
        let aspect = self
            .aspect
            .clamp(MIN_WIDTH / BASE_HEIGHT, MAX_WIDTH / BASE_HEIGHT);
        let border = 2.0 * BORDER_PADDING;
        let height = (area / aspect).sqrt().max(BASE_HEIGHT - border);
        vec2(height * aspect, height) + border
    }

    fn bins(&self) -> glam::UVec2 {
        (self.spawner.world / BIN_SIZE as f32).ceil().as_uvec2()
    }

    /// Where the world lands in a `size` view: top-left corner and extent.
    fn viewport(&self, size: Vec2) -> (Vec2, Vec2) {
        let world = self.spawner.world - 2.0 * BORDER_PADDING;
        let extent = (world * (size / world).min_element()).min(size);
        ((size - extent) * 0.5, extent)
    }

    /// World position of a point in a `size` view.
    pub fn view_to_world(&self, point: Vec2, size: Vec2) -> Vec2 {
        let (origin, extent) = self.viewport(size);
        let world = self.spawner.world - 2.0 * BORDER_PADDING;
        BORDER_PADDING + (point - origin) / extent * world
    }

    /// Handles of the selected obstacle in a `size` view.
    pub fn gizmo(&self, size: Vec2) -> Option<Gizmo> {
        let o = self.obstacles.selected()?;
        let destination = o.destination(self.spawner.world);
        let (origin, extent) = self.viewport(size);
        let scale = extent.y / (self.spawner.world.y - 2.0 * BORDER_PADDING);
        Some(Gizmo {
            is_bar: o.is_bar,
            center: origin + (destination.center - BORDER_PADDING) * scale,
            axis: if o.speed() == 0.0 {
                Vec2::from_angle(o.angle())
            } else {
                Vec2::X
            },
            size: destination.size * scale,
            speed: o.speed(),
            scale: scale * self.spawner.world.y / BASE_HEIGHT,
            view: size,
        })
    }

    fn step_uniform(&self, dt: f32, substeps: usize, mouse: Option<Mouse>) -> Step {
        let mut gpu = [bytemuck::Zeroable::zeroed(); MAX_OBSTACLES];
        let list = self.obstacles.list();
        let selected = self.obstacles.selected_index();
        for (i, o) in list.iter().enumerate() {
            gpu[i] = gpu_obstacle(o.placed(self.spawner.world), selected == Some(i));
        }
        Step {
            acc: (GRAVITY * (dt * dt)).to_array(),
            count: self.spawner.len as u32,
            obstacle_count: list.len() as u32,
            mouse: mouse.map_or([0.0; 2], |m| m.pos.to_array()),
            mouse_radius: mouse.map_or(0.0, |m| m.radius),
            viscosity: VISCOSITY_K * substeps as f32,
            world: self.spawner.world.to_array(),
            bins: self.bins().to_array(),
            obstacles: gpu,
        }
    }

    /// Record `frames` simulation frames. Each one emits a batch, then runs
    /// `substeps` steps of `dt`.
    ///
    /// Uploads go through `queue.write_buffer`, which lands before the
    /// encoder's commands, so call this at most once per submission. Batches
    /// for later frames are safe to upload early: they sit past the `count`
    /// of the frames before them.
    pub fn advance(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frames: usize,
        substeps: usize,
        dt: f32,
        input: Input,
        timer: Option<&GpuTimer>,
    ) {
        let mouse = input.push;
        assert!(frames * substeps <= MAX_SUBSTEPS);
        if frames * substeps == 0 {
            return;
        }
        let first = self.spawner.len;
        let mut uniforms = vec![0u8; frames * substeps * STEP_STRIDE];
        let mut slot = 0;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("simulate"),
            timestamp_writes: timer.and_then(|t| t.sim_writes()),
        });

        for _ in 0..frames {
            let to_target = self.target_world() - self.spawner.world;
            self.spawner.world +=
                to_target.clamp(Vec2::splat(-WALL_SPEED), Vec2::splat(WALL_SPEED));
            // One extra entry for the end sentinel.
            let blocks = (self.bins().element_product() as usize + 1).div_ceil(BLOCK);
            assert!(blocks <= MAX_BLOCKS, "world too large");
            let blocks = blocks as u32;

            if let Some(at) = input.add {
                // Adding by hand may go past the limit, which then follows.
                let limit = self.spawner.limit;
                self.spawner.limit = MAX_PARTICLES;
                emit::brush(&mut self.spawner, self.emit_count, at);
                self.spawner.limit = limit.max(self.spawner.len);
            }
            emit::dispatch(&mut self.spawner, self.emit_count);
            self.emit_count = self.emit_count.wrapping_add(1);
            let particle_groups = (self.spawner.len as u32).div_ceil(256);

            for substep in 0..substeps {
                // Viscosity acts slowly but reaches far, which makes it costly:
                // apply a whole frame's worth at once.
                let collide = if substep == 0 {
                    &self.collide_viscous
                } else {
                    &self.collide
                };
                self.obstacles.advance(dt, substeps - substep);
                let step = self.step_uniform(dt, substeps, mouse);
                let offset = slot * STEP_STRIDE;
                uniforms[offset..offset + std::mem::size_of::<Step>()]
                    .copy_from_slice(bytemuck::bytes_of(&step));
                slot += 1;

                pass.set_bind_group(0, &self.sim_group, &[offset as u32]);
                for (pipeline, groups) in [
                    (&self.integrate, particle_groups),
                    (&self.reduce, blocks),
                    (&self.scan_blocks, 1),
                    (&self.downsweep, blocks),
                    (&self.scatter, particle_groups),
                    (collide, particle_groups),
                ] {
                    pass.set_pipeline(pipeline);
                    pass.dispatch_workgroups(groups, 1, 1);
                }
            }
            if mouse.is_some() {
                pass.set_pipeline(&self.repel_mouse);
                pass.dispatch_workgroups(particle_groups, 1, 1);
            }
        }
        drop(pass);

        self.queue.write_buffer(&self.steps, 0, &uniforms);
        if !self.spawner.new_pos.is_empty() {
            self.queue.write_buffer(
                &self.pos,
                first as u64 * 16,
                bytemuck::cast_slice(&self.spawner.new_pos),
            );
            self.queue.write_buffer(
                &self.last,
                first as u64 * 8,
                bytemuck::cast_slice(&self.spawner.new_last),
            );
            self.spawner.new_pos.clear();
            self.spawner.new_last.clear();
        }
    }

    pub fn paint(&self, encoder: &mut wgpu::CommandEncoder, paint: Paint) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &self.paint_group, &[self.write_draw_slot()]);
        pass.set_pipeline(match paint {
            Paint::Picture => &self.paint_picture,
            Paint::Bins => &self.paint_bins,
        });
        pass.dispatch_workgroups((self.spawner.len as u32).div_ceil(256), 1, 1);
    }

    /// Draw into `view`, which is `size` pixels.
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: Vec2,
        timer: Option<&GpuTimer>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.and_then(|t| t.draw_writes()),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let (origin, extent) = self.viewport(size);
        pass.set_viewport(origin.x, origin.y, extent.x, extent.y, 0.0, 1.0);
        pass.set_bind_group(0, &self.draw_group, &[self.write_draw_slot()]);
        let obstacles = self.obstacles.list().len();
        pass.set_pipeline(&self.draw_obstacles);
        pass.draw(0..4, 0..obstacles as u32);
        pass.set_pipeline(&self.draw_particles);
        pass.draw(0..4, 0..self.spawner.len as u32);
    }

    /// Upload the current state for drawing, and return its uniform offset.
    fn write_draw_slot(&self) -> u32 {
        let offset = DRAW_SLOT * STEP_STRIDE;
        let step = self.step_uniform(0.0, 0, None);
        self.queue
            .write_buffer(&self.steps, offset as u64, bytemuck::bytes_of(&step));
        offset as u32
    }
}
