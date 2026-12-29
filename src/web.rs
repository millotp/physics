//! Browser shell: canvas, input, frame pacing, statistics and the `?bench` mode.

use std::cell::RefCell;
use std::f32::consts::TAU;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use glam::{vec2, Vec2};
use wasm_bindgen::prelude::*;
use web_sys::{
    CanvasRenderingContext2d, Event, HtmlCanvasElement, HtmlInputElement, KeyboardEvent,
    PointerEvent,
};

use crate::gizmo::{Gizmo, Handle, DIAL, HANDLES};
use crate::obstacles::Obstacle;
use crate::sim::{Input, Mouse, Paint, Sim};
use crate::timer::GpuTimer;

/// Simulation frames per second of wall-clock time.
const SIM_HZ: f64 = 120.0;
const SUBSTEPS: usize = 5;
const DT: f32 = 1.0 / 120.0 / SUBSTEPS as f32;
/// Most simulation frames to run per displayed frame, and the GPU time they may
/// take together with drawing. Beyond that the simulation slows down instead:
/// catching up would cost more frame rate than it gains in speed.
const MAX_CATCH_UP: f64 = 2.0;
const CATCH_UP_MS: f64 = 1000.0 / 60.0;
/// Reach of the cursor when pushing, as a fraction of the world's height.
const MOUSE_RADIUS: f32 = 73.0 / 1200.0;
/// How close to an obstacle a click selects it, in CSS pixels.
const GRAB_MARGIN: f32 = 6.0;
/// How often the numbers are refreshed.
const STATS_MS: f64 = 500.0;
/// Frames shown in the graph, and the time at its top edge.
const GRAPH_FRAMES: usize = 240;
const GRAPH_MS: f64 = 25.0;

/// Submissions the GPU has not finished yet.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

#[derive(Copy, Clone, PartialEq)]
enum Tool {
    Push,
    Add,
}

#[derive(Copy, Clone, PartialEq)]
enum Drag {
    Tool(Tool),
    /// Moving the selected obstacle, held this far from its centre.
    Obstacle(Vec2),
    /// Dragging one of its handles, held this far from its centre.
    Handle(Handle, Vec2),
}

/// Running average and maximum.
#[derive(Default)]
struct Meter {
    sum: f64,
    max: f64,
    count: u32,
}

impl Meter {
    fn add(&mut self, v: f64) {
        self.sum += v;
        self.max = self.max.max(v);
        self.count += 1;
    }

    fn mean(&self) -> f64 {
        self.sum / self.count.max(1) as f64
    }
}

/// Measurements since the numbers were last refreshed.
#[derive(Default)]
struct Window {
    start: f64,
    frame: Meter,
    cpu: Meter,
    gpu_sim: Meter,
    gpu_draw: Meter,
    sim_frames: u32,
}

struct Stats {
    window: Window,
    timer: Option<GpuTimer>,
    graph: CanvasRenderingContext2d,
    /// (frame ms, GPU ms), as a ring buffer.
    history: Vec<(f64, f64)>,
    next: usize,
    last_gpu: f64,
    /// Smoothed GPU time of one simulation frame, and of drawing.
    sim_cost: f64,
    draw_cost: f64,
}

struct App {
    canvas: HtmlCanvasElement,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    sim: Sim,
    stats: Stats,
    paused: bool,
    single_step: bool,
    /// The canvas is out of date even if the simulation does not advance.
    redraw: bool,
    paint: Option<Paint>,
    /// What `#gizmo` currently contains.
    gizmo_svg: String,
    tool: Tool,
    /// What the pointer is doing while it is down.
    dragging: Option<Drag>,
    /// Pointer position in CSS pixels.
    pointer: Vec2,
    last_time: f64,
    /// Simulation frames owed.
    debt: f64,
}

type FrameCallback = Closure<dyn FnMut(f64)>;

fn window() -> web_sys::Window {
    web_sys::window().expect("running in a window")
}

fn now() -> f64 {
    window().performance().expect("performance API").now()
}

fn element<T: JsCast>(id: &str) -> Result<T, String> {
    window()
        .document()
        .and_then(|d| d.get_element_by_id(id))
        .and_then(|e| e.dyn_into().ok())
        .ok_or(format!("the page has no #{id}"))
}

fn set_text(id: &str, text: &str) {
    if let Ok(el) = element::<web_sys::Element>(id) {
        el.set_text_content(Some(text));
    }
}

/// `1234567` as `1,234,567`.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Contents of `#gizmo`; the looks are in `index.html`.
fn gizmo_svg(g: &Gizmo, active: Option<Handle>) -> String {
    let (c, size) = (g.center, g.size);
    let mut out = String::new();
    if g.is_bar {
        // The bar itself may be spinning: show what the handles are attached to.
        out += &format!(
            r#"<rect class="outline" x="{}" y="{}" width="{}" height="{}" transform="translate({} {}) rotate({})"/>"#,
            -size.x,
            -size.y,
            size.x * 2.0,
            size.y * 2.0,
            c.x,
            c.y,
            g.axis.to_angle().to_degrees(),
        );
        out += &format!(
            r#"<circle class="outline" cx="{}" cy="{}" r="{DIAL}"/>"#,
            c.x, c.y
        );
        if let Some(end) = g.position(Handle::Spin) {
            out += &format!(
                r#"<path class="arc" d="M {} {} A {DIAL} {DIAL} 0 0 {} {} {}"/>"#,
                c.x,
                c.y - DIAL,
                (g.speed > 0.0) as u8,
                end.x,
                end.y,
            );
        }
    } else {
        out += &format!(
            r#"<circle class="outline" cx="{}" cy="{}" r="{}"/>"#,
            c.x, c.y, size.x
        );
    }
    for handle in HANDLES {
        let Some(p) = g.position(handle) else {
            continue;
        };
        let radius = if active == Some(handle) { 8 } else { 6 };
        out += &format!(
            r#"<circle class="{handle:?}" cx="{}" cy="{}" r="{radius}"/>"#,
            p.x, p.y
        );
        if handle == Handle::Delete {
            out += &format!(
                r#"<path class="cross" d="M {} {} l 5 5 m 0 -5 l -5 5"/>"#,
                p.x - 2.5,
                p.y - 2.5
            );
        }
        if active == Some(handle) {
            out += &format!(
                r#"<text x="{}" y="{}">{}</text>"#,
                p.x + 14.0,
                p.y + 4.0,
                g.label(handle)
            );
        }
    }
    out
}

fn request_frame(f: &FrameCallback) {
    window()
        .request_animation_frame(f.as_ref().unchecked_ref())
        .expect("requestAnimationFrame");
}

#[wasm_bindgen(start)]
pub fn main() {
    console_error_panic_hook::set_once();
    wasm_bindgen_futures::spawn_local(async {
        if let Err(e) = run().await {
            set_text("stats", &format!("Could not start:\n{e}"));
        }
    });
}

async fn run() -> Result<(), String> {
    let canvas: HtmlCanvasElement = element("view")?;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
        .map_err(|e| e.to_string())?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("this browser has no usable WebGPU adapter ({e})"))?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            // Optional: without it there are no GPU times.
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        })
        .await
        .map_err(|e| e.to_string())?;
    let config = surface
        .get_default_config(&adapter, 1, 1)
        .ok_or("canvas is not supported by the adapter")?;
    let timer = GpuTimer::new(&device, &queue);
    let mut sim = Sim::new(device, queue, config.format);

    let query = window().location().search().unwrap_or_default();
    if query.contains("bench") {
        return bench(&mut sim).await;
    }

    let graph = element::<HtmlCanvasElement>("graph")?
        .get_context("2d")
        .ok()
        .flatten()
        .and_then(|c| c.dyn_into().ok())
        .ok_or("no 2D canvas")?;
    let mut app = App {
        canvas,
        surface,
        config,
        sim,
        stats: Stats {
            window: Window {
                start: now(),
                ..Default::default()
            },
            timer,
            graph,
            history: vec![(0.0, 0.0); GRAPH_FRAMES],
            next: 0,
            last_gpu: 0.0,
            sim_cost: 0.0,
            draw_cost: 0.0,
        },
        paused: false,
        single_step: false,
        redraw: true,
        paint: None,
        gizmo_svg: String::new(),
        tool: Tool::Push,
        dragging: None,
        pointer: Vec2::ZERO,
        last_time: now(),
        debt: 0.0,
    };
    // Start at the page's shape instead of gliding to it.
    app.resize();
    app.sim.restart();
    app.sync_controls();
    let app = Rc::new(RefCell::new(app));
    listen(&app)?;

    let tick: Rc<RefCell<Option<FrameCallback>>> = Rc::default();
    let next = tick.clone();
    *tick.borrow_mut() = Some(Closure::new(move |time| {
        app.borrow_mut().frame(time);
        request_frame(next.borrow().as_ref().expect("set before first frame"));
    }));
    request_frame(tick.borrow().as_ref().expect("just set"));
    Ok(())
}

fn listen(app: &Rc<RefCell<App>>) -> Result<(), String> {
    fn on<E: wasm_bindgen::convert::FromWasmAbi + 'static>(
        target: &web_sys::EventTarget,
        name: &str,
        f: impl FnMut(E) + 'static,
    ) {
        let closure = Closure::<dyn FnMut(E)>::new(f);
        target
            .add_event_listener_with_callback(name, closure.as_ref().unchecked_ref())
            .expect("addEventListener");
        closure.forget();
    }

    let canvas = app.borrow().canvas.clone();
    let a = app.clone();
    on(&canvas, "pointerdown", move |e: PointerEvent| {
        let mut app = a.borrow_mut();
        let tool = match e.button() {
            0 if e.shift_key() => Tool::Add,
            0 => app.tool,
            2 => Tool::Add,
            _ => return,
        };
        // Keep receiving moves when the pointer leaves the canvas.
        let _ = app.canvas.set_pointer_capture(e.pointer_id());
        app.pointer = vec2(e.offset_x() as f32, e.offset_y() as f32);
        let plain_click = e.button() == 0 && !e.shift_key();
        app.press(tool, plain_click);
    });
    let a = app.clone();
    on(&canvas, "pointermove", move |e: PointerEvent| {
        let mut app = a.borrow_mut();
        app.pointer = vec2(e.offset_x() as f32, e.offset_y() as f32);
        app.redraw |= matches!(app.dragging, Some(Drag::Obstacle(_) | Drag::Handle(..)));
    });
    for name in ["pointerup", "pointercancel"] {
        let a = app.clone();
        on(&canvas, name, move |_: PointerEvent| {
            a.borrow_mut().dragging = None;
        });
    }
    on(&canvas, "contextmenu", |e: Event| e.prevent_default());

    let limit: HtmlInputElement = element("limit")?;
    let a = app.clone();
    on(&limit.clone(), "input", move |_: Event| {
        let mut app = a.borrow_mut();
        app.sim.set_limit(limit.value_as_number() as usize);
        app.sync_controls();
    });
    let streams: HtmlInputElement = element("streams")?;
    let a = app.clone();
    on(&streams.clone(), "input", move |_: Event| {
        let mut app = a.borrow_mut();
        app.sim.set_streams(streams.value_as_number() as u32);
        app.sync_controls();
    });

    let a = app.clone();
    on(&window(), "keydown", move |e: KeyboardEvent| {
        if e.ctrl_key() || e.meta_key() || e.alt_key() {
            return;
        }
        let mut app = a.borrow_mut();
        app.redraw = true;
        match e.key().to_lowercase().as_str() {
            " " => {
                app.paused = !app.paused;
                e.prevent_default();
            }
            "n" => {
                app.paused = true;
                app.single_step = true;
            }
            "i" => app.paint = Some(Paint::Picture),
            "b" => app.paint = Some(Paint::Bins),
            "r" => app.sim.restart(),
            "a" => {
                app.tool = match app.tool {
                    Tool::Push => Tool::Add,
                    Tool::Add => Tool::Push,
                };
                app.sync_controls();
            }
            "o" => app.add_obstacle(|at| Obstacle::circle(at, 50.0)),
            "l" => app.add_obstacle(|at| Obstacle::bar(at, vec2(100.0, 12.0), 0.0, 0.5 * TAU)),
            "delete" | "backspace" => {
                app.sim.obstacles.remove_selected();
            }
            "escape" => app.sim.obstacles.select(None),
            "h" => {
                if let Ok(panel) = element::<web_sys::Element>("panel") {
                    let _ = panel.toggle_attribute("hidden");
                }
            }
            _ => (),
        }
    });
    Ok(())
}

impl App {
    /// Make the panel's controls reflect the simulation's settings.
    fn sync_controls(&self) {
        if let Ok(limit) = element::<HtmlInputElement>("limit") {
            limit.set_value_as_number(self.sim.limit() as f64);
        }
        set_text("limit-value", &thousands(self.sim.limit()));
        if let Ok(streams) = element::<HtmlInputElement>("streams") {
            streams.set_value_as_number(self.sim.streams() as f64);
        }
        set_text(
            "streams-value",
            &format!(
                "{} · {}/s",
                self.sim.streams(),
                thousands(self.sim.streams() as usize * 48 * SIM_HZ as usize)
            ),
        );
        set_text(
            "mode",
            match self.tool {
                Tool::Push => "drag: push",
                Tool::Add => "drag: add",
            },
        );
    }

    fn pointer_in_world(&self) -> Vec2 {
        self.sim.view_to_world(self.pointer, self.css_size())
    }

    fn obstacle_at_pointer(&self) -> Option<usize> {
        let margin = self
            .sim
            .view_to_world(self.pointer + vec2(GRAB_MARGIN, 0.0), self.css_size())
            - self.pointer_in_world();
        self.sim
            .obstacles
            .find(self.pointer_in_world(), self.sim.world(), margin.x)
    }

    /// The pointer went down: grab what is under it, or use the tool.
    fn press(&mut self, tool: Tool, can_grab: bool) {
        self.dragging = Some(Drag::Tool(tool));
        if !can_grab {
            return;
        }
        self.redraw = true;
        if let Some(gizmo) = self.sim.gizmo(self.css_size()) {
            if let Some(handle) = gizmo.hit(self.pointer) {
                if handle == Handle::Delete {
                    self.sim.obstacles.remove_selected();
                    self.dragging = None;
                } else if let Some(at) = gizmo.position(handle) {
                    self.dragging = Some(Drag::Handle(handle, at - self.pointer));
                }
                return;
            }
        }
        let hit = self.obstacle_at_pointer();
        self.sim.obstacles.select(hit);
        if let Some(o) = self.sim.obstacles.selected() {
            let center = o.destination(self.sim.world()).center;
            self.dragging = Some(Drag::Obstacle(center - self.pointer_in_world()));
        }
    }

    /// Apply the drag in progress to the selected obstacle.
    fn drag_obstacle(&mut self) {
        let world = self.sim.world();
        match self.dragging {
            Some(Drag::Obstacle(offset)) => {
                let to = self.pointer_in_world() + offset;
                if let Some(o) = self.sim.obstacles.selected_mut() {
                    o.move_to(to, world);
                }
            }
            Some(Drag::Handle(handle, offset)) => {
                let gizmo = self.sim.gizmo(self.css_size());
                if let (Some(g), Some(o)) = (gizmo, self.sim.obstacles.selected_mut()) {
                    g.drag(handle, self.pointer + offset, o);
                }
            }
            _ => (),
        }
    }

    /// Show the selected obstacle's handles, and what the pointer is over.
    fn update_gizmo(&mut self) {
        let gizmo = self.sim.gizmo(self.css_size());
        let active = match self.dragging {
            Some(Drag::Handle(handle, _)) => Some(handle),
            Some(_) => None,
            None => gizmo.as_ref().and_then(|g| g.hit(self.pointer)),
        };
        let cursor = if active.is_some() {
            "handle"
        } else if self.dragging.is_none() && self.obstacle_at_pointer().is_some()
            || matches!(self.dragging, Some(Drag::Obstacle(_)))
        {
            "over"
        } else {
            ""
        };
        self.canvas.set_class_name(cursor);
        let svg = gizmo.map_or(String::new(), |g| gizmo_svg(&g, active));
        if svg != self.gizmo_svg {
            if let Ok(el) = element::<web_sys::Element>("gizmo") {
                el.set_inner_html(&svg);
            }
            self.gizmo_svg = svg;
        }
    }

    fn add_obstacle(&mut self, make: impl Fn(Vec2) -> Obstacle) {
        let spot = self.sim.obstacles.free_spot(self.sim.world());
        self.sim.obstacles.add(make(spot));
    }

    fn css_size(&self) -> Vec2 {
        vec2(
            self.canvas.client_width().max(1) as f32,
            self.canvas.client_height().max(1) as f32,
        )
    }

    /// Match the backing store and the world to the canvas' on-screen size.
    fn resize(&mut self) {
        let dpr = window().device_pixel_ratio() as f32;
        let max = self.sim.device().limits().max_texture_dimension_2d as f32;
        let css = self.css_size();
        // Scale both sides alike when hitting the limit, to keep the shape.
        let scale = dpr.min(max / css.max_element());
        let size = (css * scale).round().max(Vec2::ONE).as_uvec2();
        if (size.x, size.y) != (self.config.width, self.config.height) {
            self.canvas.set_width(size.x);
            self.canvas.set_height(size.y);
            self.config.width = size.x;
            self.config.height = size.y;
            self.surface.configure(self.sim.device(), &self.config);
            self.sim.fit_world(size.as_vec2());
            self.redraw = true;
        }
    }

    fn input(&self) -> Input {
        let at = self.pointer_in_world();
        match self.dragging {
            Some(Drag::Tool(Tool::Push)) => Input {
                push: Some(Mouse {
                    pos: at,
                    radius: MOUSE_RADIUS * self.sim.world().y,
                }),
                add: None,
            },
            Some(Drag::Tool(Tool::Add)) => Input {
                push: None,
                add: Some(at),
            },
            Some(Drag::Obstacle(_) | Drag::Handle(..)) | None => Input::default(),
        }
    }

    fn frame(&mut self, time: f64) {
        // Let a slow GPU drain instead of queueing up latency.
        if IN_FLIGHT.load(Relaxed) >= 3 {
            return;
        }
        let cpu_start = now();
        self.resize();
        self.drag_obstacle();
        self.update_gizmo();

        let elapsed = (time - self.last_time).max(0.0);
        self.last_time = time;
        self.debt += elapsed / 1000.0 * SIM_HZ;
        // Rounding (not flooring) absorbs vsync jitter: a 120 Hz display gets
        // exactly one simulation frame per refresh.
        let mut frames = self.debt.round();
        self.debt -= frames;
        let catch_up_ms = MAX_CATCH_UP * self.stats.sim_cost + self.stats.draw_cost;
        frames = frames.min(if catch_up_ms < CATCH_UP_MS {
            MAX_CATCH_UP
        } else {
            1.0
        });
        if self.paused {
            frames = if self.single_step { 1.0 } else { 0.0 };
        }
        self.single_step = false;
        if frames == 0.0 && self.paused {
            self.sim.obstacles.settle();
        }
        let frames = frames as usize;
        if frames == 0 && self.paused && !self.redraw {
            // Nothing changed: the canvas keeps its last image.
            self.stats.last_gpu = 0.0;
            self.record(time, elapsed, now() - cpu_start);
            return;
        }

        let (wgpu::CurrentSurfaceTexture::Success(target)
        | wgpu::CurrentSurfaceTexture::Suboptimal(target)) = self.surface.get_current_texture()
        else {
            return;
        };
        self.redraw = false;

        let input = self.input();
        let timer = &mut self.stats.timer;
        if let Some(t) = timer {
            t.begin(frames);
        }
        let mut encoder = self
            .sim
            .device()
            .create_command_encoder(&Default::default());
        self.sim
            .advance(&mut encoder, frames, SUBSTEPS, DT, input, timer.as_ref());
        if let Some(paint) = self.paint.take() {
            self.sim.paint(&mut encoder, paint);
        }
        let view = target.texture.create_view(&Default::default());
        let size = vec2(self.config.width as f32, self.config.height as f32);
        self.sim.draw(&mut encoder, &view, size, timer.as_ref());
        if let Some(t) = timer {
            t.resolve(&mut encoder);
        }
        IN_FLIGHT.fetch_add(1, Relaxed);
        self.sim.queue().submit([encoder.finish()]);
        self.sim.queue().on_submitted_work_done(|| {
            IN_FLIGHT.fetch_sub(1, Relaxed);
        });
        self.sim.queue().present(target);
        if let Some(t) = timer {
            t.end();
        }

        self.stats.window.sim_frames += frames as u32;
        self.record(time, elapsed, now() - cpu_start);
    }

    fn record(&mut self, time: f64, frame_ms: f64, cpu_ms: f64) {
        let stats = &mut self.stats;
        for t in stats.timer.iter().flat_map(|t| t.poll()) {
            stats.window.gpu_sim.add(t.sim_ms as f64);
            stats.window.gpu_draw.add(t.draw_ms as f64);
            if t.sim_frames > 0 {
                let cost = t.sim_ms as f64 / t.sim_frames as f64;
                stats.sim_cost += (cost - stats.sim_cost) * 0.1;
            }
            stats.draw_cost += (t.draw_ms as f64 - stats.draw_cost) * 0.1;
            stats.last_gpu = (t.sim_ms + t.draw_ms) as f64;
        }
        stats.window.frame.add(frame_ms);
        stats.window.cpu.add(cpu_ms);
        stats.history[stats.next] = (frame_ms, stats.last_gpu);
        stats.next = (stats.next + 1) % GRAPH_FRAMES;
        if stats.next.is_multiple_of(4) {
            stats.draw_graph();
        }

        let w = &stats.window;
        let elapsed = time - w.start;
        if elapsed < STATS_MS {
            return;
        }
        let gpu = |m: &Meter| match stats.timer {
            Some(_) => format!("{:6.2} ms", m.mean()),
            None => "   n/a".into(),
        };
        let text = format!(
            "particles  {:>9}\n\
             fps        {:6.0}\n\
             frame      {:6.2} ms\n\
             \u{20} worst    {:6.2} ms\n\
             gpu sim    {}\n\
             gpu draw   {}\n\
             cpu        {:6.2} ms\n\
             speed      {}",
            thousands(self.sim.nb_particles()),
            w.frame.count as f64 * 1000.0 / elapsed,
            w.frame.mean(),
            w.frame.max,
            gpu(&w.gpu_sim),
            gpu(&w.gpu_draw),
            w.cpu.mean(),
            if self.paused {
                "paused".into()
            } else {
                format!("{:6.2} x", w.sim_frames as f64 * 1000.0 / elapsed / SIM_HZ)
            },
        );
        set_text("stats", &text);
        self.stats.window = Window {
            start: time,
            ..Default::default()
        };
        // Adding by hand can raise the limit.
        self.sync_controls();
    }
}

impl Stats {
    fn draw_graph(&self) {
        let ctx = &self.graph;
        let Some(canvas) = ctx.canvas() else { return };
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        let bar = w / GRAPH_FRAMES as f64;
        let height = |ms: f64| (ms / GRAPH_MS).min(1.0) * h;
        ctx.clear_rect(0.0, 0.0, w, h);
        for (color, pick) in [
            ("#5a5a66", (|s| s.0) as fn(&(f64, f64)) -> f64),
            ("#5fd38a", |s| s.1),
        ] {
            ctx.set_fill_style_str(color);
            let (newer, older) = self.history.split_at(self.next);
            for (i, sample) in older.iter().chain(newer).enumerate() {
                let y = height(pick(sample));
                ctx.fill_rect(i as f64 * bar, h - y, bar, y);
            }
        }
        ctx.set_fill_style_str("rgb(255 255 255 / 35%)");
        for ms in [1000.0 / 120.0, 1000.0 / 60.0] {
            ctx.fill_rect(0.0, h - height(ms), w, 1.0);
        }
    }
}

/// Simulation only: every frame emits one batch and runs 10 substeps of 1/600 s.
/// Measured once at each particle count of interest, over 100 frames.
async fn bench(sim: &mut Sim) -> Result<(), String> {
    const FRAMES: usize = 100;
    let mut report = String::from("simulation only\n10 substeps per frame\n");
    let mut done = 0;
    for warmup in [500usize, 1360, 3200] {
        run_frames(sim, warmup - done).await?;
        let start = now();
        run_frames(sim, FRAMES).await?;
        let ms = (now() - start) / FRAMES as f64;
        done = warmup + FRAMES;
        report += &format!("{:>9}: {ms:.2} ms/frame\n", thousands(sim.nb_particles()));
        set_text("stats", &report);
    }
    report += "done";
    set_text("stats", &report);
    Ok(())
}

async fn run_frames(sim: &mut Sim, frames: usize) -> Result<(), String> {
    let mut left = frames;
    while left > 0 {
        // Bounded batches keep the command queue short.
        for _ in 0..left.min(50) {
            let mut encoder = sim.device().create_command_encoder(&Default::default());
            sim.advance(&mut encoder, 1, 10, 1.0 / 600.0, Input::default(), None);
            sim.queue().submit([encoder.finish()]);
        }
        left = left.saturating_sub(50);
        let (tx, rx) = futures_channel::oneshot::channel();
        sim.queue().on_submitted_work_done(move || {
            let _ = tx.send(());
        });
        rx.await.map_err(|e| e.to_string())?;
    }
    Ok(())
}
