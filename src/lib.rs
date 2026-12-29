//! Particle simulation running on WebGPU: the solver is in `sim.wgsl`, drawing
//! in `render.wgsl`, and `sim.rs` drives both.

/// Size the scenes and emitters are laid out for. The actual world is at least
/// this high, and scales up to hold more particles.
pub const BASE_HEIGHT: f32 = 1200.0;
pub const DEFAULT_WIDTH: f32 = 1200.0;
/// Limits on the world's width, relative to a height of `BASE_HEIGHT`. The
/// scenes need the minimum to fit; the maximum bounds the bin grid.
pub const MIN_WIDTH: f32 = 900.0;
pub const MAX_WIDTH: f32 = 3200.0;

mod emit;
pub mod gizmo;
pub mod obstacles;
pub mod physics;
pub mod sim;
pub mod timer;

#[cfg(target_arch = "wasm32")]
mod web;
