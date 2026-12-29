//! Simulation constants, plus the CPU side of emission: `Physics` queues newly
//! emitted particles for upload. The solver itself lives in `sim.wgsl`.

use glam::{vec2, Vec2};

use crate::{BASE_HEIGHT, DEFAULT_WIDTH};

pub const MAX_PARTICLES: usize = 1_000_000;
pub const MAX_RADIUS: f32 = 2.0;
/// Particle radii are drawn from this range.
pub const RADII: [f32; 2] = [MAX_RADIUS * 0.5, MAX_RADIUS * 0.6];
pub const BIN_SIZE: usize = 4;
pub const BORDER_PADDING: f32 = 15.0;
pub const GRAVITY: Vec2 = Vec2::new(0.0, 200.0);
pub const WALL_DAMPING: f32 = 0.75;
pub const COLLISION_RESPONSE: f32 = 0.5 * WALL_DAMPING;
pub const SMOOTH_H: f32 = 2.0 * BIN_SIZE as f32;
pub const VISCOSITY_K: f32 = 0.02;

/// Bits of a particle's `meta` word that hold its id; the radius is above.
pub const ID_BITS: u32 = 20;
const _: () = assert!(MAX_PARTICLES <= 1 << ID_BITS);

/// Area a particle takes up in the world, in a perfect hexagonal packing.
pub fn particle_area() -> f32 {
    let r = (RADII[0] + RADII[1]) * 0.5;
    2.0 * 3f32.sqrt() * r * r
}

pub struct Physics {
    pub(crate) len: usize,
    /// Emission stops at this many particles.
    pub(crate) limit: usize,
    /// Side-by-side streams, for emitters that support it.
    pub(crate) streams: u32,
    /// Current world size.
    pub(crate) world: Vec2,
    /// `meta` words: radius (12 bits, position within `RADII`) and id.
    meta: Vec<u32>,
    /// Emitted since the last upload: `[x, y, 0, meta]`, as bits.
    pub(crate) new_pos: Vec<[u32; 4]>,
    pub(crate) new_last: Vec<[f32; 2]>,
}

impl Physics {
    pub(crate) fn new() -> Self {
        Physics {
            len: 0,
            limit: 150_000,
            streams: 1,
            world: vec2(DEFAULT_WIDTH, BASE_HEIGHT),
            meta: (0..MAX_PARTICLES as u32)
                .map(|id| {
                    let radius = quad_rand::gen_range(0.0f32, 4095.0).round() as u32;
                    radius << ID_BITS | id
                })
                .collect(),
            new_pos: Vec::new(),
            new_last: Vec::new(),
        }
    }

    pub(crate) fn try_add_object(&mut self, pos: Vec2, vel: Vec2) -> bool {
        if self.len >= self.limit.min(MAX_PARTICLES) {
            return false;
        }
        let meta = self.meta[self.len];
        self.new_pos
            .push([pos.x.to_bits(), pos.y.to_bits(), 0, meta]);
        self.new_last.push((pos - vel).to_array());
        self.len += 1;
        true
    }
}
