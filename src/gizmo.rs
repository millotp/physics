//! Handles for editing the selected obstacle: where they are, and what dragging
//! them does. Everything here is in view coordinates (CSS pixels).

use std::f32::consts::TAU;

use glam::{vec2, Vec2};

use crate::obstacles::Obstacle;

/// Radius of the spin dial.
pub const DIAL: f32 = 48.0;
/// Distance from the obstacle's edge to its size handles.
const GAP: f32 = 12.0;
/// How close to a handle a click grabs it.
const REACH: f32 = 11.0;
/// Fastest spin, in rad/s, and where it is on the dial, in radians from the top.
const MAX_SPEED: f32 = 2.0 * TAU;
const MAX_TURN: f32 = 150.0 / 360.0 * TAU;
/// The dial snaps to a standstill this close to the top.
const SNAP: f32 = 6.0 / 360.0 * TAU;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Handle {
    /// Radius of a circle; length, and angle at rest, of a bar.
    Size,
    Thickness,
    Spin,
    Delete,
}

pub const HANDLES: [Handle; 4] = [
    Handle::Size,
    Handle::Thickness,
    Handle::Spin,
    Handle::Delete,
];

pub struct Gizmo {
    pub is_bar: bool,
    pub center: Vec2,
    /// Direction of the size handle. A spinning bar's handles stay still.
    pub axis: Vec2,
    /// Half extents of a bar, or (radius, 0).
    pub size: Vec2,
    pub speed: f32,
    /// Pixels per unit of obstacle size.
    pub scale: f32,
    /// Size of the view.
    pub view: Vec2,
}

impl Gizmo {
    /// `None` if the obstacle does not have this handle.
    pub fn position(&self, handle: Handle) -> Option<Vec2> {
        if !self.is_bar && matches!(handle, Handle::Thickness | Handle::Spin) {
            return None;
        }
        // On the other side if it would be out of view.
        let place = |offset: Vec2| {
            let p = self.center + offset;
            let visible = p.cmpge(Vec2::ZERO).all() && p.cmple(self.view).all();
            if visible {
                p
            } else {
                self.center - offset
            }
        };
        Some(match handle {
            Handle::Size => place(self.axis * (self.size.x + GAP)),
            Handle::Thickness => {
                // The lower side: a dial at rest has its handle at the top.
                let side = self.axis.perp();
                let side = if side.y < 0.0 { -side } else { side };
                place(side * (self.size.y + GAP))
            }
            Handle::Spin => {
                let turn = self.turn();
                self.center + vec2(turn.sin(), -turn.cos()) * DIAL
            }
            Handle::Delete if self.is_bar => place(vec2(0.0, self.size.y.max(DIAL) + 2.0 * GAP)),
            Handle::Delete => place(vec2(0.0, self.size.x + 1.5 * GAP)),
        })
    }

    /// Clockwise angle of the spin handle from the top of the dial.
    pub fn turn(&self) -> f32 {
        self.speed / MAX_SPEED * MAX_TURN
    }

    pub fn hit(&self, point: Vec2) -> Option<Handle> {
        HANDLES
            .into_iter()
            .filter_map(|h| Some((h, self.position(h)?.distance(point))))
            .filter(|(_, d)| *d <= REACH)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(h, _)| h)
    }

    /// Change the obstacle so that the handle ends up at `point`.
    pub fn drag(&self, handle: Handle, point: Vec2, obstacle: &mut Obstacle) {
        let d = point - self.center;
        let units = |pixels: f32| (pixels - GAP) / self.scale;
        match handle {
            Handle::Size if !self.is_bar => {
                obstacle.size.x = units(d.length()).clamp(10.0, 300.0);
            }
            Handle::Size if self.speed != 0.0 => {
                obstacle.size.x = units(d.dot(self.axis).abs()).clamp(10.0, 400.0);
            }
            Handle::Size => {
                obstacle.size.x = units(d.length()).clamp(10.0, 400.0);
                if d != Vec2::ZERO {
                    obstacle.set_angle(d.to_angle());
                }
            }
            Handle::Thickness => {
                obstacle.size.y = units(d.dot(self.axis.perp()).abs()).clamp(5.0, 100.0);
            }
            Handle::Spin => {
                let mut turn = d.x.atan2(-d.y);
                if turn.abs() < SNAP {
                    turn = 0.0;
                } else if turn.abs() > MAX_TURN {
                    // Do not flip direction when overshooting past the bottom.
                    let direction = if self.speed == 0.0 { turn } else { self.speed };
                    turn = MAX_TURN.copysign(direction);
                }
                obstacle.set_speed(turn / MAX_TURN * MAX_SPEED);
            }
            Handle::Delete => (),
        }
    }

    pub fn label(&self, handle: Handle) -> String {
        let units = |pixels: f32| (pixels / self.scale).round();
        match handle {
            Handle::Size if !self.is_bar => format!("radius {}", units(self.size.x)),
            Handle::Size if self.speed != 0.0 => format!("length {}", units(self.size.x * 2.0)),
            Handle::Size => {
                // Counter-clockwise from the right, as on paper.
                let angle = (-self.axis.to_angle().to_degrees()).round() + 0.0;
                format!("length {}, {angle}°", units(self.size.x * 2.0))
            }
            Handle::Thickness => format!("thickness {}", units(self.size.y * 2.0)),
            Handle::Spin if self.speed == 0.0 => "stopped".into(),
            Handle::Spin => format!("{:.2} turns/s", self.speed.abs() / TAU),
            Handle::Delete => "delete".into(),
        }
    }
}
