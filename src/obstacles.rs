//! The obstacles, their starting layout, and editing them. Collision against
//! them happens in `sim.wgsl`.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::{vec2, Vec2};

use crate::BASE_HEIGHT;

/// Obstacle scene to start with. Pick a variant to change the playfield layout.
pub const OBSTACLE_SCENE: ObstacleScene = ObstacleScene::Cascade;

/// What static / animated obstacles populate the playfield.
#[allow(
    dead_code,
    reason = "variants are scene options selected via OBSTACLE_SCENE"
)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ObstacleScene {
    /// Original: one big circular bumper at `(850, 600)`.
    Single,
    /// Pachinko: 5 rows of pegs in a triangle pattern.
    Pachinko,
    /// A long oblong (capsule) sweeping around the centre.
    RotatingBar,
    /// Five small rotating crosses (two perpendicular rects per cross),
    /// each spinning at a different phase.
    RotatingCrosses,
    /// Ring of pegs around the centre.
    Ring,
    /// Three big circles at distinctive positions.
    FewCircles,
    /// A multi-stage path: splitter circle, V-funnel, rotating paddle,
    /// flanking circles, narrowing chevron, second paddle, bottom deflector.
    /// Designed to be paired with `EmitScene::Stream` so particles enter
    /// from the top centre and visibly thread through every stage.
    Cascade,
}

/// Angular velocity for the rotating bar variants (rad / sim-second).
const BAR_ANGULAR_VEL: f32 = 5.0;

/// Per-substep push factor for the static obstacle (and the mouse cursor).
pub const OBSTACLE_PUSH: f32 = 0.1;

/// Obstacles never throw particles faster than this, in units per substep.
/// Otherwise anything deep inside an obstacle that was just moved explodes.
pub const MAX_THROW: f32 = 3.0;

pub const MAX_OBSTACLES: usize = 64;

/// Lengths are relative to a world `BASE_HEIGHT` high, and positions to the
/// middle of its top edge, so that layouts stay centred and scale with it.
#[derive(Copy, Clone, Debug)]
pub struct Obstacle {
    pub is_bar: bool,
    pub center: Vec2,
    /// Half the length and thickness of a bar, or (radius, 0).
    pub size: Vec2,
    /// Angular velocity (rad / sim-second).
    speed: f32,
    /// Angle at the start of the simulation, and at rest.
    start_angle: f32,
    /// Where it is now, on its way to the values above.
    now: Pose,
}

#[derive(Copy, Clone, Debug, Default)]
struct Pose {
    center: Vec2,
    size: Vec2,
    angle: f32,
}

/// An obstacle in world coordinates.
#[derive(Copy, Clone, Debug)]
pub struct Placed {
    pub is_bar: bool,
    pub center: Vec2,
    pub axis: Vec2,
    pub size: Vec2,
}

impl Placed {
    fn distance(&self, point: Vec2) -> f32 {
        let d = point - self.center;
        if !self.is_bar {
            return d.length() - self.size.x;
        }
        let local = vec2(d.dot(self.axis), d.dot(self.axis.perp())).abs() - self.size;
        local.max(Vec2::ZERO).length() + local.max_element().min(0.0)
    }
}

impl Obstacle {
    fn new(is_bar: bool, center: Vec2, size: Vec2, angle: f32, speed: f32) -> Obstacle {
        let now = Pose {
            center,
            size,
            angle,
        };
        Obstacle {
            is_bar,
            center,
            size,
            speed,
            start_angle: angle,
            now,
        }
    }

    pub fn circle(center: Vec2, radius: f32) -> Obstacle {
        Obstacle::new(false, center, vec2(radius, 0.0), 0.0, 0.0)
    }

    pub fn bar(center: Vec2, half_extents: Vec2, angle: f32, speed: f32) -> Obstacle {
        Obstacle::new(true, center, half_extents, angle, speed)
    }

    fn target(&self) -> Pose {
        Pose {
            center: self.center,
            size: self.size,
            angle: if self.speed == 0.0 {
                self.start_angle
            } else {
                self.now.angle
            },
        }
    }

    fn place(&self, pose: Pose, world: Vec2) -> Placed {
        let scale = world.y / BASE_HEIGHT;
        let center = vec2(world.x * 0.5, 0.0) + pose.center * scale;
        Placed {
            is_bar: self.is_bar,
            // The world may have become narrower since it was put there.
            center: center.clamp(Vec2::ZERO, world),
            axis: Vec2::from_angle(pose.angle),
            size: pose.size * scale,
        }
    }

    /// Where it is.
    pub fn placed(&self, world: Vec2) -> Placed {
        self.place(self.now, world)
    }

    /// Where it will be once edits are complete.
    pub fn destination(&self, world: Vec2) -> Placed {
        self.place(self.target(), world)
    }

    /// Send it to a point in the world.
    pub fn move_to(&mut self, point: Vec2, world: Vec2) {
        let point = point.clamp(Vec2::ZERO, world);
        self.center = (point - vec2(world.x * 0.5, 0.0)) * BASE_HEIGHT / world.y;
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub fn set_speed(&mut self, speed: f32) {
        if speed == 0.0 && self.speed != 0.0 {
            // Stop right here.
            self.start_angle = self.now.angle;
        }
        self.speed = speed;
    }

    /// Angle at rest.
    pub fn angle(&self) -> f32 {
        self.start_angle
    }

    pub fn set_angle(&mut self, angle: f32) {
        self.start_angle = angle;
    }

    /// Advance by one substep. Edits complete over `substeps_left`, sweeping
    /// particles along instead of skipping over them.
    fn advance(&mut self, dt: f32, substeps_left: usize) {
        let target = self.target();
        let t = 1.0 / substeps_left as f32;
        let now = &mut self.now;
        now.center = now.center.lerp(target.center, t);
        now.size = now.size.lerp(target.size, t);
        if self.speed == 0.0 {
            now.angle += half_turn(target.angle - now.angle) * t;
        } else {
            now.angle = (now.angle + self.speed * dt) % TAU;
        }
    }
}

/// The equivalent angle for a bar, within a quarter turn of zero.
fn half_turn(angle: f32) -> f32 {
    (angle + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2
}

pub struct Obstacles {
    list: Vec<Obstacle>,
    selected: Option<usize>,
}

impl Obstacles {
    pub(crate) fn new(scene: ObstacleScene) -> Obstacles {
        let list = layout(scene);
        assert!(list.len() <= MAX_OBSTACLES, "too many obstacles in scene");
        Obstacles {
            list,
            selected: None,
        }
    }

    pub fn list(&self) -> &[Obstacle] {
        &self.list
    }

    /// Put everything at its starting position. Edits are kept.
    pub(crate) fn restart(&mut self) {
        for o in &mut self.list {
            o.now = Pose {
                center: o.center,
                size: o.size,
                angle: o.start_angle,
            };
        }
    }

    pub(crate) fn advance(&mut self, dt: f32, substeps_left: usize) {
        for o in &mut self.list {
            o.advance(dt, substeps_left);
        }
    }

    /// Complete edits right away, for when the simulation is not running.
    pub fn settle(&mut self) {
        for o in &mut self.list {
            o.now = o.target();
        }
    }

    /// Index of the obstacle within `margin` of a point in the world.
    pub fn find(&self, point: Vec2, world: Vec2, margin: f32) -> Option<usize> {
        (0..self.list.len())
            .map(|i| (i, self.list[i].placed(world).distance(point)))
            .filter(|(_, d)| *d <= margin)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    pub fn select(&mut self, index: Option<usize>) {
        self.selected = index;
    }

    pub fn selected_index(&self) -> Option<usize> {
        self.selected
    }

    pub fn selected(&self) -> Option<&Obstacle> {
        self.list.get(self.selected?)
    }

    pub fn selected_mut(&mut self) -> Option<&mut Obstacle> {
        self.list.get_mut(self.selected?)
    }

    /// Add an obstacle and select it. Does nothing when there are too many.
    pub fn add(&mut self, obstacle: Obstacle) {
        if self.list.len() < MAX_OBSTACLES {
            self.selected = Some(self.list.len());
            self.list.push(obstacle);
        }
    }

    pub fn remove_selected(&mut self) {
        if let Some(i) = self.selected.take() {
            self.list.remove(i);
        }
    }

    /// The emptiest place around the middle of the world.
    pub fn free_spot(&self, world: Vec2) -> Vec2 {
        let half_width = 0.25 * world.x / world.y * BASE_HEIGHT;
        let room = |p: Vec2| {
            self.list
                .iter()
                .map(|o| p.distance(o.center) - o.size.x)
                .fold(f32::MAX, f32::min)
        };
        (0..11 * 11)
            .map(|i| {
                let t = vec2((i % 11) as f32, (i / 11) as f32) / 10.0;
                vec2(
                    (t.x * 2.0 - 1.0) * half_width,
                    (0.25 + 0.5 * t.y) * BASE_HEIGHT,
                )
            })
            .max_by(|a, b| room(*a).total_cmp(&room(*b)))
            .expect("the grid is not empty")
    }
}

fn layout(scene: ObstacleScene) -> Vec<Obstacle> {
    let cx = 0.0;
    let cy = BASE_HEIGHT * 0.5;
    match scene {
        ObstacleScene::Single => {
            vec![Obstacle::circle(vec2(250.0, 600.0), 100.0)]
        }
        ObstacleScene::Pachinko => {
            let mut out = Vec::new();
            let rows = 6;
            let cols_top = 6;
            let row_dy = 110.0;
            let col_dx = 130.0;
            let top_y = 320.0;
            for r in 0..rows {
                let stagger = (r % 2) as f32 * 0.5 * col_dx;
                let cols = cols_top + r;
                let row_w = (cols - 1) as f32 * col_dx;
                let row_x0 = cx - row_w * 0.5 + stagger - col_dx * 0.5 * (r as f32 / rows as f32);
                let y = top_y + r as f32 * row_dy;
                for c in 0..cols {
                    let x = row_x0 + c as f32 * col_dx;
                    out.push(Obstacle::circle(vec2(x, y), 18.0));
                }
            }
            out
        }
        ObstacleScene::RotatingBar => {
            vec![Obstacle::bar(
                vec2(cx, cy),
                vec2(280.0, 20.0),
                0.0,
                BAR_ANGULAR_VEL,
            )]
        }
        ObstacleScene::RotatingCrosses => {
            // 5 crosses: one centre + 4 corners of an inner square.
            let offset = 280.0;
            let centers = [
                vec2(cx, cy),
                vec2(cx - offset, cy - offset),
                vec2(cx + offset, cy - offset),
                vec2(cx - offset, cy + offset),
                vec2(cx + offset, cy + offset),
            ];
            // Phases stagger the rotation so the crosses don't spin in
            // lockstep. Constant array → bit-deterministic across runs.
            let phases = [0.0, 0.7, 1.4, 2.1, 2.8];
            let arm_half = vec2(80.0, 6.0);
            let mut out = Vec::with_capacity(centers.len() * 2);
            for (c, &phase) in centers.iter().zip(phases.iter()) {
                for angle in [phase, phase + FRAC_PI_2] {
                    out.push(Obstacle::bar(*c, arm_half, angle, BAR_ANGULAR_VEL));
                }
            }
            out
        }
        ObstacleScene::Ring => {
            let n = 12;
            let radius_ring = 220.0;
            (0..n)
                .map(|k| {
                    let ang = k as f32 * std::f32::consts::TAU / n as f32;
                    Obstacle::circle(
                        vec2(cx, cy) + vec2(ang.cos(), ang.sin()) * radius_ring,
                        30.0,
                    )
                })
                .collect()
        }
        ObstacleScene::FewCircles => vec![
            Obstacle::circle(vec2(cx - 250.0, 500.0), 80.0),
            Obstacle::circle(vec2(cx + 250.0, 500.0), 80.0),
            Obstacle::circle(vec2(cx, 850.0), 110.0),
        ],
        ObstacleScene::Cascade => {
            // Multi-stage cascade. Particles drop from the top, hit a
            // splitter, are funnelled inward, get whipped sideways by a
            // rotating paddle, cushioned by flanking circles, narrowed
            // again, hit a second (counter-rotating) paddle, then bounce
            // off a final big disc near the floor.
            let mut out = Vec::with_capacity(11);

            // Stage 1: splitter circle, just under the spawn line.
            out.push(Obstacle::circle(vec2(cx, 220.0), 55.0));

            // Stage 2: V-funnel made of two static angled rects. Each arm
            // is tilted ~25° toward the centre so particles slide inward.
            let arm_angle: f32 = 0.45;
            let arm_half = vec2(150.0, 10.0);
            out.push(Obstacle::bar(
                vec2(cx - 200.0, 360.0),
                arm_half,
                arm_angle,
                0.0,
            ));
            out.push(Obstacle::bar(
                vec2(cx + 200.0, 360.0),
                arm_half,
                -arm_angle,
                0.0,
            ));

            // Stage 3: rotating paddle in the middle. Slower than the
            // historical RotatingBar so particles can interact properly.
            out.push(Obstacle::bar(
                vec2(cx, 520.0),
                vec2(170.0, 14.0),
                0.0,
                BAR_ANGULAR_VEL * 0.7,
            ));

            // Stage 4: flanking circles that catch particles thrown
            // outward by the paddle and redirect them back inward.
            out.push(Obstacle::circle(vec2(cx - 320.0, 660.0), 60.0));
            out.push(Obstacle::circle(vec2(cx + 320.0, 660.0), 60.0));

            // Stage 5: chevron of two angled rects that narrow the flow
            // again toward the centre, this time pointing slightly
            // outward at the top so they form an inverted-V mouth.
            let chev_angle: f32 = -0.45;
            let chev_half = vec2(140.0, 10.0);
            out.push(Obstacle::bar(
                vec2(cx - 180.0, 800.0),
                chev_half,
                chev_angle,
                0.0,
            ));
            out.push(Obstacle::bar(
                vec2(cx + 180.0, 800.0),
                chev_half,
                -chev_angle,
                0.0,
            ));

            // Stage 6: second rotating paddle, counter-rotating against
            // the first (negative angular velocity, slight phase) for
            // visual contrast.
            out.push(Obstacle::bar(
                vec2(cx, 940.0),
                vec2(160.0, 14.0),
                0.9,
                -BAR_ANGULAR_VEL * 0.55,
            ));

            // Stage 7: final big deflector near the bottom.
            out.push(Obstacle::circle(vec2(cx, 1080.0), 75.0));

            out
        }
    }
}
