// Drawing and recolouring. Constants are prepended by `sim.rs`.

const ID_MASK: u32 = (1u << ID_BITS) - 1u;

struct Obstacle {
    center: vec2f,
    axis: vec2f,
    extent: vec2f,
    is_rect: u32,
    selected: u32,
}

struct Step {
    acc: vec2f,
    count: u32,
    obstacle_count: u32,
    mouse: vec2f,
    mouse_radius: f32,
    viscosity: f32,
    world: vec2f,
    // Bin grid size, columns and rows.
    bins: vec2u,
    obstacles: array<Obstacle, MAX_OBSTACLES>,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage, read> particles: array<vec4u>;
// Packed rgba8, indexed by particle id.
@group(0) @binding(2) var<storage, read> colors: array<u32>;

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
    @location(2) @interpolate(flat) is_rect: u32,
}

// Zoom to the playable area so the wall buffer is not visible.
fn to_clip(world: vec2f) -> vec4f {
    let n = (world - BORDER_PADDING) / (step.world - 2.0 * BORDER_PADDING);
    return vec4f(n.x * 2.0 - 1.0, 1.0 - n.y * 2.0, 0.0, 1.0);
}

fn corner(vi: u32) -> vec2f {
    return vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let p = particles[ii];
    let radius = MIN_RADIUS + f32(p.w >> ID_BITS) * (RADIUS_RANGE / 4095.0);
    // Oversized quad: leaves room for the antialiased edge.
    let uv = corner(vi) * 1.5;
    return VsOut(
        to_clip(bitcast<vec2f>(p.xy) + uv * radius),
        uv,
        unpack4x8unorm(colors[p.w & ID_MASK]),
        0u,
    );
}

@vertex
fn vs_obstacle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let o = step.obstacles[ii];
    var color = vec4f(0.35, 0.35, 0.40, 1.0);
    if o.selected == 1u {
        color = vec4f(0.37, 0.60, 0.85, 1.0);
    }
    if o.is_rect == 1u {
        let uv = corner(vi);
        let perp = vec2f(-o.axis.y, o.axis.x);
        let world = o.center + o.axis * uv.x * o.extent.x + perp * uv.y * o.extent.y;
        return VsOut(to_clip(world), uv, color, 1u);
    }
    let uv = corner(vi) * 1.1;
    return VsOut(to_clip(o.center + uv * o.extent.x), uv, color, 0u);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4f {
    let d = length(in.uv);
    let coverage = clamp((1.0 - d) / fwidth(d) + 0.5, 0.0, 1.0);
    return vec4f(in.color.rgb, select(coverage, 1.0, in.is_rect == 1u));
}

// --- Recolouring ------------------------------------------------------------

@group(0) @binding(3) var<storage, read_write> colors_out: array<u32>;
// [width, height, rgba8 pixels...]
@group(0) @binding(4) var<storage, read> picture: array<u32>;

// Height of the white band above the picture, in world units.
const SKY_H: f32 = 300.0;

@compute @workgroup_size(256)
fn paint_picture(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= step.count {
        return;
    }
    let p = bitcast<vec2f>(particles[gid.x].xy);
    let top = BORDER_PADDING + SKY_H;
    var color = 0xffffffffu;
    if p.y >= top {
        let size = vec2u(picture[0], picture[1]);
        // Cover the area below the band, cropping whatever sticks out.
        let area = step.world - vec2f(2.0 * BORDER_PADDING, BORDER_PADDING + top);
        let scale = max(area.x / f32(size.x), area.y / f32(size.y));
        let from_center = p - vec2f(BORDER_PADDING, top) - area * 0.5;
        let uv = max(from_center / scale + vec2f(size) * 0.5, vec2f(0.0));
        let px = min(vec2u(uv), size - 1u);
        color = picture[2u + px.y * size.x + px.x];
    }
    colors_out[particles[gid.x].w & ID_MASK] = color;
}

@compute @workgroup_size(256)
fn paint_bins(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= step.count {
        return;
    }
    let p = bitcast<vec2f>(particles[gid.x].xy);
    let b = vec2u(p / BIN_SIZE);
    var h = (b.x * step.bins.y + b.y) * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    colors_out[particles[gid.x].w & ID_MASK] = h | 0xff000000u;
}
