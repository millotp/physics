// The particle solver. Constants (BIN_SIZE, SMOOTH_H, ...) are prepended by
// `sim.rs` so they stay in sync with the Rust side.
//
// Per substep: integrate -> reduce -> scan_blocks -> downsweep -> scatter -> collide.
// Particles live in `pos_a`/`last_a` between substeps; `scatter` writes them
// bin-sorted into `pos_b`/`last_b`, and `collide` writes the result back.

struct Obstacle {
    center: vec2f,
    axis: vec2f,
    // Rect half extents, or (radius, 0) for circles.
    extent: vec2f,
    is_rect: u32,
    selected: u32,
}

struct Step {
    // gravity * dt^2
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
// Particles are vec4u, because packed bits must not pass through float values:
// xy = position (bitcast f32), z = velocity as two f16 (only in `pos_b`),
// w = radius and id.
@group(0) @binding(1) var<storage, read_write> pos_a: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> last_a: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> xy_b: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> last_b: array<vec2f>;
// `integrate` increments and `scatter` decrements back to zero, so this never
// needs an explicit clear.
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bin_start: array<u32>;
@group(0) @binding(7) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(8) var<storage, read_write> info_b: array<vec2u>;

fn radius_of(info: u32) -> f32 {
    return MIN_RADIUS + f32(info >> ID_BITS) * (RADIUS_RANGE / 4095.0);
}

fn bin_of(p: vec2f) -> u32 {
    let b = min(vec2u(p / BIN_SIZE), step.bins - 1u);
    return b.x * step.bins.y + b.y;
}

fn resolve(np: vec2f, r: f32, o: Obstacle) -> vec2f {
    let d = np - o.center;
    if o.is_rect == 0u {
        let dist = length(d);
        let min_dist = r + o.extent.x;
        if dist < min_dist && dist > 0.0 {
            return np - d / dist * OBSTACLE_PUSH * (dist - min_dist);
        }
        return np;
    }
    let perp = vec2f(-o.axis.y, o.axis.x);
    let local = vec2f(dot(d, o.axis), dot(d, perp));
    let outside = local - clamp(local, -o.extent, o.extent);
    let dist2 = dot(outside, outside);
    if dist2 >= r * r {
        return np;
    }
    if dist2 > 0.0 {
        let dist = sqrt(dist2);
        let n = outside / dist;
        return np - (o.axis * n.x + perp * n.y) * OBSTACLE_PUSH * (dist - r);
    }
    // Centre is inside the box: push out through the nearest face.
    let pen = o.extent - abs(local);
    if pen.x < pen.y {
        return np + o.axis * select(-1.0, 1.0, local.x >= 0.0) * OBSTACLE_PUSH * (pen.x + r);
    }
    return np + perp * select(-1.0, 1.0, local.y >= 0.0) * OBSTACLE_PUSH * (pen.y + r);
}

@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= step.count {
        return;
    }
    let info = pos_a[i].w;
    let p = bitcast<vec2f>(pos_a[i].xy);
    let r = radius_of(info);
    var np = p + (p - last_a[i]) + step.acc;
    last_a[i] = p;

    let free = np;
    for (var k = 0u; k < step.obstacle_count; k++) {
        np = resolve(np, r, step.obstacles[k]);
    }
    let v = np - p;
    if any(np != free) && dot(v, v) > MAX_THROW * MAX_THROW {
        // Move all the way, but do not keep that speed.
        last_a[i] = np - normalize(v) * MAX_THROW;
    }

    let lo = vec2f(BORDER_PADDING + r);
    let hi = step.world - BORDER_PADDING - r;
    np += WALL_DAMPING * (max(lo - np, vec2f(0.0)) - max(np - hi, vec2f(0.0)));
    np = clamp(np, lo, hi);

    pos_a[i] = vec4u(bitcast<vec2u>(np), 0u, info);
    atomicAdd(&counts[bin_of(np)], 1u);
}

// --- Exclusive prefix sum of `counts` into `bin_start` ----------------------
// Blocks of 2048 bins, eight per invocation; the block totals fit in a single
// 256-wide workgroup, so two levels are enough.

var<workgroup> wg_total: atomic<u32>;
var<workgroup> wg_scan: array<u32, 256>;

// Inclusive scan of `wg_scan`. Every read is separated from the writes by a
// barrier, so it is safe in place.
fn scan_workgroup(l: u32) {
    for (var d = 1u; d < 256u; d <<= 1u) {
        workgroupBarrier();
        var v = wg_scan[l];
        if l >= d {
            v += wg_scan[l - d];
        }
        workgroupBarrier();
        wg_scan[l] = v;
    }
    workgroupBarrier();
}

@compute @workgroup_size(256)
fn reduce(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
    let i = wid.x * 2048u + l * 8u;
    var sum = 0u;
    for (var k = 0u; k < 8u; k++) {
        sum += atomicLoad(&counts[i + k]);
    }
    atomicAdd(&wg_total, sum);
    workgroupBarrier();
    if l == 0u {
        block_sums[wid.x] = atomicLoad(&wg_total);
    }
}

@compute @workgroup_size(256)
fn scan_blocks(@builtin(local_invocation_index) l: u32) {
    var own = 0u;
    if l < arrayLength(&block_sums) {
        own = block_sums[l];
    }
    wg_scan[l] = own;
    scan_workgroup(l);
    if l < arrayLength(&block_sums) {
        block_sums[l] = wg_scan[l] - own;
    }
}

@compute @workgroup_size(256)
fn downsweep(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32) {
    let i = wid.x * 2048u + l * 8u;
    var own: array<u32, 8>;
    var sum = 0u;
    for (var k = 0u; k < 8u; k++) {
        own[k] = atomicLoad(&counts[i + k]);
        sum += own[k];
    }
    wg_scan[l] = sum;
    scan_workgroup(l);
    var start = block_sums[wid.x] + wg_scan[l] - sum;
    for (var k = 0u; k < 8u; k++) {
        bin_start[i + k] = start;
        start += own[k];
    }
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= step.count {
        return;
    }
    let p = pos_a[i];
    let xy = bitcast<vec2f>(p.xy);
    let last = last_a[i];
    let b = bin_of(xy);
    let slot = bin_start[b] + atomicSub(&counts[b], 1u) - 1u;
    xy_b[slot] = xy;
    info_b[slot] = vec2u(pack2x16float(xy - last), p.w);
    last_b[slot] = last;
}

// Slot order inside a bin depends on GPU scheduling, and float addition is not
// associative. Summing deltas as fixed-point integers makes the result
// independent of that order, so runs are reproducible.
const POS_SCALE: f32 = 1048576.0;
const LAST_SCALE: f32 = 16777216.0;

// Half of the overlap between two particles, in fixed point.
fn push_apart(v: vec2f, dist: f32, min_dist: f32, other_radius: f32) -> vec2i {
    let dn = COLLISION_RESPONSE * (min_dist - dist) / (dist * min_dist);
    return vec2i(round(v * dn * other_radius * POS_SCALE));
}

// Collisions only. They reach much less far than viscosity, so this visits
// about half as many neighbours as `collide_viscous`.
@compute @workgroup_size(256)
fn collide(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= step.count {
        return;
    }
    let own = info_b[i];
    let p = xy_b[i];
    let r = radius_of(own.y);
    var delta = vec2i(0);

    let reach = r + MIN_RADIUS + RADIUS_RANGE;
    let lo = vec2u((p - reach) / BIN_SIZE);
    let hi = vec2u((p + reach) / BIN_SIZE);
    for (var x = lo.x; x <= hi.x; x++) {
        let column = x * step.bins.y;
        let end = bin_start[column + hi.y + 1u];
        for (var j = bin_start[column + lo.y]; j < end; j++) {
            let v = p - xy_b[j];
            let dist2 = dot(v, v);
            if dist2 < reach * reach && dist2 > 0.0 {
                let qr = radius_of(info_b[j].y);
                let min_dist = r + qr;
                if dist2 < min_dist * min_dist {
                    delta += push_apart(v, sqrt(dist2), min_dist, qr);
                }
            }
        }
    }

    pos_a[i] = vec4u(bitcast<vec2u>(p + vec2f(delta) / POS_SCALE), 0u, own.y);
    last_a[i] = last_b[i];
}

@compute @workgroup_size(256)
fn collide_viscous(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= step.count {
        return;
    }
    let own = info_b[i];
    let p = xy_b[i];
    let r = radius_of(own.y);
    // Half precision is plenty for viscosity, and keeps a neighbour to one read.
    let vel = unpack2x16float(own.x);
    let b = bin_of(p);
    var delta = vec2i(0);
    var last_delta = vec2i(0);

    // Bins are column-major, so each column of the 3x3 neighbourhood is one
    // contiguous particle range. BORDER_PADDING keeps us off the outer bins.
    for (var c = 0u; c < 3u; c++) {
        let mid = b + c * step.bins.y - step.bins.y;
        let end = bin_start[mid + 2u];
        for (var j = bin_start[mid - 1u]; j < end; j++) {
            let v = p - xy_b[j];
            let dist2 = dot(v, v);
            // Zero is this particle itself (or one exactly on top of it).
            if dist2 >= SMOOTH_H * SMOOTH_H || dist2 == 0.0 {
                continue;
            }
            let dist = sqrt(dist2);
            let q = info_b[j];
            let qr = radius_of(q.y);
            let min_dist = r + qr;
            if dist < min_dist {
                delta += push_apart(v, dist, min_dist, qr);
            } else {
                let s = 1.0 - dist / SMOOTH_H;
                let rel_v = vel - unpack2x16float(q.x);
                last_delta += vec2i(round(rel_v * (step.viscosity * 0.5 * s * s) * LAST_SCALE));
            }
        }
    }

    pos_a[i] = vec4u(bitcast<vec2u>(p + vec2f(delta) / POS_SCALE), 0u, own.y);
    last_a[i] = last_b[i] + vec2f(last_delta) / LAST_SCALE;
}

@compute @workgroup_size(256)
fn repel_mouse(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= step.count {
        return;
    }
    let info = pos_a[i].w;
    let p = bitcast<vec2f>(pos_a[i].xy);
    let v = p - step.mouse;
    let dist = length(v);
    let min_dist = radius_of(info) + step.mouse_radius;
    if dist < min_dist && dist > 0.0 {
        let pushed = p - v / dist * OBSTACLE_PUSH * (dist - min_dist);
        pos_a[i] = vec4u(bitcast<vec2u>(pushed), 0u, info);
    }
}
