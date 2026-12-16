// Procedural lawn: per-frame GPU generation and culling of grass blades. Requires globals.wgsl.

struct Blade {
    p: vec4<f32>,  // root xyz, height
    d: vec4<f32>,  // facing angle, lean angle, bend amount, width
    e: vec4<f32>,  // random, patchn noise, dryness, species
}

struct DrawArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

struct GrassParams {
    origin: vec2<f32>,
    cell: f32,
    max_blades: u32,
    dims: vec2<u32>,
    exclusion_count: u32,
    height: f32,
}

// ------------------------------------------------------------------------------- compute
@group(1) @binding(0) var<storage, read_write> out_blades: array<Blade>;
@group(1) @binding(1) var<storage, read_write> args: DrawArgs;
@group(1) @binding(2) var<uniform> GP: GrassParams;
@group(1) @binding(3) var<storage, read> exclusions: array<vec4<f32>>; // xz centre, radius, softness
@group(1) @binding(4) var ground_map: texture_2d<f32>;                    // r: lawn signed distance
@group(1) @binding(5) var s_map: sampler;

// Positive inside the lawn (metres to the lawn edge).
fn lawn_sd(p: vec2<f32>) -> f32 {
    let uv = ground_uv(p);
    if (!on_ground_map(uv)) { return -1.0; }
    return textureSampleLevel(ground_map, s_map, uv, 0.0).r;
}

fn lawn_height(p: vec2<f32>) -> f32 {
    if (G.relief.x <= 0.0) { return 0.0; }
    let sd = lawn_sd(p);
    let inside = smoothstep(-0.04, 0.06, sd);
    let uv = ground_uv(p);
    let paving = smoothstep(-0.03, 0.08, textureSampleLevel(ground_map, s_map, uv, 0.0).g);
    let q = p / max(G.relief.y, 0.5);
    let broad = fbm(q * 0.42) - 0.5;
    let long = 0.55 * sin(q.x * 1.7 + q.y * 0.45) * (0.65 + 0.35 * value_noise(q * 0.8));
    return G.relief.x * (broad * 0.7 + long) * inside * (1.0 - paving);
}

fn in_frustum(c: vec3<f32>, r: f32) -> bool {
    for (var i = 0; i < 6; i++) {
        let pl = G.frustum[i];
        if (dot(pl.xyz, c) + pl.w < -r) { return false; }
    }
    return true;
}

@compute @workgroup_size(16, 16, 1)
fn cs_generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GP.dims.x || gid.y >= GP.dims.y) { return; }
    let seed = hash_u(gid.x * 7919u + gid.y * 104729u + 17u);
    let r0 = u2f(seed);
    let r1 = u2f(hash_u(seed + 1u));
    let r2 = u2f(hash_u(seed + 2u));
    let r3 = u2f(hash_u(seed + 3u));
    let r4 = u2f(hash_u(seed + 4u));
    let r5 = u2f(hash_u(seed + 5u));

    let p2 = GP.origin + (vec2<f32>(gid.xy) + vec2<f32>(r0, r1)) * GP.cell;

    // Lawn shape with a slightly ragged cut edge.
    let sd = lawn_sd(p2);
    if (sd < -0.012 * r2) { return; }
    for (var i = 0u; i < GP.exclusion_count; i++) {
        let e = exclusions[i];
        let dd = length(p2 - e.xy) - e.z;
        if (dd < e.w * r3) { return; }
    }

    // Distance-based thinning; survivors get wider to preserve coverage.
    let cam = G.cam_pos.xyz;
    let root_y = lawn_height(p2);
    let dist = length(vec3<f32>(p2.x, root_y, p2.y) - cam);
    let lod_d = G.misc.w;
    let keep = clamp(pow(lod_d / max(dist, 0.001), 1.8), 0.06, 1.0);
    if (r4 > keep) { return; }
    let widen = min(1.0 / sqrt(keep), 3.5);

    // Swedish lawn: kept at 4-5 cm and growing to 6-8 cm between cuts, so heights vary a lot.
    // Mix of fine red fescue (needle-like), meadow grass/ryegrass (flat, wider) and some dead thatch.
    let patchn = fbm(p2 * 0.45);
    let fine = value_noise(p2 * 3.1);
    let rs = u2f(hash_u(seed + 11u));
    var species = 0.0;                       // 0 fescue, 1 meadow/rye, 2 dead blade
    if (rs > 0.55) { species = 1.0; }
    if (rs > 0.94) { species = 2.0; }
    var h = GP.height * (0.65 + 0.7 * r5) * (0.8 + 0.4 * patchn) * (0.88 + 0.24 * fine);
    if (species == 1.0) { h *= 0.92; }
    if (species == 2.0) { h *= 0.6; }
    if (r2 > 0.985) { h *= 1.6; }

    if (!in_frustum(vec3<f32>(p2.x, root_y + h * 0.5, p2.y), h + 0.04)) { return; }

    let idx = atomicAdd(&args.instance_count, 1u);
    if (idx >= GP.max_blades) { return; }

    // No striping: blades flop in random directions, with a faint bias from the last cut.
    var lean = r3 * 2.0 * PI;
    let bias = select(PI * 0.5, -PI * 0.5, (i32(floor((p2.x - GP.origin.x) / 0.8)) % 2) == 0);
    if (u2f(hash_u(seed + 10u)) < 0.12) { lean = bias + (r3 - 0.5) * 1.5; }
    var bend = 0.3 + 0.5 * u2f(hash_u(seed + 6u));
    if (species == 0.0) { bend *= 0.8; }
    if (species == 2.0) { bend = 0.75 + 0.2 * bend; }
    let facing = u2f(hash_u(seed + 7u)) * 2.0 * PI;
    let rw = u2f(hash_u(seed + 8u));
    var width = 0.0009 + 0.0006 * rw;                       // fescue 0.9-1.5 mm
    if (species == 1.0) { width = 0.0022 + 0.0014 * rw; }   // 2.2-3.6 mm
    if (species == 2.0) { width = 0.0015 + 0.001 * rw; }
    width *= widen;
    let dry = smoothstep(0.62, 0.85, fbm(p2 * 0.21 + vec2<f32>(5.2, 1.3)));

    var b: Blade;
    b.p = vec4<f32>(p2.x, root_y, p2.y, h);
    b.d = vec4<f32>(facing, lean, bend, width);
    b.e = vec4<f32>(u2f(hash_u(seed + 9u)), patchn, dry, species);
    out_blades[idx] = b;
}


@compute @workgroup_size(1, 1, 1)
fn cs_clamp() {
    let c = atomicLoad(&args.instance_count);
    atomicStore(&args.instance_count, min(c, GP.max_blades));
}
