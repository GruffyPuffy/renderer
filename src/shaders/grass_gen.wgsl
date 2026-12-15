// Procedural lawn: per-frame GPU generation and culling of grass blades. Requires globals.wgsl.

struct Blade {
    p: vec4<f32>,  // root xyz, height
    d: vec4<f32>,  // facing angle, lean angle, bend amount, width
    e: vec4<f32>,  // random, patchn noise, dryness, unused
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
    _pad: u32,
}

// ------------------------------------------------------------------------------- compute
@group(1) @binding(0) var<storage, read_write> out_blades: array<Blade>;
@group(1) @binding(1) var<storage, read_write> args: DrawArgs;
@group(1) @binding(2) var<uniform> GP: GrassParams;
@group(1) @binding(3) var<storage, read> exclusions: array<vec4<f32>>; // xz centre, radius, softness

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
    let dist = length(vec3<f32>(p2.x, 0.0, p2.y) - cam);
    let lod_d = G.misc.w;
    let keep = clamp(pow(lod_d / max(dist, 0.001), 1.8), 0.06, 1.0);
    if (r4 > keep) { return; }
    let widen = min(1.0 / sqrt(keep), 3.5);

    // Patchiness: low-frequency height + colour variation, a few longer stray blades.
    let patchn = fbm(p2 * 0.45);
    let fine = value_noise(p2 * 3.1);
    var h = 0.048 * (0.7 + 0.6 * r5) * (0.8 + 0.45 * patchn) * (0.9 + 0.2 * fine);
    if (r2 > 0.992) { h *= 1.9; }

    if (!in_frustum(vec3<f32>(p2.x, h * 0.5, p2.y), h + 0.02)) { return; }

    let idx = atomicAdd(&args.instance_count, 1u);
    if (idx >= GP.max_blades) { return; }

    // Mowing stripes: alternate lean direction in 0.8 m bands along x.
    let stripe = i32(floor((p2.x - GARDEN_X0) / 0.8)) % 2;
    var lean = select(PI * 0.5, -PI * 0.5, stripe == 0);
    lean += (r3 - 0.5) * 2.6;
    // Only part of the sward keeps the mower's lean, so stripes stay subtle.
    if (u2f(hash_u(seed + 10u)) < 0.4) { lean = r3 * 2.0 * PI; }
    let bend = 0.2 + 0.4 * u2f(hash_u(seed + 6u));
    let facing = u2f(hash_u(seed + 7u)) * 2.0 * PI;
    let width = (0.0026 + 0.0014 * u2f(hash_u(seed + 8u))) * widen;
    let dry = smoothstep(0.62, 0.85, fbm(p2 * 0.21 + vec2<f32>(5.2, 1.3)));

    var b: Blade;
    b.p = vec4<f32>(p2.x, 0.0, p2.y, h);
    b.d = vec4<f32>(facing, lean, bend, width);
    b.e = vec4<f32>(u2f(hash_u(seed + 9u)), patchn, dry, 0.0);
    out_blades[idx] = b;
}


@compute @workgroup_size(1, 1, 1)
fn cs_clamp() {
    let c = atomicLoad(&args.instance_count);
    atomicStore(&args.instance_count, min(c, GP.max_blades));
}
