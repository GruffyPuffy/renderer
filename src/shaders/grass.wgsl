// Procedural lawn: grass blades rendered as curved, tapered triangle strips.
// Requires globals.wgsl + lighting.wgsl.

struct Blade {
    p: vec4<f32>,  // root xyz, height
    d: vec4<f32>,  // facing angle, lean angle, bend amount, width
    e: vec4<f32>,  // random, patchn noise, dryness, unused
}

const SEGMENTS: u32 = 4u;

// -------------------------------------------------------------------------------- render
@group(1) @binding(0) var<storage, read> blades: array<Blade>;

struct GVOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) side_n: vec3<f32>,
    @location(3) @interpolate(perspective) t: f32,
    @location(4) @interpolate(flat) bi: u32,
    @location(5) cur: vec4<f32>,
    @location(6) prev: vec4<f32>,
    @location(7) across: f32,
}

struct BladeShape {
    pos: vec3<f32>,
    tangent: vec3<f32>,
}

fn blade_point(b: Blade, t: f32, time: f32) -> BladeShape {
    let root = b.p.xyz;
    let h = b.p.w;
    let ld = vec3<f32>(cos(b.d.y), 0.0, sin(b.d.y));
    let w = wind_at(root.xz, time);
    // Short turf hardly moves in wind; only a faint tip flutter remains.
    let wv = vec3<f32>(w.x, 0.0, w.y) * 0.03 * sin(time * 7.0 + b.e.x * 30.0);
    let bend = b.d.z;
    var tip = root + vec3<f32>(0.0, h * (1.0 - 0.45 * bend * bend), 0.0) + ld * h * bend * 0.85 + wv * h;
    let ctrl = root + vec3<f32>(0.0, h * 0.7, 0.0) + ld * h * bend * 0.2 + wv * h * 0.3;
    // Keep blade length roughly constant when wind pushes the tip.
    tip = root + normalize(tip - root) * h * (1.0 - 0.15 * bend);
    let it = 1.0 - t;
    var s: BladeShape;
    s.pos = it * it * root + 2.0 * it * t * ctrl + t * t * tip;
    s.tangent = normalize(2.0 * it * (ctrl - root) + 2.0 * t * (tip - ctrl) + vec3<f32>(0.0, 1e-4, 0.0));
    return s;
}

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GVOut {
    let b = blades[ii];
    let seg = vi / 2u;
    let side = f32(vi % 2u) * 2.0 - 1.0;
    let t = min(f32(seg) / f32(SEGMENTS), 1.0);
    let time = G.params.x;
    let sh = blade_point(b, t, time);
    let shp = blade_point(b, t, time - G.params.y);

    let face = vec3<f32>(cos(b.d.x), 0.0, sin(b.d.x));
    var sv = normalize(face - sh.tangent * dot(face, sh.tangent));
    var n = normalize(cross(sv, sh.tangent));
    // Rotate slightly towards the camera when seen edge-on so blades do not vanish.
    let to_cam = normalize(G.cam_pos.xyz - sh.pos);
    if (dot(n, to_cam) < 0.0) { n = -n; sv = -sv; }
    let edge = 1.0 - abs(dot(n, to_cam));
    let width = b.d.w * pow(1.0 - t, 0.65) * (1.0 + 0.6 * edge);
    var off = sv * side * width * 0.5;
    if (vi == SEGMENTS * 2u) { off = vec3<f32>(0.0); }
    let wp = sh.pos + off;
    let pwp = shp.pos + off;

    var o: GVOut;
    o.clip = G.view_proj * vec4<f32>(wp, 1.0);
    o.wpos = wp;
    o.n = n;
    o.side_n = sv * side;
    o.t = t;
    o.bi = ii;
    o.cur = G.view_proj_nj * vec4<f32>(wp, 1.0);
    o.prev = G.prev_view_proj * vec4<f32>(pwp, 1.0);
    o.across = side;
    return o;
}

@fragment
fn fs_grass(in: GVOut, @builtin(front_facing) ff: bool) -> GOut {
    let b = blades[in.bi];
    let t = in.t;
    // Round the blade cross-section and add a central fold.
    var n = normalize(in.n);
    if (!ff) { n = -n; }
    let fold = in.across;
    n = normalize(n + normalize(in.side_n) * (fold * 0.55));
    let ng = normalize(in.n) * select(-1.0, 1.0, ff);

    // Colour: dark root, saturated mid, lighter and slightly yellow tip; patchn and dryness variation.
    let rnd = b.e.x;
    let patchn = b.e.y;
    let species = b.e.w;
    let root_c = vec3<f32>(0.020, 0.036, 0.010);
    var mid_c = vec3<f32>(0.050, 0.118, 0.020);
    var tip_c = vec3<f32>(0.092, 0.165, 0.035);
    if (species == 0.0) { mid_c *= vec3<f32>(0.92, 1.0, 1.15); tip_c *= vec3<f32>(0.9, 1.0, 1.2); }   // bluish fescue
    mid_c *= 0.8 + 0.4 * rnd;
    tip_c *= 0.85 + 0.3 * rnd;
    var albedo = mix(root_c, mid_c, smoothstep(0.0, 0.45, t));
    albedo = mix(albedo, tip_c, smoothstep(0.55, 1.0, t));
    albedo *= 0.85 + 0.3 * patchn;
    let dry_c = vec3<f32>(0.16, 0.14, 0.05) * (0.7 + 0.5 * rnd);
    albedo = mix(albedo, dry_c, b.e.z * 0.45 * smoothstep(0.3, 1.0, t) + 0.12 * step(0.93, rnd) * t);
    // Thatch: dead, straw-coloured blades in the bottom of the sward.
    if (species == 2.0) { albedo = vec3<f32>(0.13, 0.10, 0.05) * (0.7 + 0.6 * rnd); }

    var s = default_surface();
    s.pos = in.wpos;
    s.n = n;
    s.ng = ng;
    s.albedo = albedo;
    s.rough = select(0.42 + 0.15 * rnd, 0.32 + 0.1 * rnd, species == 1.0);
    s.f0 = 0.035;
    // Self-occlusion inside the turf: blades are shaded by their neighbours near the root.
    s.ao = mix(0.12, 1.0, pow(t, 0.8));
    s.translucency = select(0.55, 0.15, species == 2.0);
    s.trans_tint = vec3<f32>(1.0, 1.15, 0.55);
    s.hq_shadow = false;
    let v = normalize(G.cam_pos.xyz - in.wpos);
    var lit = shade(s, v, in.clip.xy);
    // Direct light also gets occluded inside the turf canopy.
    lit.direct *= mix(0.25, 1.0, smoothstep(0.0, 0.7, t));
    return make_gout(lit, n, 0.35, motion_vec(in.cur, in.prev));
}
