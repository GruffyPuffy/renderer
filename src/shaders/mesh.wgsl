// glTF / procedural mesh rendering. Requires globals.wgsl + lighting.wgsl.
override ALPHA_TEST: bool = false;

struct Instance {
    model: mat4x4<f32>,
    params: vec4<f32>,   // x: wind amount, y: plant height (m), z: random seed, w: foliage flutter
}
@group(1) @binding(0) var<storage, read> instances: array<Instance>;

struct Material {
    base_factor: vec4<f32>,
    uv_xform: vec4<f32>,  // scale.xy, offset.xy
    params: vec4<f32>,    // roughness factor, metallic factor, normal scale, alpha cutoff
    params2: vec4<f32>,   // uv set, translucency, world-space uv scale (0 = mesh uvs), ao strength
    tint: vec4<f32>,      // trans tint rgb, specular f0
    extra: vec4<f32>,     // x: planar mirror, y: normal bias towards +y
}
@group(2) @binding(0) var<uniform> M: Material;
@group(2) @binding(1) var t_base: texture_2d<f32>;
@group(2) @binding(2) var t_normal: texture_2d<f32>;
@group(2) @binding(3) var t_arm: texture_2d<f32>;
@group(2) @binding(4) var s_aniso: sampler;

struct ShadowPass { cascade: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(7) var<uniform> SP: ShadowPass;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv0: vec2<f32>,
    @location(4) uv1: vec2<f32>,
    @builtin(instance_index) inst: u32,
}

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) t: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) cur: vec4<f32>,
    @location(5) prev: vec4<f32>,
}

// Wind: whole-plant sway that grows with height, plus fast leaf flutter.
fn wind_offset(local: vec3<f32>, base: vec3<f32>, p: vec4<f32>, t: f32) -> vec3<f32> {
    if (p.x <= 0.0) { return vec3<f32>(0.0); }
    let h = clamp(local.y / max(p.y, 0.01), 0.0, 1.2);
    let w = wind_at(base.xz, t);
    let sway = w * (0.025 * p.y) * h * h * p.x;
    let ph = dot(local, vec3<f32>(3.1, 1.7, 2.3)) + p.z * 6.28;
    let wl = length(w) + 0.15;
    let flutter = vec3<f32>(sin(t * 7.3 + ph), sin(t * 9.1 + ph * 1.3) * 0.7, cos(t * 6.7 + ph * 0.8))
        * (0.006 * p.w * wl * h);
    // Secondary branch motion: lower frequency, depends on distance from the trunk axis.
    let r = length(local.xz);
    let branch = vec3<f32>(w.x, 0.0, w.y) * sin(t * 2.1 + ph * 0.3) * 0.012 * r * h * p.x;
    return vec3<f32>(sway.x, -0.3 * dot(sway, sway) / max(p.y, 0.1), sway.y) + flutter + branch;
}

fn world_pos(v: VIn, t: f32) -> vec3<f32> {
    let inst = instances[v.inst];
    let base = inst.model[3].xyz;
    let wp = (inst.model * vec4<f32>(v.pos, 1.0)).xyz;
    let local_scaled = wp - base;
    return wp + wind_offset(local_scaled, base, inst.params, t);
}

fn material_uv(v: VIn, wp: vec3<f32>) -> vec2<f32> {
    if (M.params2.z > 0.0) {
        return wp.xz / M.params2.z;
    }
    var uv = v.uv0;
    if (M.params2.x > 0.5) { uv = v.uv1; }
    return uv * M.uv_xform.xy + M.uv_xform.zw;
}

@vertex
fn vs_main(v: VIn) -> VOut {
    let inst = instances[v.inst];
    let t = G.params.x;
    let wp = world_pos(v, t);
    let prev_wp = world_pos(v, t - G.params.y);
    let m3 = mat3x3<f32>(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    var o: VOut;
    o.clip = G.view_proj * vec4<f32>(wp, 1.0);
    o.wpos = wp;
    o.n = m3 * v.normal;
    o.t = vec4<f32>(m3 * v.tangent.xyz, v.tangent.w);
    o.uv = material_uv(v, wp);
    o.cur = G.view_proj_nj * vec4<f32>(wp, 1.0);
    o.prev = G.prev_view_proj * vec4<f32>(prev_wp, 1.0);
    return o;
}

@fragment
fn fs_main(in: VOut, @builtin(front_facing) ff: bool) -> GOut {
    let base = textureSample(t_base, s_aniso, in.uv) * M.base_factor;
    if (ALPHA_TEST && base.a < M.params.w) { discard; }
    let arm = textureSample(t_arm, s_aniso, in.uv);
    var nt = textureSample(t_normal, s_aniso, in.uv).xyz * 2.0 - 1.0;
    nt = vec3<f32>(nt.xy * M.params.z, nt.z);

    var ng = normalize(in.n);
    if (!ff) { ng = -ng; }
    if (M.extra.y > 0.0) { ng = normalize(ng + vec3<f32>(0.0, M.extra.y, 0.0)); }
    var tg = in.t.xyz - ng * dot(ng, in.t.xyz);
    let tl = length(tg);
    var n = ng;
    if (tl > 1e-5) {
        tg = tg / tl;
        let bt = cross(ng, tg) * in.t.w;
        n = normalize(tg * nt.x + bt * nt.y + ng * max(nt.z, 0.05));
    }

    var s = default_surface();
    s.pos = in.wpos;
    s.n = n;
    s.ng = ng;
    s.albedo = base.rgb;
    s.ao = mix(1.0, arm.r, M.params2.w);
    s.rough = clamp(arm.g * M.params.x, 0.04, 1.0);
    s.metal = arm.b * M.params.y;
    s.f0 = M.tint.w;
    s.translucency = M.params2.y;
    s.trans_tint = M.tint.rgb;
    var ao_strength = 1.0;
    if (M.extra.x > 0.5) {
        s.planar = planar_reflection(in.wpos);
        ao_strength = 1.0 - s.planar.a;
    }
    let v = normalize(G.cam_pos.xyz - in.wpos);
    let lit = shade(s, v, in.clip.xy);
    return make_gout(lit, n, ao_strength, motion_vec(in.cur, in.prev));
}

// ---------------------------------------------------------------- shadow pass
struct SOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_shadow(v: VIn) -> SOut {
    let wp = world_pos(v, G.params.x);
    var o: SOut;
    o.clip = G.cascade_vp[SP.cascade] * vec4<f32>(wp, 1.0);
    o.uv = material_uv(v, wp);
    return o;
}

@fragment
fn fs_shadow_masked(in: SOut) {
    let a = textureSampleLevel(t_base, s_aniso, in.uv, 0.0).a;
    if (a < M.params.w) { discard; }
}
