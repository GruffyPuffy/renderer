// Lighting library for all lit geometry passes. Requires globals.wgsl.
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_cmp: sampler_comparison;
@group(0) @binding(3) var env_spec: texture_cube<f32>;
@group(0) @binding(4) var brdf_lut: texture_2d<f32>;
@group(0) @binding(5) var lin_clamp: sampler;
@group(0) @binding(6) var env_equirect: texture_2d<f32>;
@group(0) @binding(8) var refl_direct: texture_2d<f32>;
@group(0) @binding(9) var refl_indirect: texture_2d<f32>;

const SHADOW_RES: f32 = 4096.0;

var<private> POISSON: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216), vec2<f32>(0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870), vec2<f32>(0.34495938, 0.29387760),
    vec2<f32>(-0.91588581, 0.45771432), vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543, 0.27676845), vec2<f32>(0.97484398, 0.75648379),
    vec2<f32>(0.44323325, -0.97511554), vec2<f32>(0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023), vec2<f32>(0.79197514, 0.19090188),
    vec2<f32>(-0.24188840, 0.99706507), vec2<f32>(-0.81409955, 0.91437590),
    vec2<f32>(0.19984126, 0.78641367), vec2<f32>(0.14383161, -0.14100790),
);

struct Surface {
    pos: vec3<f32>,
    n: vec3<f32>,        // shading normal (facing the viewer for two-sided surfaces)
    ng: vec3<f32>,       // geometric normal (same side as n)
    albedo: vec3<f32>,
    rough: f32,          // perceptual roughness
    metal: f32,
    ao: f32,
    f0: f32,             // dielectric specular reflectance
    translucency: f32,   // 0 = opaque, ~0.5 for thin leaves
    trans_tint: vec3<f32>,
    hq_shadow: bool,
    inside_occ: f32,     // how much occluder volumes darken surfaces inside them
    planar: vec4<f32>,   // planar reflection radiance (rgb) and its weight (a); replaces env specular
}

struct Lit {
    direct: vec3<f32>,
    indirect: vec3<f32>,
}

struct GOut {
    @location(0) direct: vec4<f32>,
    @location(1) indirect: vec4<f32>,
    @location(2) normal: vec4<f32>,   // world normal, w = SSAO strength
    @location(3) motion: vec2<f32>,   // uv(current) - uv(previous)
}

fn motion_vec(cur: vec4<f32>, prev: vec4<f32>) -> vec2<f32> {
    return (cur.xy / cur.w - prev.xy / prev.w) * vec2<f32>(0.5, -0.5);
}

fn d_ggx(noh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn v_smith(nov: f32, nol: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = nol * sqrt(nov * nov * (1.0 - a2) + a2);
    let gl = nov * sqrt(nol * nol * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(f0: vec3<f32>, voh: f32) -> vec3<f32> {
    let f = pow(1.0 - voh, 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn select_cascade(vd: f32, noise: f32) -> u32 {
    var c = 0u;
    if (vd > G.cascade_splits.x) { c = 1u; }
    if (vd > G.cascade_splits.y) { c = 2u; }
    if (vd > G.cascade_splits.z) { c = 3u; }
    if (vd > G.cascade_splits.w) { return 4u; }
    if (c < 3u) {
        let end = G.cascade_splits[c];
        var start = 0.0;
        if (c > 0u) { start = G.cascade_splits[c - 1u]; }
        let zone = (end - start) * 0.15;
        // Stochastic blend between cascades; TAA resolves the dither.
        if (vd > end - zone && noise < (vd - (end - zone)) / zone) { c += 1u; }
    }
    return c;
}

// Cascaded shadow map lookup. hq = PCSS (contact-hardening penumbra from the sun's angular size).
fn shadow_factor(p: vec3<f32>, ng: vec3<f32>, pix: vec2<f32>, hq: bool) -> f32 {
    let l = G.sun_dir.xyz;
    let vd = -(G.view * vec4<f32>(p, 1.0)).z;
    let noise = ign(pix);
    let c = select_cascade(vd, noise);
    if (c >= 4u) { return 1.0; }
    let texel = G.cascade_texel[c];
    let nl = dot(ng, l);
    let ns = select(-ng, ng, nl >= 0.0);
    let offset = ns * texel * (1.2 + 2.0 * (1.0 - abs(nl))) + l * texel * 0.5;
    let lp = G.cascade_vp[c] * vec4<f32>(p + offset, 1.0);
    let uv = lp.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let z = lp.z;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || z >= 1.0) { return 1.0; }

    let world_w = texel * SHADOW_RES;
    let ang = noise * 2.0 * PI;
    let cs = cos(ang);
    let sn = sin(ang);
    let rot = mat2x2<f32>(cs, sn, -sn, cs);
    var radius_uv = 1.25 / SHADOW_RES;
    var taps = 8;
    if (hq) {
        taps = 16;
        let search = max(0.12 / world_w, 3.0 / SHADOW_RES);
        var sum = 0.0;
        var n = 0.0;
        for (var i = 0; i < 12; i++) {
            let o = rot * POISSON[i] * search;
            let tc = vec2<i32>(clamp((uv + o) * SHADOW_RES, vec2<f32>(0.0), vec2<f32>(SHADOW_RES - 1.0)));
            let d = textureLoad(shadow_map, tc, i32(c), 0);
            if (d < z) {
                sum += d;
                n += 1.0;
            }
        }
        if (n == 0.0) { return 1.0; }
        let blocker_dist = max(z - sum / n, 0.0) * G.misc.x;
        let pen = blocker_dist * tan(G.sun_dir.w);
        radius_uv = clamp(pen / world_w, 1.25 / SHADOW_RES, search);
    }
    var lit = 0.0;
    for (var i = 0; i < taps; i++) {
        let o = rot * POISSON[i] * radius_uv;
        lit += textureSampleCompareLevel(shadow_map, shadow_cmp, uv + o, i32(c), z);
    }
    return lit / f32(taps);
}

// Analytic sky occlusion from large soft occluders (tree canopies, hedges, wall).
// Gives the darkening under trees and at hedge feet that screen-space AO cannot see.
fn sky_visibility(p: vec3<f32>, n: vec3<f32>, inside_occ: f32) -> f32 {
    var vis = 1.0;
    let count = min(G.counts.x, MAX_OCCLUDERS);
    for (var i = 0u; i < count; i++) {
        let s = G.occluders[i];
        let op = G.occluder_opacity[i / 4u][i % 4u];
        let d = s.xyz - p;
        let l = length(d);
        let dl = d / max(l, 1e-4);
        // Solid-angle term, saturating inside the volume; continuous across the boundary.
        let sin2 = min((s.w * s.w) / max(l * l, 1e-6), 1.0);
        var occ = sin2 * clamp(0.2 + 0.8 * dot(n, dl), 0.0, 1.0);
        occ = mix(occ, 0.9, clamp(1.0 - l / s.w, 0.0, 1.0));
        // Surfaces that are part of the occluder (hedge leaves) carry their own AO.
        occ *= mix(inside_occ, 1.0, smoothstep(s.w, 1.6 * s.w, l));
        vis *= 1.0 - op * clamp(occ, 0.0, 1.0);
    }
    return vis;
}

fn env_specular(r: vec3<f32>, rough: f32) -> vec3<f32> {
    let mips = f32(textureNumLevels(env_spec)) - 1.0;
    return textureSampleLevel(env_spec, lin_clamp, to_env(r), rough * mips).rgb * G.env.z;
}

fn sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let uv = dir_to_equirect(to_env(d));
    return textureSampleLevel(env_equirect, lin_clamp, uv, 0.0).rgb * G.env.w;
}

fn shade(s: Surface, v: vec3<f32>, pix: vec2<f32>) -> Lit {
    let n = s.n;
    let l = G.sun_dir.xyz;
    let nov = clamp(dot(n, v), 1e-4, 1.0);
    let nol = dot(n, l);
    let a = max(s.rough * s.rough, 0.002);
    let f0 = mix(vec3<f32>(s.f0), s.albedo, s.metal);
    let diff_col = s.albedo * (1.0 - s.metal);

    var shadow = 1.0;
    if (nol > 0.0 || s.translucency > 0.0) {
        shadow = shadow_factor(s.pos, s.ng, pix, s.hq_shadow);
    }
    let e = G.sun_color.rgb * shadow;
    var direct = vec3<f32>(0.0);
    if (nol > 0.0) {
        let h = normalize(v + l);
        let noh = max(dot(n, h), 0.0);
        let voh = max(dot(v, h), 0.0);
        let f = f_schlick(f0, voh);
        // The planar reflection already contains the sun disc.
        let spec = d_ggx(noh, a) * v_smith(nov, nol, a) * f * (1.0 - s.planar.a);
        direct = e * nol * (diff_col * (vec3<f32>(1.0) - f) / PI + spec);
    }
    if (s.translucency > 0.0) {
        // Thin-leaf transmission: diffuse light from the back face plus a forward-scattering lobe.
        let back = max(-nol, 0.0);
        let fwd = pow(clamp(dot(-v, l), 0.0, 1.0), 6.0) * 1.5;
        direct += e * s.translucency * s.trans_tint * diff_col * (back + fwd) / PI;
    }

    let sky = sky_visibility(s.pos, n, s.inside_occ);
    var indirect = diff_col * sh_irradiance(n) * s.ao * sky;
    if (s.translucency > 0.0) {
        indirect += diff_col * s.trans_tint * s.translucency * sh_irradiance(-n) * s.ao * sky;
    }
    let r = reflect(-v, n);
    let lut = textureSampleLevel(brdf_lut, lin_clamp, vec2<f32>(nov, s.rough), 0.0).rg;
    let spec_occ = clamp(pow(nov + s.ao, exp2(-16.0 * a - 1.0)) - 1.0 + s.ao, 0.0, 1.0);
    let env_spec_l = mix(env_specular(r, s.rough) * spec_occ * sky, s.planar.rgb, s.planar.a);
    indirect += env_spec_l * (f0 * lut.x + lut.y);
    return Lit(direct, indirect);
}

fn make_gout(l: Lit, n: vec3<f32>, ao_strength: f32, mv: vec2<f32>) -> GOut {
    var o: GOut;
    o.direct = vec4<f32>(l.direct, 1.0);
    o.indirect = vec4<f32>(l.indirect, 1.0);
    o.normal = vec4<f32>(n, ao_strength);
    o.motion = mv;
    return o;
}

fn default_surface() -> Surface {
    var s: Surface;
    s.pos = vec3<f32>(0.0);
    s.n = vec3<f32>(0.0, 1.0, 0.0);
    s.ng = s.n;
    s.albedo = vec3<f32>(0.5);
    s.rough = 0.8;
    s.metal = 0.0;
    s.ao = 1.0;
    s.f0 = 0.04;
    s.translucency = 0.0;
    s.trans_tint = vec3<f32>(1.0);
    s.hq_shadow = true;
    s.inside_occ = 1.0;
    s.planar = vec4<f32>(0.0);
    return s;
}

// Planar reflection lookup for flat mirror-like surfaces (window glass).
fn planar_reflection(p: vec3<f32>) -> vec4<f32> {
    if (G.counts.y == 0u) { return vec4<f32>(0.0); }
    let c = G.refl_view_proj * vec4<f32>(p, 1.0);
    if (c.w <= 0.0) { return vec4<f32>(0.0); }
    let uv = c.xy / c.w * vec2<f32>(0.5, -0.5) + 0.5;
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let w = smoothstep(0.0, 0.02, edge);
    let col = textureSampleLevel(refl_direct, lin_clamp, uv, 0.0).rgb + textureSampleLevel(refl_indirect, lin_clamp, uv, 0.0).rgb;
    return vec4<f32>(col, w);
}
