// Ground plane: patio pavers, flower-bed soil and the lawn underlay, with parallax occlusion
// mapping on the patio and beds. Requires globals + lighting.

@group(2) @binding(0) var lawn_diff: texture_2d<f32>;
@group(2) @binding(1) var lawn_nor: texture_2d<f32>;
@group(2) @binding(2) var lawn_arm: texture_2d<f32>;
@group(2) @binding(3) var bed_diff: texture_2d<f32>;
@group(2) @binding(4) var bed_nor: texture_2d<f32>;
@group(2) @binding(5) var bed_arm: texture_2d<f32>;
@group(2) @binding(6) var bed_disp: texture_2d<f32>;
@group(2) @binding(7) var patio_diff: texture_2d<f32>;
@group(2) @binding(8) var patio_nor: texture_2d<f32>;
@group(2) @binding(9) var patio_arm: texture_2d<f32>;
@group(2) @binding(10) var patio_disp: texture_2d<f32>;
@group(2) @binding(11) var s_aniso: sampler;
@group(2) @binding(12) var ground_map: texture_2d<f32>;
@group(2) @binding(13) var s_map: sampler;

// Signed distances (positive inside) to the lawn, paving and soil areas; -1 off the map.
fn ground_sd(xz: vec2<f32>) -> vec3<f32> {
    let uv = ground_uv(xz);
    if (!on_ground_map(uv)) { return vec3<f32>(-1.0); }
    return textureSampleLevel(ground_map, s_map, uv, 0.0).rgb;
}

fn garden_height(xz: vec2<f32>) -> f32 {
    if (G.relief.x <= 0.0) { return 0.0; }
    let sd = ground_sd(xz);
    let paving = smoothstep(-0.03, 0.08, sd.y);
    let inside = smoothstep(-0.04, 0.06, max(sd.x, max(sd.y, sd.z)));
    let p = xz / max(G.relief.y, 0.5);
    let broad = fbm(p * 0.42) - 0.5;
    let long = 0.55 * sin(p.x * 1.7 + p.y * 0.45) * (0.65 + 0.35 * value_noise(p * 0.8));
    return G.relief.x * (broad * 0.7 + long) * inside * (1.0 - paving);
}

struct GrOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) cur: vec4<f32>,
    @location(2) prev: vec4<f32>,
}

@vertex
fn vs_ground(@builtin(vertex_index) vi: u32) -> GrOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0),
    );
    let nx = 64u;
    let quad = vi / 6u;
    let gx = quad % nx;
    let gy = quad / nx;
    let local = corners[vi % 6u];
    let cell = (vec2<f32>(f32(gx), f32(gy)) + local * 0.5 + 0.5) / f32(nx);
    let uvndc = cell * 2.0 - 1.0;
    var c = uvndc * G.ground_scale.w;
    if (G.ground_scale.w < 0.0) {
        let margin = -G.ground_scale.w;
        let lo = G.ground_map.xy - vec2<f32>(margin);
        let hi = G.ground_map.xy + 1.0 / G.ground_map.zw + vec2<f32>(margin);
        c = mix(lo, hi, cell);
    }
    let wp = vec3<f32>(c.x, garden_height(c), c.y);
    var o: GrOut;
    o.clip = G.view_proj * vec4<f32>(wp, 1.0);
    o.wpos = wp;
    o.cur = G.view_proj_nj * vec4<f32>(wp, 1.0);
    o.prev = G.prev_view_proj * vec4<f32>(wp, 1.0);
    return o;
}

// Parallax occlusion mapping in world units on the flat ground. Returns displaced xz.
fn pom(disp: texture_2d<f32>, xz: vec2<f32>, scale: f32, depth: f32, v: vec3<f32>,
       dx: vec2<f32>, dy: vec2<f32>, dist: f32) -> vec2<f32> {
    if (dist > 14.0) { return xz; }
    let steps = 20.0;
    let ray = -v.xz / max(v.y, 0.08);
    let step_d = depth / steps;
    var cur_d = 0.0;
    var p = xz;
    var prev_p = xz;
    var prev_h = 0.0;
    var prev_d = 0.0;
    for (var i = 0; i < 20; i++) {
        let h = (1.0 - textureSampleGrad(disp, s_aniso, p / scale, dx, dy).r) * depth;
        if (h <= cur_d) {
            // Linear refinement between the last two samples.
            let a = h - cur_d;
            let b = prev_h - prev_d;
            let w = clamp(a / (a - b + 1e-6), 0.0, 1.0);
            let hit = mix(p, prev_p, w);
            return mix(hit, xz, smoothstep(9.0, 14.0, dist));
        }
        prev_p = p;
        prev_h = h;
        prev_d = cur_d;
        cur_d += step_d;
        p = xz + ray * cur_d;
    }
    return mix(p, xz, smoothstep(9.0, 14.0, dist));
}

fn tbn_normal(t: texture_2d<f32>, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, strength: f32) -> vec3<f32> {
    let nt = textureSampleGrad(t, s_aniso, uv, dx, dy).xyz * 2.0 - 1.0;
    // Ground tangent frame: T = +x, B = cross(N, T) = -z, N = +y.
    return normalize(vec3<f32>(nt.x * strength, nt.z, -nt.y * strength));
}

@fragment
fn fs_ground(in: GrOut) -> GOut {
    let xz = in.wpos.xz;
    if (G.backdrop.w > 0.0 && length(xz - G.backdrop.xz) > G.backdrop.w - 0.03) {
        discard;
    }
    let v = normalize(G.cam_pos.xyz - in.wpos);
    let dist = length(G.cam_pos.xyz - in.wpos);
    let dx = dpdx(xz);
    let dy = dpdy(xz);

    let LAWN_SCALE = G.ground_scale.x;
    let BED_SCALE = G.ground_scale.y;
    let PATIO_SCALE = G.ground_scale.z;
    let gsd = ground_sd(xz);
    let lsd = gsd.x;
    // Outside every area: plain turf underlay (no blades, no covering).
    let in_garden = max(gsd.x, max(gsd.y, gsd.z)) > -0.005;
    let is_patio = gsd.y > 0.0;
    let lawn_w = select(smoothstep(-0.015, 0.02, lsd), 1.0, !in_garden);

    var albedo = vec3<f32>(0.0);
    var n = vec3<f32>(0.0, 1.0, 0.0);
    var rough = 0.9;
    var ao = 1.0;
    var ssao_strength = 1.0;

    if (is_patio) {
        let p = pom(patio_disp, xz, PATIO_SCALE, 0.012, v, dx, dy, dist);
        let uv = p / PATIO_SCALE;
        let duv = dx / PATIO_SCALE;
        let dvv = dy / PATIO_SCALE;
        albedo = textureSampleGrad(patio_diff, s_aniso, uv, duv, dvv).rgb;
        let arm = textureSampleGrad(patio_arm, s_aniso, uv, duv, dvv);
        n = tbn_normal(patio_nor, uv, duv, dvv, 1.0);
        ao = arm.r;
        rough = arm.g;
        // Darken the strip along the lawn edge (soil/moss in the joint).
        albedo *= mix(0.55, 1.0, smoothstep(0.0, 0.08, gsd.y));
    } else {
        // Soil of the borders.
        var bed_col = vec3<f32>(0.0);
        var bed_n = n;
        var bed_ao = 1.0;
        var bed_r = 0.9;
        if (lawn_w < 1.0) {
            let p = pom(bed_disp, xz, BED_SCALE, 0.035, v, dx, dy, dist);
            let uv = p / BED_SCALE;
            let duv = dx / BED_SCALE;
            let dvv = dy / BED_SCALE;
            bed_col = textureSampleGrad(bed_diff, s_aniso, uv, duv, dvv).rgb;
            // Second, rotated sample breaks up the tiling.
            let uv2 = vec2<f32>(uv.y, -uv.x) * 0.73 + 0.31;
            let mixw = smoothstep(0.35, 0.65, value_noise(xz * 0.6));
            bed_col = mix(bed_col, textureSampleGrad(bed_diff, s_aniso, uv2, duv * 0.73, dvv * 0.73).rgb, mixw * 0.6);
            let arm = textureSampleGrad(bed_arm, s_aniso, uv, duv, dvv);
            bed_n = tbn_normal(bed_nor, uv, duv, dvv, 1.0);
            bed_ao = arm.r;
            bed_r = arm.g;
            // Freshly cut lawn edge: slightly darker, damp soil.
            bed_col *= mix(0.65, 1.0, smoothstep(-0.05, -0.35, lsd));
        }
        // Lawn underlay: what you glimpse between the blades. Mostly shaded turf.
        var lawn_col = vec3<f32>(0.0);
        var lawn_n = n;
        if (lawn_w > 0.0) {
            let uv = xz / LAWN_SCALE;
            let duv = dx / LAWN_SCALE;
            let dvv = dy / LAWN_SCALE;
            let tex = textureSampleGrad(lawn_diff, s_aniso, uv, duv, dvv).rgb;
            lawn_n = tbn_normal(lawn_nor, uv, duv, dvv, 0.5);
            let turf = vec3<f32>(0.045, 0.085, 0.015) * (0.8 + 0.4 * fbm(xz * 0.45));
            // Close up, between-blade gaps are dark thatch; far away the ground stands in for blades.
            let far = smoothstep(4.0, 18.0, dist);
            lawn_col = mix(tex * vec3<f32>(0.35, 0.4, 0.25), turf, 0.5 + 0.4 * far);
        }
        albedo = mix(bed_col, lawn_col, lawn_w);
        n = normalize(mix(bed_n, lawn_n, lawn_w));
        rough = mix(bed_r, 0.85, lawn_w);
        ao = mix(bed_ao, 0.45, lawn_w * select(1.0, 0.0, !in_garden));
        ssao_strength = mix(1.0, 0.4, lawn_w);
    }

    let e = 0.08;
    let dxh = garden_height(xz + vec2<f32>(e, 0.0)) - garden_height(xz - vec2<f32>(e, 0.0));
    let dzh = garden_height(xz + vec2<f32>(0.0, e)) - garden_height(xz - vec2<f32>(0.0, e));
    n = normalize(n + vec3<f32>(-dxh / (2.0 * e), 0.0, -dzh / (2.0 * e)));

    var s = default_surface();
    s.pos = in.wpos;
    s.n = n;
    s.ng = vec3<f32>(0.0, 1.0, 0.0);
    s.albedo = albedo;
    s.rough = rough;
    s.ao = ao;
    s.hq_shadow = true;
    var lit = shade(s, v, in.clip.xy);
    // Inside the lawn the underlay is covered by blades: direct light mostly blocked.
    let covered = lawn_w * select(0.0, 1.0, in_garden && !is_patio) * (1.0 - smoothstep(6.0, 20.0, dist) * 0.6);
    lit.direct *= 1.0 - 0.75 * covered;
    return make_gout(lit, n, ssao_strength, motion_vec(in.cur, in.prev));
}
