// Temporal anti-aliasing: reprojection with dilated motion vectors, Catmull-Rom history
// sampling and variance clipping in YCoCg. Requires globals.wgsl.

@group(0) @binding(1) var cur_tex: texture_2d<f32>;
@group(0) @binding(2) var hist_tex: texture_2d<f32>;
@group(0) @binding(3) var motion_tex: texture_2d<f32>;
@group(0) @binding(4) var depth_tex: texture_depth_2d;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var lin_clamp: sampler;

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b,
    );
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Reversible tonemap so that bright pixels do not dominate the filtering.
fn tm(c: vec3<f32>) -> vec3<f32> { return c / (1.0 + luminance(c)); }
fn itm(c: vec3<f32>) -> vec3<f32> { return c / max(1.0 - luminance(c), 1e-4); }

fn sample_catmull_rom(uv: vec2<f32>) -> vec3<f32> {
    let size = G.screen.xy;
    let pos = uv * size;
    let tc1 = floor(pos - 0.5) + 0.5;
    let f = pos - tc1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let tc0 = (tc1 - 1.0) * G.screen.zw;
    let tc3 = (tc1 + 2.0) * G.screen.zw;
    let tc12 = (tc1 + w2 / w12) * G.screen.zw;
    var r = vec3<f32>(0.0);
    r += textureSampleLevel(hist_tex, lin_clamp, vec2<f32>(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y);
    r += textureSampleLevel(hist_tex, lin_clamp, vec2<f32>(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y);
    r += textureSampleLevel(hist_tex, lin_clamp, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y);
    r += textureSampleLevel(hist_tex, lin_clamp, vec2<f32>(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y);
    r += textureSampleLevel(hist_tex, lin_clamp, vec2<f32>(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / wsum, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(G.screen.xy);
    let pix = vec2<i32>(gid.xy);
    if (pix.x >= size.x || pix.y >= size.y) { return; }
    let cur = textureLoad(cur_tex, pix, 0).rgb;
    if (G.post.x < 0.5 || G.post.y > 0.5) {
        textureStore(out_tex, pix, vec4<f32>(cur, 1.0));
        return;
    }

    // Neighbourhood statistics + closest-depth motion dilation.
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var best_d = -1.0;
    var best_pix = pix;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(pix + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            let c = rgb_to_ycocg(tm(textureLoad(cur_tex, q, 0).rgb));
            m1 += c;
            m2 += c * c;
            let d = textureLoad(depth_tex, q, 0);
            if (d > best_d) {
                best_d = d;
                best_pix = q;
            }
        }
    }
    let mean = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));

    let motion = textureLoad(motion_tex, best_pix, 0).xy;
    let uv = (vec2<f32>(pix) + 0.5) * G.screen.zw;
    let prev_uv = uv - motion;
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        textureStore(out_tex, pix, vec4<f32>(cur, 1.0));
        return;
    }

    let hist = rgb_to_ycocg(tm(sample_catmull_rom(prev_uv)));
    // Variance clipping: clip the history towards the mean into the neighbourhood AABB.
    let gamma = 1.1;
    let mn = mean - gamma * sigma;
    let mx = mean + gamma * sigma;
    let center = 0.5 * (mx + mn);
    let ext = 0.5 * (mx - mn) + 1e-5;
    let off = hist - center;
    let unit = abs(off / ext);
    let ma = max(unit.x, max(unit.y, unit.z));
    var clipped = hist;
    if (ma > 1.0) { clipped = center + off / ma; }

    let c = rgb_to_ycocg(tm(cur));
    // Less history weight when moving fast (sub-pixel motion keeps more history).
    let speed = length(motion * G.screen.xy);
    let alpha = mix(0.08, 0.2, clamp(speed / 8.0, 0.0, 1.0));
    let res = mix(clipped, c, alpha);
    let out = itm(ycocg_to_rgb(res));
    textureStore(out_tex, pix, vec4<f32>(max(out, vec3<f32>(0.0)), 1.0));
}
