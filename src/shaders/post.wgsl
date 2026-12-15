// Physically-motivated bloom (Jimenez 2014 style down/up sampling chain) and auto exposure.
// Requires globals.wgsl.

@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var lin_clamp: sampler;
@group(0) @binding(4) var add_tex: texture_2d<f32>;

fn karis_weight(c: vec3<f32>) -> f32 { return 1.0 / (1.0 + luminance(c)); }

fn down13(uv: vec2<f32>, texel: vec2<f32>, karis: bool) -> vec3<f32> {
    let a = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(-2.0, -2.0), 0.0).rgb;
    let b = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(0.0, -2.0), 0.0).rgb;
    let c = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(2.0, -2.0), 0.0).rgb;
    let d = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(-2.0, 0.0), 0.0).rgb;
    let e = textureSampleLevel(src_tex, lin_clamp, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(2.0, 0.0), 0.0).rgb;
    let g = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(-2.0, 2.0), 0.0).rgb;
    let h = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(0.0, 2.0), 0.0).rgb;
    let i = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(2.0, 2.0), 0.0).rgb;
    let j = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let k = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(1.0, -1.0), 0.0).rgb;
    let l = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    let m = textureSampleLevel(src_tex, lin_clamp, uv + texel * vec2<f32>(1.0, 1.0), 0.0).rgb;
    if (karis) {
        // Karis average per 2x2 group suppresses fireflies from the sun / speculars.
        let g0 = (a + b + d + e) * 0.25;
        let g1 = (b + c + e + f) * 0.25;
        let g2 = (d + e + g + h) * 0.25;
        let g3 = (e + f + h + i) * 0.25;
        let g4 = (j + k + l + m) * 0.25;
        let w0 = karis_weight(g0) * 0.125;
        let w1 = karis_weight(g1) * 0.125;
        let w2 = karis_weight(g2) * 0.125;
        let w3 = karis_weight(g3) * 0.125;
        let w4 = karis_weight(g4) * 0.5;
        return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    }
    return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

fn downsample(gid: vec3<u32>, karis: bool) {
    let size = textureDimensions(dst_tex);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let texel = 1.0 / vec2<f32>(textureDimensions(src_tex));
    var c = down13(uv, texel, karis);
    if (any(c != c)) { c = vec3<f32>(0.0); }
    textureStore(dst_tex, gid.xy, vec4<f32>(min(c, vec3<f32>(60000.0)), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_down_first(@builtin(global_invocation_id) gid: vec3<u32>) { downsample(gid, true); }

@compute @workgroup_size(8, 8, 1)
fn cs_down(@builtin(global_invocation_id) gid: vec3<u32>) { downsample(gid, false); }

// Upsample the lower level (src) with a 3x3 tent and add the matching down level (add_tex).
@compute @workgroup_size(8, 8, 1)
fn cs_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(dst_tex);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let t = 1.0 / vec2<f32>(textureDimensions(src_tex));
    var s = textureSampleLevel(src_tex, lin_clamp, uv, 0.0).rgb * 4.0;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(-t.x, 0.0), 0.0).rgb * 2.0;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(t.x, 0.0), 0.0).rgb * 2.0;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(0.0, -t.y), 0.0).rgb * 2.0;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(0.0, t.y), 0.0).rgb * 2.0;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(-t.x, -t.y), 0.0).rgb;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(t.x, -t.y), 0.0).rgb;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(-t.x, t.y), 0.0).rgb;
    s += textureSampleLevel(src_tex, lin_clamp, uv + vec2<f32>(t.x, t.y), 0.0).rgb;
    let base = textureLoad(add_tex, gid.xy, 0).rgb;
    textureStore(dst_tex, gid.xy, vec4<f32>(base + s / 16.0, 1.0));
}

// ------------------------------------------------------------------------- auto exposure
struct Exposure {
    avg_lum: f32,
    exposure: f32,
    _p0: f32,
    _p1: f32,
}
@group(0) @binding(5) var<storage, read_write> exposure_buf: Exposure;
@group(0) @binding(6) var lum_src: texture_2d<f32>;

var<workgroup> shared_sum: array<vec2<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn cs_exposure(@builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3<u32>) {
    let size = vec2<f32>(textureDimensions(lum_src));
    var acc = vec2<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        for (var i = 0u; i < 4u; i++) {
            let cell = vec2<f32>(f32(lid.x * 4u + i), f32(lid.y * 4u + j)) + 0.5;
            let uv = cell / 64.0;
            let c = textureSampleLevel(lum_src, lin_clamp, uv, 0.0).rgb;
            let l = max(luminance(c), 1e-4);
            // Centre-weighted metering; ignore the extreme sun pixels.
            let w = 1.0 - 0.75 * length(uv - 0.5);
            acc += vec2<f32>(log2(min(l, 2e3)) * w, w);
        }
    }
    shared_sum[li] = acc;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (li < stride) { shared_sum[li] += shared_sum[li + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (li == 0u) {
        let avg = exp2(shared_sum[0].x / shared_sum[0].y);
        var prev = exposure_buf.avg_lum;
        if (!(prev > 0.0) || G.post.y > 0.5) { prev = avg; }
        let k = 1.0 - exp(-G.params.y * 1.5);
        let lum = prev + (avg - prev) * k;
        exposure_buf.avg_lum = lum;
        exposure_buf.exposure = 0.16 / lum * exp2(G.params.w);
    }
}
