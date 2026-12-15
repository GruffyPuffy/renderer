// Final display transform: sharpen, exposure, bloom, AgX, vignette, dither. Requires globals.wgsl.

@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_clamp: sampler;
struct Exposure {
    avg_lum: f32,
    exposure: f32,
    _p0: f32,
    _p1: f32,
}
@group(0) @binding(4) var<storage, read> exposure_buf: Exposure;

struct FsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> FsOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: FsOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return o;
}

// AgX (Troy Sobotka), Blender-like base with sigmoid polynomial fit.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(c: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * max(c, vec3<f32>(1e-10));
    v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_contrast(v);
    // Mild "punchy" look: a touch more saturation.
    let l = luminance(v);
    v = l + 1.08 * (v - l);
    v = outset * v;
    return pow(max(v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@fragment
fn fs_tonemap(in: FsOut) -> @location(0) vec4<f32> {
    let pix = vec2<i32>(in.clip.xy);
    let size = vec2<i32>(textureDimensions(hdr_tex));
    var c = textureLoad(hdr_tex, pix, 0).rgb;
    // Contrast-adaptive-ish sharpening to counter TAA softness.
    let sharp = G.post.w;
    if (sharp > 0.0) {
        let n = textureLoad(hdr_tex, clamp(pix + vec2<i32>(0, -1), vec2<i32>(0), size - 1), 0).rgb;
        let s = textureLoad(hdr_tex, clamp(pix + vec2<i32>(0, 1), vec2<i32>(0), size - 1), 0).rgb;
        let e = textureLoad(hdr_tex, clamp(pix + vec2<i32>(1, 0), vec2<i32>(0), size - 1), 0).rgb;
        let w = textureLoad(hdr_tex, clamp(pix + vec2<i32>(-1, 0), vec2<i32>(0), size - 1), 0).rgb;
        let mn = min(min(min(n, s), min(e, w)), c);
        let mx = max(max(max(n, s), max(e, w)), c);
        let amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
        let wgt = -sqrt(amp) * 0.2 * sharp;
        let tm = (c + (n + s + e + w) * wgt) / (1.0 + 4.0 * wgt);
        c = max(tm, vec3<f32>(0.0));
    }
    let exposure = exposure_buf.exposure;
    let bloom = textureSampleLevel(bloom_tex, lin_clamp, in.uv, 0.0).rgb / 6.0;
    c = mix(c, bloom, G.post.z);
    c *= exposure;
    var o = agx(c);
    // Gentle optical vignette.
    let d = in.uv - 0.5;
    o *= mix(1.0, 0.82, smoothstep(0.15, 0.75, dot(d, d) * 2.0));
    // Triangular dither before 8-bit quantisation.
    let r = hash12(in.clip.xy + fract(G.params.x) * 61.0) + hash12(in.clip.xy * 1.37 + 17.0) - 1.0;
    // Output is linear; the sRGB render target encodes it. Dither in the encoded domain approx.
    o = max(o + r / 255.0 * o * 0.8, vec3<f32>(0.0));
    return vec4<f32>(o, 1.0);
}
