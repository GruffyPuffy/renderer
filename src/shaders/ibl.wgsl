// Image based lighting precomputation (standalone, does not include globals).

const PI: f32 = 3.14159265359;

fn face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let u = uv.x * 2.0 - 1.0;
    let v = uv.y * 2.0 - 1.0;
    var d: vec3<f32>;
    switch face {
        case 0u: { d = vec3<f32>(1.0, -v, -u); }
        case 1u: { d = vec3<f32>(-1.0, -v, u); }
        case 2u: { d = vec3<f32>(u, 1.0, v); }
        case 3u: { d = vec3<f32>(u, -1.0, -v); }
        case 4u: { d = vec3<f32>(u, -v, 1.0); }
        default: { d = vec3<f32>(-u, -v, -1.0); }
    }
    return normalize(d);
}

fn dir_to_equirect(d: vec3<f32>) -> vec2<f32> {
    let u = atan2(d.x, -d.z) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}

// ---- equirect -> cube
@group(0) @binding(0) var eq_tex: texture_2d<f32>;
@group(0) @binding(1) var eq_samp: sampler;
@group(0) @binding(2) var cube_out: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_equirect_to_cube(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(cube_out);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    // 2x2 supersample to reduce aliasing from the 8k source.
    var c = vec3<f32>(0.0);
    for (var j = 0u; j < 2u; j++) {
        for (var i = 0u; i < 2u; i++) {
            let uv = (vec2<f32>(gid.xy) + (vec2<f32>(f32(i), f32(j)) + 0.5) * 0.5) / vec2<f32>(size);
            let d = face_dir(gid.z, uv);
            c += textureSampleLevel(eq_tex, eq_samp, dir_to_equirect(d), 0.0).rgb;
        }
    }
    textureStore(cube_out, gid.xy, gid.z, vec4<f32>(c * 0.25, 1.0));
}

// ---- cube mip downsample (2D array view of previous mip)
@group(0) @binding(3) var mip_src: texture_2d_array<f32>;
@group(0) @binding(4) var mip_dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(mip_dst);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let p = vec2<i32>(gid.xy) * 2;
    let f = i32(gid.z);
    let c = textureLoad(mip_src, p, f, 0) + textureLoad(mip_src, p + vec2<i32>(1, 0), f, 0)
          + textureLoad(mip_src, p + vec2<i32>(0, 1), f, 0) + textureLoad(mip_src, p + vec2<i32>(1, 1), f, 0);
    textureStore(mip_dst, gid.xy, gid.z, c * 0.25);
}

// ---- GGX prefilter
@group(0) @binding(5) var env_cube: texture_cube<f32>;
@group(0) @binding(6) var spec_out: texture_storage_2d_array<rgba16float, write>;
struct PrefilterParams {
    roughness: f32,
    src_size: f32,
    _p0: f32,
    _p1: f32,
}
@group(0) @binding(7) var<uniform> pf: PrefilterParams;

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    let bits = reverseBits(i);
    return vec2<f32>(f32(i) / f32(n), f32(bits) * 2.3283064365386963e-10);
}

fn importance_ggx(xi: vec2<f32>, n: vec3<f32>, a: f32) -> vec3<f32> {
    let phi = 2.0 * PI * xi.x;
    let cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_t = sqrt(1.0 - cos_t * cos_t);
    let h = vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * h.x + b * h.y + n * h.z);
}

fn d_ggx(noh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

@compute @workgroup_size(8, 8, 1)
fn cs_prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(spec_out);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
    let n = face_dir(gid.z, uv);
    let a = max(pf.roughness * pf.roughness, 1e-4);
    if (pf.roughness <= 0.0) {
        textureStore(spec_out, gid.xy, gid.z, vec4<f32>(textureSampleLevel(env_cube, eq_samp, n, 0.0).rgb, 1.0));
        return;
    }
    let count = 512u;
    var sum = vec3<f32>(0.0);
    var w = 0.0;
    let sa_texel = 4.0 * PI / (6.0 * pf.src_size * pf.src_size);
    for (var i = 0u; i < count; i++) {
        let h = importance_ggx(hammersley(i, count), n, a);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let nol = dot(n, l);
        if (nol > 0.0) {
            let noh = max(dot(n, h), 0.0);
            let pdf = d_ggx(noh, a) * 0.25 + 1e-4;
            let sa_sample = 1.0 / (f32(count) * pdf);
            let mip = clamp(0.5 * log2(sa_sample / sa_texel) + 1.0, 0.0, 10.0);
            sum += min(textureSampleLevel(env_cube, eq_samp, l, mip).rgb, vec3<f32>(500.0)) * nol;
            w += nol;
        }
    }
    textureStore(spec_out, gid.xy, gid.z, vec4<f32>(sum / max(w, 1e-4), 1.0));
}

// ---- split-sum BRDF LUT
@group(0) @binding(8) var lut_out: texture_storage_2d<rgba16float, write>;

fn g_smith_ibl(nov: f32, nol: f32, rough: f32) -> f32 {
    let k = rough * rough / 2.0;
    let gv = nov / (nov * (1.0 - k) + k);
    let gl = nol / (nol * (1.0 - k) + k);
    return gv * gl;
}

@compute @workgroup_size(8, 8, 1)
fn cs_brdf_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(lut_out);
    if (gid.x >= size.x || gid.y >= size.y) { return; }
    let nov = max((f32(gid.x) + 0.5) / f32(size.x), 1e-3);
    let rough = (f32(gid.y) + 0.5) / f32(size.y);
    let v = vec3<f32>(sqrt(1.0 - nov * nov), 0.0, nov);
    let n = vec3<f32>(0.0, 0.0, 1.0);
    var a = 0.0;
    var b = 0.0;
    let count = 1024u;
    for (var i = 0u; i < count; i++) {
        let h = importance_ggx(hammersley(i, count), n, rough * rough);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let nol = max(l.z, 0.0);
        let noh = max(h.z, 0.0);
        let voh = max(dot(v, h), 0.0);
        if (nol > 0.0) {
            let g = g_smith_ibl(nov, nol, rough);
            let gv = g * voh / (noh * nov);
            let fc = pow(1.0 - voh, 5.0);
            a += (1.0 - fc) * gv;
            b += fc * gv;
        }
    }
    textureStore(lut_out, gid.xy, vec4<f32>(a / f32(count), b / f32(count), 0.0, 1.0));
}
