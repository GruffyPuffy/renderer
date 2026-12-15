// Screen-space ambient occlusion (normal-oriented hemisphere) + bilateral blur, and the
// lighting composite. Requires globals.wgsl.

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var ao_in: texture_2d<f32>;

fn view_pos(pix: vec2<i32>, d: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pix) + 0.5) * G.screen.zw;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let v = G.inv_proj * ndc;
    return v.xyz / v.w;
}

const AO_SAMPLES: i32 = 12;
const AO_RADIUS: f32 = 0.45;

@compute @workgroup_size(8, 8, 1)
fn cs_ssao(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(G.screen.xy);
    let pix = vec2<i32>(gid.xy);
    if (pix.x >= size.x || pix.y >= size.y) { return; }
    let d = textureLoad(depth_tex, pix, 0);
    let nw = textureLoad(normal_tex, pix, 0);
    if (d <= 0.0 || nw.w <= 0.0 || G.misc.y < 0.5) {
        textureStore(ao_out, pix, vec4<f32>(1.0));
        return;
    }
    let p = view_pos(pix, d);
    let n = normalize((G.view * vec4<f32>(nw.xyz, 0.0)).xyz);
    let noise = ign(vec2<f32>(pix));
    let noise2 = hash12(vec2<f32>(pix) + G.params.z * 7.31);
    // Keep the kernel at least a few pixels wide but shrink with distance.
    let radius = AO_RADIUS * mix(0.6, 1.0, nw.w);
    var occ = 0.0;
    for (var i = 0; i < AO_SAMPLES; i++) {
        let fi = (f32(i) + noise2) / f32(AO_SAMPLES);
        let phi = (f32(i) * 2.399963 + noise * 6.2831853);
        let cos_t = sqrt(1.0 - fract(fi * 7.0 + noise));
        let sin_t = sqrt(1.0 - cos_t * cos_t);
        var dir = vec3<f32>(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
        // Build basis around the normal.
        let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        let t = normalize(cross(up, n));
        let b = cross(n, t);
        dir = t * dir.x + b * dir.y + n * dir.z;
        let sp = p + dir * radius * mix(0.1, 1.0, fi * fi);
        let clip = G.proj * vec4<f32>(sp, 1.0);
        let suv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
        if (any(suv < vec2<f32>(0.0)) || any(suv > vec2<f32>(1.0))) { continue; }
        let spix = vec2<i32>(suv * G.screen.xy);
        let sd = textureLoad(depth_tex, spix, 0);
        let scene = view_pos(spix, sd);
        let range = smoothstep(0.0, 1.0, radius / max(abs(p.z - scene.z), 1e-4));
        if (scene.z >= sp.z + 0.02) { occ += range; }
    }
    let ao = 1.0 - (occ / f32(AO_SAMPLES)) * nw.w;
    textureStore(ao_out, pix, vec4<f32>(clamp(ao, 0.0, 1.0)));
}

@compute @workgroup_size(8, 8, 1)
fn cs_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(G.screen.xy);
    let pix = vec2<i32>(gid.xy);
    if (pix.x >= size.x || pix.y >= size.y) { return; }
    let d0 = textureLoad(depth_tex, pix, 0);
    if (d0 <= 0.0) {
        textureStore(ao_out, pix, vec4<f32>(1.0));
        return;
    }
    let z0 = view_pos(pix, d0).z;
    let n0 = textureLoad(normal_tex, pix, 0).xyz;
    var sum = 0.0;
    var wsum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let q = clamp(pix + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            let dq = textureLoad(depth_tex, q, 0);
            let zq = view_pos(q, dq).z;
            let nq = textureLoad(normal_tex, q, 0).xyz;
            let w = exp(-abs(zq - z0) / (0.02 * abs(z0) + 0.01)) * max(dot(n0, nq), 0.0) + 1e-4;
            sum += textureLoad(ao_in, q, 0).r * w;
            wsum += w;
        }
    }
    textureStore(ao_out, pix, vec4<f32>(sum / wsum));
}
