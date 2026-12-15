// Combine direct + occluded indirect light and fade distant geometry into the sky.
// Requires globals.wgsl.

@group(0) @binding(1) var direct_tex: texture_2d<f32>;
@group(0) @binding(2) var indirect_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
@group(0) @binding(4) var depth_tex: texture_depth_2d;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var env_equirect: texture_2d<f32>;
@group(0) @binding(7) var lin_clamp: sampler;

@compute @workgroup_size(8, 8, 1)
fn cs_composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(G.screen.xy);
    let pix = vec2<i32>(gid.xy);
    if (pix.x >= size.x || pix.y >= size.y) { return; }
    let direct = textureLoad(direct_tex, pix, 0).rgb;
    let indirect = textureLoad(indirect_tex, pix, 0).rgb;
    let ao = textureLoad(ao_tex, pix, 0).r;
    // Multi-bounce AO approximation (Jimenez et al. 2016) for a mid-grey/green albedo.
    let a = 2.0404 * 0.3 - 0.3324;
    let b = -4.7951 * 0.3 + 0.6417;
    let c = 2.7552 * 0.3 + 0.6903;
    let ao_mb = max(ao, ((ao * a + b) * ao + c) * ao);
    var col = direct + indirect * ao_mb;

    let d = textureLoad(depth_tex, pix, 0);
    if (d > 0.0) {
        let uv = (vec2<f32>(pix) + 0.5) * G.screen.zw;
        let wp4 = G.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
        let wp = wp4.xyz / wp4.w;
        let dv = wp - G.cam_pos.xyz;
        let dist = length(dv);
        let dir = dv / dist;
        // Slight aerial perspective plus a fade of the far ground into the HDRI horizon.
        let env_uv = dir_to_equirect(to_env(vec3<f32>(dir.x, max(dir.y, 0.02), dir.z)));
        let horizon = textureSampleLevel(env_equirect, lin_clamp, env_uv, 4.0).rgb * G.env.w;
        let haze = 1.0 - exp(-dist * 0.0012);
        col = mix(col, horizon, haze * 0.5);
        col = mix(col, horizon, smoothstep(45.0, 140.0, dist));
    }
    let dbg = u32(G.misc.z);
    if (dbg == 1u) { col = direct; }
    if (dbg == 2u) { col = indirect * ao_mb; }
    if (dbg == 3u) { col = vec3<f32>(ao) * 0.3; }
    if (any(col != col)) { col = vec3<f32>(0.0); }
    textureStore(out_tex, pix, vec4<f32>(max(col, vec3<f32>(0.0)), 1.0));
}
