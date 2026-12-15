// HDRI sky background with an analytic sun disc. Requires globals + lighting.

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    let ndc = uv * 2.0 - 1.0;
    var o: SkyOut;
    o.clip = vec4<f32>(ndc, 0.0, 1.0);
    o.ndc = ndc;
    return o;
}

@fragment
fn fs_sky(in: SkyOut) -> GOut {
    let far = G.inv_view_proj * vec4<f32>(in.ndc, 1e-7, 1.0);
    let d = normalize(far.xyz / far.w - G.cam_pos.xyz);
    var col = sky_radiance(d);
    // Sun disc (removed from the HDRI and replaced by the analytic light), with limb darkening.
    let r = G.sun_dir.w;
    let cosang = dot(d, G.sun_dir.xyz);
    let ang = acos(clamp(cosang, -1.0, 1.0));
    if (ang < r) {
        let mu = sqrt(max(1.0 - (ang / r) * (ang / r), 0.0));
        let limb = 1.0 - 0.6 * (1.0 - mu);
        col += G.sun_color.rgb / (PI * r * r) * limb / 0.8;
    }
    // Rotation-only reprojection for motion vectors.
    let cur = G.view_proj_nj * vec4<f32>(d, 0.0);
    let prev = G.prev_view_proj * vec4<f32>(d, 0.0);
    var o: GOut;
    o.direct = vec4<f32>(col, 1.0);
    o.indirect = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.normal = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    o.motion = motion_vec(cur, prev);
    return o;
}
