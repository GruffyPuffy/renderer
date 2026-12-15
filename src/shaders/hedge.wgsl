// Procedural hedge: hundreds of thousands of instanced privet-like leaves (real geometry,
// no alpha testing) arranged in a shell around a dark core. Requires globals + lighting.

struct Leaf {
    pos_len: vec4<f32>,   // position, leaf length
    rot: vec4<f32>,       // quaternion
    color: vec4<f32>,     // linear albedo, random
    extra: vec4<f32>,     // ao (depth inside hedge), wind amount, unused, unused
}
@group(1) @binding(0) var<storage, read> leaves: array<Leaf>;

struct ShadowPass { cascade: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(7) var<uniform> SP: ShadowPass;

// Leaf outline (x across in half-widths, y along the leaf), 4 triangles.
var<private> LEAF_SHAPE: array<vec2<f32>, 12> = array<vec2<f32>, 12>(
    vec2<f32>(0.0, 0.0), vec2<f32>(-0.5, 0.3), vec2<f32>(0.5, 0.3),
    vec2<f32>(-0.5, 0.3), vec2<f32>(-0.38, 0.7), vec2<f32>(0.5, 0.3),
    vec2<f32>(0.5, 0.3), vec2<f32>(-0.38, 0.7), vec2<f32>(0.38, 0.7),
    vec2<f32>(-0.38, 0.7), vec2<f32>(0.0, 1.0), vec2<f32>(0.38, 0.7),
);

fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

struct LeafVert {
    pos: vec3<f32>,
    n: vec3<f32>,
}

fn leaf_vertex(l: Leaf, vi: u32, t: f32) -> LeafVert {
    let s = LEAF_SHAPE[vi % 12u];
    let len = l.pos_len.w;
    let wdt = len * 0.48;
    let fold = 0.22;
    let droop = 0.18;
    // Folded along the midrib and drooping towards the tip.
    let local = vec3<f32>(s.x * wdt, s.y * len, abs(s.x) * wdt * fold - s.y * s.y * len * droop);
    let ln = normalize(vec3<f32>(-sign(s.x) * fold * 2.0, 2.0 * s.y * droop, 1.0));
    // Flutter: rotate the leaf about its petiole, more at the tip.
    let w = wind_at(l.pos_len.xz, t);
    let flut = sin(t * (6.0 + 4.0 * l.color.w) + l.color.w * 40.0) * (0.25 + length(w)) * l.extra.y;
    let disp = vec3<f32>(0.0, 0.0, flut * 0.12 * s.y * len);
    var lv: LeafVert;
    lv.pos = l.pos_len.xyz + qrot(l.rot, local + disp) + vec3<f32>(w.x, 0.0, w.y) * 0.004 * l.extra.y;
    lv.n = qrot(l.rot, ln);
    return lv;
}

struct HOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) ao: f32,
    @location(4) cur: vec4<f32>,
    @location(5) prev: vec4<f32>,
}

@vertex
fn vs_hedge(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> HOut {
    let l = leaves[ii];
    let t = G.params.x;
    let v = leaf_vertex(l, vi, t);
    let pv = leaf_vertex(l, vi, t - G.params.y);
    var o: HOut;
    o.clip = G.view_proj * vec4<f32>(v.pos, 1.0);
    o.wpos = v.pos;
    o.n = v.n;
    o.color = l.color;
    o.ao = l.extra.x;
    o.cur = G.view_proj_nj * vec4<f32>(v.pos, 1.0);
    o.prev = G.prev_view_proj * vec4<f32>(pv.pos, 1.0);
    return o;
}

@fragment
fn fs_hedge(in: HOut, @builtin(front_facing) ff: bool) -> GOut {
    var n = normalize(in.n);
    if (!ff) { n = -n; }
    var albedo = in.color.rgb;
    if (!ff) { albedo *= vec3<f32>(1.25, 1.2, 1.05); } // paler underside
    var s = default_surface();
    s.pos = in.wpos;
    s.n = n;
    s.ng = n;
    s.albedo = albedo;
    s.rough = select(0.55, 0.38, ff);
    s.f0 = 0.04;
    s.ao = in.ao;
    s.translucency = 0.45;
    s.trans_tint = vec3<f32>(1.0, 1.1, 0.5);
    s.inside_occ = 0.15;
    let v = normalize(G.cam_pos.xyz - in.wpos);
    let lit = shade(s, v, in.clip.xy);
    return make_gout(lit, n, 1.0, motion_vec(in.cur, in.prev));
}

@vertex
fn vs_hedge_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    let v = leaf_vertex(leaves[ii], vi, G.params.x);
    return G.cascade_vp[SP.cascade] * vec4<f32>(v.pos, 1.0);
}
