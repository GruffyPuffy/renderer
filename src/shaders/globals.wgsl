// Shared per-frame uniforms. Must match `Globals` in src/renderer.rs.
const PI: f32 = 3.14159265359;
const MAX_OCCLUDERS: u32 = 64u;

struct Globals {
    view_proj: mat4x4<f32>,      // jittered
    inv_view_proj: mat4x4<f32>,  // jittered
    view: mat4x4<f32>,
    proj: mat4x4<f32>,           // jittered
    inv_proj: mat4x4<f32>,       // jittered
    prev_view_proj: mat4x4<f32>, // previous frame, unjittered
    view_proj_nj: mat4x4<f32>,   // current frame, unjittered
    cascade_vp: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,   // view-space far distance of each cascade
    cascade_texel: vec4<f32>,    // world-space size of one shadow texel per cascade
    cam_pos: vec4<f32>,          // xyz, w = near plane
    sun_dir: vec4<f32>,          // direction towards the sun, w = angular radius (rad)
    sun_color: vec4<f32>,        // sun irradiance (rgb), w = unused
    screen: vec4<f32>,           // width, height, 1/width, 1/height
    jitter: vec4<f32>,           // current jitter (ndc) xy, previous zw
    wind: vec4<f32>,             // dir.xy, strength, unused
    params: vec4<f32>,           // time, dt, frame index, exposure compensation (EV)
    env: vec4<f32>,              // cos(yaw), sin(yaw), ibl intensity, sky intensity
    misc: vec4<f32>,             // shadow depth range, ssao on, debug view, grass lod distance
    post: vec4<f32>,             // taa on, taa reset, bloom strength, sharpen
    frustum: array<vec4<f32>, 6>,
    sh: array<vec4<f32>, 9>,     // irradiance SH (divided by pi), env space
    occluders: array<vec4<f32>, 64>,       // canopy/hedge "sky occluder" spheres: xyz, radius
    occluder_opacity: array<vec4<f32>, 16>,
    counts: vec4<u32>,           // x: occluder count, y: planar reflection available
    refl_view_proj: mat4x4<f32>, // planar reflection camera (window glass)
}

@group(0) @binding(0) var<uniform> G: Globals;

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn hash_u(x: u32) -> u32 {
    var v = x;
    v ^= v >> 16u; v *= 0x7feb352du;
    v ^= v >> 15u; v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn u2f(x: u32) -> f32 { return f32(x >> 8u) / 16777216.0; }

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2<f32>(1.0, 0.0));
    let c = hash12(i + vec2<f32>(0.0, 1.0));
    let d = hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 4; i++) {
        s += a * value_noise(q);
        q = q * 2.03 + vec2<f32>(17.1, 9.7);
        a *= 0.5;
    }
    return s / 0.9375;
}

// Interleaved gradient noise, animated per frame so TAA integrates it.
fn ign(pix: vec2<f32>) -> f32 {
    let f = G.params.z % 64.0;
    let q = pix + 5.588238 * f;
    return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
}

// Horizontal wind vector at a world xz position. Gusts travel along the wind direction.
fn wind_at(p: vec2<f32>, t: f32) -> vec2<f32> {
    let dir = G.wind.xy;
    let along = dot(p, dir);
    let gust = 0.55
        + 0.35 * sin(along * 0.45 - t * 1.7) * sin(along * 0.17 - t * 0.63 + 1.3)
        + 0.25 * (value_noise(p * 0.35 - dir * t * 1.2) - 0.5);
    return dir * G.wind.z * gust;
}

// ---------------------------------------------------------------------------------------------
// Garden layout (mirrored in src/scene.rs). Ground is y = 0, the patio is z > 0.
const GARDEN_X0: f32 = -7.5;
const GARDEN_X1: f32 = 7.5;
const GARDEN_Z0: f32 = -14.0;
const GARDEN_Z1: f32 = 0.0;
const PATIO_Z1: f32 = 6.0;

fn bed_left(z: f32) -> f32 { return 1.15 + 0.25 * sin(z * 0.9 + 1.0) + 0.1 * sin(z * 2.3); }
fn bed_back(x: f32) -> f32 { return 1.3 + 0.3 * sin(x * 0.7) + 0.1 * sin(x * 2.1 + 2.0); }
fn bed_right(z: f32) -> f32 { return 0.75 + 0.15 * sin(z * 1.1 + 0.5); }

// Positive inside the lawn (approximate distance in metres to the lawn edge).
fn lawn_sd(p: vec2<f32>) -> f32 {
    let a = p.x - (GARDEN_X0 + bed_left(p.y));
    let b = (GARDEN_X1 - bed_right(p.y)) - p.x;
    let c = p.y - (GARDEN_Z0 + bed_back(p.x));
    let d = GARDEN_Z1 - p.y;
    return min(min(a, b), min(c, d));
}

fn rotate_y(d: vec3<f32>, c: f32, s: f32) -> vec3<f32> {
    return vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
}

// World direction -> environment map direction (the HDRI can be rotated around Y).
fn to_env(d: vec3<f32>) -> vec3<f32> {
    return rotate_y(d, G.env.x, -G.env.y);
}

fn dir_to_equirect(d: vec3<f32>) -> vec2<f32> {
    let u = atan2(d.x, -d.z) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    return vec2<f32>(u, v);
}

fn sh_irradiance(n_world: vec3<f32>) -> vec3<f32> {
    let n = to_env(n_world);
    var r = G.sh[0].xyz * 0.282095;
    r += G.sh[1].xyz * 0.488603 * n.y;
    r += G.sh[2].xyz * 0.488603 * n.z;
    r += G.sh[3].xyz * 0.488603 * n.x;
    r += G.sh[4].xyz * 1.092548 * n.x * n.y;
    r += G.sh[5].xyz * 1.092548 * n.y * n.z;
    r += G.sh[6].xyz * 0.315392 * (3.0 * n.z * n.z - 1.0);
    r += G.sh[7].xyz * 1.092548 * n.x * n.z;
    r += G.sh[8].xyz * 0.546274 * (n.x * n.x - n.y * n.y);
    return max(r, vec3<f32>(0.0)) * G.env.z;
}

fn luminance(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
