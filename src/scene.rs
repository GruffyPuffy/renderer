//! Garden layout: model placement, procedural hardscape, hedge leaves, occluders.
use crate::assets::{AssetStore, MaterialDesc, TexKind, Vertex};
use anyhow::Result;
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use std::f32::consts::PI;
use std::path::Path;

// Mirrors src/shaders/globals.wgsl.
pub const GARDEN_X0: f32 = -7.5;
pub const GARDEN_X1: f32 = 7.5;
pub const GARDEN_Z0: f32 = -14.0;
pub const GARDEN_Z1: f32 = 0.0;

pub fn bed_left(z: f32) -> f32 {
    1.15 + 0.25 * (z * 0.9 + 1.0).sin() + 0.1 * (z * 2.3).sin()
}
pub fn bed_back(x: f32) -> f32 {
    1.3 + 0.3 * (x * 0.7).sin() + 0.1 * (x * 2.1 + 2.0).sin()
}
pub fn bed_right(z: f32) -> f32 {
    0.75 + 0.15 * (z * 1.1 + 0.5).sin()
}
pub fn lawn_sd(p: Vec2) -> f32 {
    let a = p.x - (GARDEN_X0 + bed_left(p.y));
    let b = (GARDEN_X1 - bed_right(p.y)) - p.x;
    let c = p.y - (GARDEN_Z0 + bed_back(p.x));
    let d = GARDEN_Z1 - p.y;
    a.min(b).min(c.min(d))
}

/// Small deterministic PRNG (PCG32).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    pub fn u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }
    pub fn f(&mut self) -> f32 {
        (self.u32() >> 8) as f32 / 16777216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn unit(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(self.range(-1.0, 1.0), self.range(-1.0, 1.0), self.range(-1.0, 1.0));
            let l = v.length_squared();
            if l > 1e-4 && l <= 1.0 {
                return v / l.sqrt();
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceGpu {
    pub model: [[f32; 4]; 4],
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LeafGpu {
    pub pos_len: [f32; 4],
    pub rot: [f32; 4],
    pub color: [f32; 4],
    pub extra: [f32; 4],
}

pub struct Draw {
    pub prefab: usize,
    pub first_instance: u32,
    pub count: u32,
}

pub struct Scene {
    pub instances: Vec<InstanceGpu>,
    pub draws: Vec<Draw>,
    pub leaves: Vec<LeafGpu>,
    pub occluders: Vec<(Vec4, f32)>,
    pub exclusions: Vec<Vec4>,
}

struct Placer {
    per_prefab: Vec<Vec<InstanceGpu>>,
}
impl Placer {
    fn add(&mut self, prefab: usize, m: Mat4, params: Vec4) {
        if self.per_prefab.len() <= prefab {
            self.per_prefab.resize_with(prefab + 1, Vec::new);
        }
        self.per_prefab[prefab].push(InstanceGpu { model: m.to_cols_array_2d(), params: params.into() });
    }
}

pub(crate) fn tex_material(
    assets: &mut AssetStore,
    dir: &Path,
    name: &str,
    scale_m: f32,
    max_size: u32,
) -> MaterialDesc {
    MaterialDesc {
        name: name.to_string(),
        base_tex: Some(assets.texture(dir.join("diff.jpg"), TexKind::Srgb, None, max_size)),
        normal_tex: Some(assets.texture(dir.join("nor.png"), TexKind::Normal, None, max_size)),
        arm_tex: Some(assets.texture(dir.join("arm.jpg"), TexKind::Linear, None, max_size)),
        uv_scale: Vec2::splat(1.0 / scale_m),
        ..Default::default()
    }
}

pub(crate) fn vtx(p: Vec3, n: Vec3, uv: Vec2) -> Vertex {
    Vertex { pos: p.into(), normal: n.into(), tangent: [1.0, 0.0, 0.0, 1.0], uv0: uv.into(), uv1: uv.into() }
}

/// Axis-aligned box with planar per-face UVs in metres. `skip_bottom` omits the -y face.
pub(crate) fn add_box(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, mn: Vec3, mx: Vec3) {
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
    ];
    let c = (mn + mx) * 0.5;
    let h = (mx - mn) * 0.5;
    for (n, u, up) in faces {
        let base = v.len() as u32;
        let fc = c + n * h;
        let hu = (u * h).length();
        let hv = (up * h).length();
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = fc + u * hu * su + up * hv * sv;
            // UV in metres: u along the face tangent, v downwards.
            let uv = Vec2::new(p.dot(u), -p.dot(up));
            v.push(vtx(p, n, uv));
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Irregular flat stepping stone, baked in world space.
fn add_stone(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, rng: &mut Rng, c: Vec2, rx: f32, rz: f32, rot: f32) {
    const N: usize = 20;
    let top = 0.014;
    let phase: Vec<f32> = (0..4).map(|_| rng.range(0.0, 2.0 * PI)).collect();
    let amp: Vec<f32> = (0..4).map(|i| rng.range(0.02, 0.07) / (i as f32 + 1.0)).collect();
    let (s, co) = rot.sin_cos();
    let ring = |r_scale: f32, a: f32| -> Vec2 {
        let mut r = 1.0;
        for k in 0..4 {
            r += amp[k] * ((k as f32 + 2.0) * a + phase[k]).sin();
        }
        let l = Vec2::new(a.cos() * rx * r * r_scale, a.sin() * rz * r * r_scale);
        c + Vec2::new(co * l.x - s * l.y, s * l.x + co * l.y)
    };
    let p3 = |p: Vec2, y: f32| Vec3::new(p.x, y, p.y);
    let uv = |p: Vec3| Vec2::new(p.x, p.z);
    // Top: centre fan + slightly bevelled rim.
    let centre = p3(c, top + 0.004);
    let b0 = v.len() as u32;
    v.push(vtx(centre, Vec3::Y, uv(centre)));
    for i in 0..N {
        let a = i as f32 / N as f32 * 2.0 * PI;
        let p = p3(ring(0.9, a), top);
        v.push(vtx(p, Vec3::Y, uv(p)));
    }
    for i in 0..N as u32 {
        let j = (i + 1) % N as u32;
        idx.extend_from_slice(&[b0, b0 + 1 + j, b0 + 1 + i]);
    }
    // Bevel + sides.
    let b1 = v.len() as u32;
    for i in 0..=N {
        let a = i as f32 / N as f32 * 2.0 * PI;
        let inner = p3(ring(0.9, a), top);
        let outer2 = ring(1.0, a);
        let outer = p3(outer2, top - 0.012);
        let bottom = p3(outer2, -0.06);
        let radial = (outer2 - c).normalize_or(Vec2::X);
        let nb = Vec3::new(radial.x, 1.2, radial.y).normalize();
        let ns = Vec3::new(radial.x, 0.15, radial.y).normalize();
        v.push(vtx(inner, nb, uv(inner)));
        v.push(vtx(outer, nb, uv(outer)));
        v.push(vtx(outer, ns, uv(outer)));
        v.push(vtx(bottom, ns, uv(bottom)));
    }
    for i in 0..N as u32 {
        let a = b1 + i * 4;
        let b = b1 + (i + 1) * 4;
        idx.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
        idx.extend_from_slice(&[a + 2, b + 2, b + 3, a + 2, b + 3, a + 3]);
    }
}

pub struct HedgeSpec {
    pub mn: Vec3,
    pub mx: Vec3,
    /// Faces to cover with leaves: +x, -x, +y, +z, -z
    pub faces: [bool; 5],
}

fn gen_hedge(h: &HedgeSpec, rng: &mut Rng, density: f32, out: &mut Vec<LeafGpu>) {
    let size = h.mx - h.mn;
    let round = 0.14;
    // (normal, area) per face.
    let faces = [
        (Vec3::X, size.y * size.z),
        (Vec3::NEG_X, size.y * size.z),
        (Vec3::Y, size.x * size.z),
        (Vec3::Z, size.x * size.y),
        (Vec3::NEG_Z, size.x * size.y),
    ];
    let inner_min = h.mn + Vec3::splat(round);
    let inner_max = h.mx - Vec3::splat(round);
    for (fi, (n, area)) in faces.iter().enumerate() {
        if !h.faces[fi] {
            continue;
        }
        let count = (area * density) as usize;
        for _ in 0..count {
            // Random point on the face.
            let mut p = h.mn + size * Vec3::new(rng.f(), rng.f(), rng.f());
            if n.x > 0.0 { p.x = h.mx.x; }
            if n.x < 0.0 { p.x = h.mn.x; }
            if n.y > 0.0 { p.y = h.mx.y; }
            if n.z > 0.0 { p.z = h.mx.z; }
            if n.z < 0.0 { p.z = h.mn.z; }
            // Project onto the rounded box.
            let q = p.clamp(inner_min, inner_max);
            let dir = (p - q).normalize_or(*n);
            // Clipped lumpy surface: low frequency bulges from imperfect trimming.
            let lump = 0.035 * ((p.x * 2.3 + p.z * 1.7).sin() * (p.y * 3.1 + p.x * 0.7).sin())
                + 0.02 * ((p.x * 7.1 - p.y * 5.3 + p.z * 6.1).sin());
            let surf = q + dir * (round + lump);
            // Depth inside the hedge (most leaves on the outside).
            let depth = (-(1.0 - rng.f() * 0.97).ln() * 0.055).min(0.3);
            let pos = surf - dir * depth + rng.unit() * 0.01;
            // Bottom of hedges is sparser and lower leaves are shaded by the bed.
            if pos.y < 0.25 && rng.f() > pos.y / 0.25 {
                continue;
            }
            // Leaf orientation: mostly facing outward/up with strong randomness.
            let ln = (dir * 0.9 + rng.unit() * 0.8 + Vec3::Y * 0.35).normalize_or(dir);
            let mut tip = (rng.unit() + dir * 0.6 + Vec3::Y * 0.4).normalize_or(Vec3::Y);
            tip = (tip - ln * ln.dot(tip)).normalize_or(ln.any_orthonormal_vector());
            let xv = tip.cross(ln);
            let q = Quat::from_mat3(&Mat3::from_cols(xv, tip, ln)).normalize();
            let len = rng.range(0.028, 0.048);
            let outer = (-depth * 14.0).exp();
            let young = rng.f() * outer;
            let dark = Vec3::new(0.022, 0.05, 0.011);
            let light = Vec3::new(0.06, 0.115, 0.022);
            let mut col = dark.lerp(light, young * 0.9 + rng.f() * 0.25);
            col *= rng.range(0.85, 1.15);
            // Slight variation in hue between patches of the hedge.
            let patch = 0.5 + 0.5 * (p.x * 0.8 + p.z * 1.3).sin() * (p.y * 1.1).sin();
            col.x *= 1.0 + 0.25 * patch;
            let ao = 0.25 + 0.75 * outer;
            out.push(LeafGpu {
                pos_len: [pos.x, pos.y, pos.z, len],
                rot: q.into(),
                color: [col.x, col.y, col.z, rng.f()],
                extra: [ao, 0.3 + 0.7 * outer, 0.0, 0.0],
            });
        }
    }
}

pub fn build_scene(assets: &mut AssetStore, root: &Path) -> Result<Scene> {
    let models = root.join("assets/models");
    let textures = root.join("assets/textures");
    let load = |a: &mut AssetStore, n: &str, split: bool| a.load_gltf(&models.join(n).join(format!("{n}.gltf")), split);
    let tree_small = load(assets, "tree_small_02", false)?[0];
    let island_tree = load(assets, "island_tree_02", false)?[0];
    let bench = load(assets, "painted_wooden_bench", false)?[0];
    let ferns = load(assets, "fern_02", true)?;
    let periwinkles = load(assets, "periwinkle_plant", true)?;
    let shrub = load(assets, "shrub_04", false)?[0];

    let mut rng = Rng::new(42);
    let mut placer = Placer { per_prefab: Vec::new() };
    let mut occluders: Vec<(Vec4, f32)> = Vec::new();
    let mut exclusions: Vec<Vec4> = Vec::new();

    // ------------------------------------------------------------------ trees + bench
    let place_tree = |placer: &mut Placer, occ: &mut Vec<(Vec4, f32)>, prefab: usize, pos: Vec3, yaw: f32, scale: f32, seed: f32| {
        let m = Mat4::from_translation(pos) * Mat4::from_rotation_y(yaw) * Mat4::from_scale(Vec3::splat(scale));
        let pf = &assets.prefabs[prefab];
        let h = (pf.bmax.y - pf.bmin.y) * scale;
        placer.add(prefab, m, Vec4::new(0.8, h, seed, 1.0));
        // Canopy occluder spheres: one centred on the foliage, one lower for the skirt.
        let fmin = m.transform_point3(pf.fmin);
        let fmax = m.transform_point3(pf.fmax);
        let (fmin, fmax) = (fmin.min(fmax), fmin.max(fmax));
        let c = (fmin + fmax) * 0.5;
        let ext = fmax - fmin;
        let r = 0.5 * ext.x.max(ext.z) * 0.85;
        occ.push((Vec4::new(c.x, c.y + ext.y * 0.1, c.z, r), 0.75));
        occ.push((Vec4::new(c.x, fmin.y + r * 0.6, c.z, r * 0.7), 0.5));
    };
    let tree1_pos = Vec3::new(-4.3, 0.0, -10.2);
    place_tree(&mut placer, &mut occluders, tree_small, tree1_pos, 0.15, 1.0, 0.3);
    let tree2_pos = Vec3::new(6.4, -0.09, -12.6);
    place_tree(&mut placer, &mut occluders, island_tree, tree2_pos, -PI * 0.5, 1.15, 0.7);
    exclusions.push(Vec4::new(tree1_pos.x, tree1_pos.z, 0.09, 0.05));

    let bench_pos = Vec3::new(-3.3, 0.0, -7.4);
    placer.add(bench, Mat4::from_translation(bench_pos) * Mat4::from_rotation_y(0.25), Vec4::ZERO);

    // ------------------------------------------------------------------ hardscape meshes
    let rock = tex_material(assets, &textures.join("rock_pitted_mossy"), "stones", 0.9, 4096);
    let rock = assets.add_material(MaterialDesc { rough: 1.0, base_factor: Vec4::new(0.55, 0.53, 0.5, 1.0), ..rock });
    let mut sv = Vec::new();
    let mut si = Vec::new();
    // Stepping stones from the patio to the bench along a quadratic Bezier.
    let (p0, p1, p2) = (Vec2::new(0.45, -0.6), Vec2::new(0.1, -5.0), Vec2::new(-2.9, -6.6));
    let n_stones = 8;
    for i in 0..n_stones {
        let t = i as f32 / (n_stones - 1) as f32;
        let c = p0 * (1.0 - t) * (1.0 - t) + p1 * 2.0 * t * (1.0 - t) + p2 * t * t;
        let c = c + Vec2::new(rng.range(-0.06, 0.06), rng.range(-0.06, 0.06));
        let rx = rng.range(0.24, 0.29);
        let rz = rng.range(0.19, 0.23);
        let tangent = (p1 - p0) * 2.0 * (1.0 - t) + (p2 - p1) * 2.0 * t;
        let rot = tangent.y.atan2(tangent.x) + PI * 0.5 + rng.range(-0.3, 0.3);
        add_stone(&mut sv, &mut si, &mut rng, c, rx, rz, rot);
        exclusions.push(Vec4::new(c.x, c.y, (rx + rz) * 0.5 * 0.92, 0.04));
    }
    let stone_part = assets.add_mesh(sv, si, rock);

    let brick = tex_material(assets, &textures.join("brick_wall_02"), "brick", 2.5, 4096);
    let brick = assets.add_material(brick);
    let mut wv = Vec::new();
    let mut wi = Vec::new();
    add_box(&mut wv, &mut wi, Vec3::new(7.55, -0.1, -15.0), Vec3::new(7.85, 2.0, 6.0));
    let wall_part = assets.add_mesh(wv, wi, brick);
    let coping_base = tex_material(assets, &textures.join("rock_pitted_mossy"), "coping", 1.5, 4096);
    let coping_mat = assets.add_material(MaterialDesc {
        name: "coping".into(),
        base_factor: Vec4::new(0.32, 0.3, 0.27, 1.0),
        rough: 0.8,
        ..coping_base
    });
    let mut cv = Vec::new();
    let mut ci = Vec::new();
    add_box(&mut cv, &mut ci, Vec3::new(7.5, 2.0, -15.0), Vec3::new(7.9, 2.07, 6.0));
    let coping_part = assets.add_mesh(cv, ci, coping_mat);

    // Hedges: leaf shells around a dark core.
    let hedge_core_mat = assets.add_material(MaterialDesc {
        name: "hedge core".into(),
        base_factor: Vec4::new(0.012, 0.022, 0.008, 1.0),
        rough: 0.9,
        translucency: 0.2,
        trans_tint: Vec3::new(1.0, 1.1, 0.5),
        ..Default::default()
    });
    let hedges = [
        HedgeSpec { mn: Vec3::new(-7.5, 0.0, -14.95), mx: Vec3::new(7.6, 1.9, -14.0), faces: [false, false, true, true, false] },
        HedgeSpec { mn: Vec3::new(-8.45, 0.0, -14.95), mx: Vec3::new(-7.5, 1.95, 5.95), faces: [true, false, true, true, false] },
    ];
    let mut leaves = Vec::new();
    let mut hv = Vec::new();
    let mut hi = Vec::new();
    for h in &hedges {
        gen_hedge(h, &mut rng, 3800.0, &mut leaves);
        let inset = Vec3::new(0.13, 0.0, 0.13);
        add_box(&mut hv, &mut hi, h.mn + inset, h.mx - inset - Vec3::Y * 0.1);
        // Occluder spheres along the hedge.
        let size = h.mx - h.mn;
        let along_x = size.x > size.z;
        let len = if along_x { size.x } else { size.z };
        let n = (len / 1.1).ceil() as usize;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let c = if along_x {
                Vec3::new(h.mn.x + size.x * t, 0.95, (h.mn.z + h.mx.z) * 0.5)
            } else {
                Vec3::new((h.mn.x + h.mx.x) * 0.5, 0.95, h.mn.z + size.z * t)
            };
            occluders.push((c.extend(0.78), 0.85));
        }
    }
    let core_part = assets.add_mesh(hv, hi, hedge_core_mat);
    log::info!("hedge leaves: {}", leaves.len());
    // Wall occluders.
    for i in 0..14 {
        let z = -14.5 + i as f32 * 1.5;
        occluders.push((Vec4::new(7.75, 1.0, z, 1.0), 0.6));
    }

    let hardscape = assets.add_prefab(
        "hardscape",
        vec![stone_part, wall_part, coping_part, core_part],
        Vec3::new(-9.0, -0.1, -15.0),
        Vec3::new(8.0, 2.1, 6.0),
        Vec3::ZERO,
        Vec3::ZERO,
    );
    placer.add(hardscape, Mat4::IDENTITY, Vec4::ZERO);

    let (house_parts, hmin, hmax, house_occ) = crate::house::build(assets, &textures);
    let house = assets.add_prefab("house", house_parts, hmin, hmax, Vec3::ZERO, Vec3::ZERO);
    placer.add(house, Mat4::IDENTITY, Vec4::ZERO);
    occluders.extend(house_occ);

    // ------------------------------------------------------------------ bed planting
    let trunks = [tree1_pos, tree2_pos];
    let in_bed = |p: Vec2, margin: f32| -> bool {
        p.x > GARDEN_X0 + 0.12
            && p.x < GARDEN_X1 - 0.1
            && p.y > GARDEN_Z0 + 0.15
            && p.y < GARDEN_Z1 - 0.3
            && lawn_sd(p) < -margin
            && trunks.iter().all(|t| (Vec2::new(t.x, t.z) - p).length() > 0.35)
    };
    let sample_bed = |rng: &mut Rng, margin: f32| -> Vec2 {
        loop {
            let p = Vec2::new(rng.range(GARDEN_X0, GARDEN_X1), rng.range(GARDEN_Z0, GARDEN_Z1));
            if in_bed(p, margin) {
                return p;
            }
        }
    };
    let mut planted: Vec<(Vec2, f32)> = Vec::new();
    let try_plant = |rng: &mut Rng, planted: &mut Vec<(Vec2, f32)>, margin: f32, r: f32| -> Option<Vec2> {
        for _ in 0..200 {
            let p = sample_bed(rng, margin);
            if planted.iter().all(|(q, qr)| (*q - p).length() > (r + qr) * 0.8) {
                planted.push((p, r));
                return Some(p);
            }
        }
        None
    };
    let plant = |placer: &mut Placer, rng: &mut Rng, prefab: usize, p: Vec2, scale: f32, wind: f32, flutter: f32| {
        let pf = &assets.prefabs[prefab];
        let h = (pf.bmax.y - pf.bmin.y) * scale;
        let m = Mat4::from_translation(Vec3::new(p.x, -0.01, p.y))
            * Mat4::from_rotation_y(rng.range(0.0, 2.0 * PI))
            * Mat4::from_scale(Vec3::splat(scale));
        placer.add(prefab, m, Vec4::new(wind, h, rng.f(), flutter));
    };
    // Ferns: shade lovers in the left and back borders.
    for _ in 0..22 {
        if let Some(p) = try_plant(&mut rng, &mut planted, 0.3, 0.45) {
            let f = ferns[rng.u32() as usize % ferns.len()];
            let s = rng.range(1.7, 2.4);
            plant(&mut placer, &mut rng, f, p, s, 1.0, 1.5);
        }
    }
    // Low shrubs along the wall border.
    for _ in 0..10 {
        let z = rng.range(-12.0, -0.6);
        let x = GARDEN_X1 - bed_right(z) * rng.range(0.35, 0.6);
        let p = Vec2::new(x, z);
        if planted.iter().all(|(q, qr)| (*q - p).length() > qr + 0.4) {
            planted.push((p, 0.4));
            let s = rng.range(2.2, 3.0);
            plant(&mut placer, &mut rng, shrub, p, s, 0.7, 1.0);
        }
    }
    // Periwinkle as ground cover filling the gaps.
    for _ in 0..140 {
        if let Some(p) = try_plant(&mut rng, &mut planted, 0.12, 0.2) {
            let v = periwinkles[rng.u32() as usize % periwinkles.len()];
            let s = rng.range(1.1, 1.6);
            plant(&mut placer, &mut rng, v, p, s, 0.6, 1.0);
        }
    }

    // ------------------------------------------------------------------ flatten
    let mut instances = Vec::new();
    let mut draws = Vec::new();
    for (prefab, list) in placer.per_prefab.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        draws.push(Draw { prefab, first_instance: instances.len() as u32, count: list.len() as u32 });
        instances.extend(list);
    }
    occluders.truncate(64);
    exclusions.truncate(64);
    log::info!("scene: {} instances, {} occluders, {} exclusions", instances.len(), occluders.len(), exclusions.len());
    Ok(Scene { instances, draws, leaves, occluders, exclusions })
}

