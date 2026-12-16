//! Clipped hedges: a dark core box wrapped in instanced leaves.
use super::build::BuildContext;
use super::mesh::{Frame, add_box};
use super::spec::{Face, HedgeSpec};
use super::{LeafGpu, Rng};
use glam::{Mat3, Quat, Vec2, Vec3, Vec4};

pub fn build(ctx: &mut BuildContext, h: &HedgeSpec) {
    let (a, b) = (Vec2::from(h.from), Vec2::from(h.to));
    let len = (b - a).length();
    if len < 1e-3 {
        log::warn!("hedge with zero length ignored");
        return;
    }
    let frame = Frame::new(Vec3::new(a.x, 0.0, a.y), b - a);
    let mn = Vec3::new(0.0, 0.0, -h.thickness * 0.5);
    let mx = Vec3::new(len, h.height, h.thickness * 0.5);
    // Local face order: +x end, -x start, +y top, +z front, -z back.
    let faces = [Face::End, Face::Start, Face::Top, Face::Front, Face::Back].map(|f| h.faces.contains(&f));
    let first = ctx.leaves.len();
    gen_leaves(mn, mx, faces, &mut ctx.rng, h.leaf_density, &mut ctx.leaves);
    for l in &mut ctx.leaves[first..] {
        let p = frame.point(Vec3::new(l.pos_len[0], l.pos_len[1], l.pos_len[2]));
        let q = Quat::from_mat3(&frame.rot) * Quat::from_array(l.rot);
        l.pos_len = [p.x, p.y, p.z, l.pos_len[3]];
        l.rot = q.normalize().into();
    }

    let (mut v, mut i) = (Vec::new(), Vec::new());
    let inset = Vec3::new(0.13, 0.0, 0.13);
    add_box(&mut v, &mut i, mn + inset, mx - inset - Vec3::Y * 0.1);
    frame.apply(&mut v);
    let core = ctx.hedge_core_material();
    ctx.add_static(core, v, i);

    // Soft sky occluders along the hedge.
    let n = (len / 1.1).ceil() as usize;
    let r = (h.height * 0.41).max(h.thickness * 0.8);
    for k in 0..n {
        let t = (k as f32 + 0.5) / n as f32;
        let c = frame.point(Vec3::new(len * t, h.height * 0.5, 0.0));
        ctx.occluders.push((c.extend(r), 0.85));
    }
}

fn gen_leaves(mn: Vec3, mx: Vec3, faces_on: [bool; 5], rng: &mut Rng, density: f32, out: &mut Vec<LeafGpu>) {
    let size = mx - mn;
    let round = 0.14;
    // (normal, area) per face.
    let faces = [
        (Vec3::X, size.y * size.z),
        (Vec3::NEG_X, size.y * size.z),
        (Vec3::Y, size.x * size.z),
        (Vec3::Z, size.x * size.y),
        (Vec3::NEG_Z, size.x * size.y),
    ];
    let inner_min = mn + Vec3::splat(round);
    let inner_max = mx - Vec3::splat(round);
    for (fi, (n, area)) in faces.iter().enumerate() {
        if !faces_on[fi] {
            continue;
        }
        let count = (area * density) as usize;
        for _ in 0..count {
            // Random point on the face.
            let mut p = mn + size * Vec3::new(rng.f(), rng.f(), rng.f());
            if n.x > 0.0 { p.x = mx.x; }
            if n.x < 0.0 { p.x = mn.x; }
            if n.y > 0.0 { p.y = mx.y; }
            if n.z > 0.0 { p.z = mx.z; }
            if n.z < 0.0 { p.z = mn.z; }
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
                extra: Vec4::new(ao, 0.3 + 0.7 * outer, 0.0, 0.0).into(),
            });
        }
    }
}
