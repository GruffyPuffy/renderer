//! Irregular flat stepping stones laid along a Bezier path.
use super::build::BuildContext;
use super::mesh::{material, vtx};
use super::spec::StonesSpec;
use super::Rng;
use crate::assets::Vertex;
use glam::{Vec2, Vec3, Vec4};
use std::f32::consts::PI;

fn bezier(pts: &[Vec2], t: f32) -> Vec2 {
    let mut p = pts.to_vec();
    while p.len() > 1 {
        p = p.windows(2).map(|w| w[0].lerp(w[1], t)).collect();
    }
    p[0]
}

pub fn build(ctx: &mut BuildContext, s: &StonesSpec) {
    if s.path.len() < 2 || s.count == 0 {
        log::warn!("stepping stones need at least two path points");
        return;
    }
    let pts: Vec<Vec2> = s.path.iter().map(|p| Vec2::from(*p)).collect();
    let mat = material(ctx.assets, &ctx.textures, "stones", &s.material);
    let (mut v, mut i) = (Vec::new(), Vec::new());
    for k in 0..s.count {
        let t = if s.count == 1 { 0.5 } else { k as f32 / (s.count - 1) as f32 };
        let rng = &mut ctx.rng;
        let c = bezier(&pts, t) + Vec2::new(rng.range(-s.jitter, s.jitter), rng.range(-s.jitter, s.jitter));
        let rx = rng.range(s.radius_x[0], s.radius_x[1]);
        let rz = rng.range(s.radius_z[0], s.radius_z[1]);
        let tangent = bezier(&pts, (t + 0.01).min(1.0)) - bezier(&pts, (t - 0.01).max(0.0));
        let rot = tangent.y.atan2(tangent.x) + PI * 0.5 + rng.range(-0.3, 0.3);
        add_stone(&mut v, &mut i, rng, c, rx, rz, rot);
        ctx.exclusions.push(Vec4::new(c.x, c.y, (rx + rz) * 0.5 * 0.92, 0.04));
    }
    ctx.add_static(mat, v, i);
}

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
