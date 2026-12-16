//! Geometry helpers for procedural objects.
use super::spec::MaterialSpec;
use crate::assets::{AssetStore, MaterialDesc, TexKind, Vertex};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use std::path::Path;

pub fn vtx(p: Vec3, n: Vec3, uv: Vec2) -> Vertex {
    Vertex { pos: p.into(), normal: n.into(), tangent: [1.0, 0.0, 0.0, 1.0], uv0: uv.into(), uv1: uv.into() }
}

/// Axis-aligned box with planar per-face UVs in metres.
pub fn add_box(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, mn: Vec3, mx: Vec3) {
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

/// Quad with corners o, o+eu, o+eu+ev, o+ev; UVs in metres (v runs against `ev`).
pub fn quad(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, o: Vec3, eu: Vec3, ev: Vec3, n: Vec3) {
    let (un, vn) = (eu.normalize(), ev.normalize());
    let base = v.len() as u32;
    for p in [o, o + eu, o + eu + ev, o + ev] {
        v.push(vtx(p, n, Vec2::new(p.dot(un), -p.dot(vn))));
    }
    // Wind counter-clockwise around `n` (front faces drive the shading normal).
    if eu.cross(ev).dot(n) >= 0.0 {
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    } else {
        idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
}

/// Rigid placement on the ground plane: local x runs along `dir`, local z to its left
/// (`(-dir.z, dir.x)`), y stays up.
#[derive(Clone, Copy)]
pub struct Frame {
    pub m: Mat4,
    pub rot: Mat3,
}
impl Frame {
    pub fn new(origin: Vec3, dir_xz: Vec2) -> Self {
        let d = dir_xz.normalize();
        let rot = Mat3::from_cols(Vec3::new(d.x, 0.0, d.y), Vec3::Y, Vec3::new(-d.y, 0.0, d.x));
        Frame { m: Mat4::from_translation(origin) * Mat4::from_mat3(rot), rot }
    }
    /// Yaw about +y (glam convention: local +x goes to (cos, 0, -sin)).
    pub fn yaw(origin: Vec3, yaw: f32) -> Self {
        let rot = Mat3::from_rotation_y(yaw);
        Frame { m: Mat4::from_translation(origin) * Mat4::from_mat3(rot), rot }
    }
    pub fn point(&self, p: Vec3) -> Vec3 {
        self.m.transform_point3(p)
    }
    pub fn vector(&self, v: Vec3) -> Vec3 {
        self.rot * v
    }
    pub fn apply(&self, verts: &mut [Vertex]) {
        for v in verts {
            v.pos = self.point(Vec3::from(v.pos)).into();
            v.normal = self.vector(Vec3::from(v.normal)).into();
            let t = Vec4::from(v.tangent);
            v.tangent = self.vector(t.truncate()).extend(t.w).into();
        }
    }
    /// World AABB of a local box.
    pub fn aabb(&self, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
        let mut a = Vec3::splat(f32::MAX);
        let mut b = Vec3::splat(f32::MIN);
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            );
            let w = self.point(c);
            a = a.min(w);
            b = b.max(w);
        }
        (a, b)
    }
}

/// Create a GPU material from a garden-file material.
pub fn material(assets: &mut AssetStore, textures: &Path, name: &str, m: &MaterialSpec) -> usize {
    let tint = Vec3::from(m.tint).extend(1.0);
    let desc = match &m.texture {
        Some(t) => {
            let dir = textures.join(t);
            MaterialDesc {
                name: name.to_string(),
                base_tex: Some(assets.texture(dir.join("diff.jpg"), TexKind::Srgb, None, 4096)),
                normal_tex: Some(assets.texture(dir.join("nor.png"), TexKind::Normal, None, 4096)),
                arm_tex: Some(assets.texture(dir.join("arm.jpg"), TexKind::Linear, None, 4096)),
                uv_scale: Vec2::splat(1.0 / m.scale_m),
                base_factor: tint,
                rough: m.roughness.unwrap_or(1.0),
                f0: m.f0,
                ..Default::default()
            }
        }
        None => MaterialDesc {
            name: name.to_string(),
            base_factor: tint,
            rough: m.roughness.unwrap_or(0.8),
            f0: m.f0,
            ..Default::default()
        },
    };
    assets.add_material(desc)
}

pub fn solid(assets: &mut AssetStore, name: &str, c: Vec3, rough: f32, f0: f32) -> usize {
    assets.add_material(MaterialDesc { name: name.into(), base_factor: c.extend(1.0), rough, f0, ..Default::default() })
}
