//! White picket fence (staket): posts, two rails and pointed pickets along a polyline.
use super::build::BuildContext;
use super::mesh::{Frame, add_box, material, vtx};
use super::spec::FenceSpec;
use crate::assets::Vertex;
use glam::{Vec2, Vec3};

/// Pointed picket: a pentagonal prism, `x` centred, front face at `z0`.
#[allow(clippy::too_many_arguments)]
fn picket(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, x: f32, w: f32, z0: f32, t: f32, y0: f32, y1: f32) {
    let hw = w * 0.5;
    let shoulder = y1 - hw * 0.9;
    let outline = [
        Vec2::new(x - hw, y0),
        Vec2::new(x + hw, y0),
        Vec2::new(x + hw, shoulder),
        Vec2::new(x, y1),
        Vec2::new(x - hw, shoulder),
    ];
    for (z, n) in [(z0, Vec3::NEG_Z), (z0 + t, Vec3::Z)] {
        let b = v.len() as u32;
        for p in outline {
            v.push(vtx(Vec3::new(p.x, p.y, z), n, Vec2::new(if n.z < 0.0 { -p.x } else { p.x }, -p.y)));
        }
        if n.z < 0.0 {
            idx.extend_from_slice(&[b, b + 4, b + 3, b, b + 3, b + 2, b, b + 2, b + 1]);
        } else {
            idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3, b, b + 3, b + 4]);
        }
    }
    for k in 0..5 {
        let (a, c) = (outline[k], outline[(k + 1) % 5]);
        let e = c - a;
        let n = Vec3::new(e.y, -e.x, 0.0).normalize();
        let b = v.len() as u32;
        let l = e.length();
        for (p, uv) in [(a, Vec2::new(0.0, 0.0)), (c, Vec2::new(l, 0.0)), (c, Vec2::new(l, t)), (a, Vec2::new(0.0, t))]
            .into_iter()
            .enumerate()
            .map(|(i, (p, uv))| (Vec3::new(p.x, p.y, if i < 2 { z0 } else { z0 + t }), uv))
        {
            v.push(vtx(p, n, uv));
        }
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
}

pub fn build(ctx: &mut BuildContext, f: &FenceSpec) {
    if f.points.len() < 2 {
        log::warn!("fence needs at least two points");
        return;
    }
    let tex = ctx.textures.clone();
    let mat = material(ctx.assets, &tex, "fence", &f.material);
    let in_gap = |d: f32, pad: f32| f.gaps.iter().any(|g| d > g[0] - pad && d < g[0] + g[1] + pad);
    let (h, pw) = (f.height, f.picket_width);
    let post = 0.09;
    let (rail_h, rail_t) = (0.075, 0.028);
    let t = 0.022;
    let mut dist = 0.0;
    for seg in f.points.windows(2) {
        let (a, b) = (Vec2::from(seg[0]), Vec2::from(seg[1]));
        let len = (b - a).length();
        if len < 1e-3 {
            continue;
        }
        let frame = Frame::new(Vec3::new(a.x, 0.0, a.y), b - a);
        let (mut v, mut i) = (Vec::new(), Vec::new());
        // Posts at regular spacing and at both ends of every gap.
        let mut posts: Vec<f32> = Vec::new();
        let n = (len / f.post_spacing).ceil().max(1.0) as usize;
        posts.extend((0..=n).map(|k| len * k as f32 / n as f32));
        for g in &f.gaps {
            for e in [g[0], g[0] + g[1]] {
                if e > dist && e < dist + len {
                    posts.push(e - dist);
                }
            }
        }
        posts.sort_by(f32::total_cmp);
        posts.dedup_by(|x, y| (*x - *y).abs() < 0.3);
        // Rails and posts sit behind the pickets, on the left of the from->to direction.
        let zr = t;
        for &x in &posts {
            if in_gap(dist + x, -0.05) {
                continue;
            }
            add_box(&mut v, &mut i, Vec3::new(x - post * 0.5, -0.1, zr + rail_t), Vec3::new(x + post * 0.5, h + 0.04, zr + rail_t + post));
            // Small pyramid-ish cap.
            add_box(&mut v, &mut i, Vec3::new(x - post * 0.6, h + 0.04, zr + rail_t - post * 0.1), Vec3::new(x + post * 0.6, h + 0.07, zr + rail_t + post * 1.1));
        }
        for w in posts.windows(2) {
            let (x0, x1) = (w[0], w[1]);
            if in_gap(dist + (x0 + x1) * 0.5, 0.0) {
                continue;
            }
            for y in [0.22, h - 0.28] {
                add_box(&mut v, &mut i, Vec3::new(x0, y, zr), Vec3::new(x1, y + rail_h, zr + rail_t));
            }
        }
        let count = (len / f.picket_spacing).floor() as usize;
        let start = (len - (count as f32 - 1.0) * f.picket_spacing) * 0.5;
        for k in 0..count {
            let x = start + k as f32 * f.picket_spacing;
            if in_gap(dist + x, pw * 0.5) {
                continue;
            }
            let top = h - 0.015 * ((k * 7919 % 13) as f32 / 13.0);
            picket(&mut v, &mut i, x, pw, 0.0, t, 0.06, top);
        }
        frame.apply(&mut v);
        ctx.add_static(mat, v, i);
        // Keep plants and grass off the fence line.
        let steps = (len / 0.6).ceil() as usize;
        for k in 0..=steps {
            let p = a + (b - a) * (k as f32 / steps as f32);
            ctx.obstacles.push((p, 0.15));
        }
        dist += len;
    }
}
