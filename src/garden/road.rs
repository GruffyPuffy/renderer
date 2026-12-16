//! Gravel roads (grusväg): a ribbon along a smoothed polyline that follows the terrain, with
//! an optional grass strip down the middle.
use super::build::BuildContext;
use super::mesh::{material, vtx};
use super::spec::{RoadSpec, Shape};
use glam::{Vec2, Vec3};

/// Catmull-Rom resampling of the centre line every ~`step` metres.
fn smooth(pts: &[Vec2], step: f32) -> Vec<Vec2> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let mut out = Vec::new();
    for k in 0..pts.len() - 1 {
        let p0 = pts[k.saturating_sub(1)];
        let (p1, p2) = (pts[k], pts[k + 1]);
        let p3 = pts[(k + 2).min(pts.len() - 1)];
        let n = ((p2 - p1).length() / step).ceil().max(1.0) as usize;
        for i in 0..n {
            let t = i as f32 / n as f32;
            let (t2, t3) = (t * t, t * t * t);
            out.push(0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3));
        }
    }
    out.push(*pts.last().unwrap());
    out
}

pub fn build(ctx: &mut BuildContext, r: &RoadSpec) {
    let line = smooth(&r.points.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>(), 1.0);
    if line.len() < 2 {
        return;
    }
    let tex = ctx.textures.clone();
    let mat = material(ctx.assets, &tex, "road", &r.material);
    // Across the road: shoulders dip into the verge, the middle is crowned.
    let hw = r.width * 0.5;
    let across: [(f32, f32); 7] = [(-hw - 0.35, -0.03), (-hw, 0.035), (-hw * 0.5, 0.05), (0.0, 0.055), (hw * 0.5, 0.05), (hw, 0.035), (hw + 0.35, -0.03)];
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    let mut s = 0.0;
    for (k, &p) in line.iter().enumerate() {
        let a = line[k.saturating_sub(1)];
        let b = line[(k + 1).min(line.len() - 1)];
        let d = (b - a).normalize_or(Vec2::X);
        let side = Vec2::new(-d.y, d.x);
        if k > 0 {
            s += (p - line[k - 1]).length();
        }
        for &(o, lift) in &across {
            let q = p + side * o;
            let y = ctx.ground_y(q) + lift;
            v.push(vtx(Vec3::new(q.x, y, q.y), Vec3::Y, Vec2::new(o, s)));
        }
    }
    let w = across.len() as u32;
    for k in 0..line.len() as u32 - 1 {
        for i in 0..w - 1 {
            let a = k * w + i;
            let b = a + w;
            // Ribbon runs along +s with +o to the left: keep the faces upward.
            idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    // Normals from the surface.
    let mut nrm = vec![Vec3::ZERO; v.len()];
    for t in idx.chunks_exact(3) {
        let (p0, p1, p2) = (Vec3::from(v[t[0] as usize].pos), Vec3::from(v[t[1] as usize].pos), Vec3::from(v[t[2] as usize].pos));
        let n = (p1 - p0).cross(p2 - p0);
        for &i in t {
            nrm[i as usize] += n;
        }
    }
    let flip = nrm.iter().map(|n| n.y).sum::<f32>() < 0.0;
    if flip {
        for t in idx.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }
    for (x, n) in v.iter_mut().zip(nrm) {
        let n = if flip { -n } else { n };
        x.normal = n.normalize_or(Vec3::Y).into();
    }
    ctx.add_static(mat, v, idx);

    // Keep meadow and trees off the road; the grass strip stays.
    for seg in line.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let d = (b - a).normalize_or(Vec2::X) * (hw + 0.2);
        let n = Vec2::new(-d.y, d.x);
        let inner = if r.centre_grass > 0.0 { r.width * r.centre_grass * 0.5 } else { 0.0 };
        if inner > 0.0 {
            let m = Vec2::new(-d.y, d.x).normalize() * inner;
            for (o0, o1) in [(n, m), (-m, -n)] {
                let poly = vec![(a + o1).into(), (b + o1).into(), (b + o0).into(), (a + o0).into()];
                ctx.keepout.push((Shape::Polygon(poly), 0.05));
            }
        } else {
            let poly = vec![(a - n).into(), (b - n).into(), (b + n).into(), (a + n).into()];
            ctx.keepout.push((Shape::Polygon(poly), 0.05));
        }

    }
    ctx.road_strips.push((line, r.width * r.centre_grass));
}
