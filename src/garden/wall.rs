//! Garden walls (a box along a segment) with an optional coping on top.
use super::build::BuildContext;
use super::mesh::{Frame, add_box, material};
use super::spec::WallSpec;
use glam::{Vec2, Vec3};

pub fn build(ctx: &mut BuildContext, w: &WallSpec) {
    let (a, b) = (Vec2::from(w.from), Vec2::from(w.to));
    let len = (b - a).length();
    if len < 1e-3 {
        log::warn!("wall with zero length ignored");
        return;
    }
    let frame = Frame::new(Vec3::new(a.x, 0.0, a.y), b - a);
    let ht = w.thickness * 0.5;
    let mat = material(ctx.assets, &ctx.textures, "wall", &w.material);
    let (mut v, mut i) = (Vec::new(), Vec::new());
    add_box(&mut v, &mut i, Vec3::new(0.0, w.base_y, -ht), Vec3::new(len, w.height, ht));
    frame.apply(&mut v);
    ctx.add_static(mat, v, i);
    if let Some(c) = &w.coping {
        let mat = material(ctx.assets, &ctx.textures, "coping", &c.material);
        let (mut v, mut i) = (Vec::new(), Vec::new());
        let o = c.overhang;
        add_box(&mut v, &mut i, Vec3::new(0.0, w.height, -ht - o), Vec3::new(len, w.height + c.height, ht + o));
        frame.apply(&mut v);
        ctx.add_static(mat, v, i);
    }
    // Sky occluders: walls shade the beds next to them.
    let r = w.height * 0.5;
    let n = (len / 1.5).ceil() as usize;
    for k in 0..n {
        let t = (k as f32 + 0.5) / n as f32;
        let c = frame.point(Vec3::new(len * t, r, 0.0));
        ctx.occluders.push((c.extend(r), 0.6));
    }
}
