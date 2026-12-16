//! Random planting: rejection-sample positions on a ground surface, keeping plants apart.
use super::build::BuildContext;
use super::ground_map::{shape_bounds, shape_sd};
use super::spec::ScatterSpec;
use anyhow::Result;
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::f32::consts::PI;

pub fn build(ctx: &mut BuildContext, s: &ScatterSpec) -> Result<()> {
    let mut prefabs = Vec::new();
    for a in &s.assets {
        prefabs.extend(ctx.model(a, s.variants)?);
    }
    if prefabs.is_empty() {
        return Ok(());
    }
    let (lo, hi) = match &s.within {
        Some(w) => shape_bounds(w),
        None => match ctx.ground.surface_bounds(s.surface) {
            Some(b) => b,
            None => {
                log::warn!("scatter: no {:?} in this garden", s.surface);
                return Ok(());
            }
        },
    };
    let ok = |ctx: &BuildContext, p: Vec2| {
        ctx.ground.surface_distance(p, s.surface) > s.margin
            && s.within.as_ref().is_none_or(|w| shape_sd(w, p) > 0.0)
            && ctx.obstacles.iter().all(|(o, r)| (*o - p).length() > *r)
            && ctx.planted.iter().all(|(q, qr)| (*q - p).length() > (s.radius + qr) * s.spacing)
    };
    let mut placed = 0;
    for _ in 0..s.count {
        for _ in 0..400 {
            let p = Vec2::new(ctx.rng.range(lo.x, hi.x), ctx.rng.range(lo.y, hi.y));
            if !ok(ctx, p) {
                continue;
            }
            ctx.planted.push((p, s.radius));
            let prefab = prefabs[ctx.rng.u32() as usize % prefabs.len()];
            let scale = ctx.rng.range(s.scale[0], s.scale[1]);
            let pf = &ctx.assets.prefabs[prefab];
            let height = (pf.bmax.y - pf.bmin.y) * scale;
            let m = Mat4::from_translation(Vec3::new(p.x, ctx.ground_y(p) - 0.01, p.y))
                * Mat4::from_rotation_y(ctx.rng.range(0.0, 2.0 * PI))
                * Mat4::from_scale(Vec3::splat(scale));
            let seed = ctx.rng.f();
            ctx.place(prefab, m, Vec4::new(s.wind, height, seed, s.flutter));
            placed += 1;
            break;
        }
    }
    if placed < s.count {
        log::info!("scatter {:?}: placed {placed} of {} (no more room)", s.assets, s.count);
    }
    Ok(())
}
