//! Single glTF models (trees, furniture, ...).
use super::build::BuildContext;
use super::spec::ModelSpec;
use anyhow::Result;
use glam::{Mat4, Vec2, Vec3, Vec4};

pub fn build(ctx: &mut BuildContext, m: &ModelSpec) -> Result<()> {
    let pick = |v: Vec<usize>| -> Result<usize> {
        let i = m.variant.unwrap_or(0);
        v.get(i).copied().ok_or_else(|| anyhow::anyhow!("model '{}' has {} variants, asked for #{i}", m.asset, v.len()))
    };
    let chain = match m.lod_distance {
        Some(d) if d <= 0.0 => Some(pick(ctx.model_lods(
            &m.asset,
            -1.0,
            &[(0.5, 0.025, f32::INFINITY)],
        )?)?),
        Some(d) => Some(pick(ctx.model_lods(
            &m.asset,
            d,
            &[(0.15, 0.03, d * 2.5), (0.04, 0.1, f32::INFINITY)],
        )?)?),
        None => None,
    };
    let prefab = match chain {
        Some(c) => ctx.chain_prefab(c),
        None => pick(ctx.model(&m.asset, m.variant.is_some())?)?,
    };
    let mut pos = Vec3::from(m.position);
    pos.y += ctx.ground_y(Vec2::new(pos.x, pos.z));
    let xf = Mat4::from_translation(pos) * Mat4::from_rotation_y(m.yaw_deg.to_radians()) * Mat4::from_scale(Vec3::splat(m.scale));
    let pf = &ctx.assets.prefabs[prefab];
    let height = (pf.bmax.y - pf.bmin.y) * m.scale;
    let (fmin, fmax) = (xf.transform_point3(pf.fmin), xf.transform_point3(pf.fmax));
    let seed = ctx.rng.f();
    match chain {
        Some(c) => ctx.place_lod(c, xf, Vec4::new(m.wind, height, seed, m.flutter)),
        None => ctx.place(prefab, xf, Vec4::new(m.wind, height, seed, m.flutter)),
    }
    if m.canopy_occluder {
        // One sphere centred on the foliage, one lower for the skirt.
        let (fmin, fmax) = (fmin.min(fmax), fmin.max(fmax));
        let c = (fmin + fmax) * 0.5;
        let ext = fmax - fmin;
        let r = 0.5 * ext.x.max(ext.z) * 0.85;
        ctx.occluders.push((Vec4::new(c.x, c.y + ext.y * 0.1, c.z, r), 0.75));
        ctx.occluders.push((Vec4::new(c.x, fmin.y + r * 0.6, c.z, r * 0.7), 0.5));
    }
    if m.plant_clearance > 0.0 {
        ctx.obstacles.push((Vec2::new(pos.x, pos.z), m.plant_clearance));
    }
    if let Some([r, soft]) = m.grass_clearance {
        ctx.exclusions.push(Vec4::new(pos.x, pos.z, r, soft));
    }
    Ok(())
}
