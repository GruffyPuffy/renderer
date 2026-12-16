//! Single glTF models (trees, furniture, ...).
use super::build::BuildContext;
use super::spec::ModelSpec;
use anyhow::Result;
use glam::{Mat4, Vec2, Vec3, Vec4};

pub fn build(ctx: &mut BuildContext, m: &ModelSpec) -> Result<()> {
    let prefab = ctx.model(&m.asset, false)?[0];
    let pos = Vec3::from(m.position);
    let xf = Mat4::from_translation(pos) * Mat4::from_rotation_y(m.yaw_deg.to_radians()) * Mat4::from_scale(Vec3::splat(m.scale));
    let pf = &ctx.assets.prefabs[prefab];
    let height = (pf.bmax.y - pf.bmin.y) * m.scale;
    let (fmin, fmax) = (xf.transform_point3(pf.fmin), xf.transform_point3(pf.fmax));
    let seed = ctx.rng.f();
    ctx.place(prefab, xf, Vec4::new(m.wind, height, seed, m.flutter));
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
