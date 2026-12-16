//! Forests: many trees from a species mix, planted with a minimum spacing inside a region.
//! A few variants per species are grown (or loaded) once and instanced, with simplified
//! copies for distant chunks.
use super::build::BuildContext;
use super::ground_map::{shape_bounds, shape_sd};
use super::spec::{ForestSpec, TreeSpec};
use super::tree;
use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3, Vec4};

/// One plantable variant: LOD chains placed together with their flutter, height and trunk
/// radius (unscaled).
struct Variant {
    chains: Vec<(usize, f32)>,
    height: f32,
    trunk_r: f32,
}

/// Simplification levels for photoscanned trees: (foliage kept, cluster cell, max distance).
const MODEL_LODS: [(f32, f32, f32); 2] = [(0.04, 0.07, 30.0), (0.012, 0.16, f32::INFINITY)];

pub fn build(ctx: &mut BuildContext, f: &ForestSpec) -> Result<()> {
    let mut kinds: Vec<(f32, f32, [f32; 2], Vec<Variant>)> = Vec::new();
    for (k, t) in f.trees.iter().enumerate() {
        let mut vars = Vec::new();
        match (&t.asset, t.species) {
            (Some(asset), None) => {
                // Full detail is never drawn in a forest; the source geometry is freed later.
                for chain in ctx.model_lods(asset, -1.0, &MODEL_LODS)?
                    .into_iter()
                    .take(f.variants.max(1) as usize)
                {
                    let pf = &ctx.assets.prefabs[ctx.chain_prefab(chain)];
                    vars.push(Variant { chains: vec![(chain, 1.0)], height: pf.bmax.y - pf.bmin.y.max(0.0), trunk_r: 0.3 });
                }
            }
            (None, Some(species)) => {
                for v in 0..f.variants.max(1) {
                    let spec = TreeSpec {
                        species,
                        position: [0.0; 3],
                        yaw_deg: 0.0,
                        scale: 1.0,
                        seed: None,
                        bark: t.bark.clone(),
                        leaves: t.leaves.clone(),
                        fruit: 0,
                        wind: t.wind,
                        flutter: 1.0,
                        canopy_occluder: false,
                    };
                    let seed = (f.seed as u64) * 1000 + k as u64 * 100 + v as u64 + 1;
                    let near = tree::grow(ctx, &spec, seed, f.detail).with_context(|| format!("{species:?} variant {v}"))?;
                    let far = tree::grow(ctx, &spec, seed, f.detail * 0.3)?;
                    // Wood and leaves share instances, so both prefabs go into each level.
                    let wood = ctx.lod_chain(vec![(near.wood, 50.0), (far.wood, f32::INFINITY)]);
                    let leaves = ctx.lod_chain(vec![(near.leaves, 50.0), (far.leaves, f32::INFINITY)]);
                    vars.push(Variant { chains: vec![(wood, 0.0), (leaves, 1.0)], height: near.height, trunk_r: near.trunk_r });
                }
            }
            _ => anyhow::bail!("forest tree needs exactly one of \"species\" or \"asset\""),
        }
        kinds.push((t.weight.max(0.0), t.wind, t.scale, vars));
    }
    let total: f32 = kinds.iter().map(|k| k.0).sum();
    anyhow::ensure!(total > 0.0, "forest has no trees");

    let (lo, hi) = shape_bounds(&f.within);
    let mut trunks: Vec<Vec2> = Vec::new();
    let mut placed = 0;
    for _ in 0..f.count {
        for _ in 0..200 {
            let p = Vec2::new(ctx.rng.range(lo.x, hi.x), ctx.rng.range(lo.y, hi.y));
            let in_garden = ctx.terrain.as_ref().is_some_and(|t| t.outside(p) < 0.5);
            if shape_sd(&f.within, p) <= 0.0
                || in_garden
                || f.exclude.iter().any(|e| shape_sd(e, p) > -0.5)
                || ctx.kept_out(p, 1.5)
                || ctx.obstacles.iter().any(|(o, r)| (*o - p).length() < r + 1.0)
                || trunks.iter().any(|q| (*q - p).length_squared() < f.spacing * f.spacing)
            {
                continue;
            }
            // Pick a species by weight, then a variant.
            let mut x = ctx.rng.f() * total;
            let kind = kinds.iter().find(|k| {
                x -= k.0;
                x <= 0.0
            });
            let (_, wind, scale, vars) = kind.unwrap_or(&kinds[0]);
            let v = &vars[ctx.rng.u32() as usize % vars.len()];
            let s = ctx.rng.range(scale[0], scale[1]);
            let y = ctx.ground_y(p) - 0.08;
            let m = Mat4::from_translation(Vec3::new(p.x, y, p.y)) * Mat4::from_rotation_y(ctx.rng.range(0.0, std::f32::consts::TAU)) * Mat4::from_scale(Vec3::splat(s));
            let seed = ctx.rng.f();
            for &(chain, flutter) in &v.chains {
                ctx.place_lod(chain, m, Vec4::new(*wind, v.height * s, seed, flutter));
            }
            ctx.obstacles.push((p, v.trunk_r * s + 0.4));
            trunks.push(p);
            placed += 1;
            break;
        }
    }
    log::info!("forest: {placed} of {} trees", f.count);
    Ok(())
}
