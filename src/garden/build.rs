//! Turns a [`GardenSpec`] into a [`Scene`]: every object kind writes into a shared
//! [`BuildContext`] (instances, static geometry, leaves, occluders, grass exclusions...).
use super::ground_map::GroundMap;
use super::spec::{GardenSpec, Object, Surface};
use super::{Draw, GrassSetup, GroundTextures, InstanceGpu, LeafGpu, MirrorPlane, Rng, Scene};
use crate::assets::{AssetStore, MaterialDesc, Vertex};
use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const MAX_OCCLUDERS: usize = 64;
pub const MAX_EXCLUSIONS: usize = 64;

pub struct BuildContext<'a> {
    pub assets: &'a mut AssetStore,
    pub models: PathBuf,
    pub textures: PathBuf,
    pub rng: Rng,
    pub ground: GroundMap,
    pub leaves: Vec<LeafGpu>,
    pub occluders: Vec<(Vec4, f32)>,
    pub exclusions: Vec<Vec4>,
    /// Points scattered plants keep away from: (xz, radius).
    pub obstacles: Vec<(Vec2, f32)>,
    /// Plants placed so far: (xz, radius).
    pub planted: Vec<(Vec2, f32)>,
    pub mirror: Option<MirrorPlane>,
    instances: Vec<Vec<InstanceGpu>>,
    /// World-space procedural geometry, merged per material into one prefab.
    statics: Vec<(usize, Vec<Vertex>, Vec<u32>)>,
    model_cache: HashMap<(String, bool), Vec<usize>>,
    hedge_core: Option<usize>,
}

impl<'a> BuildContext<'a> {
    /// Load (once) a glTF model; with `variants`, each root node becomes its own prefab.
    pub fn model(&mut self, asset: &str, variants: bool) -> Result<Vec<usize>> {
        let key = (asset.to_string(), variants);
        if let Some(v) = self.model_cache.get(&key) {
            return Ok(v.clone());
        }
        let path = self.models.join(asset).join(format!("{asset}.gltf"));
        anyhow::ensure!(path.exists(), "model '{asset}' not found at {} (run: python3 tools/fetch_assets.py)", path.display());
        let v = self.assets.load_gltf(&path, variants)?;
        self.model_cache.insert(key, v.clone());
        Ok(v)
    }

    pub fn place(&mut self, prefab: usize, m: Mat4, params: Vec4) {
        if self.instances.len() <= prefab {
            self.instances.resize_with(prefab + 1, Vec::new);
        }
        self.instances[prefab].push(InstanceGpu { model: m.to_cols_array_2d(), params: params.into() });
    }

    /// Add world-space geometry. Tangents are generated later.
    pub fn add_static(&mut self, material: usize, v: Vec<Vertex>, i: Vec<u32>) {
        if i.is_empty() {
            return;
        }
        match self.statics.iter_mut().find(|s| s.0 == material) {
            Some(s) => {
                let base = s.1.len() as u32;
                s.1.extend(v);
                s.2.extend(i.into_iter().map(|x| x + base));
            }
            None => self.statics.push((material, v, i)),
        }
    }

    pub fn hedge_core_material(&mut self) -> usize {
        *self.hedge_core.get_or_insert_with(|| {
            self.assets.add_material(MaterialDesc {
                name: "hedge core".into(),
                base_factor: Vec4::new(0.012, 0.022, 0.008, 1.0),
                rough: 0.9,
                translucency: 0.2,
                trans_tint: Vec3::new(1.0, 1.1, 0.5),
                ..Default::default()
            })
        })
    }
}

fn texture_dir(textures: &Path, id: &str) -> Result<PathBuf> {
    let d = textures.join(id);
    anyhow::ensure!(d.join("diff.jpg").exists(), "texture '{id}' not found in {} (run: python3 tools/fetch_assets.py)", d.display());
    Ok(d)
}

pub fn build_scene(spec: &GardenSpec, assets: &mut AssetStore, root: &Path) -> Result<Scene> {
    let textures = root.join("assets/textures");
    let hdri = root.join("assets/hdri").join(format!("{}.hdr", spec.environment.hdri));
    anyhow::ensure!(hdri.exists(), "HDRI '{}' not found at {} (run: python3 tools/fetch_assets.py)", spec.environment.hdri, hdri.display());
    let ground = GroundMap::build(&spec.ground.areas, spec.ground.resolution_m).context("ground areas")?;
    log::info!("ground map {}x{} @ {} m", ground.w, ground.h, ground.texel);

    // Validate texture references up front so a typo gives a clear error.
    let gm = &spec.ground.materials;
    let ground_tex = GroundTextures {
        lawn: (texture_dir(&textures, &gm.lawn.texture)?, gm.lawn.scale_m),
        soil: (texture_dir(&textures, &gm.soil.texture)?, gm.soil.scale_m),
        paving: (texture_dir(&textures, &gm.paving.texture)?, gm.paving.scale_m),
    };

    let mut ctx = BuildContext {
        assets,
        models: root.join("assets/models"),
        textures: textures.clone(),
        rng: Rng::new(spec.seed),
        ground,
        leaves: Vec::new(),
        occluders: Vec::new(),
        exclusions: Vec::new(),
        obstacles: Vec::new(),
        planted: Vec::new(),
        mirror: None,
        instances: Vec::new(),
        statics: Vec::new(),
        model_cache: HashMap::new(),
        hedge_core: None,
    };

    // Models first so trunks are known before planting; scatter last, in file order.
    let mut order: Vec<&Object> = spec.objects.iter().filter(|o| !matches!(o, Object::Scatter(_))).collect();
    order.extend(spec.objects.iter().filter(|o| matches!(o, Object::Scatter(_))));
    for (n, obj) in order.into_iter().enumerate() {
        let what = match obj {
            Object::Model(m) => format!("model '{}'", m.asset),
            Object::Hedge(_) => "hedge".into(),
            Object::Wall(_) => "wall".into(),
            Object::SteppingStones(_) => "stepping_stones".into(),
            Object::House(_) => "house".into(),
            Object::Cottage(_) => "cottage".into(),
            Object::Tree(t) => format!("tree '{:?}'", t.species).to_lowercase(),
            Object::Fence(_) => "fence".into(),
            Object::Scatter(s) => format!("scatter {:?}", s.assets),
        };
        let r: Result<()> = match obj {
            Object::Model(m) => super::model::build(&mut ctx, m),
            Object::Hedge(h) => Ok(super::hedge::build(&mut ctx, h)),
            Object::Wall(w) => Ok(super::wall::build(&mut ctx, w)),
            Object::SteppingStones(s) => Ok(super::stones::build(&mut ctx, s)),
            Object::House(h) => Ok(super::house::build(&mut ctx, h)),
            Object::Cottage(c) => Ok(super::cottage::build(&mut ctx, c)),
            Object::Tree(t) => super::tree::build(&mut ctx, t),
            Object::Fence(f) => Ok(super::fence::build(&mut ctx, f)),
            Object::Scatter(s) => super::scatter::build(&mut ctx, s),
        };
        r.with_context(|| format!("object #{n} ({what})"))?;
    }

    // ------------------------------------------------------------------ static geometry
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    let statics = std::mem::take(&mut ctx.statics);
    if !statics.is_empty() {
        let mut parts = Vec::new();
        let (mut slo, mut shi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for (mat, v, i) in statics {
            for p in &v {
                slo = slo.min(Vec3::from(p.pos));
                shi = shi.max(Vec3::from(p.pos));
            }
            parts.push(ctx.assets.add_mesh(v, i, mat));
        }
        let prefab = ctx.assets.add_prefab("static", parts, slo, shi, Vec3::ZERO, Vec3::ZERO);
        ctx.place(prefab, Mat4::IDENTITY, Vec4::ZERO);
    }

    // ------------------------------------------------------------------ flatten instances
    let mut instances = Vec::new();
    let mut draws = Vec::new();
    for (prefab, list) in std::mem::take(&mut ctx.instances).into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let pf = &ctx.assets.prefabs[prefab];
        for inst in &list {
            let m = Mat4::from_cols_array_2d(&inst.model);
            for k in 0..8 {
                let c = Vec3::new(
                    if k & 1 == 0 { pf.bmin.x } else { pf.bmax.x },
                    if k & 2 == 0 { pf.bmin.y } else { pf.bmax.y },
                    if k & 4 == 0 { pf.bmin.z } else { pf.bmax.z },
                );
                let w = m.transform_point3(c);
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        draws.push(Draw { prefab, first_instance: instances.len() as u32, count: list.len() as u32 });
        instances.extend(list);
    }
    for l in &ctx.leaves {
        let p = Vec3::new(l.pos_len[0], l.pos_len[1], l.pos_len[2]);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let (glo, ghi) = (ctx.ground.origin, ctx.ground.origin + Vec2::new(ctx.ground.w as f32, ctx.ground.h as f32) * ctx.ground.texel);
    lo = lo.min(Vec3::new(glo.x, 0.0, glo.y));
    hi = hi.max(Vec3::new(ghi.x, 0.0, ghi.y));

    if ctx.occluders.len() > MAX_OCCLUDERS {
        log::warn!("{} sky occluders, keeping the first {MAX_OCCLUDERS}", ctx.occluders.len());
        ctx.occluders.truncate(MAX_OCCLUDERS);
    }
    if ctx.exclusions.len() > MAX_EXCLUSIONS {
        log::warn!("{} grass exclusions, keeping the first {MAX_EXCLUSIONS}", ctx.exclusions.len());
        ctx.exclusions.truncate(MAX_EXCLUSIONS);
    }

    // Grass grid covers the lawn.
    let (gorigin, gsize) = match ctx.ground.surface_bounds(Surface::Lawn) {
        Some((a, b)) => (a, b - a),
        None => (Vec2::ZERO, Vec2::ZERO),
    };
    let g = &spec.grass;
    let grass = GrassSetup {
        origin: gorigin,
        size: gsize,
        cell: g.cell_m.max(0.003),
        height: g.height_m,
        lod_distance: g.lod_distance,
    };
    log::info!(
        "garden '{}': {} instances, {} hedge leaves, {} occluders, {} exclusions, lawn {:.1}x{:.1} m",
        spec.name,
        instances.len(),
        ctx.leaves.len(),
        ctx.occluders.len(),
        ctx.exclusions.len(),
        gsize.x,
        gsize.y
    );
    Ok(Scene {
        instances,
        draws,
        leaves: ctx.leaves,
        occluders: ctx.occluders,
        exclusions: ctx.exclusions,
        mirror: ctx.mirror,
        ground_map: ctx.ground,
        ground: ground_tex,
        grass,
        bounds: (lo, hi),
    })
}
