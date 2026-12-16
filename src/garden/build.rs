//! Turns a [`GardenSpec`] into a [`Scene`]: every object kind writes into a shared
//! [`BuildContext`] (instances, static geometry, leaves, occluders, grass exclusions...).
use super::ground_map::GroundMap;
use super::ground_map::shape_sd;
use super::spec::{GardenSpec, Object, Shape, Surface};
use super::terrain::Terrain;
use super::{Draw, GrassSetup, GroundTextures, InstanceGpu, LeafGpu, MirrorPlane, Rng, Scene};
use crate::assets::{AssetStore, MaterialDesc, Vertex};
use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3, Vec3Swizzles, Vec4};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const MAX_OCCLUDERS: usize = 64;
pub const MAX_EXCLUSIONS: usize = 64;

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash12(p: Vec2) -> f32 {
    let mut q = Vec3::new(p.x, p.y, p.x) * 0.1031;
    q = q.fract();
    q += (q.yzx() + 33.33).dot(q);
    ((q.x + q.y) * q.z).fract()
}

fn value_noise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p.fract();
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + Vec2::X);
    let c = hash12(i + Vec2::Y);
    let d = hash12(i + Vec2::ONE);
    let x0 = a + (b - a) * u.x;
    let x1 = c + (d - c) * u.x;
    x0 + (x1 - x0) * u.y
}

fn fbm(mut p: Vec2) -> f32 {
    let (mut sum, mut amp) = (0.0, 0.5);
    for _ in 0..4 {
        sum += amp * value_noise(p);
        p = p * 2.03 + Vec2::new(17.1, 9.7);
        amp *= 0.5;
    }
    sum / 0.9375
}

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
    /// Countryside outside the garden (None: flat ground everywhere).
    pub terrain: Option<Terrain>,
    pub relief: Option<[f32; 2]>,
    /// Areas outside the garden that meadow and forest keep clear of: (shape, margin).
    pub keepout: Vec<(Shape, f32)>,
    /// LOD chains: (prefab, maximum camera distance) from the most detailed.
    chains: Vec<Vec<(usize, f32)>>,
    chain_of: HashMap<usize, usize>,
    lod_cache: HashMap<(usize, u32, u32), usize>,
    /// Road centre lines with the width of their grass strip.
    pub road_strips: Vec<(Vec<Vec2>, f32)>,
    /// Instances per LOD chain.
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
        let chain = match self.chain_of.get(&prefab) {
            Some(&c) => c,
            None => {
                let c = self.lod_chain(vec![(prefab, f32::INFINITY)]);
                self.chain_of.insert(prefab, c);
                c
            }
        };
        self.place_lod(chain, m, params);
    }

    /// Register prefabs that share instances, each drawn up to its camera distance.
    pub fn lod_chain(&mut self, lods: Vec<(usize, f32)>) -> usize {
        self.chains.push(lods);
        self.instances.push(Vec::new());
        self.chains.len() - 1
    }

    pub fn place_lod(&mut self, chain: usize, m: Mat4, params: Vec4) {
        self.instances[chain].push(InstanceGpu { model: m.to_cols_array_2d(), params: params.into() });
    }

    /// Ground height: 0 in the garden, the terrain surface outside.
    pub fn ground_y(&self, p: Vec2) -> f32 {
        if let Some(t) = &self.terrain {
            return t.height(p);
        }
        let Some([amp, wavelength]) = self.relief else {
            return 0.0;
        };
        let sd = self.ground.sample(p);
        let inside = smoothstep(-0.04, 0.06, sd[0].max(sd[1]).max(sd[2]));
        let paving = smoothstep(-0.03, 0.08, sd[1]);
        let q = p / wavelength.max(0.5);
        let broad = fbm(q * 0.42) - 0.5;
        let long = 0.55 * (q.x * 1.7 + q.y * 0.45).sin() * (0.65 + 0.35 * value_noise(q * 0.8));
        amp * (broad * 0.7 + long) * inside * (1.0 - paving)
    }

    /// Inside a keep-out area (roads, buildings...)?
    pub fn kept_out(&self, p: Vec2, extra: f32) -> bool {
        self.keepout.iter().any(|(s, m)| shape_sd(s, p) > -(m + extra))
    }

    /// A glTF model with automatic LODs for distant copies (see `lod.rs`):
    /// `levels` = (foliage kept, cluster cell m, max distance) after the full model.
    pub fn model_lods(&mut self, asset: &str, full_until: f32, levels: &[(f32, f32, f32)]) -> Result<Vec<usize>> {
        let prefabs = self.model(asset, true)?;
        let mut chains = Vec::new();
        for pf in prefabs {
            let mut lods = vec![(pf, full_until)];
            for &(keep, cell, dist) in levels {
                let key = (pf, keep.to_bits(), cell.to_bits());
                let lod = match self.lod_cache.get(&key) {
                    Some(&l) => l,
                    None => {
                        let l = super::lod::simplify(self.assets, pf, keep, cell);
                        self.lod_cache.insert(key, l);
                        l
                    }
                };
                lods.push((lod, dist));
            }
            chains.push(self.lod_chain(lods));
        }
        Ok(chains)
    }

    pub fn chain_prefab(&self, chain: usize) -> usize {
        self.chains[chain][0].0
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
        terrain: None,
        relief: spec.ground.relief,
        keepout: Vec::new(),
        chains: Vec::new(),
        chain_of: HashMap::new(),
        lod_cache: HashMap::new(),
        road_strips: Vec::new(),
        instances: Vec::new(),
        statics: Vec::new(),
        model_cache: HashMap::new(),
        hedge_core: None,
    };

    // Terrain first (everything outside stands on it), then buildings, roads and single
    // plants so trunks and keep-out areas are known; forests, meadows and scatter last.
    let rank = |o: &Object| match o {
        Object::Terrain(_) => 0,
        Object::Forest(_) => 2,
        Object::Meadow(_) => 3,
        Object::Scatter(_) => 4,
        _ => 1,
    };
    let mut order: Vec<&Object> = spec.objects.iter().collect();
    order.sort_by_key(|o| rank(o));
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
            Object::Terrain(_) => "terrain".into(),
            Object::Road(_) => "road".into(),
            Object::Forest(_) => "forest".into(),
            Object::Meadow(_) => "meadow".into(),
            Object::Flagpole(_) => "flagpole".into(),
            Object::Woodpile(_) => "woodpile".into(),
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
            Object::Terrain(t) => super::terrain::build(&mut ctx, t),
            Object::Road(r) => Ok(super::road::build(&mut ctx, r)),
            Object::Forest(f) => super::forest::build(&mut ctx, f),
            Object::Meadow(m) => super::meadow::build(&mut ctx, m),
            Object::Flagpole(_) => { log::warn!("flagpole: not implemented yet"); Ok(()) }
            Object::Woodpile(_) => { log::warn!("woodpile: not implemented yet"); Ok(()) }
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
    // Instances are grouped per LOD chain into spatial chunks; each chunk is culled and
    // given a LOD as a whole.
    const CHUNK: f32 = 24.0;
    let mut instances = Vec::new();
    let mut draws = Vec::new();
    let chains = std::mem::take(&mut ctx.chains);
    for (chain, mut list) in std::mem::take(&mut ctx.instances).into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        let pf = &ctx.assets.prefabs[chains[chain][0].0];
        let cell = |i: &InstanceGpu| ((i.model[3][0] / CHUNK).floor() as i32, (i.model[3][2] / CHUNK).floor() as i32);
        list.sort_by_key(cell);
        let mut k = 0;
        while k < list.len() {
            let c = cell(&list[k]);
            let first = k;
            let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            while k < list.len() && cell(&list[k]) == c {
                let m = Mat4::from_cols_array_2d(&list[k].model);
                for j in 0..8 {
                    let p = Vec3::new(
                        if j & 1 == 0 { pf.bmin.x } else { pf.bmax.x },
                        if j & 2 == 0 { pf.bmin.y } else { pf.bmax.y },
                        if j & 4 == 0 { pf.bmin.z } else { pf.bmax.z },
                    );
                    let w = m.transform_point3(p);
                    clo = clo.min(w);
                    chi = chi.max(w);
                }
                k += 1;
            }
            // Wind sway.
            let pad = Vec3::splat(0.3 + 0.03 * (chi.y - clo.y));
            draws.push(Draw {
                lods: chains[chain].clone(),
                first_instance: (instances.len() + first) as u32,
                count: (k - first) as u32,
                lo: clo - pad,
                hi: chi + pad,
            });
            lo = lo.min(clo);
            hi = hi.max(chi);
        }
        instances.extend(list);
    }
    // Free geometry that no draw uses (full-detail sources of LOD-only models).
    let mut used: Vec<usize> = draws.iter().flat_map(|d| d.lods.iter().map(|l| l.0)).collect();
    used.sort_unstable();
    used.dedup();
    ctx.assets.compact(&used);
    for l in &ctx.leaves {
        let p = Vec3::new(l.pos_len[0], l.pos_len[1], l.pos_len[2]);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let (glo, ghi) = (ctx.ground.origin, ctx.ground.origin + Vec2::new(ctx.ground.w as f32, ctx.ground.h as f32) * ctx.ground.texel);
    lo = lo.min(Vec3::new(glo.x, 0.0, glo.y));
    hi = hi.max(Vec3::new(ghi.x, 0.0, ghi.y));
    // The whole-scene shadow cascade covers the garden and its near surroundings only.
    let margin = Vec3::new(25.0, 0.0, 25.0);
    lo = lo.max(Vec3::new(glo.x, -5.0, glo.y) - margin);
    hi = hi.min(Vec3::new(ghi.x, 40.0, ghi.y) + margin);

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
