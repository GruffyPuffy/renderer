//! Countryside terrain around the garden: a grid mesh from the garden edge out to the horizon
//! with gentle hills that start a few metres outside the fence. The garden itself (the hole)
//! stays the flat ground plane with its lawn, beds and paths.
use super::build::BuildContext;
use super::ground_map::shape_sd;
use super::mesh::{material, vtx};
use super::spec::{Shape, TerrainSpec};
use anyhow::Result;
use glam::{Vec2, Vec3};

/// Terrain lies this far above the ground plane so the two never z-fight.
const LIFT: f32 = 0.02;

pub struct Terrain {
    lo: Vec2,
    hi: Vec2,
    amp: f32,
    wavelength: f32,
    from: f32,
    ramp: f32,
    flat: Vec<Shape>,
    flat_margin: f32,
    seed: u32,
}

fn hash2(i: i32, j: i32, seed: u32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x8DA6_B343) ^ (j as u32).wrapping_mul(0xD816_3841) ^ seed.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 / 65535.0
}

fn value_noise(p: Vec2, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (i.x as i32, i.y as i32);
    let a = hash2(x, y, seed);
    let b = hash2(x + 1, y, seed);
    let c = hash2(x, y + 1, seed);
    let d = hash2(x + 1, y + 1, seed);
    a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Terrain {
    /// Distance outside the garden rectangle (0 inside).
    pub fn outside(&self, p: Vec2) -> f32 {
        let d = (self.lo - p).max(p - self.hi).max(Vec2::ZERO);
        d.length()
    }

    pub fn in_garden(&self, p: Vec2) -> bool {
        p.x > self.lo.x && p.x < self.hi.x && p.y > self.lo.y && p.y < self.hi.y
    }

    /// Height of the terrain surface (0 inside the garden).
    pub fn height(&self, p: Vec2) -> f32 {
        if self.in_garden(p) {
            return 0.0;
        }
        let d = self.outside(p);
        let mut h = 0.0;
        let (mut f, mut a, mut norm) = (1.0 / self.wavelength, 1.0, 0.0);
        for o in 0..4 {
            h += value_noise(p * f + Vec2::splat(o as f32 * 17.3), self.seed + o) * a;
            norm += a;
            f *= 2.1;
            a *= 0.45;
        }
        // Rises away from the garden; the noise keeps the ground undulating.
        let mut hill = self.amp * (h / norm) * smoothstep(self.from, self.from + self.ramp, d);
        for s in &self.flat {
            let w = smoothstep(-self.flat_margin, 0.0, shape_sd(s, p));
            hill *= 1.0 - w;
        }
        // Micro relief (tussocks, ruts) so the ground is never perfectly flat.
        let micro = (value_noise(p * 0.45, self.seed + 9) - 0.5) * 0.12 * smoothstep(0.5, 3.0, d);
        LIFT + hill + micro.max(-0.01)
    }
}

/// Grid lines: dense near the garden, growing towards the horizon.
fn axis(lo: f32, hi: f32, extent: f32) -> Vec<f32> {
    let mut v = Vec::new();
    let n = ((hi - lo) / 1.0).ceil().max(1.0) as usize;
    for k in 0..=n {
        v.push(lo + (hi - lo) * k as f32 / n as f32);
    }
    let (mut x, mut step) = (hi, 0.75);
    while x < extent {
        x += step;
        v.push(x.min(extent));
        step = (step * 1.06).min(30.0);
    }
    let (mut x, mut step) = (lo, 0.75);
    while x > -extent {
        x -= step;
        v.push(x.max(-extent));
        step = (step * 1.06).min(30.0);
    }
    v.sort_by(f32::total_cmp);
    v.dedup();
    v
}

pub fn build(ctx: &mut BuildContext, t: &TerrainSpec) -> Result<()> {
    let (lo, hi) = match t.hole {
        Some([a, b]) => (Vec2::from(a).min(Vec2::from(b)), Vec2::from(a).max(Vec2::from(b))),
        None => (ctx.ground.origin, ctx.ground.origin + Vec2::new(ctx.ground.w as f32, ctx.ground.h as f32) * ctx.ground.texel),
    };
    let terrain = Terrain {
        lo,
        hi,
        amp: t.hills[0],
        wavelength: t.hills[1].max(1.0),
        from: t.hills_from,
        ramp: t.hills_ramp.max(1.0),
        flat: t.flat.clone(),
        flat_margin: t.flat_margin.max(0.1),
        seed: t.seed,
    };
    let xs = axis(lo.x, hi.x, t.extent);
    let zs = axis(lo.y, hi.y, t.extent);
    let (nx, nz) = (xs.len(), zs.len());
    let mut v = Vec::with_capacity(nx * nz);
    for &z in &zs {
        for &x in &xs {
            let p = Vec2::new(x, z);
            // On the hole edge the terrain meets the ground plane.
            let h = if terrain.outside(p) < 1e-3 { LIFT } else { terrain.height(p) };
            let e = 0.4;
            let dx = terrain.height(p + Vec2::X * e) - terrain.height(p - Vec2::X * e);
            let dz = terrain.height(p + Vec2::Y * e) - terrain.height(p - Vec2::Y * e);
            let n = Vec3::new(-dx / (2.0 * e), 1.0, -dz / (2.0 * e)).normalize();
            v.push(vtx(Vec3::new(x, h, z), n, p));
        }
    }
    let mut idx = Vec::new();
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let c = Vec2::new((xs[i] + xs[i + 1]) * 0.5, (zs[j] + zs[j + 1]) * 0.5);
            if terrain.in_garden(c) {
                continue;
            }
            let a = (j * nx + i) as u32;
            let b = a + nx as u32;
            idx.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    log::info!("terrain: {}x{} grid, {} triangles, extent {} m", nx, nz, idx.len() / 3, t.extent);
    let tex = ctx.textures.clone();
    let mat = material(ctx.assets, &tex, "terrain", &t.material);
    ctx.add_static(mat, v, idx);
    ctx.terrain = Some(terrain);
    Ok(())
}
