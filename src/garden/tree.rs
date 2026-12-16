//! Procedural trees: recursive branching with tapered bark tubes and alpha-tested leaf-spray
//! cards (see `leafspray.rs`). Wood and foliage are two prefabs placed with the
//! same transform, so they sway together but only the leaves flutter.
use super::bark;
use super::leafspray::{self, SprayStyle};
use super::build::BuildContext;
use super::mesh::{material, vtx};
use super::spec::{Species, TreeSpec};
use super::Rng;
use crate::assets::{MaterialDesc, TexKind, Vertex};
use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3, Vec4};

/// Branch order parameters. Level 0 is the trunk; only the growth fields apply to it.
#[derive(Clone, Copy)]
struct Level {
    /// Children per metre of the parent between `start` and `end` (fractions of its length).
    per_m: f32,
    start: f32,
    end: f32,
    /// Angle from the parent direction (degrees) and its random spread.
    angle: f32,
    spread: f32,
    /// Length relative to the parent.
    length: f32,
    /// Radius relative to the parent's radius at the attachment point.
    radius: f32,
    segs: usize,
    sides: usize,
    /// Random bending per metre and upward (+) / downward (-) bending per metre.
    curve: f32,
    tropism: f32,
    /// Leaves per metre (from `leaf_from` along the branch).
    leaves: f32,
    leaf_from: f32,
}

struct Params {
    trunk_len: f32,
    trunk_r: f32,
    /// Trunk radius at the top relative to the base.
    trunk_tip: f32,
    lean: f32,
    flare: f32,
    levels: [Level; 4],
    /// Length profile of first-order branches along the trunk: (bottom, peak position, top).
    crown: (f32, f32, f32),
    /// Length of one leaf spray (card).
    leaf_size: f32,
    spray: SprayStyle,
    /// Leaves hang towards the ground by this much.
    droop: f32,
    /// Plain colour for the thin branches (birch twigs are dark, not white).
    twig_colour: Option<(Vec3, usize)>,
}

#[allow(clippy::too_many_arguments)]
const fn lv(per_m: f32, start: f32, end: f32, angle: f32, spread: f32, length: f32, radius: f32, segs: usize, sides: usize, curve: f32, tropism: f32, leaves: f32, leaf_from: f32) -> Level {
    Level { per_m, start, end, angle, spread, length, radius, segs, sides, curve, tropism, leaves, leaf_from }
}

fn params(s: Species) -> Params {
    match s {
        // Silver birch: slender excurrent trunk, ascending limbs with long weeping twigs.
        Species::Birch => Params {
            trunk_len: 10.5,
            trunk_r: 0.17,
            trunk_tip: 0.12,
            lean: 0.05,
            flare: 0.35,
            levels: [
                lv(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 16, 14, 0.04, 0.0, 0.0, 1.0),
                lv(3.6, 0.27, 0.98, 48.0, 12.0, 0.3, 0.55, 8, 7, 0.25, 0.04, 0.0, 1.0),
                lv(4.2, 0.12, 1.0, 48.0, 15.0, 0.42, 0.6, 5, 4, 0.5, -0.55, 7.0, 0.5),
                lv(7.0, 0.1, 1.0, 35.0, 15.0, 0.55, 0.6, 3, 3, 0.6, -1.6, 20.0, 0.1),
            ],
            crown: (0.65, 0.3, 0.2),
            leaf_size: 0.32,
            spray: SprayStyle { leaves: 11, leaf_len: 0.19, start: 0.12, angle: 50.0, curve: 0.15, taper: 0.3, stem_rgb: [52, 36, 28] },
            droop: 0.5,
            twig_colour: Some((Vec3::new(0.05, 0.032, 0.025), 2)),
        },
        // Apple: short leaning trunk, a few gnarled scaffold limbs, dense spurs.
        Species::Apple => Params {
            trunk_len: 1.9,
            trunk_r: 0.13,
            trunk_tip: 0.55,
            lean: 0.12,
            flare: 0.25,
            levels: [
                lv(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 6, 12, 0.25, 0.0, 0.0, 1.0),
                lv(6.5, 0.55, 1.0, 48.0, 14.0, 1.35, 0.75, 8, 8, 0.55, 0.12, 0.0, 1.0),
                lv(5.0, 0.12, 1.0, 55.0, 16.0, 0.5, 0.55, 5, 5, 0.75, 0.0, 12.0, 0.3),
                lv(8.0, 0.1, 1.0, 48.0, 18.0, 0.45, 0.6, 3, 3, 0.9, -0.25, 34.0, 0.05),
            ],
            crown: (1.0, 0.4, 0.75),
            leaf_size: 0.3,
            spray: SprayStyle { leaves: 7, leaf_len: 0.3, start: 0.12, angle: 50.0, curve: 0.12, taper: 0.2, stem_rgb: [70, 52, 38] },
            droop: 0.15,
            twig_colour: None,
        },
        // Pedunculate oak: massive short bole, wide crooked limbs, broad crown.
        Species::Oak => Params {
            trunk_len: 6.5,
            trunk_r: 0.4,
            trunk_tip: 0.25,
            lean: 0.04,
            flare: 0.4,
            levels: [
                lv(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 12, 16, 0.12, 0.0, 0.0, 1.0),
                lv(1.5, 0.33, 1.0, 58.0, 14.0, 0.85, 0.7, 10, 10, 0.4, 0.06, 0.0, 1.0),
                lv(2.4, 0.15, 1.0, 52.0, 16.0, 0.45, 0.55, 6, 6, 0.55, 0.0, 5.0, 0.5),
                lv(5.0, 0.1, 1.0, 45.0, 18.0, 0.42, 0.6, 3, 3, 0.7, -0.12, 20.0, 0.1),
            ],
            crown: (0.8, 0.3, 0.5),
            leaf_size: 0.34,
            spray: SprayStyle { leaves: 7, leaf_len: 0.32, start: 0.4, angle: 45.0, curve: 0.1, taper: 0.35, stem_rgb: [66, 52, 36] },
            droop: 0.2,
            twig_colour: None,
        },
        // Norway spruce: straight leader, near-horizontal limbs in a cone, curtains of
        // hanging branchlets.
        Species::Spruce => Params {
            trunk_len: 14.0,
            trunk_r: 0.24,
            trunk_tip: 0.03,
            lean: 0.01,
            flare: 0.3,
            levels: [
                lv(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 24, 12, 0.01, 0.0, 0.0, 1.0),
                lv(9.0, 0.06, 0.99, 92.0, 8.0, 0.3, 0.35, 8, 5, 0.12, 0.09, 4.0, 0.25),
                lv(5.0, 0.1, 1.0, 62.0, 12.0, 0.36, 0.5, 4, 3, 0.25, -0.75, 9.0, 0.0),
                lv(3.0, 0.15, 1.0, 50.0, 14.0, 0.4, 0.6, 2, 3, 0.3, -0.3, 12.0, 0.0),
            ],
            crown: (1.0, 0.0, 0.06),
            leaf_size: 0.4,
            spray: SprayStyle { leaves: 0, leaf_len: 0.05, start: 0.0, angle: 55.0, curve: 0.08, taper: 0.3, stem_rgb: [72, 50, 34] },
            droop: 0.35,
            twig_colour: None,
        },
    }
}

struct Branch {
    pts: Vec<Vec3>,
    radii: Vec<f32>,
    level: usize,
    /// Arc length at each point.
    s: Vec<f32>,
}

impl Branch {
    fn len(&self) -> f32 {
        *self.s.last().unwrap()
    }
    /// Point, direction and radius at fraction `t` of the length.
    fn at(&self, t: f32) -> (Vec3, Vec3, f32) {
        let target = t.clamp(0.0, 1.0) * self.len();
        let k = self.s.partition_point(|&x| x < target).clamp(1, self.pts.len() - 1);
        let (a, b) = (self.pts[k - 1], self.pts[k]);
        let f = ((target - self.s[k - 1]) / (self.s[k] - self.s[k - 1]).max(1e-6)).clamp(0.0, 1.0);
        let r = self.radii[k - 1] + (self.radii[k] - self.radii[k - 1]) * f;
        (a.lerp(b, f), (b - a).normalize_or(Vec3::Y), r)
    }
}

struct Leaf {
    base: Vec3,
    tip: Vec3,
    normal: Vec3,
    cell: u32,
    size: f32,
}

struct Grower<'a> {
    p: &'a Params,
    rng: Rng,
    branches: Vec<Branch>,
    leaves: Vec<Leaf>,
    leaf_density: f32,
    cells: u32,
}

impl Grower<'_> {
    fn grow(&mut self, level: usize, origin: Vec3, dir: Vec3, len: f32, r0: f32, r1: f32) {
        let l = self.p.levels[level];
        let segs = l.segs.max(1);
        let seg = len / segs as f32;
        let (mut pts, mut radii, mut s) = (vec![origin], vec![r0], vec![0.0]);
        let (mut p, mut d) = (origin, dir);
        for i in 1..=segs {
            d = (d + self.rng.unit() * l.curve * seg + Vec3::Y * l.tropism * seg).normalize_or(d);
            if p.y < 0.4 && d.y < 0.0 {
                d.y = d.y.abs();
            }
            p += d * seg;
            let t = i as f32 / segs as f32;
            pts.push(p);
            radii.push((r0 + (r1 - r0) * t).max(0.0025));
            s.push(seg * i as f32);
        }
        let b = Branch { pts, radii, level, s };

        // Leaves along the outer part of the branch plus a tuft at the tip.
        if l.leaves > 0.0 {
            let span = len * (1.0 - l.leaf_from);
            let n = stochastic(&mut self.rng, l.leaves * span * self.leaf_density);
            for k in 0..n + 2 {
                let t = if k < n { l.leaf_from + (1.0 - l.leaf_from) * self.rng.f() } else { 1.0 };
                let (pt, dt, rt) = b.at(t);
                self.add_leaf(pt, dt, rt);
            }
        }

        if level + 1 < self.p.levels.len() {
            let c = self.p.levels[level + 1];
            let n = stochastic(&mut self.rng, c.per_m * len * (c.end - c.start));
            let mut az = self.rng.f() * std::f32::consts::TAU;
            for k in 0..n {
                let t = c.start + (c.end - c.start) * (k as f32 + self.rng.f()) / n as f32;
                az += 137.5f32.to_radians() + self.rng.range(-0.4, 0.4);
                let (pt, dt, rt) = b.at(t);
                let (b1, b2) = dt.any_orthonormal_pair();
                let mut perp = b1 * az.cos() + b2 * az.sin();
                if level > 0 {
                    // Side branches spread sideways rather than straight up or down.
                    perp = (perp - Vec3::Y * perp.y * 0.5).normalize_or(perp);
                }
                let ang = (c.angle + self.rng.range(-c.spread, c.spread)).to_radians();
                let cd = (dt * ang.cos() + perp * ang.sin()).normalize();
                let shape = if level == 0 {
                    let u = (t - c.start) / (c.end - c.start).max(1e-3);
                    let (lo, peak, hi) = self.p.crown;
                    if u < peak { lo + (1.0 - lo) * u / peak.max(1e-3) } else { 1.0 + (hi - 1.0) * (u - peak) / (1.0 - peak).max(1e-3) }
                } else {
                    1.0 - 0.55 * t
                };
                let cl = len * c.length * shape * self.rng.range(0.8, 1.2);
                if cl < 0.05 {
                    continue;
                }
                let cr0 = (rt * c.radius * (cl / len).sqrt().min(1.0)).min(rt * 0.9);
                let cr1 = cr0 * if level + 2 < self.p.levels.len() { 0.3 } else { 0.25 };
                // Start inside the parent so the joint is closed.
                self.grow(level + 1, pt - cd * rt * 0.5, cd, cl, cr0, cr1);
            }
        }
        self.branches.push(b);
    }

    fn add_leaf(&mut self, p: Vec3, d: Vec3, r: f32) {
        let (b1, b2) = d.any_orthonormal_pair();
        let a = self.rng.f() * std::f32::consts::TAU;
        let side = b1 * a.cos() + b2 * a.sin();
        let base = p + side * (r + 0.008);
        let tip = (side * 0.8 + d * 0.6 + self.rng.unit() * 0.4 - Vec3::Y * self.p.droop).normalize_or(side);
        let n = (Vec3::Y * 0.8 + self.rng.unit() * 0.7).normalize_or(Vec3::Y);
        let n = (n - tip * n.dot(tip)).normalize_or(tip.any_orthogonal_vector());
        let cell = self.rng.u32() % self.cells;
        let size = self.p.leaf_size * self.rng.range(0.75, 1.2);
        self.leaves.push(Leaf { base, tip, normal: n, cell, size });
    }
}

fn stochastic(rng: &mut Rng, x: f32) -> usize {
    let f = x.max(0.0);
    (f.floor() + if rng.f() < f.fract() { 1.0 } else { 0.0 }) as usize
}

/// Bark texture coordinates: `u` around the tube, `v` along it.
enum BarkUv {
    /// Tiled texture of `scale` metres.
    Tiled(f32),
    /// Generated birch bark (`bark.rs`): one 1 m x 8 m tile whose bottom part is the dark base
    /// of the trunk; higher up (and on branches) the tiling top region repeats.
    Birch,
}

fn tube(b: &Branch, sides: usize, uv: &BarkUv, flare: f32, seed: f32, v: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let n = b.pts.len();
    let (period, scale) = match uv {
        BarkUv::Tiled(s) => (*s, *s),
        BarkUv::Birch => (1.0, 1.0),
    };
    let k = (std::f32::consts::TAU * b.radii[0] / period).round().max(1.0) * period;
    // Rings: (point index, interpolation to the next point, texture v).
    let mut rings: Vec<(usize, f32, f32)> = Vec::new();
    match uv {
        BarkUv::Tiled(_) => rings.extend((0..n).map(|i| (i, 0.0, b.s[i] / scale))),
        BarkUv::Birch => {
            let (from, len) = (bark::BIRCH_TILE_FROM, bark::BIRCH_TILE_LEN);
            let off = if b.level == 0 { 0.0 } else { from };
            let tile = |h: f32| if h > from { ((h - from) / len).floor() } else { -1.0 };
            let vmap = |h: f32, t: f32| if t < 0.0 { 1.0 - h / 8.0 } else { 1.0 - (h - t * len) / 8.0 };
            for i in 0..n {
                let h = b.s[i] + off;
                if i > 0 {
                    // Close the previous tile and restart at the bottom of the tiling region.
                    let hp = b.s[i - 1] + off;
                    let (tp, tc) = (tile(hp), tile(h));
                    if tc > tp && tp >= 0.0 {
                        let hw = from + (tp + 1.0) * len;
                        let f = (hw - hp) / (h - hp).max(1e-6);
                        rings.push((i - 1, f, vmap(hw, tp)));
                        rings.push((i - 1, f, vmap(hw, tc)));
                    }
                }
                rings.push((i, 0.0, vmap(h, tile(h))));
            }
        }
    }
    let mut nrm = (b.pts[1.min(n - 1)] - b.pts[0]).any_orthogonal_vector();
    let base_v = v.len() as u32;
    let mut prev_i = usize::MAX;
    let mut frame = (nrm, Vec3::ZERO);
    for &(i, f, vv) in &rings {
        if i != prev_i {
            let t = (b.pts[(i + 1).min(n - 1)] - b.pts[i.saturating_sub(1)]).normalize_or(Vec3::Y);
            nrm = (nrm - t * nrm.dot(t)).normalize_or(t.any_orthogonal_vector());
            frame = (nrm, t.cross(nrm));
            prev_i = i;
        }
        let j1 = (i + 1).min(n - 1);
        let c = b.pts[i].lerp(b.pts[j1], f);
        let rr = b.radii[i] + (b.radii[j1] - b.radii[i]) * f;
        for j in 0..=sides {
            let a = j as f32 / sides as f32 * std::f32::consts::TAU;
            let dir = frame.0 * a.cos() + frame.1 * a.sin();
            let mut r = rr;
            if b.level == 0 && flare > 0.0 {
                // Root buttresses.
                let lobes = 0.55 + 0.45 * (5.0 * a + seed * std::f32::consts::TAU).sin().abs();
                r *= 1.0 + flare * (-c.y.max(0.0) / 0.35).exp() * lobes * 1.6;
            }
            let u = j as f32 / sides as f32 * k / scale;
            v.push(vtx(c + dir * r, dir, Vec2::new(u, vv)));
        }
    }
    let ring = (sides + 1) as u32;
    for i in 0..(rings.len() - 1) as u32 {
        for j in 0..sides as u32 {
            let a = base_v + i * ring + j;
            let c = a + ring;
            idx.extend_from_slice(&[a, a + 1, c + 1, a, c + 1, c]);
        }
    }
}

/// Folded leaf card: two quads meeting along the midrib, lifted towards the normal.
fn leaf_card(l: &Leaf, out: Vec3, grid: [u32; 2], v: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let (cols, rows) = (grid[0].max(1), grid[1].max(1));
    let mut n = l.normal;
    if n.dot(out) < 0.0 {
        n = -n;
    }
    let up = l.tip;
    let right = up.cross(n);
    let h = l.size / 0.9;
    let w = h * rows as f32 / cols as f32;
    let fold = n * w * 0.12;
    let (ci, ri) = (l.cell % cols, (l.cell / cols) % rows);
    let e = 0.004;
    let (u0, u1) = (ci as f32 / cols as f32 + e, (ci + 1) as f32 / cols as f32 - e);
    let (v0, v1) = (ri as f32 / rows as f32 + e, (ri + 1) as f32 / rows as f32 - e);
    let um = (u0 + u1) * 0.5;
    let base = l.base - up * h * 0.04;
    let shade_n = (n + out * 0.6).normalize();
    let b = v.len() as u32;
    let pts = [
        (base - right * w * 0.5, Vec2::new(u0, v1)),
        (base + fold * 0.3, Vec2::new(um, v1)),
        (base + right * w * 0.5, Vec2::new(u1, v1)),
        (base + up * h - right * w * 0.5, Vec2::new(u0, v0)),
        (base + up * h + fold, Vec2::new(um, v0)),
        (base + up * h + right * w * 0.5, Vec2::new(u1, v0)),
    ];
    for (p, uv) in pts {
        v.push(vtx(p, shade_n, uv));
    }
    idx.extend_from_slice(&[b, b + 1, b + 4, b, b + 4, b + 3, b + 1, b + 2, b + 5, b + 1, b + 5, b + 4]);
}

/// Slightly flattened sphere with a dimple at the stalk.
fn apple(c: Vec3, r: f32, v: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let (nu, nv) = (12u32, 8u32);
    let b = v.len() as u32;
    for i in 0..=nv {
        let th = i as f32 / nv as f32 * std::f32::consts::PI;
        for j in 0..=nu {
            let ph = j as f32 / nu as f32 * std::f32::consts::TAU;
            let d = Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
            let dimple = 1.0 - 0.25 * (-(th / 0.35).powi(2)).exp() - 0.15 * (-((std::f32::consts::PI - th) / 0.4).powi(2)).exp();
            let p = Vec3::new(d.x, d.y * 0.85, d.z) * r * dimple;
            v.push(vtx(c + p, d, Vec2::new(j as f32 / nu as f32, i as f32 / nv as f32)));
        }
    }
    for i in 0..nv {
        for j in 0..nu {
            let a = b + i * (nu + 1) + j;
            let c = a + nu + 1;
            idx.extend_from_slice(&[a, c, a + 1, a + 1, c, c + 1]);
        }
    }
}

/// A grown tree: wood and foliage prefabs sharing one local frame (base at the origin).
pub struct Grown {
    pub wood: usize,
    pub leaves: usize,
    /// Height and crown bounds in local space (unscaled).
    pub height: f32,
    pub fmin: Vec3,
    pub fmax: Vec3,
    pub trunk_r: f32,
    pub flare: f32,
}

/// Grow one tree. `detail` < 1 gives a cheaper variant for distant trees: fewer, larger
/// sprays (same foliage area) and no twig-level tubes.
pub fn grow(ctx: &mut BuildContext, t: &TreeSpec, seed: u64, detail: f32) -> Result<Grown> {
    let detail = detail.clamp(0.05, 1.0);
    let mut p = params(t.species);
    if let Some(s) = t.leaves.size_m {
        p.leaf_size = s;
    }
    p.leaf_size /= detail.sqrt();
    let mut g = Grower {
        p: &p,
        rng: Rng::new(seed),
        branches: Vec::new(),
        leaves: Vec::new(),
        leaf_density: t.leaves.density * detail,
        cells: 4,
    };
    let lean = g.rng.unit() * p.lean;
    let dir = (Vec3::Y + Vec3::new(lean.x, 0.0, lean.z)).normalize();
    g.grow(0, Vec3::new(0.0, -0.08, 0.0), dir, p.trunk_len, p.trunk_r, p.trunk_r * p.trunk_tip);

    // ------------------------------------------------------------------ materials
    let tex = ctx.textures.clone();
    let (bark_mat, uv) = match (&t.bark, t.species) {
        (Some(m), _) => (material(ctx.assets, &tex, "bark", m), BarkUv::Tiled(m.scale_m)),
        (None, Species::Birch) => {
            let dir = bark::birch(&tex.parent().unwrap().join("generated")).context("generating birch bark")?;
            let base_tex = Some(ctx.assets.texture(dir.join("diff.jpg"), TexKind::Srgb, None, 4096));
            let normal_tex = Some(ctx.assets.texture(dir.join("nor.png"), TexKind::Normal, None, 4096));
            let arm_tex = Some(ctx.assets.texture(dir.join("arm.jpg"), TexKind::Linear, None, 4096));
            let m = ctx.assets.add_material(MaterialDesc { name: "birch bark".into(), base_tex, normal_tex, arm_tex, ..Default::default() });
            (m, BarkUv::Birch)
        }
        (None, s) => anyhow::bail!("tree species {s:?} needs a \"bark\" material"),
    };
    let twig_mat = p.twig_colour.map(|(c, from)| {
        (ctx.assets.add_material(MaterialDesc { name: "twigs".into(), base_factor: c.extend(1.0), rough: 0.6, ..Default::default() }), from)
    });
    let key = format!("{:?}", t.species).to_lowercase();
    let generated = tex.parent().unwrap().join("generated");
    let sprays = match (&t.leaves.atlas, t.species) {
        (_, Species::Spruce) => leafspray::needles(&generated, &p.spray, &key).context("generating needle sprays")?,
        (Some(id), _) => {
            let atlas = tex.join(id);
            anyhow::ensure!(
                atlas.join("color.jpg").exists(),
                "leaf atlas '{id}' not found in {} (run: python3 tools/fetch_assets.py)",
                atlas.display()
            );
            leafspray::generate(&generated, &atlas, t.leaves.grid, &p.spray, &key).context("generating leaf sprays")?
        }
        (None, s) => anyhow::bail!("tree species {s:?} needs \"leaves\": {{\"atlas\": ...}}"),
    };
    let leaf_base = ctx.assets.texture(sprays.join("color.jpg"), TexKind::Srgb, Some(sprays.join("opacity.png")), 2048);
    let leaf_nrm = ctx.assets.texture(sprays.join("normal.png"), TexKind::Normal, None, 2048);
    let conifer = t.species == Species::Spruce;
    let tint = Vec3::from(t.leaves.tint) * if conifer { Vec3::new(0.55, 0.6, 0.5) } else { Vec3::ONE };
    // Crown depth groups: outer leaves are sunlit and fresh, inner ones darker (baked occlusion).
    let shades = [Vec3::new(1.0, 1.0, 0.95), Vec3::new(0.8, 0.82, 0.8), Vec3::new(0.58, 0.6, 0.6)];
    let leaf_mats: Vec<usize> = shades
        .iter()
        .enumerate()
        .map(|(k, s)| {
            ctx.assets.add_material(MaterialDesc {
                name: format!("leaves {k}"),
                base_tex: Some(leaf_base),
                normal_tex: Some(leaf_nrm),
                base_factor: (tint * *s).extend(1.0),
                rough: if conifer { 0.9 } else { 0.55 },
                cutoff: 0.4,
                alpha_test: true,
                double_sided: true,
                translucency: if conifer { 0.25 } else { 0.55 },
                trans_tint: Vec3::new(1.0, 1.05, 0.45),
                ao_strength: 0.6,
                ..Default::default()
            })
        })
        .collect();

    // ------------------------------------------------------------------ geometry
    let mut wood: Vec<(usize, Vec<Vertex>, Vec<u32>)> = vec![(bark_mat, Vec::new(), Vec::new())];
    if let Some((m, _)) = twig_mat {
        wood.push((m, Vec::new(), Vec::new()));
    }
    let fseed = (seed % 1000) as f32 / 1000.0;
    let last = p.levels.len() - 1;
    for b in &g.branches {
        if detail < 0.6 && b.level == last && b.level > 1 {
            continue;
        }
        let slot = match twig_mat {
            Some((_, from)) if b.level >= from => 1,
            _ => 0,
        };
        let (_, v, i) = &mut wood[slot];
        tube(b, p.levels[b.level].sides, &uv, p.flare, fseed, v, i);
    }

    let n = g.leaves.len().max(1) as f32;
    let centre = g.leaves.iter().fold(Vec3::ZERO, |a, l| a + l.base) / n;
    let mut ext = Vec3::splat(0.1);
    for l in &g.leaves {
        ext = ext.max((l.base - centre).abs());
    }
    let mut foliage: Vec<(Vec<Vertex>, Vec<u32>)> = (0..3).map(|_| (Vec::new(), Vec::new())).collect();
    let (mut fmin, mut fmax) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for l in &g.leaves {
        let q = (l.base - centre) / (ext * 0.85);
        let depth = q.length();
        let group = if depth > 0.78 { 0 } else if depth > 0.55 { 1 } else { 2 };
        let out = q.normalize_or(Vec3::Y);
        let (v, i) = &mut foliage[group];
        leaf_card(l, out, [2, 2], v, i);
        fmin = fmin.min(l.base);
        fmax = fmax.max(l.base);
    }

    // Apples hang below random outer leaves.
    let mut fruit: Vec<(usize, Vec<Vertex>, Vec<u32>)> = Vec::new();
    if t.fruit > 0 && !g.leaves.is_empty() {
        let colours = [Vec3::new(0.45, 0.03, 0.02), Vec3::new(0.55, 0.12, 0.025), Vec3::new(0.42, 0.45, 0.07)];
        for (k, c) in colours.iter().enumerate() {
            let m = ctx.assets.add_material(MaterialDesc { name: format!("apples {k}"), base_factor: c.extend(1.0), rough: 0.35, ..Default::default() });
            fruit.push((m, Vec::new(), Vec::new()));
        }
        let mut placed = 0;
        for _ in 0..t.fruit * 20 {
            if placed >= t.fruit {
                break;
            }
            let l = &g.leaves[g.rng.u32() as usize % g.leaves.len()];
            let depth = ((l.base - centre) / (ext * 0.85)).length();
            if !(0.5..0.95).contains(&depth) || l.base.y < 1.2 {
                continue;
            }
            let r = g.rng.range(0.036, 0.046);
            let (_, v, i) = &mut fruit[g.rng.u32() as usize % 3];
            apple(l.base - Vec3::Y * (r + 0.03), r, v, i);
            placed += 1;
        }
    }

    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut wood_parts = Vec::new();
    for (m, v, i) in wood {
        for x in &v {
            lo = lo.min(Vec3::from(x.pos));
            hi = hi.max(Vec3::from(x.pos));
        }
        if !i.is_empty() {
            wood_parts.push(ctx.assets.add_mesh(v, i, m));
        }
    }
    let mut leaf_parts = Vec::new();
    for (k, (v, i)) in foliage.into_iter().enumerate() {
        if !i.is_empty() {
            leaf_parts.push(ctx.assets.add_mesh(v, i, leaf_mats[k]));
        }
    }
    for (m, v, i) in fruit {
        if !i.is_empty() {
            leaf_parts.push(ctx.assets.add_mesh(v, i, m));
        }
    }
    if fmin.x > fmax.x {
        (fmin, fmax) = (lo, hi);
    }
    let (llo, lhi) = (lo.min(fmin - Vec3::splat(0.2)), hi.max(fmax + Vec3::splat(0.2)));
    let name = format!("{:?} tree", t.species).to_lowercase();
    let wood_pf = ctx.assets.add_prefab(&name, wood_parts, lo, hi, Vec3::ZERO, Vec3::ZERO);
    let leaf_pf = ctx.assets.add_prefab(&format!("{name} leaves"), leaf_parts, llo, lhi, fmin, fmax);

    log::info!(
        "{name}: {} branches, {} leaf sprays, {:.1} m tall, crown {:.1} m{}",
        g.branches.len(),
        g.leaves.len(),
        lhi.y.max(hi.y) * t.scale,
        (fmax.x - fmin.x).max(fmax.z - fmin.z) * t.scale,
        if detail < 1.0 { format!(" (detail {detail:.2})") } else { String::new() }
    );
    Ok(Grown { wood: wood_pf, leaves: leaf_pf, height: lhi.y.max(hi.y), fmin, fmax, trunk_r: p.trunk_r, flare: p.flare })
}

pub fn build(ctx: &mut BuildContext, t: &TreeSpec) -> Result<()> {
    let seed = t.seed.unwrap_or_else(|| ctx.rng.u32() as u64);
    let gr = grow(ctx, t, seed, 1.0)?;
    let (fmin, fmax) = (gr.fmin, gr.fmax);
    let mut pos = Vec3::from(t.position);
    pos.y += ctx.ground_y(Vec2::new(pos.x, pos.z));
    let xf = Mat4::from_translation(pos) * Mat4::from_rotation_y(t.yaw_deg.to_radians()) * Mat4::from_scale(Vec3::splat(t.scale));
    let height = gr.height * t.scale;
    let wseed = ctx.rng.f();
    ctx.place(gr.wood, xf, Vec4::new(t.wind, height, wseed, 0.0));
    ctx.place(gr.leaves, xf, Vec4::new(t.wind, height, wseed, t.flutter));

    if t.canopy_occluder {
        let (a, b) = (xf.transform_point3(fmin), xf.transform_point3(fmax));
        let (a, b) = (a.min(b), a.max(b));
        let c = (a + b) * 0.5;
        let e = b - a;
        let r = 0.5 * e.x.max(e.z) * 0.8;
        ctx.occluders.push((Vec4::new(c.x, c.y + e.y * 0.05, c.z, r), 0.7));
        ctx.occluders.push((Vec4::new(c.x, a.y + r * 0.5, c.z, r * 0.7), 0.45));
    }
    let trunk_r = gr.trunk_r * t.scale;
    ctx.obstacles.push((Vec2::new(pos.x, pos.z), trunk_r + 0.35));
    ctx.exclusions.push(Vec4::new(pos.x, pos.z, trunk_r * (1.0 + gr.flare) + 0.02, 0.06));
    Ok(())
}
