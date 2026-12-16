//! Meadow (äng): uncut grass and wild flowers outside the garden, as instanced tufts of
//! crossed alpha-tested cards on the terrain. The tuft atlas is painted procedurally (2x2
//! variants) and cached in `assets/generated/`.
use super::build::BuildContext;
use super::ground_map::{shape_bounds, shape_sd};
use super::mesh::vtx;
use super::spec::MeadowSpec;
use crate::assets::{MaterialDesc, TexKind};
use anyhow::Result;
use glam::{Mat4, Vec2, Vec3, Vec4};
use image::{GrayImage, Luma, Rgb, RgbImage};
use std::path::{Path, PathBuf};

const VERSION: &str = "meadow_v1";
const CELL: usize = 1024;
const SIZE: usize = CELL * 2;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / 16777216.0
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

/// Anti-aliased painter for colour, opacity and a GL normal map; clipped to one cell.
struct Painter {
    col: RgbImage,
    op: GrayImage,
    nrm: RgbImage,
    clip: (usize, usize),
}

impl Painter {
    fn blend(&mut self, x: usize, y: usize, cov: f32, c: [f32; 3], n: [f32; 3]) {
        let (x, y) = (x as u32, y as u32);
        let prev = self.op.get_pixel(x, y).0[0] as f32 / 255.0;
        let pc = self.col.get_pixel(x, y).0;
        let pn = self.nrm.get_pixel(x, y).0;
        let nn = n.map(|v| (v * 0.5 + 0.5) * 255.0);
        let mut oc = [0u8; 3];
        let mut on = [0u8; 3];
        for k in 0..3 {
            let bc = if prev > 0.0 { pc[k] as f32 } else { c[k] };
            oc[k] = (bc + (c[k] - bc) * cov).clamp(0.0, 255.0) as u8;
            let bn = if prev > 0.0 { pn[k] as f32 } else { nn[k] };
            on[k] = (bn + (nn[k] - bn) * cov).clamp(0.0, 255.0) as u8;
        }
        self.col.put_pixel(x, y, Rgb(oc));
        self.nrm.put_pixel(x, y, Rgb(on));
        self.op.put_pixel(x, y, Luma([((prev + cov * (1.0 - prev)) * 255.0) as u8]));
    }

    fn range(&self, a: f32, b: f32, r: f32, lo: usize) -> (usize, usize) {
        let x0 = (a.min(b) - r).floor().max(lo as f32) as usize;
        let x1 = ((a.max(b) + r).ceil() as usize).min(lo + CELL - 1);
        (x0, x1)
    }

    /// Tapering stroke from a to b with a rounded cross-section in the normal map.
    fn line(&mut self, a: (f32, f32), b: (f32, f32), r0: f32, r1: f32, c: [f32; 3], tilt: (f32, f32)) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l2 = (dx * dx + dy * dy).max(1e-6);
        let l = l2.sqrt();
        let r = r0.max(r1);
        let (x0, x1) = self.range(a.0, b.0, r, self.clip.0);
        let (y0, y1) = self.range(a.1, b.1, r, self.clip.1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5 - a.0, y as f32 + 0.5 - a.1);
                let t = ((px * dx + py * dy) / l2).clamp(0.0, 1.0);
                let (ex, ey) = (px - dx * t, py - dy * t);
                let d = (ex * ex + ey * ey).sqrt();
                let rr = r0 + (r1 - r0) * t;
                let cov = (rr + 0.5 - d).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let across = ((ex * dy - ey * dx) / l / rr.max(0.5)).clamp(-1.0, 1.0);
                let (nx, ny) = (-dy / l * across * 0.6 + tilt.0, -(dx / l) * across * 0.6 + tilt.1);
                let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                let shade = 0.82 + 0.22 * (1.0 - across.abs());
                self.blend(x, y, cov, c.map(|v| v * shade), [nx, ny, nz]);
            }
        }
    }

    /// Soft disc (petals, flower heads); `dome` bulges the normal outwards.
    fn disc(&mut self, c: (f32, f32), r: f32, col: [f32; 3], dome: f32) {
        let (x0, x1) = self.range(c.0, c.0, r, self.clip.0);
        let (y0, y1) = self.range(c.1, c.1, r, self.clip.1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f32 + 0.5 - c.0, y as f32 + 0.5 - c.1);
                let d = (px * px + py * py).sqrt();
                let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let (nx, ny) = (px / r.max(0.5) * dome, -py / r.max(0.5) * dome);
                let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                let shade = 0.85 + 0.2 * (1.0 - d / r.max(0.5));
                self.blend(x, y, cov, col.map(|v| v * shade), [nx, ny, nz]);
            }
        }
    }
}

/// Quadratic Bézier.
fn bez(a: (f32, f32), b: (f32, f32), c: (f32, f32), t: f32) -> (f32, f32) {
    let u = 1.0 - t;
    (u * u * a.0 + 2.0 * u * t * b.0 + t * t * c.0, u * u * a.1 + 2.0 * u * t * b.1 + t * t * c.1)
}

fn stroke(p: &mut Painter, a: (f32, f32), ctl: (f32, f32), b: (f32, f32), r0: f32, r1: f32, col: impl Fn(f32) -> [f32; 3], tilt: (f32, f32)) {
    let n = 14;
    let mut prev = a;
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let q = bez(a, ctl, b, t);
        let t0 = (i - 1) as f32 / n as f32;
        p.line(prev, q, r0 + (r1 - r0) * t0, r0 + (r1 - r0) * t, col(t), tilt);
        prev = q;
    }
}

/// Paint (or reuse) the tuft atlas. Cells: 0 grass + buttercups, 1 grass + daisies and cow
/// parsley, 2 grass + timothy and harebells, 3 grass + red clover.
fn atlas(generated: &Path, flowers: f32) -> Result<PathBuf> {
    let dir = generated.join(format!("{VERSION}_{:02}", (flowers * 10.0).round() as u32));
    if ["color.jpg", "opacity.png", "normal.png"].iter().all(|f| dir.join(f).exists()) {
        return Ok(dir);
    }
    let t0 = std::time::Instant::now();
    let mut p = Painter {
        col: RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb([52, 66, 30])),
        op: GrayImage::new(SIZE as u32, SIZE as u32),
        nrm: RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb([128, 128, 255])),
        clip: (0, 0),
    };
    let mut rng = Rng(0x6d65_6164_6f77);
    let s = CELL as f32;
    for cell in 0..4usize {
        let (ox, oy) = ((cell % 2 * CELL) as f32, ((cell / 2 + 1) * CELL) as f32);
        p.clip = (ox as usize, oy as usize - CELL);
        // Cell space: x in -0.5..0.5 (centre 0), y up from 0 (ground) to 1.
        let px = |x: f32, y: f32| (ox + s * (0.5 + x), oy - 1.0 - y * s * 0.985);
        let mut heads: Vec<((f32, f32), f32)> = Vec::new();
        // Blades: back to front, dry ones mixed in; darker near the ground.
        let blades = 190;
        for _ in 0..blades {
            let x0 = (rng.f() + rng.f() + rng.f() - 1.5) * 0.42;
            let h = rng.range(0.35, 0.95) * if rng.f() < 0.25 { 0.6 } else { 1.0 };
            let lean = rng.range(-0.25, 0.25) + x0 * 0.35;
            let tip = (x0 + lean * h, h);
            let ctl = (x0 + lean * h * 0.2, h * 0.6);
            let w = rng.range(3.2, 6.0);
            let dry = rng.f() < 0.16;
            let base = if dry {
                [rng.range(120.0, 150.0), rng.range(115.0, 135.0), rng.range(60.0, 80.0)]
            } else {
                let g = rng.f();
                [32.0 + 40.0 * g, 62.0 + 45.0 * g, 18.0 + 14.0 * g]
            };
            let tilt = (rng.range(-0.3, 0.3), rng.range(-0.2, 0.3));
            stroke(&mut p, px(x0, 0.0), px(ctl.0, ctl.1), px(tip.0, tip.1), w, 0.7, |t| {
                let ao = 0.38 + 0.62 * (t * h * 2.2).min(1.0);
                base.map(|v| v * ao)
            }, tilt);
            if rng.f() < 0.12 {
                heads.push((tip, h));
            }
        }
        // Seed heads on some stems: panicles of tiny spikelets.
        for &(tip, _) in &heads {
            let c = [rng.range(95.0, 125.0), rng.range(95.0, 110.0), rng.range(55.0, 70.0)];
            for _ in 0..10 {
                let q = (tip.0 + rng.range(-0.025, 0.025), tip.1 - rng.range(0.0, 0.07));
                let (a, b) = (px(tip.0, tip.1 - 0.005), px(q.0, q.1));
                p.line(a, b, 1.0, 0.8, c, (0.0, 0.0));
                p.disc(b, 2.6, c, 0.5);
            }
        }
        let n_flowers = (flowers * 9.0).round() as usize;
        for k in 0..n_flowers {
            let x0 = rng.range(-0.38, 0.38);
            let h = rng.range(0.4, 0.85);
            let top = (x0 + rng.range(-0.08, 0.08), h);
            let stem = [40.0, 70.0, 24.0];
            let ctl = (x0, h * 0.5);
            stroke(&mut p, px(x0, 0.0), px(ctl.0, ctl.1), px(top.0, top.1), 2.6, 1.4, |t| stem.map(|v| v * (0.45 + 0.55 * t)), (0.0, 0.0));
            let c = px(top.0, top.1);
            match (cell, k % 2) {
                // Smörblomma: glossy yellow cups.
                (0, _) => {
                    for i in 0..5 {
                        let a = i as f32 / 5.0 * std::f32::consts::TAU + rng.f();
                        p.disc((c.0 + a.cos() * 7.0, c.1 + a.sin() * 5.0), 7.5, [235.0, 190.0, 20.0], 0.6);
                    }
                    p.disc(c, 4.0, [200.0, 150.0, 20.0], 0.3);
                }
                // Prästkrage: white rays around a yellow disc.
                (1, 0) => {
                    for i in 0..16 {
                        let a = i as f32 / 16.0 * std::f32::consts::TAU;
                        let e = (c.0 + a.cos() * 17.0, c.1 + a.sin() * 9.0);
                        p.line(c, e, 3.4, 2.6, [238.0, 238.0, 228.0], (a.cos() * 0.3, a.sin() * 0.3));
                    }
                    p.disc(c, 6.0, [220.0, 170.0, 25.0], 0.6);
                }
                // Hundkex: flat white umbels of tiny flowers.
                (1, _) => {
                    for _ in 0..7 {
                        let a = rng.range(-1.2, 1.2);
                        let e = (c.0 + a * 26.0, c.1 - 14.0 - a.abs() * -4.0);
                        p.line(c, e, 1.3, 1.0, stem, (0.0, 0.0));
                        for _ in 0..7 {
                            p.disc((e.0 + rng.range(-7.0, 7.0), e.1 - rng.range(0.0, 5.0)), 2.6, [232.0, 232.0, 222.0], 0.4);
                        }
                    }
                }
                // Blåklocka: nodding violet-blue bells.
                (2, _) => {
                    for i in 0..2 {
                        let b = (c.0 + 6.0 + i as f32 * 9.0, c.1 + 8.0 + i as f32 * 14.0);
                        p.line(c, b, 1.2, 1.0, stem, (0.0, 0.0));
                        p.line(b, (b.0 + 2.0, b.1 + 14.0), 5.0, 7.5, [95.0, 95.0, 190.0], (0.2, -0.2));
                    }
                }
                // Rödklöver: pink-purple flower balls.
                _ => {
                    for _ in 0..14 {
                        p.disc((c.0 + rng.range(-7.0, 7.0), c.1 + rng.range(-7.0, 7.0)), 4.0, [170.0, 60.0, 115.0], 0.5);
                    }
                }
            }
        }
        // Timothy (timotej): dense cylindrical spikes.
        if cell == 2 {
            for _ in 0..6 {
                let x0 = rng.range(-0.3, 0.3);
                let h = rng.range(0.7, 0.95);
                let top = (x0 + rng.range(-0.05, 0.05), h);
                stroke(&mut p, px(x0, 0.0), px(x0, h * 0.5), px(top.0, top.1), 2.2, 1.4, |_| [70.0, 90.0, 40.0], (0.0, 0.0));
                let (a, b) = (px(top.0, top.1), px(top.0, top.1 - 0.09));
                p.line(a, b, 5.0, 6.0, [110.0, 112.0, 70.0], (0.0, 0.0));
            }
        }
    }
    std::fs::create_dir_all(&dir)?;
    p.col.save(dir.join("color.jpg"))?;
    p.op.save(dir.join("opacity.png"))?;
    p.nrm.save(dir.join("normal.png"))?;
    log::info!("generated meadow tufts {} in {:.1}s", dir.display(), t0.elapsed().as_secs_f32());
    Ok(dir)
}

/// One tuft: three crossed cards (unit height), each showing one atlas cell.
fn tuft_mesh(first_cell: u32) -> (Vec<crate::assets::Vertex>, Vec<u32>) {
    let (mut v, mut idx) = (Vec::new(), Vec::new());
    for k in 0..3u32 {
        let a = k as f32 * std::f32::consts::PI / 3.0 + 0.3 * first_cell as f32;
        let right = Vec3::new(a.cos(), 0.0, a.sin()) * 0.55;
        let n = Vec3::new(-a.sin(), 0.0, a.cos());
        let cell = (first_cell + k) % 4;
        let e = 0.003;
        let (u0, v0) = ((cell % 2) as f32 * 0.5 + e, (cell / 2) as f32 * 0.5 + e);
        let (u1, v1) = (u0 + 0.5 - 2.0 * e, v0 + 0.5 - 2.0 * e);
        let b = v.len() as u32;
        // Slight outward lean of the top edge.
        let lean = n * 0.04;
        for (p, uv) in [
            (-right, Vec2::new(u0, v1)),
            (right, Vec2::new(u1, v1)),
            (right * 1.15 + Vec3::Y + lean, Vec2::new(u1, v0)),
            (-right * 1.15 + Vec3::Y + lean, Vec2::new(u0, v0)),
        ] {
            v.push(vtx(p, n, uv));
        }
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (v, idx)
}

pub fn build(ctx: &mut BuildContext, m: &MeadowSpec) -> Result<()> {
    let generated = ctx.textures.parent().unwrap().join("generated");
    let dir = atlas(&generated, m.flowers.clamp(0.0, 1.0))?;
    let base = ctx.assets.texture(dir.join("color.jpg"), TexKind::Srgb, Some(dir.join("opacity.png")), 2048);
    let nrm = ctx.assets.texture(dir.join("normal.png"), TexKind::Normal, None, 2048);
    let mat = ctx.assets.add_material(MaterialDesc {
        name: "meadow".into(),
        base_tex: Some(base),
        normal_tex: Some(nrm),
        base_factor: Vec3::from(m.tint).extend(1.0),
        rough: 0.8,
        cutoff: 0.45,
        alpha_test: true,
        double_sided: true,
        translucency: 0.5,
        trans_tint: Vec3::new(1.0, 1.05, 0.5),
        ao_strength: 0.0,
        up_bias: 1.2,
        ..Default::default()
    });
    let mut chains = Vec::new();
    for c in 0..4 {
        let (v, i) = tuft_mesh(c);
        let part = ctx.assets.add_mesh(v, i, mat);
        let pf = ctx.assets.add_prefab("meadow tuft", vec![part], Vec3::new(-0.65, 0.0, -0.65), Vec3::new(0.65, 1.05, 0.65), Vec3::new(-0.65, 0.0, -0.65), Vec3::new(0.65, 1.05, 0.65));
        // Tufts melt into the terrain colour in the distance.
        chains.push(ctx.lod_chain(vec![(pf, 90.0)]));
    }

    let (lo, hi) = shape_bounds(&m.within);
    let mut placed = 0usize;
    // Stratified jitter on a fine grid, thinned by distance from the garden.
    let cell = 0.25;
    let (nx, nz) = (((hi.x - lo.x) / cell) as usize, ((hi.y - lo.y) / cell) as usize);
    for j in 0..nz {
        for i in 0..nx {
            let p = lo + Vec2::new((i as f32 + ctx.rng.f()) * cell, (j as f32 + ctx.rng.f()) * cell);
            let d = ctx.terrain.as_ref().map_or(0.0, |t| t.outside(p));
            if d < 0.15 || d > m.distance[1] {
                continue;
            }
            let t = ((d - m.distance[0]) / (m.distance[1] - m.distance[0]).max(0.1)).clamp(0.0, 1.0);
            let density = m.density[0] + (m.density[1] - m.density[0]) * t;
            if ctx.rng.f() >= density * cell * cell {
                continue;
            }
            if shape_sd(&m.within, p) <= 0.0 || m.exclude.iter().any(|e| shape_sd(e, p) > 0.0) || ctx.kept_out(p, 0.0) {
                continue;
            }
            // Thin out around trunks (shade under the canopy).
            if ctx.obstacles.iter().any(|(o, r)| (*o - p).length_squared() < (r * 2.5) * (r * 2.5)) && ctx.rng.f() < 0.75 {
                continue;
            }
            let h = ctx.rng.range(m.height[0], m.height[1]);
            let w = h * ctx.rng.range(0.8, 1.2);
            let y = ctx.ground_y(p) - 0.02;
            let xf = Mat4::from_translation(Vec3::new(p.x, y, p.y)) * Mat4::from_rotation_y(ctx.rng.range(0.0, std::f32::consts::TAU)) * Mat4::from_scale(Vec3::new(w, h, w));
            let seed = ctx.rng.f();
            let chain = chains[ctx.rng.u32() as usize % 4];
            ctx.place_lod(chain, xf, Vec4::new(m.wind, h, seed, 0.6));
            placed += 1;
        }
    }
    // Low grass along the middle of gravel roads.
    let strips = ctx.road_strips.clone();
    for (line, width) in strips.iter().filter(|s| s.1 > 0.0) {
        for seg in line.windows(2) {
            let len = (seg[1] - seg[0]).length();
            for _ in 0..(len * width * 6.0) as usize {
                let p = seg[0].lerp(seg[1], ctx.rng.f());
                let dir = (seg[1] - seg[0]).normalize_or(Vec2::X);
                let p = p + Vec2::new(-dir.y, dir.x) * ctx.rng.range(-0.5, 0.5) * width;
                let h = ctx.rng.range(0.1, 0.22);
                let y = ctx.ground_y(p) + 0.03;
                let xf = Mat4::from_translation(Vec3::new(p.x, y, p.y)) * Mat4::from_rotation_y(ctx.rng.range(0.0, 6.28)) * Mat4::from_scale(Vec3::new(h * 1.3, h, h * 1.3));
                let seed = ctx.rng.f();
                let ch = chains[ctx.rng.u32() as usize % 4];
                ctx.place_lod(ch, xf, Vec4::new(m.wind * 0.5, h, seed, 0.4));
                placed += 1;
            }
        }
    }
    log::info!("meadow: {placed} tufts");
    Ok(())
}
