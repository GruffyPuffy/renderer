//! Leaf sprays: small twigs with many leaves composed from a single-leaf atlas (ambientCG
//! LeafSets). One alpha-tested card per spray gives a tree tens of thousands of leaves at a
//! fraction of the geometry of one card per leaf.
//!
//! Output: a 2x2 atlas of spray variants (`color.jpg`, `opacity.png`, GL `normal.png`) cached
//! in `assets/generated/`. In each cell the twig starts at the bottom centre and grows upwards,
//! the convention `tree.rs` expects for leaf cards.
use anyhow::{Context, Result};
use image::{GrayImage, Luma, Rgb, RgbImage};
use std::path::{Path, PathBuf};

const VERSION: &str = "spray_v2";
const CELL: usize = 1024;
const SIZE: usize = CELL * 2;

/// Spray layout, all lengths relative to the spray length.
#[derive(Clone, Copy, Debug)]
pub struct SprayStyle {
    pub leaves: u32,
    /// Leaf length (petiole included).
    pub leaf_len: f32,
    /// Leaves grow from this fraction of the stem to its tip.
    pub start: f32,
    /// Angle between the stem and the leaves, degrees.
    pub angle: f32,
    /// Sideways bend of the stem.
    pub curve: f32,
    /// Leaves shrink towards the base by this fraction.
    pub taper: f32,
    pub stem_rgb: [u8; 3],
}

/// Leaf in the source atlas: base and tip (pixels), half-width and cell rectangle.
type SourceLeaf = ([f32; 2], [f32; 2], f32, [f32; 4]);

struct Source {
    col: RgbImage,
    op: GrayImage,
    nrm: RgbImage,
    leaves: Vec<SourceLeaf>,
}

fn bilinear<const N: usize>(get: impl Fn(u32, u32) -> [u8; N], w: u32, h: u32, x: f32, y: f32) -> [f32; N] {
    let x = x.clamp(0.0, w as f32 - 1.001);
    let y = y.clamp(0.0, h as f32 - 1.001);
    let (xi, yi) = (x as u32, y as u32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (a, b, c, d) = (get(xi, yi), get(xi + 1, yi), get(xi, yi + 1), get(xi + 1, yi + 1));
    let mut o = [0.0; N];
    for k in 0..N {
        let top = a[k] as f32 + (b[k] as f32 - a[k] as f32) * fx;
        let bot = c[k] as f32 + (d[k] as f32 - c[k] as f32) * fx;
        o[k] = top + (bot - top) * fy;
    }
    o
}

fn load(atlas: &Path, grid: [u32; 2]) -> Result<Source> {
    let open = |n: &str| image::open(atlas.join(n)).with_context(|| format!("loading {}", atlas.join(n).display()));
    let col = open("color.jpg")?.to_rgb8();
    let (w, h) = col.dimensions();
    let op = open("opacity.jpg")?.to_luma8();
    let nrm = open("normal.jpg")?.to_rgb8();
    anyhow::ensure!(op.dimensions() == (w, h) && nrm.dimensions() == (w, h), "leaf atlas maps differ in size");
    let (cw, ch) = (w / grid[0], h / grid[1]);
    let mut leaves = Vec::new();
    for r in 0..grid[1] {
        for c in 0..grid[0] {
            // Opaque bounds of the leaf in this cell; the stalk is at the bottom.
            let (x0, y0) = (c * cw, r * ch);
            let (mut top, mut bot) = (u32::MAX, 0);
            let (mut left, mut right) = (u32::MAX, 0);
            for y in y0..y0 + ch {
                for x in x0..x0 + cw {
                    if op.get_pixel(x, y).0[0] > 128 {
                        top = top.min(y);
                        bot = bot.max(y);
                        left = left.min(x);
                        right = right.max(x);
                    }
                }
            }
            if top >= bot {
                continue;
            }
            let mean_x = |ya: u32, yb: u32| {
                let (mut s, mut n) = (0.0, 0.0);
                for y in ya..=yb {
                    for x in x0..x0 + cw {
                        if op.get_pixel(x, y).0[0] > 128 {
                            s += x as f32;
                            n += 1.0;
                        }
                    }
                }
                if n > 0.0 { s / n } else { (left + right) as f32 * 0.5 }
            };
            let band = ((bot - top) / 40).max(2);
            let base = [mean_x(bot - band, bot), bot as f32];
            let tip = [mean_x(top, top + band), top as f32];
            let rect = [x0 as f32, y0 as f32, (x0 + cw) as f32 - 1.0, (y0 + ch) as f32 - 1.0];
            leaves.push((base, tip, (right - left) as f32 * 0.5, rect));
        }
    }
    anyhow::ensure!(!leaves.is_empty(), "no leaves found in atlas {}", atlas.display());
    Ok(Source { col, op, nrm, leaves })
}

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

/// Generates (or reuses) the spray atlas for `atlas` and returns its directory.
pub fn generate(generated: &Path, atlas: &Path, grid: [u32; 2], style: &SprayStyle, key: &str) -> Result<PathBuf> {
    let name = atlas.file_name().and_then(|s| s.to_str()).unwrap_or("leaves");
    let dir = generated.join(format!("{VERSION}_{key}_{name}"));
    if ["color.jpg", "opacity.png", "normal.png"].iter().all(|f| dir.join(f).exists()) {
        return Ok(dir);
    }
    let t0 = std::time::Instant::now();
    let src = load(atlas, grid)?;
    let (sw, sh) = src.col.dimensions();

    // Average leaf colour fills the transparent background (no dark fringes in the mips).
    let (mut avg, mut n) = ([0.0f32; 3], 0.0f32);
    for (c, o) in src.col.pixels().zip(src.op.pixels()).step_by(7) {
        if o.0[0] > 200 {
            for k in 0..3 {
                avg[k] += c.0[k] as f32;
            }
            n += 1.0;
        }
    }
    let avg = avg.map(|a| (a / n.max(1.0)) as u8);
    let mut col = RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb(avg));
    let mut op = GrayImage::new(SIZE as u32, SIZE as u32);
    let mut nrm = RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb([128, 128, 255]));

    let mut rng = Rng(0x9e3779b97f4a7c15 ^ key.len() as u64);
    let len = CELL as f32 * 0.94;
    for cell in 0..4 {
        let (ox, oy) = ((cell % 2 * CELL) as f32, ((cell / 2 + 1) * CELL) as f32);
        // Pixel position of a point in spray space (x right, y up, units of the spray length).
        let to_px = |x: f32, y: f32| (ox + CELL as f32 * 0.5 + x * len, oy - CELL as f32 * 0.02 - y * len);
        let bend = style.curve * rng.range(-1.0, 1.0);
        let stem = |t: f32| (bend * t * t, t * (1.0 - 0.06 * bend.abs()));
        let tangent = |t: f32| {
            let (a, b) = (stem((t - 0.01).max(0.0)), stem((t + 0.01).min(1.0)));
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let l = (dx * dx + dy * dy).sqrt();
            (dx / l, dy / l)
        };
        let stem_top = 0.97 - style.leaf_len;

        // Stem: tapering line.
        let steps = 400;
        for s in 0..steps {
            let t = s as f32 / steps as f32 * stem_top;
            let (x, y) = stem(t);
            let (px, py) = to_px(x, y);
            let r = (CELL as f32 * 0.0055 * (1.0 - 0.6 * t)).max(1.2);
            for yy in (py - r).floor() as i32..=(py + r).ceil() as i32 {
                for xx in (px - r).floor() as i32..=(px + r).ceil() as i32 {
                    let d = ((xx as f32 - px).powi(2) + (yy as f32 - py).powi(2)).sqrt();
                    if d <= r && xx >= 0 && yy >= 0 && (xx as usize) < SIZE && (yy as usize) < SIZE {
                        let shade = 1.0 - 0.35 * (d / r);
                        col.put_pixel(xx as u32, yy as u32, Rgb(style.stem_rgb.map(|c| (c as f32 * shade) as u8)));
                        op.put_pixel(xx as u32, yy as u32, Luma([255]));
                        let nx = (xx as f32 - px) / r;
                        nrm.put_pixel(xx as u32, yy as u32, Rgb([(128.0 + nx * 100.0) as u8, 128, (255.0 - nx.abs() * 60.0) as u8]));
                    }
                }
            }
        }

        // Leaves, alternating sides, the last one terminal.
        let count = style.leaves.max(1);
        let mut order: Vec<u32> = (0..count).collect();
        // Paint the upper leaves first so the lower ones (closer to the viewer in a drooping
        // spray) overlap them; shuffle a little for variety.
        order.reverse();
        for i in 1..order.len() {
            if rng.f() < 0.3 {
                order.swap(i - 1, i);
            }
        }
        for &i in &order {
            let terminal = i + 1 == count;
            let f = if count == 1 { 1.0 } else { i as f32 / (count - 1) as f32 };
            let t = if terminal { stem_top } else { (style.start + (stem_top - style.start) * f * 0.97 + rng.range(-0.02, 0.02)).clamp(0.0, stem_top) };
            let (sx, sy) = stem(t);
            let (tx, ty) = tangent(t);
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let ang = if terminal { rng.range(-8.0, 8.0) } else { side * style.angle * rng.range(0.75, 1.2) * (1.0 - 0.35 * f) };
            let (sa, ca) = ang.to_radians().sin_cos();
            // Leaf direction (rotate the tangent; positive angle turns left).
            let (dx, dy) = (tx * ca - ty * sa, tx * sa + ty * ca);
            let leaf_len = style.leaf_len * (1.0 - style.taper * (1.0 - f)) * rng.range(0.85, 1.1) * len;

            let (base, tip, half_w, rect) = src.leaves[(rng.f() * src.leaves.len() as f32) as usize % src.leaves.len()];
            let (ux, uy) = (tip[0] - base[0], tip[1] - base[1]);
            let src_len = (ux * ux + uy * uy).sqrt();
            let (ux, uy) = (ux / src_len, uy / src_len);
            let (rx, ry) = (-uy, ux); // right of the leaf axis in image space (y down)
            let scale = leaf_len / src_len;
            let flip = if rng.f() < 0.5 { 1.0 } else { -1.0 };
            // Normal rotation: source axis (in y-up space) to the destination axis.
            let rot = dy.atan2(dx) - (-uy).atan2(ux);
            let (sr, cr) = rot.sin_cos();
            let tilt = (rng.range(-0.25, 0.25), rng.range(-0.25, 0.25));
            let tint = [rng.range(0.85, 1.08), rng.range(0.88, 1.08), rng.range(0.8, 1.0)];
            let tint = [tint[0], tint[1], tint[2] * tint[1]];

            let (bx, by) = to_px(sx, sy);
            let reach = leaf_len + half_w * scale + 2.0;
            let (x0, x1) = ((bx - reach).max(0.0) as usize, ((bx + reach) as usize).min(SIZE - 1));
            let (y0, y1) = ((by - reach).max(0.0) as usize, ((by + reach) as usize).min(SIZE - 1));
            // Stay inside this cell.
            let (cx0, cy0) = (ox as usize, oy as usize - CELL);
            let (x0, x1) = (x0.max(cx0), x1.min(cx0 + CELL - 1));
            let (y0, y1) = (y0.max(cy0), y1.min(cy0 + CELL - 1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    // Destination offset in y-up pixels.
                    let (px, py) = (x as f32 - bx, by - y as f32);
                    let along = px * dx + py * dy;
                    let across = (px * dy - py * dx) * flip;
                    if along < -4.0 || along > leaf_len + 4.0 {
                        continue;
                    }
                    let (a, c) = (along / scale, across / scale);
                    let (qx, qy) = (base[0] + c * rx + a * ux, base[1] + c * ry + a * uy);
                    if qx < rect[0] || qy < rect[1] || qx > rect[2] || qy > rect[3] {
                        continue;
                    }
                    let o = bilinear(|x, y| src.op.get_pixel(x, y).0, sw, sh, qx, qy)[0] / 255.0;
                    if o < 0.02 {
                        continue;
                    }
                    let s = bilinear(|x, y| src.col.get_pixel(x, y).0, sw, sh, qx, qy);
                    let nn = bilinear(|x, y| src.nrm.get_pixel(x, y).0, sw, sh, qx, qy);
                    let (mut nx, ny, nz) = (nn[0] / 127.5 - 1.0, nn[1] / 127.5 - 1.0, nn[2] / 127.5 - 1.0);
                    nx *= flip;
                    let (nx, ny) = (nx * cr - ny * sr + tilt.0, nx * sr + ny * cr + tilt.1);
                    let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-4);
                    let new_n = [nx / l, ny / l, nz / l].map(|v| ((v * 0.5 + 0.5) * 255.0).clamp(0.0, 255.0));

                    let prev_o = op.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
                    let pc = col.get_pixel(x as u32, y as u32).0;
                    let pn = nrm.get_pixel(x as u32, y as u32).0;
                    let mut oc = [0u8; 3];
                    let mut on = [0u8; 3];
                    for k in 0..3 {
                        let base_c = if prev_o > 0.0 { pc[k] as f32 } else { s[k] * tint[k] };
                        oc[k] = (base_c + (s[k] * tint[k] - base_c) * o).clamp(0.0, 255.0) as u8;
                        let base_n = if prev_o > 0.0 { pn[k] as f32 } else { new_n[k] };
                        on[k] = (base_n + (new_n[k] - base_n) * o) as u8;
                    }
                    col.put_pixel(x as u32, y as u32, Rgb(oc));
                    nrm.put_pixel(x as u32, y as u32, Rgb(on));
                    op.put_pixel(x as u32, y as u32, Luma([((prev_o + o * (1.0 - prev_o)) * 255.0) as u8]));
                }
            }
        }
    }

    std::fs::create_dir_all(&dir)?;
    col.save(dir.join("color.jpg"))?;
    op.save(dir.join("opacity.png"))?;
    nrm.save(dir.join("normal.png"))?;
    log::info!("generated leaf sprays {} in {:.1}s", dir.display(), t0.elapsed().as_secs_f32());
    Ok(dir)
}

/// Spruce needle sprays: a shoot with side shoots, densely set with short needles. Same layout
/// and output as [`generate`]; `style.leaf_len` is the needle length and `style.angle` the
/// side-shoot angle.
pub fn needles(generated: &Path, style: &SprayStyle, key: &str) -> Result<PathBuf> {
    let dir = generated.join(format!("{VERSION}_{key}_needles"));
    if ["color.jpg", "opacity.png", "normal.png"].iter().all(|f| dir.join(f).exists()) {
        return Ok(dir);
    }
    let t0 = std::time::Instant::now();
    let bg = [34u8, 52, 26];
    let mut col = RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb(bg));
    let mut op = GrayImage::new(SIZE as u32, SIZE as u32);
    let mut nrm = RgbImage::from_pixel(SIZE as u32, SIZE as u32, Rgb([128, 128, 255]));
    let mut rng = Rng(0x51ce_55ee_d00d ^ key.len() as u64);
    let len = CELL as f32 * 0.94;

    // A tapering line from a to b (pixels), with colour and a normal tilted across it.
    let mut line = |a: (f32, f32), b: (f32, f32), r0: f32, r1: f32, c: [f32; 3], tilt: (f32, f32), cell: (usize, usize)| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let l2 = (dx * dx + dy * dy).max(1e-6);
        let r = r0.max(r1);
        let (x0, x1) = ((a.0.min(b.0) - r).floor().max(cell.0 as f32) as usize, ((a.0.max(b.0) + r).ceil() as usize).min(cell.0 + CELL - 1));
        let (y0, y1) = ((a.1.min(b.1) - r).floor().max(cell.1 as f32) as usize, ((a.1.max(b.1) + r).ceil() as usize).min(cell.1 + CELL - 1));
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
                // Rounded cross-section: normal leans across the needle.
                let across = ((ex * dy - ey * dx) / l2.sqrt() / rr.max(0.5)).clamp(-1.0, 1.0);
                let (nlx, nly) = (-dy / l2.sqrt(), dx / l2.sqrt());
                let (nx, ny) = (nlx * across * 0.7 + tilt.0, -nly * across * 0.7 + tilt.1);
                let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
                let shade = 0.8 + 0.25 * (1.0 - across.abs());
                let prev = op.get_pixel(x as u32, y as u32).0[0] as f32 / 255.0;
                let pc = col.get_pixel(x as u32, y as u32).0;
                let pn = nrm.get_pixel(x as u32, y as u32).0;
                let nc = c.map(|v| v * shade);
                let nn = [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5].map(|v| v * 255.0);
                let mut oc = [0u8; 3];
                let mut on = [0u8; 3];
                for k in 0..3 {
                    let bc = if prev > 0.0 { pc[k] as f32 } else { nc[k] };
                    oc[k] = (bc + (nc[k] - bc) * cov).clamp(0.0, 255.0) as u8;
                    let bn = if prev > 0.0 { pn[k] as f32 } else { nn[k] };
                    on[k] = (bn + (nn[k] - bn) * cov).clamp(0.0, 255.0) as u8;
                }
                col.put_pixel(x as u32, y as u32, Rgb(oc));
                nrm.put_pixel(x as u32, y as u32, Rgb(on));
                op.put_pixel(x as u32, y as u32, Luma([((prev + cov * (1.0 - prev)) * 255.0) as u8]));
            }
        }
    };

    for cell in 0..4 {
        let (ox, oy) = ((cell % 2 * CELL) as f32, ((cell / 2 + 1) * CELL) as f32);
        let corner = (ox as usize, oy as usize - CELL);
        let to_px = |x: f32, y: f32| (ox + CELL as f32 * 0.5 + x * len, oy - CELL as f32 * 0.02 - y * len);
        // Shoots: (start, direction, length) in spray space; the main axis plus side shoots.
        let mut shoots = vec![((0.0f32, 0.0f32), (0.0f32, 1.0f32), 0.97 - style.leaf_len)];
        let n_side = 3 + (rng.f() * 2.0) as usize;
        for k in 0..n_side * 2 {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let t = 0.12 + 0.6 * (k / 2) as f32 / n_side as f32 + rng.range(0.0, 0.05);
            let a = (style.angle * rng.range(0.8, 1.15)).to_radians() * side;
            let l = (0.55 - 0.45 * t) * rng.range(0.85, 1.1);
            shoots.push(((0.0, t), (-a.sin(), a.cos()), l));
        }
        // Draw needles first from the farthest shoots, stems on top.
        for &(s0, dir, l) in shoots.iter().rev() {
            let steps = (l * len / 3.2) as usize;
            for i in 0..steps {
                let t = i as f32 / steps as f32;
                let p = (s0.0 + dir.0 * l * t, s0.1 + dir.1 * l * t);
                for side in [-1.0f32, 1.0] {
                    // Needles point forwards, all around the shoot (projected lengths vary).
                    let a = rng.range(35.0, 70.0).to_radians() * side;
                    let (sa, ca) = a.sin_cos();
                    let nd = (dir.0 * ca - dir.1 * sa, dir.0 * sa + dir.1 * ca);
                    let nl = style.leaf_len * rng.range(0.55, 1.05) * (1.0 - 0.35 * t);
                    let q = (p.0 + nd.0 * nl, p.1 + nd.1 * nl);
                    let fresh = rng.f();
                    // Older needles darker, the tips fresher.
                    let c = if t > 0.8 && fresh < 0.5 { [60.0, 92.0, 38.0] } else { [26.0 + 14.0 * fresh, 44.0 + 18.0 * fresh, 22.0 + 6.0 * fresh] };
                    let tilt = (rng.range(-0.35, 0.35), rng.range(-0.35, 0.35));
                    line(to_px(p.0, p.1), to_px(q.0, q.1), 2.4, 0.9, c, tilt, corner);
                }
            }
        }
        for &(s0, dir, l) in &shoots {
            let e = (s0.0 + dir.0 * l, s0.1 + dir.1 * l);
            let main = s0 == (0.0, 0.0);
            let c = style.stem_rgb.map(|v| v as f32);
            line(to_px(s0.0, s0.1), to_px(e.0, e.1), if main { 4.5 } else { 3.0 }, 1.5, c, (0.0, 0.0), corner);
        }
    }

    std::fs::create_dir_all(&dir)?;
    col.save(dir.join("color.jpg"))?;
    op.save(dir.join("opacity.png"))?;
    nrm.save(dir.join("normal.png"))?;
    log::info!("generated needle sprays {} in {:.1}s", dir.display(), t0.elapsed().as_secs_f32());
    Ok(dir)
}
