//! Procedurally generated textures that are not available as CC0 scans.
//!
//! Silver birch bark: one tile covering 1 m around the trunk and 8 m up it. The bottom ~2.5 m is
//! the dark, deeply fissured base of an old birch, above it white papery bark with horizontal
//! lenticels and black "eye" marks. Rows 6-8 m tile vertically so taller trunks and branches
//! can repeat that part (see `tree.rs`).
use anyhow::Result;
use image::{Rgb, RgbImage};
use std::path::{Path, PathBuf};

const PX_PER_M: usize = 512;
const W: usize = PX_PER_M;
const H: usize = PX_PER_M * 8;
pub const BIRCH_TILE_FROM: f32 = 6.0;
pub const BIRCH_TILE_LEN: f32 = 2.0;
const VERSION: &str = "birch_bark_v1";

fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ seed.wrapping_mul(0xcb1ab31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1e995);
    h ^= h >> 15;
    (h & 0xffffff) as f32 / 16777216.0
}

/// Value noise, periodic in x with `px` cells.
fn vnoise(x: f32, y: f32, px: i32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx), s(fy));
    let h = |a: i32, b: i32| hash(a.rem_euclid(px), b, seed);
    let a = h(xi, yi) + (h(xi + 1, yi) - h(xi, yi)) * sx;
    let b = h(xi, yi + 1) + (h(xi + 1, yi + 1) - h(xi, yi + 1)) * sx;
    a + (b - a) * sy
}

/// Fractal noise at (u around the trunk in [0,1), h metres), periodic in u.
fn fbm(u: f32, h: f32, freq_u: i32, freq_h: f32, oct: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0.0, 1.0, 0.0);
    for o in 0..oct {
        let f = 1 << o;
        sum += amp * vnoise(u * (freq_u * f) as f32, h * freq_h * f as f32, freq_u * f, seed + o * 101);
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

/// Same, but seamless across the vertically tiling top region.
fn tfbm(u: f32, h: f32, freq_u: i32, freq_h: f32, oct: u32, seed: u32) -> f32 {
    if h <= BIRCH_TILE_FROM {
        return fbm(u, h, freq_u, freq_h, oct, seed);
    }
    let t = (h - BIRCH_TILE_FROM) / BIRCH_TILE_LEN;
    fbm(u, h, freq_u, freq_h, oct, seed) * (1.0 - t) + fbm(u, h - BIRCH_TILE_LEN, freq_u, freq_h, oct, seed) * t
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Mark {
    u: f32,
    h: f32,
    ru: f32,
    rh: f32,
    dark: f32,
    /// 0: lenticel (groove), 1: black patch (raised, rough).
    kind: u8,
}

/// Returns the directory with `diff.jpg`, `nor.png` and `arm.jpg`, generating it if needed.
pub fn birch(generated: &Path) -> Result<PathBuf> {
    let dir = generated.join(VERSION);
    if ["diff.jpg", "nor.png", "arm.jpg"].iter().all(|f| dir.join(f).exists()) {
        return Ok(dir);
    }
    log::info!("generating birch bark texture in {}", dir.display());
    std::fs::create_dir_all(&dir)?;
    let mut rng = super::Rng::new(0xb17c4);

    // Marks scattered over the white part; those in the tiling region wrap within it.
    let mut marks = Vec::new();
    for _ in 0..2600 {
        let h = rng.range(1.2, 8.0);
        marks.push(Mark { u: rng.f(), h, ru: rng.range(0.006, 0.045), rh: rng.range(0.0015, 0.004), dark: rng.range(0.5, 1.0), kind: 0 });
    }
    for _ in 0..70 {
        let h = rng.range(1.6, 8.0);
        let big = rng.f().powi(2);
        marks.push(Mark {
            u: rng.f(),
            h,
            ru: 0.03 + 0.17 * big,
            rh: 0.012 + 0.05 * big * rng.f(),
            dark: rng.range(0.8, 1.0),
            kind: 1,
        });
    }

    // Mark coverage per pixel: (lenticel, patch).
    let mut lent = vec![0f32; W * H];
    let mut patch = vec![0f32; W * H];
    for m in &marks {
        let mut copies = vec![m.h];
        if m.h > BIRCH_TILE_FROM {
            copies.push(m.h - BIRCH_TILE_LEN);
            copies.push(m.h + BIRCH_TILE_LEN);
        }
        for (ci, &mh) in copies.iter().enumerate() {
            let ru = m.ru * 1.6;
            let rh = m.rh * 1.8;
            let (y0, y1) = (((8.0 - mh - rh) * PX_PER_M as f32) as i32, ((8.0 - mh + rh) * PX_PER_M as f32) as i32 + 1);
            let (x0, x1) = (((m.u - ru) * W as f32) as i32, ((m.u + ru) * W as f32) as i32 + 1);
            for y in y0.max(0)..y1.min(H as i32) {
                let h = 8.0 - (y as f32 + 0.5) / PX_PER_M as f32;
                // Copies only draw inside the tiling region.
                if ci > 0 && h < BIRCH_TILE_FROM {
                    continue;
                }
                for x in x0..x1 {
                    let u = (x as f32 + 0.5) / W as f32;
                    let du = (u - m.u) / m.ru;
                    let dh = (h - mh) / m.rh;
                    let xw = x.rem_euclid(W as i32) as usize;
                    let i = y as usize * W + xw;
                    if m.kind == 0 {
                        // Lens-shaped dash with ragged ends.
                        let d = du * du + dh * dh * (1.0 + du * du * 2.0);
                        let c = (1.0 - d).clamp(0.0, 1.0).powf(0.6) * m.dark;
                        lent[i] = lent[i].max(c);
                    } else {
                        let edge = 0.45 * (fbm(u, h, 64, 60.0, 3, 7) - 0.5);
                        let d = (du * du + dh * dh).sqrt() + edge;
                        let c = smoothstep(1.0, 0.75, d) * m.dark;
                        patch[i] = patch[i].max(c);
                    }
                }
            }
        }
    }

    let mut diff = RgbImage::new(W as u32, H as u32);
    let mut height = vec![0f32; W * H];
    let mut arm = RgbImage::new(W as u32, H as u32);
    for y in 0..H {
        let h = 8.0 - (y as f32 + 0.5) / PX_PER_M as f32;
        for x in 0..W {
            let u = (x as f32 + 0.5) / W as f32;
            let i = y * W + x;
            // White papery bark with faint peeling bands.
            let n = tfbm(u, h, 8, 6.0, 5, 1);
            let bands = tfbm(u, h, 3, 40.0, 3, 2);
            let fine = tfbm(u, h, 128, 160.0, 2, 3);
            let mut col = [0.6, 0.585, 0.54].map(|c: f32| c * (0.86 + 0.24 * n) * (0.95 + 0.08 * fine));
            let peel = smoothstep(0.62, 0.8, bands) * 0.5;
            col = [col[0] * (1.0 - peel * 0.12), col[1] * (1.0 - peel * 0.2), col[2] * (1.0 - peel * 0.3)];
            let grey = smoothstep(0.55, 0.85, tfbm(u, h, 6, 3.0, 4, 4)) * 0.35;
            col = col.map(|c| c * (1.0 - grey * 0.45));
            let mut ht = 0.5 + 0.15 * n + 0.1 * fine - peel * 0.1;
            let mut rough = 0.55 + 0.15 * grey;
            let mut ao = 1.0;

            let l = lent[i];
            col = col.map(|c| c * (1.0 - 0.88 * l)).map(|c| c + l * 0.012);
            ht -= l * 0.5;
            ao -= l * 0.4;
            let p = patch[i];
            let pc = 0.02 + 0.03 * fbm(u, h, 48, 50.0, 3, 5);
            col = col.map(|c| c + (pc - c) * p);
            ht += p * (0.15 + 0.3 * fbm(u, h, 64, 80.0, 3, 6));
            rough += p * 0.3;

            // Dark fissured base of the trunk.
            let m = 1.0 - smoothstep(0.9, 2.5, h + (fbm(u, h, 6, 2.0, 4, 8) - 0.5) * 1.4);
            if m > 0.0 {
                let warp = fbm(u, h, 6, 1.5, 3, 9) * 1.6;
                let ridge = ((u * 11.0 + warp) * std::f32::consts::TAU).sin().abs();
                let fiss = smoothstep(0.0, 0.45, ridge);
                let plate = 0.06 + 0.08 * fbm(u, h, 32, 12.0, 4, 10);
                let bc = [plate * 1.05, plate, plate * 0.92].map(|c| c * (0.25 + 0.75 * fiss));
                col = [0, 1, 2].map(|k| col[k] + (bc[k] - col[k]) * m);
                ht = ht + (0.2 + 0.7 * fiss - ht) * m;
                rough = rough + (0.92 - rough) * m;
                ao = ao + ((0.35 + 0.65 * fiss) - ao) * m;
            }
            height[i] = ht;
            let s = col.map(|c| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8);
            diff.put_pixel(x as u32, y as u32, Rgb(s));
            arm.put_pixel(x as u32, y as u32, Rgb([(ao.clamp(0.0, 1.0) * 255.0) as u8, (rough.clamp(0.0, 1.0) * 255.0) as u8, 0]));
        }
    }

    // OpenGL-convention normal map from the height field (x wraps; 1 px = 1/512 m).
    let mut nor = RgbImage::new(W as u32, H as u32);
    let strength = 2.0;
    for y in 0..H {
        for x in 0..W {
            let hx = |dx: i32| height[y * W + (x as i32 + dx).rem_euclid(W as i32) as usize];
            let hy = |dy: i32| height[(y as i32 + dy).clamp(0, H as i32 - 1) as usize * W + x];
            let gx = (hx(1) - hx(-1)) * strength;
            let gy = (hy(1) - hy(-1)) * strength; // image rows go down; GL green points up
            let n = glam::Vec3::new(-gx, gy, 1.0).normalize();
            nor.put_pixel(x as u32, y as u32, Rgb([n.x, n.y, n.z].map(|c| ((c * 0.5 + 0.5) * 255.0 + 0.5) as u8)));
        }
    }
    diff.save(dir.join("diff.jpg"))?;
    arm.save(dir.join("arm.jpg"))?;
    nor.save(dir.join("nor.png"))?;
    Ok(dir)
}
