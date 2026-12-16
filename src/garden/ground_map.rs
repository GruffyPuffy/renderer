//! Ground map: the garden's surface layout (lawn / soil / paving) rasterised from the garden
//! file's areas into signed-distance channels, used by the ground shader, the grass generator
//! and plant scattering.
use super::spec::{Area, Shape, Surface, Wobble};
use anyhow::Result;
use glam::Vec2;
use rayon::prelude::*;

pub const OUTSIDE: f32 = -1.0;

pub fn channel(s: Surface) -> usize {
    match s {
        Surface::Lawn => 0,
        Surface::Paving => 1,
        Surface::Soil => 2,
    }
}

/// Signed distance (metres, positive inside) to a shape.
pub fn shape_sd(shape: &Shape, p: Vec2) -> f32 {
    match shape {
        Shape::Rect([a, b]) => {
            let (lo, hi) = (Vec2::from(*a).min(Vec2::from(*b)), Vec2::from(*a).max(Vec2::from(*b)));
            let c = (lo + hi) * 0.5;
            let q = (p - c).abs() - (hi - lo) * 0.5;
            -(q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0))
        }
        Shape::Circle(c) => c.radius - (p - Vec2::from(c.center)).length(),
        Shape::Polygon(pts) => {
            // Inigo Quilez' polygon SDF (even-odd), negated so the inside is positive.
            let n = pts.len();
            if n < 3 {
                return OUTSIDE;
            }
            let v = |i: usize| Vec2::from(pts[i]);
            let mut d = (p - v(0)).length_squared();
            let mut s = 1.0;
            let mut j = n - 1;
            for i in 0..n {
                let e = v(j) - v(i);
                let w = p - v(i);
                let b = w - e * (w.dot(e) / e.length_squared()).clamp(0.0, 1.0);
                d = d.min(b.length_squared());
                let c = [p.y >= v(i).y, p.y < v(j).y, e.x * w.y > e.y * w.x];
                if (c[0] && c[1] && c[2]) || (!c[0] && !c[1] && !c[2]) {
                    s = -s;
                }
                j = i;
            }
            -s * d.sqrt()
        }
    }
}

pub fn shape_bounds(shape: &Shape) -> (Vec2, Vec2) {
    match shape {
        Shape::Rect([a, b]) => (Vec2::from(*a).min(Vec2::from(*b)), Vec2::from(*a).max(Vec2::from(*b))),
        Shape::Circle(c) => (Vec2::from(c.center) - c.radius, Vec2::from(c.center) + c.radius),
        Shape::Polygon(pts) => pts.iter().fold((Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)), |(lo, hi), p| {
            (lo.min(Vec2::from(*p)), hi.max(Vec2::from(*p)))
        }),
    }
}

fn wobble(w: &Wobble, p: Vec2) -> f32 {
    let k = std::f32::consts::TAU / w.wavelength.max(0.01);
    let ph = |i: u32| {
        let h = (w.seed.wrapping_mul(747796405).wrapping_add(i.wrapping_mul(2891336453))) ^ 0x9e3779b9;
        (h.wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 * std::f32::consts::TAU
    };
    let s = 0.6 * (k * p.x + ph(0)).sin()
        + 0.6 * (k * 0.83 * p.y + ph(1)).sin()
        + 0.25 * (k * 2.6 * p.x + ph(2)).sin()
        + 0.25 * (k * 2.3 * p.y + ph(3)).sin();
    w.amplitude * s / 1.7
}

struct Painted {
    shape: Shape,
    channel: usize,
    wobble: Option<Wobble>,
    lo: Vec2,
    hi: Vec2,
}

pub struct GroundMap {
    pub origin: Vec2,
    pub texel: f32,
    pub w: u32,
    pub h: u32,
    /// Per texel: signed distance to lawn, paving, soil (positive inside).
    pub data: Vec<[f32; 3]>,
}

impl GroundMap {
    pub fn build(areas: &[Area], texel: f32) -> Result<GroundMap> {
        let mut painted = Vec::new();
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for a in areas {
            let shape = a.shape()?;
            let pad = a.wobble.map_or(0.0, |w| w.amplitude.abs());
            let (l, h) = shape_bounds(&shape);
            let (l, h) = (l - pad, h + pad);
            lo = lo.min(l);
            hi = hi.max(h);
            painted.push(Painted { shape, channel: channel(a.surface), wobble: a.wobble, lo: l, hi: h });
        }
        if painted.is_empty() {
            lo = Vec2::ZERO;
            hi = Vec2::splat(texel);
        }
        let origin = lo - 0.1;
        let size = hi + 0.1 - origin;
        let texel = texel.max(0.005);
        let w = (size.x / texel).ceil().max(1.0) as u32;
        let h = (size.y / texel).ceil().max(1.0) as u32;
        anyhow::ensure!(w <= 8192 && h <= 8192, "ground areas are too large for a {texel} m ground map ({w}x{h})");
        let mut data = vec![[OUTSIDE; 3]; (w * h) as usize];
        data.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
            for (x, t) in row.iter_mut().enumerate() {
                let p = origin + (Vec2::new(x as f32, y as f32) + 0.5) * texel;
                for a in &painted {
                    // Far outside an area's bounds it cannot change anything.
                    if p.x < a.lo.x - 1.0 || p.y < a.lo.y - 1.0 || p.x > a.hi.x + 1.0 || p.y > a.hi.y + 1.0 {
                        continue;
                    }
                    let mut d = shape_sd(&a.shape, p);
                    if let Some(wb) = &a.wobble {
                        d -= wobble(wb, p);
                    }
                    for (c, v) in t.iter_mut().enumerate() {
                        *v = if c == a.channel { v.max(d) } else { v.min(-d) };
                    }
                }
            }
        });
        Ok(GroundMap { origin, texel, w, h, data })
    }

    /// Bilinear sample: `[lawn, paving, soil]` signed distances.
    pub fn sample(&self, p: Vec2) -> [f32; 3] {
        let f = (p - self.origin) / self.texel - 0.5;
        if f.x < 0.0 || f.y < 0.0 || f.x > (self.w - 1) as f32 || f.y > (self.h - 1) as f32 {
            return [OUTSIDE; 3];
        }
        let (x0, y0) = (f.x.floor() as u32, f.y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (tx, ty) = (f.x - x0 as f32, f.y - y0 as f32);
        let g = |x: u32, y: u32| self.data[(y * self.w + x) as usize];
        let (a, b, c, d) = (g(x0, y0), g(x1, y0), g(x0, y1), g(x1, y1));
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[i] = (a[i] * (1.0 - tx) + b[i] * tx) * (1.0 - ty) + (c[i] * (1.0 - tx) + d[i] * tx) * ty;
        }
        out
    }

    pub fn surface_distance(&self, p: Vec2, s: Surface) -> f32 {
        self.sample(p)[channel(s)]
    }

    /// Bounds of texels where `s` is present.
    pub fn surface_bounds(&self, s: Surface) -> Option<(Vec2, Vec2)> {
        let c = channel(s);
        let (mut lo, mut hi) = (glam::UVec2::MAX, glam::UVec2::ZERO);
        for y in 0..self.h {
            for x in 0..self.w {
                if self.data[(y * self.w + x) as usize][c] > -0.02 {
                    lo = lo.min(glam::UVec2::new(x, y));
                    hi = hi.max(glam::UVec2::new(x, y));
                }
            }
        }
        (lo.x <= hi.x).then(|| (self.origin + lo.as_vec2() * self.texel, self.origin + (hi.as_vec2() + 1.0) * self.texel))
    }

    /// RGBA16F texels for upload (alpha unused).
    pub fn to_rgba16f(&self) -> Vec<half::f16> {
        let mut out = Vec::with_capacity(self.data.len() * 4);
        for t in &self.data {
            // Distances beyond 1 m carry no information for the shaders; clamping keeps f16 precise.
            for v in t {
                out.push(half::f16::from_f32(v.clamp(-4.0, 4.0)));
            }
            out.push(half::f16::ONE);
        }
        out
    }
}
