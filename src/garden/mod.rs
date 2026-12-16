//! Data-driven gardens: a garden is described by a JSONC file in `gardens/` (see
//! `gardens/villa.jsonc`), parsed into [`spec::GardenSpec`] and built into a renderable [`Scene`].
//!
//! Adding a new kind of object: add a variant to [`spec::Object`], write a builder module that
//! emits geometry/instances into the [`build::BuildContext`], and dispatch to it in `build.rs`.
mod bark;
pub mod build;
mod cottage;
mod fence;
mod forest;
pub mod ground_map;
mod hedge;
mod house;
mod leafspray;
mod lod;
mod meadow;
mod mesh;
mod model;
mod road;
mod scatter;
pub mod spec;
mod stones;
pub mod terrain;
mod tree;
mod wall;

use anyhow::{Context, Result};
use glam::{Vec3, Vec4};
use std::path::{Path, PathBuf};

pub use build::build_scene;
pub use ground_map::GroundMap;
pub use spec::GardenSpec;

pub const DEFAULT_GARDEN: &str = "villa";

/// Resolve `--garden`: a path to a file, or a name in `<root>/gardens/`.
pub fn resolve(root: &Path, name_or_path: &str) -> PathBuf {
    let p = PathBuf::from(name_or_path);
    if p.extension().is_some() || p.components().count() > 1 {
        return p;
    }
    root.join("gardens").join(format!("{name_or_path}.jsonc"))
}

pub fn list(root: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(root.join("gardens")) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "jsonc" || x == "json") {
                let name = p.file_stem().unwrap().to_string_lossy().to_string();
                let desc = load(&p).map(|g| format!("{} — {}", g.name, g.description)).unwrap_or_else(|e| format!("(invalid: {e:#})"));
                out.push((name, desc));
            }
        }
    }
    out.sort();
    out
}

pub fn load(path: &Path) -> Result<GardenSpec> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading garden file {}", path.display()))?;
    let json = strip_jsonc(&text);
    serde_json::from_str(&json).with_context(|| format!("parsing garden file {}", path.display()))
}

/// JSON with comments (`//`, `/* */`) and trailing commas -> plain JSON. Removed characters are
/// replaced by spaces so error line/column numbers still match the original file.
pub fn strip_jsonc(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            let start = i;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
            out.extend_from_slice(&b[start..i]);
        } else if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                out.push(b' ');
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                i += 1;
            }
            out.extend_from_slice(b"  ");
            i = (i + 2).min(b.len());
        } else {
            out.push(c);
            i += 1;
        }
    }
    // Trailing commas: a comma followed (after whitespace) by } or ].
    let mut j = out.len();
    let mut next_close = false;
    while j > 0 {
        j -= 1;
        match out[j] {
            b'}' | b']' => next_close = true,
            b',' if next_close => out[j] = b' ',
            b' ' | b'\t' | b'\r' | b'\n' => {}
            b'"' => {
                // Skip back over a string literal so commas inside strings are kept.
                next_close = false;
                while j > 0 {
                    j -= 1;
                    if out[j] == b'"' && (j == 0 || out[j - 1] != b'\\') {
                        break;
                    }
                }
            }
            _ => next_close = false,
        }
    }
    String::from_utf8(out).expect("utf8 preserved")
}

/// Small deterministic PRNG (PCG32).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    pub fn u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }
    pub fn f(&mut self) -> f32 {
        (self.u32() >> 8) as f32 / 16777216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn unit(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(self.range(-1.0, 1.0), self.range(-1.0, 1.0), self.range(-1.0, 1.0));
            let l = v.length_squared();
            if l > 1e-4 && l <= 1.0 {
                return v / l.sqrt();
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceGpu {
    pub model: [[f32; 4]; 4],
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LeafGpu {
    pub pos_len: [f32; 4],
    pub rot: [f32; 4],
    pub color: [f32; 4],
    pub extra: [f32; 4],
}

pub struct Draw {
    /// (prefab, maximum camera distance), most detailed first; all share the instances.
    pub lods: Vec<(usize, f32)>,
    pub first_instance: u32,
    pub count: u32,
    /// World bounds of the instances.
    pub lo: Vec3,
    pub hi: Vec3,
}

/// A flat reflective surface (window glass) rendered with a planar reflection.
#[derive(Clone, Copy, Debug)]
pub struct MirrorPlane {
    /// Unit normal pointing towards the viewer side.
    pub normal: Vec3,
    /// Mirror plane: `normal · p = d_glass`.
    pub d_glass: f32,
    /// Geometry behind `normal · p < d_clip` is clipped from the reflection.
    pub d_clip: f32,
    /// World bounds of the reflective area (visibility test).
    pub lo: Vec3,
    pub hi: Vec3,
}

pub struct GroundTextures {
    pub lawn: (PathBuf, f32),
    pub soil: (PathBuf, f32),
    pub paving: (PathBuf, f32),
}

pub struct GrassSetup {
    pub origin: glam::Vec2,
    pub size: glam::Vec2,
    pub cell: f32,
    pub height: f32,
    pub lod_distance: f32,
}

pub struct Scene {
    pub instances: Vec<InstanceGpu>,
    pub draws: Vec<Draw>,
    pub leaves: Vec<LeafGpu>,
    /// Sky occluders: (centre.xyz, radius), opacity.
    pub occluders: Vec<(Vec4, f32)>,
    /// Grass exclusion discs: (x, z, radius, softness).
    pub exclusions: Vec<Vec4>,
    pub mirror: Option<MirrorPlane>,
    pub ground_map: GroundMap,
    pub ground: GroundTextures,
    pub grass: GrassSetup,
    /// World bounds of everything, for the whole-scene shadow cascade.
    pub bounds: (Vec3, Vec3),
}
