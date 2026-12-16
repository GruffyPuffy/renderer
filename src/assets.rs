//! Asset loading: images (with CPU mip generation), glTF models, procedural mesh storage.
use anyhow::{Context, Result};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexKind {
    Srgb,
    Normal,
    Linear,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TexRequest {
    pub path: PathBuf,
    pub kind: TexKind,
    pub alpha: Option<PathBuf>,
    pub max_size: u32,
}

pub struct ImageData {
    pub w: u32,
    pub h: u32,
    pub kind: TexKind,
    pub mips: Vec<Vec<u8>>,
}

fn srgb_to_linear_lut() -> [f32; 256] {
    let mut t = [0.0; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let c = i as f32 / 255.0;
        *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    }
    t
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Coverage at alpha cutoff 0.5.
fn coverage(rgba: &[u8], cutoff: u8) -> f32 {
    let n = rgba.len() / 4;
    let c = rgba.chunks_exact(4).filter(|p| p[3] >= cutoff).count();
    c as f32 / n.max(1) as f32
}

/// Rescale alpha so that the alpha-tested coverage matches the base level (prevents foliage
/// from thinning out in the distance).
fn preserve_coverage(rgba: &mut [u8], target: f32) {
    let mut hist = [0u32; 256];
    for p in rgba.chunks_exact(4) {
        hist[p[3] as usize] += 1;
    }
    let n = (rgba.len() / 4) as f32;
    let want = (target * n) as u32;
    let mut acc = 0u32;
    let mut q = 255usize;
    loop {
        acc += hist[q];
        if acc >= want || q == 1 {
            break;
        }
        q -= 1;
    }
    let scale = 128.0 / q.max(1) as f32;
    for p in rgba.chunks_exact_mut(4) {
        p[3] = (p[3] as f32 * scale).min(255.0) as u8;
    }
}

fn downsample(src: &[u8], w: u32, h: u32, kind: TexKind, lut: &[f32; 256]) -> Vec<u8> {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    out.par_chunks_mut((nw * 4) as usize).enumerate().for_each(|(y, row)| {
        let y = y as u32;
        for x in 0..nw {
            let xs = [(2 * x).min(w - 1), (2 * x + 1).min(w - 1)];
            let ys = [(2 * y).min(h - 1), (2 * y + 1).min(h - 1)];
            let mut acc = [0.0f32; 4];
            for &sy in &ys {
                for &sx in &xs {
                    let i = ((sy * w + sx) * 4) as usize;
                    for c in 0..4 {
                        let v = src[i + c];
                        acc[c] += match (kind, c) {
                            (TexKind::Srgb, 0..=2) => lut[v as usize],
                            (TexKind::Normal, 0..=2) => v as f32 / 255.0 * 2.0 - 1.0,
                            _ => v as f32 / 255.0,
                        };
                    }
                }
            }
            for a in &mut acc {
                *a *= 0.25;
            }
            let o = (x * 4) as usize;
            match kind {
                TexKind::Srgb => {
                    for c in 0..3 {
                        row[o + c] = linear_to_srgb(acc[c]);
                    }
                }
                TexKind::Normal => {
                    let n = Vec3::new(acc[0], acc[1], acc[2]).normalize_or(Vec3::Z);
                    row[o] = ((n.x * 0.5 + 0.5) * 255.0 + 0.5) as u8;
                    row[o + 1] = ((n.y * 0.5 + 0.5) * 255.0 + 0.5) as u8;
                    row[o + 2] = ((n.z * 0.5 + 0.5) * 255.0 + 0.5) as u8;
                }
                TexKind::Linear => {
                    for c in 0..3 {
                        row[o + c] = (acc[c] * 255.0 + 0.5) as u8;
                    }
                }
            }
            row[o + 3] = (acc[3] * 255.0 + 0.5) as u8;
        }
    });
    out
}

pub fn load_image(req: &TexRequest) -> Result<ImageData> {
    let img = image::open(&req.path).with_context(|| format!("loading {}", req.path.display()))?;
    let mut rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let has_alpha = req.alpha.is_some();
    if let Some(ap) = &req.alpha {
        let a = image::open(ap).with_context(|| format!("loading {}", ap.display()))?;
        let a = a.resize_exact(w, h, image::imageops::FilterType::Triangle).to_luma8();
        for (p, av) in rgba.pixels_mut().zip(a.pixels()) {
            p.0[3] = av.0[0];
        }
    }
    let lut = srgb_to_linear_lut();
    let mut mips = vec![rgba.into_raw()];
    let (mut cw, mut ch) = (w, h);
    let cov = if has_alpha { coverage(&mips[0], 128) } else { 0.0 };
    while cw > 1 || ch > 1 {
        let mut next = downsample(mips.last().unwrap(), cw, ch, req.kind, &lut);
        cw = (cw / 2).max(1);
        ch = (ch / 2).max(1);
        if has_alpha {
            preserve_coverage(&mut next, cov);
        }
        mips.push(next);
    }
    // Drop levels above the size limit.
    let (mut w, mut h) = (w, h);
    while w.max(h) > req.max_size && mips.len() > 1 {
        mips.remove(0);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    Ok(ImageData { w, h, kind: req.kind, mips })
}

pub fn load_images_parallel(reqs: &[TexRequest]) -> Result<Vec<ImageData>> {
    reqs.par_iter().map(load_image).collect()
}

// ---------------------------------------------------------------------------------- meshes

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct MaterialDesc {
    pub name: String,
    pub base_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    pub arm_tex: Option<usize>,
    pub base_factor: Vec4,
    pub uv_scale: Vec2,
    pub uv_offset: Vec2,
    pub rough: f32,
    pub metal: f32,
    pub normal_scale: f32,
    pub cutoff: f32,
    pub uv_set: u32,
    pub translucency: f32,
    pub world_uv_scale: f32,
    pub ao_strength: f32,
    pub trans_tint: Vec3,
    pub f0: f32,
    pub alpha_test: bool,
    pub double_sided: bool,
    /// Flat glass that samples the planar reflection instead of the environment map.
    pub planar_mirror: bool,
    /// Bend shading normals towards +y (grass cards: lit like a canopy, not like flat cards).
    pub up_bias: f32,
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_tex: None,
            normal_tex: None,
            arm_tex: None,
            base_factor: Vec4::ONE,
            uv_scale: Vec2::ONE,
            uv_offset: Vec2::ZERO,
            rough: 1.0,
            metal: 0.0,
            normal_scale: 1.0,
            cutoff: 0.5,
            uv_set: 0,
            translucency: 0.0,
            world_uv_scale: 0.0,
            ao_strength: 1.0,
            trans_tint: Vec3::ONE,
            f0: 0.04,
            alpha_test: false,
            double_sided: false,
            planar_mirror: false,
            up_bias: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub material: usize,
}

#[derive(Clone, Debug)]
pub struct Prefab {
    #[allow(dead_code)]
    pub name: String,
    pub parts: Vec<Part>,
    pub bmin: Vec3,
    pub bmax: Vec3,
    /// Bounds of alpha-tested (foliage) geometry; used for canopy occluders.
    pub fmin: Vec3,
    pub fmax: Vec3,
}

#[derive(Default)]
pub struct AssetStore {
    pub tex_requests: Vec<TexRequest>,
    tex_index: HashMap<TexRequest, usize>,
    pub materials: Vec<MaterialDesc>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub prefabs: Vec<Prefab>,
}

impl AssetStore {
    pub fn texture(&mut self, path: impl Into<PathBuf>, kind: TexKind, alpha: Option<PathBuf>, max_size: u32) -> usize {
        let req = TexRequest { path: path.into(), kind, alpha, max_size };
        if let Some(&i) = self.tex_index.get(&req) {
            return i;
        }
        let i = self.tex_requests.len();
        self.tex_requests.push(req.clone());
        self.tex_index.insert(req, i);
        i
    }

    pub fn add_material(&mut self, m: MaterialDesc) -> usize {
        self.materials.push(m);
        self.materials.len() - 1
    }

    /// Append a mesh (tangents are generated from uv0) and return a part.
    pub fn add_mesh(&mut self, mut verts: Vec<Vertex>, idx: Vec<u32>, material: usize) -> Part {
        generate_tangents(&mut verts, &idx);
        let part = Part {
            first_index: self.indices.len() as u32,
            index_count: idx.len() as u32,
            base_vertex: self.vertices.len() as i32,
            material,
        };
        self.vertices.extend(verts);
        self.indices.extend(idx);
        part
    }

    /// Drop the geometry of prefabs not in `used` (sorted) and repack the buffers.
    pub fn compact(&mut self, used: &[usize]) {
        let (old_v, old_i) = (std::mem::take(&mut self.vertices), std::mem::take(&mut self.indices));
        let before = old_v.len();
        for (k, pf) in self.prefabs.iter_mut().enumerate() {
            let keep = used.binary_search(&k).is_ok();
            if !keep {
                pf.parts.clear();
                continue;
            }
            for p in &mut pf.parts {
                let idx = &old_i[p.first_index as usize..(p.first_index + p.index_count) as usize];
                let (lo, hi) = idx.iter().fold((u32::MAX, 0), |(a, b), &i| (a.min(i), b.max(i)));
                let first_index = self.indices.len() as u32;
                let base_vertex = self.vertices.len() as i32;
                if !idx.is_empty() {
                    let b = p.base_vertex as usize;
                    self.vertices.extend_from_slice(&old_v[b + lo as usize..=b + hi as usize]);
                    self.indices.extend(idx.iter().map(|i| i - lo));
                }
                p.first_index = first_index;
                p.base_vertex = base_vertex;
            }
        }
        log::info!("geometry: {} of {before} vertices in use, {} indices", self.vertices.len(), self.indices.len());
    }

    pub fn add_prefab(&mut self, name: &str, parts: Vec<Part>, bmin: Vec3, bmax: Vec3, fmin: Vec3, fmax: Vec3) -> usize {
        self.prefabs.push(Prefab { name: name.to_string(), parts, bmin, bmax, fmin, fmax });
        self.prefabs.len() - 1
    }

    /// Load a glTF file. With `split_roots`, every root node becomes its own prefab (centred
    /// on its own origin), which is how Poly Haven packs plant variants.
    pub fn load_gltf(&mut self, path: &Path, split_roots: bool) -> Result<Vec<usize>> {
        let base = path.parent().unwrap().to_path_buf();
        let gltf = gltf::Gltf::open(path).with_context(|| format!("opening {}", path.display()))?;
        let buffers = gltf::import_buffers(&gltf.document, Some(&base), gltf.blob.clone())?;
        let doc = &gltf.document;

        let mut mat_map: HashMap<Option<usize>, usize> = HashMap::new();
        let scene = doc.default_scene().or_else(|| doc.scenes().next()).context("no scene")?;
        let roots: Vec<gltf::Node> = scene.nodes().collect();
        let groups: Vec<Vec<gltf::Node>> =
            if split_roots { roots.iter().map(|n| vec![n.clone()]).collect() } else { vec![roots.clone()] };

        let mut out = Vec::new();
        for group in groups {
            let mut parts = Vec::new();
            let mut bmin = Vec3::splat(f32::MAX);
            let mut bmax = Vec3::splat(f32::MIN);
            let mut fmin = Vec3::splat(f32::MAX);
            let mut fmax = Vec3::splat(f32::MIN);
            let name = group[0].name().unwrap_or("node").to_string();
            for root in &group {
                let mut m = Mat4::from_cols_array_2d(&root.transform().matrix());
                if split_roots {
                    m.w_axis = Vec4::new(0.0, 0.0, 0.0, 1.0);
                }
                let mut stack = vec![(root.clone(), m)];
                while let Some((node, xf)) = stack.pop() {
                    for c in node.children() {
                        let cm = xf * Mat4::from_cols_array_2d(&c.transform().matrix());
                        stack.push((c, cm));
                    }
                    let Some(mesh) = node.mesh() else { continue };
                    let nmat = Mat3::from_mat4(xf).inverse().transpose();
                    for prim in mesh.primitives() {
                        let reader = prim.reader(|b| Some(&buffers[b.index()]));
                        let Some(pos) = reader.read_positions() else { continue };
                        let pos: Vec<Vec3> = pos.map(|p| xf.transform_point3(Vec3::from(p))).collect();
                        let nrm: Vec<Vec3> = match reader.read_normals() {
                            Some(n) => n.map(|n| (nmat * Vec3::from(n)).normalize_or(Vec3::Y)).collect(),
                            None => vec![Vec3::Y; pos.len()],
                        };
                        let uv0: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                            Some(t) => t.into_f32().collect(),
                            None => vec![[0.0; 2]; pos.len()],
                        };
                        let uv1: Vec<[f32; 2]> = match reader.read_tex_coords(1) {
                            Some(t) => t.into_f32().collect(),
                            None => uv0.clone(),
                        };
                        let idx: Vec<u32> = match reader.read_indices() {
                            Some(i) => i.into_u32().collect(),
                            None => (0..pos.len() as u32).collect(),
                        };
                        let key = prim.material().index();
                        let mat = match mat_map.get(&key) {
                            Some(&m) => m,
                            None => {
                                let md = self.convert_material(&prim.material(), &base);
                                let id = self.add_material(md);
                                mat_map.insert(key, id);
                                id
                            }
                        };
                        let uv_set = self.materials[mat].uv_set;
                        let verts: Vec<Vertex> = (0..pos.len())
                            .map(|i| Vertex {
                                pos: pos[i].into(),
                                normal: nrm[i].into(),
                                tangent: [1.0, 0.0, 0.0, 1.0],
                                uv0: uv0[i],
                                uv1: uv1[i],
                            })
                            .collect();
                        for p in &pos {
                            bmin = bmin.min(*p);
                            bmax = bmax.max(*p);
                            if self.materials[mat].alpha_test {
                                fmin = fmin.min(*p);
                                fmax = fmax.max(*p);
                            }
                        }
                        let mut verts = verts;
                        if uv_set == 1 {
                            // Tangent generation works on uv0; swap temporarily.
                            for v in &mut verts {
                                std::mem::swap(&mut v.uv0, &mut v.uv1);
                            }
                            generate_tangents(&mut verts, &idx);
                            for v in &mut verts {
                                std::mem::swap(&mut v.uv0, &mut v.uv1);
                            }
                            let part = Part {
                                first_index: self.indices.len() as u32,
                                index_count: idx.len() as u32,
                                base_vertex: self.vertices.len() as i32,
                                material: mat,
                            };
                            self.vertices.extend(verts);
                            self.indices.extend(idx);
                            parts.push(part);
                        } else {
                            parts.push(self.add_mesh(verts, idx, mat));
                        }
                    }
                }
            }
            if fmin.x > fmax.x {
                fmin = bmin;
                fmax = bmax;
            }
            log::info!("prefab {name}: {} parts, bounds {bmin:?}..{bmax:?}", parts.len());
            out.push(self.add_prefab(&name, parts, bmin, bmax, fmin, fmax));
        }
        Ok(out)
    }

    fn convert_material(&mut self, m: &gltf::Material, base: &Path) -> MaterialDesc {
        let pbr = m.pbr_metallic_roughness();
        let mut md = MaterialDesc { name: m.name().unwrap_or("").to_string(), ..Default::default() };
        md.base_factor = Vec4::from(pbr.base_color_factor());
        md.rough = pbr.roughness_factor();
        md.metal = pbr.metallic_factor();
        md.double_sided = m.double_sided();
        md.alpha_test = !matches!(m.alpha_mode(), gltf::material::AlphaMode::Opaque);
        md.cutoff = m.alpha_cutoff().unwrap_or(0.5).max(0.3);

        let uri_of = |t: &gltf::Texture| -> Option<(PathBuf, String)> {
            let img = t.source();
            match img.source() {
                gltf::image::Source::Uri { uri, .. } => Some((base.join(uri), img.name().unwrap_or("").to_string())),
                _ => None,
            }
        };
        if let Some(info) = pbr.base_color_texture() {
            md.uv_set = info.tex_coord();
            if let Some(t) = info.texture_transform() {
                md.uv_scale = Vec2::from(t.scale());
                md.uv_offset = Vec2::from(t.offset());
            }
            if let Some((path, name)) = uri_of(&info.texture()) {
                let mut alpha = None;
                if md.alpha_test {
                    let tex_dir = path.parent().unwrap().to_path_buf();
                    let mut cands = Vec::new();
                    if let Some((_, a)) = name.split_once('-') {
                        cands.push(tex_dir.join(format!("{a}_2k.png")));
                    }
                    let stem = path.file_name().unwrap().to_string_lossy().replace("_diff_2k.jpg", "");
                    cands.push(tex_dir.join(format!("{stem}_alpha_2k.png")));
                    cands.push(tex_dir.join(format!("{stem}_opacity_2k.png")));
                    alpha = cands.into_iter().find(|p| p.exists());
                    if alpha.is_none() {
                        log::warn!("no alpha map found for {}", path.display());
                    }
                }
                md.base_tex = Some(self.texture(path, TexKind::Srgb, alpha, 2048));
            }
        }
        if let Some(n) = m.normal_texture() {
            md.normal_scale = n.scale();
            if let Some((path, _)) = uri_of(&n.texture()) {
                md.normal_tex = Some(self.texture(path, TexKind::Normal, None, 2048));
            }
        }
        if let Some(info) = pbr.metallic_roughness_texture() {
            if let Some((path, _)) = uri_of(&info.texture()) {
                md.arm_tex = Some(self.texture(path, TexKind::Linear, None, 2048));
            }
        }
        if md.alpha_test {
            // Thin foliage: transmits a yellow-green fraction of the light.
            md.translucency = 0.55;
            md.trans_tint = Vec3::new(1.0, 1.05, 0.45);
            md.double_sided = true;
            md.ao_strength = 0.6;
        }
        md
    }
}

/// Per-vertex tangents from uv0 (top-left UV origin, glTF/GL normal maps).
pub fn generate_tangents(verts: &mut [Vertex], idx: &[u32]) {
    let n = verts.len();
    let mut tan = vec![Vec3::ZERO; n];
    let mut bit = vec![Vec3::ZERO; n];
    for tri in idx.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from(verts[a].pos);
        let p1 = Vec3::from(verts[b].pos);
        let p2 = Vec3::from(verts[c].pos);
        let t0 = Vec2::from(verts[a].uv0);
        let t1 = Vec2::from(verts[b].uv0);
        let t2 = Vec2::from(verts[c].uv0);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d1 = t1 - t0;
        let d2 = t2 - t0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if det.abs() < 1e-12 {
            continue;
        }
        let r = 1.0 / det;
        let dpdu = (e1 * d2.y - e2 * d1.y) * r;
        let dpdv = (e2 * d1.x - e1 * d2.x) * r;
        for &v in &[a, b, c] {
            tan[v] += dpdu;
            bit[v] += dpdv;
        }
    }
    for (i, v) in verts.iter_mut().enumerate() {
        let nn = Vec3::from(v.normal);
        let mut t = tan[i] - nn * nn.dot(tan[i]);
        if t.length_squared() < 1e-14 {
            t = nn.any_orthonormal_vector();
        }
        let t = t.normalize();
        // Texture v points down (top-left origin) so the bitangent of a GL normal map is -dP/dv.
        let w = if nn.cross(t).dot(bit[i]) < 0.0 { 1.0 } else { -1.0 };
        v.tangent = [t.x, t.y, t.z, w];
    }
}
