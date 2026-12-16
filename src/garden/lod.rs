//! Automatic levels of detail for heavy glTF plants (Poly Haven's photoscanned trees have
//! millions of needle and twig triangles).
//!
//! * Foliage parts (alpha-tested, or named like twigs/needles) are thinned: the mesh is split
//!   into connected pieces (cards, sprigs, needles), a random `keep` fraction survives and each
//!   survivor grows about its centre so the crown keeps its coverage.
//! * Solid parts (trunk, branches) are simplified by vertex clustering on a grid of `cell`
//!   metres; texture seams stay separate because the UV cell is part of the key.
use crate::assets::{AssetStore, Part, Vertex};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

fn part_mesh(a: &AssetStore, p: &Part) -> (Vec<Vertex>, Vec<u32>) {
    let idx = &a.indices[p.first_index as usize..(p.first_index + p.index_count) as usize];
    let (mut lo, mut hi) = (u32::MAX, 0);
    for &i in idx {
        lo = lo.min(i);
        hi = hi.max(i);
    }
    if idx.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let b = p.base_vertex as usize;
    let verts = a.vertices[b + lo as usize..=b + hi as usize].to_vec();
    (verts, idx.iter().map(|i| i - lo).collect())
}

fn is_foliage(a: &AssetStore, p: &Part) -> bool {
    let m = &a.materials[p.material];
    let n = m.name.to_lowercase();
    m.alpha_test || n.contains("twig") || n.contains("needle") || n.contains("leaf") || n.contains("leaves")
}

fn hash(x: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

fn find(p: &mut [u32], mut x: u32) -> u32 {
    while p[x as usize] != x {
        p[x as usize] = p[p[x as usize] as usize];
        x = p[x as usize];
    }
    x
}

/// Keep a random `keep` fraction of the connected pieces, enlarged about their centres.
fn thin(v: &[Vertex], idx: &[u32], keep: f32, seed: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut parent: Vec<u32> = (0..v.len() as u32).collect();
    for t in idx.chunks_exact(3) {
        let a = find(&mut parent, t[0]);
        for &o in &t[1..] {
            let b = find(&mut parent, o);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    let mut centre: HashMap<u32, (Vec3, f32)> = HashMap::new();
    for i in 0..v.len() as u32 {
        let r = find(&mut parent, i);
        let e = centre.entry(r).or_insert((Vec3::ZERO, 0.0));
        e.0 += Vec3::from(v[i as usize].pos);
        e.1 += 1.0;
    }
    let grow = keep.powf(-0.5).min(4.0);
    let mut remap = vec![u32::MAX; v.len()];
    let (mut ov, mut oi) = (Vec::new(), Vec::new());
    for t in idx.chunks_exact(3) {
        let r = find(&mut parent, t[0]);
        if hash(r ^ seed) >= keep {
            continue;
        }
        let (sum, n) = centre.get(&r).copied().unwrap_or((Vec3::from(v[t[0] as usize].pos), 1.0));
        let c = sum / n;
        for &k in t {
            if remap[k as usize] == u32::MAX {
                remap[k as usize] = ov.len() as u32;
                let mut x = v[k as usize];
                x.pos = (c + (Vec3::from(x.pos) - c) * grow).into();
                ov.push(x);
            }
            oi.push(remap[k as usize]);
        }
    }
    (ov, oi)
}

/// Vertex clustering: merge vertices that share a grid cell (and UV cell).
fn cluster(v: &[Vertex], idx: &[u32], cell: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut map: HashMap<(i32, i32, i32, i32, i32), u32> = HashMap::new();
    let mut acc: Vec<(Vec3, Vec3, Vertex, f32)> = Vec::new();
    let mut remap = Vec::with_capacity(v.len());
    for x in v {
        let p = Vec3::from(x.pos);
        let q = (p / cell).floor();
        let uv = (Vec2::from(x.uv0) * 2.0).floor();
        let key = (q.x as i32, q.y as i32, q.z as i32, uv.x as i32, uv.y as i32);
        let id = *map.entry(key).or_insert_with(|| {
            acc.push((Vec3::ZERO, Vec3::ZERO, *x, 0.0));
            acc.len() as u32 - 1
        });
        let a = &mut acc[id as usize];
        a.0 += p;
        a.1 += Vec3::from(x.normal);
        a.3 += 1.0;
        remap.push(id);
    }
    let ov: Vec<Vertex> = acc
        .into_iter()
        .map(|(p, n, mut x, c)| {
            x.pos = (p / c).into();
            x.normal = n.normalize_or(Vec3::from(x.normal)).into();
            x
        })
        .collect();
    let mut oi = Vec::with_capacity(idx.len() / 4);
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]);
        if a != b && b != c && a != c {
            oi.extend_from_slice(&[a, b, c]);
        }
    }
    (ov, oi)
}

/// A simplified copy of `prefab`.
pub fn simplify(a: &mut AssetStore, prefab: usize, keep: f32, cell: f32) -> usize {
    let pf = a.prefabs[prefab].clone();
    let mut parts = Vec::new();
    let (mut tris0, mut tris1) = (0, 0);
    for (k, p) in pf.parts.iter().enumerate() {
        let (v, i) = part_mesh(a, p);
        tris0 += i.len() / 3;
        let (v, i) = if is_foliage(a, p) { thin(&v, &i, keep, k as u32 * 7919 + prefab as u32) } else { cluster(&v, &i, cell) };
        tris1 += i.len() / 3;
        if !i.is_empty() {
            parts.push(a.add_mesh(v, i, p.material));
        }
    }
    log::info!("lod of {}: keep {keep}, cell {cell} m: {tris0} -> {tris1} triangles", pf.name);
    a.add_prefab(&format!("{} lod", pf.name), parts, pf.bmin, pf.bmax, pf.fmin, pf.fmax)
}
