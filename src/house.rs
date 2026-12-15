//! The house behind the patio: two-storey rendered facade with recessed glazing and a clay-tile gable roof.
use crate::assets::{AssetStore, MaterialDesc, Part, Vertex};
use crate::scene::{add_box, tex_material, vtx};
use glam::{Vec2, Vec3, Vec4};
use std::path::Path;

/// Facade plane (outer face) and footprint.
pub const FZ: f32 = 6.0;
pub const X0: f32 = -10.0;
pub const X1: f32 = 8.5;
const BACK_Z: f32 = 14.0;
pub const EAVE_Y: f32 = 5.6;
/// Plane of the window glass; the renderer draws a planar reflection about it.
pub const GLASS_Z: f32 = FZ + 0.115;
const WALL_T: f32 = 0.3;
const PITCH_DEG: f32 = 38.0;
const OVERHANG: f32 = 0.45;
const GABLE_OVERHANG: f32 = 0.3;

struct Opening {
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    mullions: &'static [f32],
    transom: Option<f32>,
    sill: bool,
}

const OPENINGS: &[Opening] = &[
    // Sliding patio doors.
    Opening { x0: -2.0, x1: 2.0, y0: 0.06, y1: 2.35, mullions: &[0.0], transom: None, sill: false },
    // Ground-floor windows.
    Opening { x0: -6.6, x1: -4.4, y0: 0.85, y1: 2.35, mullions: &[-5.5], transom: Some(1.95), sill: true },
    Opening { x0: 4.2, x1: 6.4, y0: 0.85, y1: 2.35, mullions: &[5.3], transom: Some(1.95), sill: true },
    // Upstairs.
    Opening { x0: -6.2, x1: -4.8, y0: 3.25, y1: 4.75, mullions: &[], transom: None, sill: true },
    Opening { x0: -0.9, x1: 0.9, y0: 3.25, y1: 4.75, mullions: &[0.0], transom: None, sill: true },
    Opening { x0: 4.6, x1: 6.0, y0: 3.25, y1: 4.75, mullions: &[], transom: None, sill: true },
];

/// Quad with corners o, o+eu, o+eu+ev, o+ev; UVs in metres (v runs against `ev`).
fn quad(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, o: Vec3, eu: Vec3, ev: Vec3, n: Vec3) {
    let (un, vn) = (eu.normalize(), ev.normalize());
    let base = v.len() as u32;
    for p in [o, o + eu, o + eu + ev, o + ev] {
        v.push(vtx(p, n, Vec2::new(p.dot(un), -p.dot(vn))));
    }
    // Wind counter-clockwise around `n` (front faces drive the shading normal).
    if eu.cross(ev).dot(n) >= 0.0 {
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    } else {
        idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
}

/// Front wall face (normal -Z) with rectangular holes, plus the reveals of each hole.
fn facade_with_openings(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, y0: f32, y1: f32, reveal_depth: f32) {
    let mut xs: Vec<f32> = vec![X0, X1];
    for o in OPENINGS {
        xs.extend([o.x0, o.x1]);
    }
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    for w in xs.windows(2) {
        let (xa, xb) = (w[0], w[1]);
        let holes: Vec<&Opening> = OPENINGS.iter().filter(|o| o.x0 <= xa && o.x1 >= xb).collect();
        let mut ys = vec![y0, y1];
        for o in &holes {
            ys.extend([o.y0, o.y1]);
        }
        ys.sort_by(f32::total_cmp);
        ys.dedup();
        for h in ys.windows(2) {
            let (ya, yb) = (h[0], h[1]);
            let ym = (ya + yb) * 0.5;
            if holes.iter().any(|o| ym > o.y0 && ym < o.y1) {
                continue;
            }
            quad(v, idx, Vec3::new(xb, ya, FZ), Vec3::new(xa - xb, 0.0, 0.0), Vec3::new(0.0, yb - ya, 0.0), Vec3::NEG_Z);
        }
    }
    for o in OPENINGS {
        let d = Vec3::new(0.0, 0.0, reveal_depth);
        let (w, h) = (o.x1 - o.x0, o.y1 - o.y0);
        quad(v, idx, Vec3::new(o.x0, o.y0, FZ), d, Vec3::new(0.0, h, 0.0), Vec3::X);
        quad(v, idx, Vec3::new(o.x1, o.y0, FZ), d, Vec3::new(0.0, h, 0.0), Vec3::NEG_X);
        quad(v, idx, Vec3::new(o.x0, o.y1, FZ), Vec3::new(w, 0.0, 0.0), d, Vec3::NEG_Y);
        quad(v, idx, Vec3::new(o.x0, o.y0, FZ), Vec3::new(w, 0.0, 0.0), d, Vec3::Y);
    }
}

/// Returns the house parts, its bounds and sky-occluder spheres (centre.xyz, radius; opacity).
pub fn build(assets: &mut AssetStore, textures: &Path) -> (Vec<Part>, Vec3, Vec3, Vec<(Vec4, f32)>) {
    let tan_p = PITCH_DEG.to_radians().tan();
    let depth = BACK_Z - FZ;
    let ridge_z = FZ + depth * 0.5;
    let ridge_y = EAVE_Y + depth * 0.5 * tan_p;

    let plaster = tex_material(assets, &textures.join("painted_plaster_wall"), "house plaster", 2.0, 4096);
    let plaster = assets.add_material(MaterialDesc { base_factor: Vec4::new(1.0, 0.86, 0.7, 1.0), ..plaster });
    let roof = tex_material(assets, &textures.join("clay_roof_tiles_02"), "roof tiles", 2.5, 4096);
    let roof = assets.add_material(roof);
    let brick = tex_material(assets, &textures.join("brick_wall_02"), "plinth", 2.5, 4096);
    let brick = assets.add_material(MaterialDesc { base_factor: Vec4::new(0.75, 0.72, 0.7, 1.0), ..brick });
    let stone = tex_material(assets, &textures.join("rock_pitted_mossy"), "sills", 1.5, 4096);
    let stone = assets.add_material(MaterialDesc { base_factor: Vec4::new(0.45, 0.43, 0.4, 1.0), rough: 0.8, ..stone });
    let solid = |assets: &mut AssetStore, name: &str, c: Vec3, rough: f32, f0: f32| {
        assets.add_material(MaterialDesc {
            name: name.into(),
            base_factor: c.extend(1.0),
            rough,
            f0,
            ..Default::default()
        })
    };
    let frame = solid(assets, "window frames", Vec3::new(0.045, 0.047, 0.05), 0.35, 0.04);
    let glass = assets.add_material(MaterialDesc {
        name: "glass".into(),
        base_factor: Vec4::new(0.006, 0.008, 0.009, 1.0),
        rough: 0.02,
        f0: 0.07, // double glazing: four reflecting surfaces
        planar_mirror: true,
        ..Default::default()
    });
    let white = solid(assets, "fascia", Vec3::new(0.78, 0.78, 0.76), 0.5, 0.04);
    let gutter = solid(assets, "gutter", Vec3::new(0.06, 0.062, 0.065), 0.3, 0.05);
    let interior = solid(assets, "interior", Vec3::new(0.05, 0.045, 0.04), 0.9, 0.04);

    let mut parts = Vec::new();
    let mut mesh = |assets: &mut AssetStore, build: &dyn Fn(&mut Vec<Vertex>, &mut Vec<u32>), mat: usize| {
        let (mut v, mut i) = (Vec::new(), Vec::new());
        build(&mut v, &mut i);
        if !i.is_empty() {
            parts.push(assets.add_mesh(v, i, mat));
        }
    };

    // ---------------------------------------------------------------- walls
    mesh(
        assets,
        &|v, i| {
            facade_with_openings(v, i, 0.45, EAVE_Y, WALL_T);
            // Side walls with gables, back wall. Below 0.45 m the facade is the brick plinth.
            for (x, n) in [(X0, Vec3::NEG_X), (X1, Vec3::X)] {
                quad(v, i, Vec3::new(x, 0.0, FZ), Vec3::new(0.0, 0.0, depth), Vec3::new(0.0, EAVE_Y, 0.0), n);
                // Gable triangle (degenerate quad).
                let base = v.len() as u32;
                for p in [
                    Vec3::new(x, EAVE_Y, FZ),
                    Vec3::new(x, EAVE_Y, BACK_Z),
                    Vec3::new(x, ridge_y, ridge_z),
                ] {
                    v.push(vtx(p, n, Vec2::new(p.z, -p.y)));
                }
                if n.x < 0.0 {
                    i.extend_from_slice(&[base, base + 1, base + 2]);
                } else {
                    i.extend_from_slice(&[base, base + 2, base + 1]);
                }
            }
            quad(v, i, Vec3::new(X0, 0.0, BACK_Z), Vec3::new(X1 - X0, 0.0, 0.0), Vec3::new(0.0, EAVE_Y, 0.0), Vec3::Z);
        },
        plaster,
    );
    // Brick plinth either side of the patio door, slightly proud of the render.
    mesh(
        assets,
        &|v, i| {
            add_box(v, i, Vec3::new(X0 - 0.02, -0.1, FZ - 0.025), Vec3::new(-2.0, 0.45, FZ + 0.1));
            add_box(v, i, Vec3::new(2.0, -0.1, FZ - 0.025), Vec3::new(X1 + 0.02, 0.45, FZ + 0.1));
        },
        brick,
    );
    // Dark room volume behind the glass so the reveals never show the sky.
    mesh(
        assets,
        &|v, i| {
            quad(v, i, Vec3::new(X1, 0.0, FZ + WALL_T + 0.01), Vec3::new(X0 - X1, 0.0, 0.0), Vec3::new(0.0, EAVE_Y, 0.0), Vec3::NEG_Z);
        },
        interior,
    );

    // ---------------------------------------------------------------- glazing
    let fw = 0.065; // frame profile width
    let (fz0, fz1) = (FZ + 0.07, FZ + 0.16);
    mesh(
        assets,
        &|v, i| {
            for o in OPENINGS {
                add_box(v, i, Vec3::new(o.x0, o.y0, fz0), Vec3::new(o.x0 + fw, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x1 - fw, o.y0, fz0), Vec3::new(o.x1, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x0, o.y1 - fw, fz0), Vec3::new(o.x1, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x0, o.y0, fz0), Vec3::new(o.x1, o.y0 + fw * 1.4, fz1));
                for &m in o.mullions {
                    // Sliding panels overlap slightly in depth.
                    add_box(v, i, Vec3::new(m - fw, o.y0, fz0 - 0.01), Vec3::new(m + fw, o.y1, fz1));
                }
                if let Some(t) = o.transom {
                    add_box(v, i, Vec3::new(o.x0, t - fw * 0.5, fz0), Vec3::new(o.x1, t + fw * 0.5, fz1));
                }
            }
        },
        frame,
    );
    mesh(
        assets,
        &|v, i| {
            for o in OPENINGS {
                quad(v, i, Vec3::new(o.x1, o.y0, GLASS_Z), Vec3::new(o.x0 - o.x1, 0.0, 0.0), Vec3::new(0.0, o.y1 - o.y0, 0.0), Vec3::NEG_Z);
            }
        },
        glass,
    );
    // Stone sills and the door threshold.
    mesh(
        assets,
        &|v, i| {
            for o in OPENINGS {
                if o.sill {
                    add_box(v, i, Vec3::new(o.x0 - 0.05, o.y0 - 0.06, FZ - 0.06), Vec3::new(o.x1 + 0.05, o.y0, FZ + 0.08));
                } else {
                    add_box(v, i, Vec3::new(o.x0 - 0.05, -0.05, FZ - 0.12), Vec3::new(o.x1 + 0.05, o.y0, FZ + 0.08));
                }
            }
        },
        stone,
    );

    // ---------------------------------------------------------------- roof
    let rx0 = X0 - GABLE_OVERHANG;
    let rx1 = X1 + GABLE_OVERHANG;
    let len = rx1 - rx0;
    let thick = 0.18;
    // Eave point of each slope, and the direction up the slope.
    let slopes = [
        (Vec3::new(0.0, EAVE_Y - OVERHANG * tan_p, FZ - OVERHANG), Vec3::new(0.0, ridge_y, ridge_z)),
        (Vec3::new(0.0, EAVE_Y - OVERHANG * tan_p, BACK_Z + OVERHANG), Vec3::new(0.0, ridge_y, ridge_z)),
    ];
    mesh(
        assets,
        &|v, i| {
            for (eave, ridge) in slopes {
                let up = ridge - eave;
                let n = Vec3::new(0.0, up.z.abs(), -up.z.signum() * up.y).normalize();
                let n = if n.y < 0.0 { -n } else { n };
                // Tiles sit `thick` above the wall plate line.
                let o = Vec3::new(rx0, eave.y, eave.z) + n * thick;
                quad(v, i, o, Vec3::new(len, 0.0, 0.0), up, n);
            }
        },
        roof,
    );
    // Ridge cap.
    mesh(
        assets,
        &|v, i| {
            let top = ridge_y + thick / PITCH_DEG.to_radians().cos();
            add_box(v, i, Vec3::new(rx0, top - 0.08, ridge_z - 0.14), Vec3::new(rx1, top + 0.06, ridge_z + 0.14));
        },
        roof,
    );
    // Soffits, fascias and barge boards in white.
    mesh(
        assets,
        &|v, i| {
            for (eave, ridge) in slopes {
                let up = ridge - eave;
                let n = Vec3::new(0.0, up.z.abs(), -up.z.signum() * up.y).normalize();
                let n = if n.y < 0.0 { -n } else { n };
                // Sloped soffit under the overhang.
                quad(v, i, Vec3::new(rx0, eave.y, eave.z), Vec3::new(len, 0.0, 0.0), up, -n);
                // Fascia board on the eave edge.
                let fz = eave.z;
                let (za, zb) = if fz < ridge_z { (fz - 0.03, fz + 0.01) } else { (fz - 0.01, fz + 0.03) };
                add_box(v, i, Vec3::new(rx0, eave.y - 0.04, za), Vec3::new(rx1, eave.y + thick + 0.06, zb));
                // Barge boards along the gable edges.
                for x in [rx0, rx1] {
                    let o = Vec3::new(x, eave.y - 0.04, eave.z);
                    let side = if x < 0.0 { Vec3::NEG_X } else { Vec3::X };
                    quad(v, i, o, up, n * (thick + 0.12), side);
                }
            }
        },
        white,
    );
    // Gutters and a downpipe.
    mesh(
        assets,
        &|v, i| {
            for (eave, _) in slopes {
                let outward = if eave.z < ridge_z { -1.0 } else { 1.0 };
                let gz = eave.z + outward * 0.1;
                let (za, zb) = (gz.min(gz - outward * 0.12), gz.max(gz - outward * 0.12));
                add_box(v, i, Vec3::new(rx0 + 0.05, eave.y - 0.06, za), Vec3::new(rx1 - 0.05, eave.y + 0.06, zb));
            }
            // Downpipe: drop from the gutter, swan-neck back to the wall, then down to the ground.
            let px = X1 - 0.25;
            let gz = FZ - OVERHANG - 0.04;
            let eave_y = EAVE_Y - OVERHANG * tan_p;
            add_box(v, i, Vec3::new(px - 0.04, EAVE_Y - 0.7, gz - 0.04), Vec3::new(px + 0.04, eave_y, gz + 0.04));
            add_box(v, i, Vec3::new(px - 0.04, EAVE_Y - 0.7, gz - 0.04), Vec3::new(px + 0.04, EAVE_Y - 0.6, FZ - 0.02));
            add_box(v, i, Vec3::new(px - 0.04, 0.0, FZ - 0.1), Vec3::new(px + 0.04, EAVE_Y - 0.6, FZ - 0.02));
            // Wall lantern beside the patio doors.
            add_box(v, i, Vec3::new(2.3, 1.95, FZ - 0.14), Vec3::new(2.48, 2.3, FZ));
        },
        gutter,
    );

    let bmin = Vec3::new(rx0 - 0.1, -0.15, FZ - OVERHANG - 0.3);
    let bmax = Vec3::new(rx1 + 0.1, ridge_y + 0.5, BACK_Z + OVERHANG + 0.3);

    // Large soft occluders: the house blocks part of the sky for the patio.
    let mut occ = Vec::new();
    for x in [-8.0, -4.5, -1.0, 2.5, 6.0] {
        occ.push((Vec4::new(x, 2.0, FZ + 2.0, 2.0), 0.6));
    }
    (parts, bmin, bmax, occ)
}
