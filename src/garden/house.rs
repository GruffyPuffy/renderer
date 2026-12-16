//! Procedural house: rendered facade with recessed glazing and a clay-tile gable roof.
//! Built in local space (facade outer face on z = 0 facing -z, centred on x = 0, the house
//! extending towards +z) and placed with the spec's position and yaw.
use super::build::BuildContext;
use super::mesh::{Frame, add_box, material, quad, solid, vtx};
use super::spec::HouseSpec;
use super::MirrorPlane;
use crate::assets::{MaterialDesc, Vertex};
use glam::{Vec2, Vec3, Vec4};

/// Glass sits this far behind the facade's outer face.
const GLASS_DEPTH: f32 = 0.115;

struct Opening {
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    mullions: Vec<f32>,
    transom: Option<f32>,
    sill: bool,
}

struct Dims {
    x0: f32,
    x1: f32,
    back: f32,
    eave: f32,
    wall_t: f32,
    openings: Vec<Opening>,
}

/// Front wall face (normal -Z) with rectangular holes, plus the reveals of each hole.
fn facade_with_openings(d: &Dims, v: &mut Vec<Vertex>, idx: &mut Vec<u32>, y0: f32, y1: f32) {
    let mut xs: Vec<f32> = vec![d.x0, d.x1];
    for o in &d.openings {
        xs.extend([o.x0, o.x1]);
    }
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    for w in xs.windows(2) {
        let (xa, xb) = (w[0], w[1]);
        let holes: Vec<&Opening> = d.openings.iter().filter(|o| o.x0 <= xa && o.x1 >= xb).collect();
        let mut ys = vec![y0, y1];
        for o in &holes {
            ys.extend([o.y0.max(y0), o.y1.min(y1)]);
        }
        ys.sort_by(f32::total_cmp);
        ys.dedup();
        for h in ys.windows(2) {
            let (ya, yb) = (h[0], h[1]);
            let ym = (ya + yb) * 0.5;
            if holes.iter().any(|o| ym > o.y0 && ym < o.y1) {
                continue;
            }
            quad(v, idx, Vec3::new(xb, ya, 0.0), Vec3::new(xa - xb, 0.0, 0.0), Vec3::new(0.0, yb - ya, 0.0), Vec3::NEG_Z);
        }
    }
    for o in &d.openings {
        let dz = Vec3::new(0.0, 0.0, d.wall_t);
        let (w, h) = (o.x1 - o.x0, o.y1 - o.y0);
        quad(v, idx, Vec3::new(o.x0, o.y0, 0.0), dz, Vec3::new(0.0, h, 0.0), Vec3::X);
        quad(v, idx, Vec3::new(o.x1, o.y0, 0.0), dz, Vec3::new(0.0, h, 0.0), Vec3::NEG_X);
        quad(v, idx, Vec3::new(o.x0, o.y1, 0.0), Vec3::new(w, 0.0, 0.0), dz, Vec3::NEG_Y);
        quad(v, idx, Vec3::new(o.x0, o.y0, 0.0), Vec3::new(w, 0.0, 0.0), dz, Vec3::Y);
    }
}

pub fn build(ctx: &mut BuildContext, s: &HouseSpec) {
    let openings: Vec<Opening> = s
        .openings
        .iter()
        .map(|o| {
            let (x0, x1) = (o.x - o.width * 0.5, o.x + o.width * 0.5);
            let panes = o.panes.max(1);
            Opening {
                x0,
                x1,
                y0: o.bottom,
                y1: o.top,
                mullions: (1..panes).map(|k| x0 + o.width * k as f32 / panes as f32).collect(),
                transom: o.transom,
                sill: o.sill,
            }
        })
        .collect();
    let d = Dims { x0: -s.width * 0.5, x1: s.width * 0.5, back: s.depth, eave: s.eave_height, wall_t: s.wall_thickness, openings };
    let (x0, x1, back, eave) = (d.x0, d.x1, d.back, d.eave);
    let pitch = s.roof_pitch_deg.to_radians();
    let tan_p = pitch.tan();
    let ridge_z = back * 0.5;
    let ridge_y = eave + back * 0.5 * tan_p;
    let plinth_h = s.plinth_height;
    let frame = Frame::yaw(Vec3::new(s.position[0], 0.0, s.position[1]), s.yaw_deg.to_radians());

    let mirrored = s.reflections && !d.openings.is_empty() && ctx.mirror.is_none();
    if s.reflections && !mirrored && ctx.mirror.is_some() {
        log::warn!("only one reflective house per garden is supported; extra reflections ignored");
    }
    let tex = ctx.textures.clone();
    let plaster = material(ctx.assets, &tex, "house walls", &s.materials.walls);
    let roof = material(ctx.assets, &tex, "roof", &s.materials.roof);
    let brick = material(ctx.assets, &tex, "plinth", &s.materials.plinth);
    let stone = material(ctx.assets, &tex, "sills", &s.materials.sills);
    let frame_mat = solid(ctx.assets, "window frames", Vec3::new(0.045, 0.047, 0.05), 0.35, 0.04);
    let glass = ctx.assets.add_material(MaterialDesc {
        name: "glass".into(),
        base_factor: Vec4::new(0.006, 0.008, 0.009, 1.0),
        rough: 0.02,
        f0: 0.07, // double glazing: four reflecting surfaces
        planar_mirror: mirrored,
        ..Default::default()
    });
    let white = solid(ctx.assets, "fascia", Vec3::new(0.78, 0.78, 0.76), 0.5, 0.04);
    let gutter = solid(ctx.assets, "gutter", Vec3::new(0.06, 0.062, 0.065), 0.3, 0.05);
    let interior = solid(ctx.assets, "interior", Vec3::new(0.05, 0.045, 0.04), 0.9, 0.04);

    let mesh = |ctx: &mut BuildContext, build: &dyn Fn(&mut Vec<Vertex>, &mut Vec<u32>), mat: usize| {
        let (mut v, mut i) = (Vec::new(), Vec::new());
        build(&mut v, &mut i);
        frame.apply(&mut v);
        ctx.add_static(mat, v, i);
    };

    // ---------------------------------------------------------------- walls
    mesh(
        ctx,
        &|v, i| {
            facade_with_openings(&d, v, i, plinth_h, eave);
            // Side walls with gables, back wall. Below the plinth line the facade is brick.
            for (x, n) in [(x0, Vec3::NEG_X), (x1, Vec3::X)] {
                quad(v, i, Vec3::new(x, 0.0, 0.0), Vec3::new(0.0, 0.0, back), Vec3::new(0.0, eave, 0.0), n);
                // Gable triangle.
                let base = v.len() as u32;
                for p in [Vec3::new(x, eave, 0.0), Vec3::new(x, eave, back), Vec3::new(x, ridge_y, ridge_z)] {
                    v.push(vtx(p, n, Vec2::new(p.z, -p.y)));
                }
                if n.x < 0.0 {
                    i.extend_from_slice(&[base, base + 1, base + 2]);
                } else {
                    i.extend_from_slice(&[base, base + 2, base + 1]);
                }
            }
            quad(v, i, Vec3::new(x0, 0.0, back), Vec3::new(x1 - x0, 0.0, 0.0), Vec3::new(0.0, eave, 0.0), Vec3::Z);
        },
        plaster,
    );
    // Brick plinth, slightly proud of the render, interrupted by doors.
    mesh(
        ctx,
        &|v, i| {
            let mut doors: Vec<(f32, f32)> =
                d.openings.iter().filter(|o| o.y0 < plinth_h).map(|o| (o.x0, o.x1)).collect();
            doors.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut x = x0 - 0.02;
            for (a, b) in doors.into_iter().chain([(x1 + 0.02, x1 + 0.02)]) {
                if a > x {
                    add_box(v, i, Vec3::new(x, -0.1, -0.025), Vec3::new(a, plinth_h, 0.1));
                }
                x = x.max(b);
            }
        },
        brick,
    );
    // Dark room volume behind the glass so the reveals never show the sky.
    mesh(
        ctx,
        &|v, i| {
            let z = d.wall_t + 0.01;
            quad(v, i, Vec3::new(x1, 0.0, z), Vec3::new(x0 - x1, 0.0, 0.0), Vec3::new(0.0, eave, 0.0), Vec3::NEG_Z);
        },
        interior,
    );

    // ---------------------------------------------------------------- glazing
    let fw = 0.065; // frame profile width
    let (fz0, fz1) = (0.07, 0.16);
    mesh(
        ctx,
        &|v, i| {
            for o in &d.openings {
                add_box(v, i, Vec3::new(o.x0, o.y0, fz0), Vec3::new(o.x0 + fw, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x1 - fw, o.y0, fz0), Vec3::new(o.x1, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x0, o.y1 - fw, fz0), Vec3::new(o.x1, o.y1, fz1));
                add_box(v, i, Vec3::new(o.x0, o.y0, fz0), Vec3::new(o.x1, o.y0 + fw * 1.4, fz1));
                for &m in &o.mullions {
                    // Sliding panels overlap slightly in depth.
                    add_box(v, i, Vec3::new(m - fw, o.y0, fz0 - 0.01), Vec3::new(m + fw, o.y1, fz1));
                }
                if let Some(t) = o.transom {
                    add_box(v, i, Vec3::new(o.x0, t - fw * 0.5, fz0), Vec3::new(o.x1, t + fw * 0.5, fz1));
                }
            }
        },
        frame_mat,
    );
    mesh(
        ctx,
        &|v, i| {
            for o in &d.openings {
                let o3 = Vec3::new(o.x1, o.y0, GLASS_DEPTH);
                quad(v, i, o3, Vec3::new(o.x0 - o.x1, 0.0, 0.0), Vec3::new(0.0, o.y1 - o.y0, 0.0), Vec3::NEG_Z);
            }
        },
        glass,
    );
    // Stone sills and door thresholds.
    mesh(
        ctx,
        &|v, i| {
            for o in &d.openings {
                if o.sill {
                    add_box(v, i, Vec3::new(o.x0 - 0.05, o.y0 - 0.06, -0.06), Vec3::new(o.x1 + 0.05, o.y0, 0.08));
                } else {
                    add_box(v, i, Vec3::new(o.x0 - 0.05, -0.05, -0.12), Vec3::new(o.x1 + 0.05, o.y0, 0.08));
                }
            }
        },
        stone,
    );

    // ---------------------------------------------------------------- roof
    let rx0 = x0 - s.gable_overhang;
    let rx1 = x1 + s.gable_overhang;
    let len = rx1 - rx0;
    let thick = 0.18;
    let ov = s.overhang;
    // Eave point of each slope, and the ridge it runs up to.
    let slopes = [
        (Vec3::new(0.0, eave - ov * tan_p, -ov), Vec3::new(0.0, ridge_y, ridge_z)),
        (Vec3::new(0.0, eave - ov * tan_p, back + ov), Vec3::new(0.0, ridge_y, ridge_z)),
    ];
    let slope_n = |eave_p: Vec3, ridge: Vec3| {
        let up = ridge - eave_p;
        let n = Vec3::new(0.0, up.z.abs(), -up.z.signum() * up.y).normalize();
        (up, if n.y < 0.0 { -n } else { n })
    };
    mesh(
        ctx,
        &|v, i| {
            for (e, r) in slopes {
                let (up, n) = slope_n(e, r);
                // Tiles sit `thick` above the wall plate line.
                let o = Vec3::new(rx0, e.y, e.z) + n * thick;
                quad(v, i, o, Vec3::new(len, 0.0, 0.0), up, n);
            }
            // Ridge cap.
            let top = ridge_y + thick / pitch.cos();
            add_box(v, i, Vec3::new(rx0, top - 0.08, ridge_z - 0.14), Vec3::new(rx1, top + 0.06, ridge_z + 0.14));
        },
        roof,
    );
    // Soffits, fascias and barge boards in white.
    mesh(
        ctx,
        &|v, i| {
            for (e, r) in slopes {
                let (up, n) = slope_n(e, r);
                quad(v, i, Vec3::new(rx0, e.y, e.z), Vec3::new(len, 0.0, 0.0), up, -n);
                let fz = e.z;
                let (za, zb) = if fz < ridge_z { (fz - 0.03, fz + 0.01) } else { (fz - 0.01, fz + 0.03) };
                add_box(v, i, Vec3::new(rx0, e.y - 0.04, za), Vec3::new(rx1, e.y + thick + 0.06, zb));
                for x in [rx0, rx1] {
                    let o = Vec3::new(x, e.y - 0.04, e.z);
                    let side = if x < 0.0 { Vec3::NEG_X } else { Vec3::X };
                    quad(v, i, o, up, n * (thick + 0.12), side);
                }
            }
        },
        white,
    );
    // Gutters, downpipe and lantern.
    let lantern = s.lantern;
    let downpipe = s.downpipe;
    mesh(
        ctx,
        &|v, i| {
            for (e, _) in slopes {
                let outward = if e.z < ridge_z { -1.0 } else { 1.0 };
                let gz = e.z + outward * 0.1;
                let (za, zb) = (gz.min(gz - outward * 0.12), gz.max(gz - outward * 0.12));
                add_box(v, i, Vec3::new(rx0 + 0.05, e.y - 0.06, za), Vec3::new(rx1 - 0.05, e.y + 0.06, zb));
            }
            if downpipe {
                // Drop from the gutter, swan-neck back to the wall, then down to the ground.
                let px = x1 - 0.25;
                let gz = -ov - 0.04;
                let eave_y = eave - ov * tan_p;
                add_box(v, i, Vec3::new(px - 0.04, eave - 0.7, gz - 0.04), Vec3::new(px + 0.04, eave_y, gz + 0.04));
                add_box(v, i, Vec3::new(px - 0.04, eave - 0.7, gz - 0.04), Vec3::new(px + 0.04, eave - 0.6, -0.02));
                add_box(v, i, Vec3::new(px - 0.04, 0.0, -0.1), Vec3::new(px + 0.04, eave - 0.6, -0.02));
            }
            if let Some([lx, ly]) = lantern {
                add_box(v, i, Vec3::new(lx - 0.09, ly - 0.175, -0.14), Vec3::new(lx + 0.09, ly + 0.175, 0.0));
            }
        },
        gutter,
    );

    // Large soft occluders: the house blocks part of the sky near the facade.
    let n = (s.width / 3.7).ceil().max(1.0) as usize;
    for k in 0..n {
        let x = x0 + s.width * (k as f32 + 0.5) / n as f32;
        let c = frame.point(Vec3::new(x, 2.0, 2.0));
        ctx.occluders.push((c.extend(2.0), 0.6));
    }

    if mirrored {
        let normal = frame.vector(Vec3::NEG_Z);
        let p_glass = frame.point(Vec3::new(0.0, 0.0, GLASS_DEPTH));
        // Clip just in front of the facade so the house itself never appears in its own windows.
        let p_clip = frame.point(Vec3::new(0.0, 0.0, -0.02));
        let ymax = d.openings.iter().map(|o| o.y1).fold(0.0, f32::max);
        let (lo, hi) = frame.aabb(Vec3::new(x0, 0.0, GLASS_DEPTH - 0.2), Vec3::new(x1, ymax, GLASS_DEPTH + 0.01));
        ctx.mirror = Some(MirrorPlane { normal, d_glass: normal.dot(p_glass), d_clip: normal.dot(p_clip), lo, hi });
    }
}
