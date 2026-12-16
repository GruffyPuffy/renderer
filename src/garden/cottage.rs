//! Swedish timber cottage ("rött hus med vita knutar"): Falu-red board-and-batten siding, white
//! corner boards, white window surrounds and glazing bars, a panelled door with granite steps,
//! gable roof with white barge boards, and a chimney.
//!
//! Built in house-local space (front wall's outer face on z = 0 facing -z, centred on x = 0,
//! the house extending towards +z). Each wall is modelled in its own right-handed wall space:
//! outer face on z = 0 facing -z, inside towards +z, so +x is to the *left* as seen from
//! outside; spec positions (measured to the right) are negated.
use super::build::BuildContext;
use super::mesh::{Frame, add_box, material, quad, solid, vtx};
use super::spec::{CottageSpec, WallSide};
use super::MirrorPlane;
use crate::assets::{MaterialDesc, Vertex};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use std::collections::BTreeMap;

const GLASS_DEPTH: f32 = 0.09;

/// Geometry buffers per material.
#[derive(Default)]
struct Geo(BTreeMap<usize, (Vec<Vertex>, Vec<u32>)>);
impl Geo {
    fn g(&mut self, mat: usize) -> (&mut Vec<Vertex>, &mut Vec<u32>) {
        let e = self.0.entry(mat).or_default();
        (&mut e.0, &mut e.1)
    }
    fn bx(&mut self, mat: usize, mn: Vec3, mx: Vec3) {
        let (v, i) = self.g(mat);
        add_box(v, i, mn.min(mx), mn.max(mx));
    }
    fn merge(&mut self, other: Geo, f: &Frame) {
        for (m, (mut v, i)) in other.0 {
            f.apply(&mut v);
            let (dv, di) = self.g(m);
            let base = dv.len() as u32;
            dv.extend(v);
            di.extend(i.into_iter().map(|x| x + base));
        }
    }
}

/// Box with arbitrary orientation: centre, three unit axes and half extents.
fn obox(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, c: Vec3, ax: [Vec3; 3], h: Vec3) {
    let mut lv = Vec::new();
    let mut li = Vec::new();
    add_box(&mut lv, &mut li, -h, h);
    let rot = Mat3::from_cols(ax[0], ax[1], ax[2]);
    let f = Frame { m: Mat4::from_translation(c) * Mat4::from_mat3(rot), rot };
    f.apply(&mut lv);
    let base = v.len() as u32;
    v.extend(lv);
    idx.extend(li.into_iter().map(|x| x + base));
}

/// Wall face piece facing -z with a possibly sloped top edge.
fn trap(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, xa: f32, xb: f32, y0: f32, ya: f32, yb: f32) {
    let b = v.len() as u32;
    for (x, y) in [(xb, y0), (xa, y0), (xa, ya), (xb, yb)] {
        v.push(vtx(Vec3::new(x, y, 0.0), Vec3::NEG_Z, Vec2::new(-x, -y)));
    }
    idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
}

#[derive(Clone, Copy)]
struct Hole {
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    window: Option<(u32, u32)>,
    door: Option<usize>,
}

struct Wall {
    side: WallSide,
    len: f32,
    gable: bool,
    frame: Frame,
}

struct Mats {
    siding: usize,
    trim: usize,
    glass: usize,
    mirror_glass: usize,
    interior: usize,
    curtain: usize,
    plinth: usize,
    steps: usize,
    dark: usize,
}

pub fn build(ctx: &mut BuildContext, s: &CottageSpec) {
    let (w, d, eave) = (s.width, s.depth, s.eave_height);
    let tan_p = s.roof_pitch_deg.to_radians().tan();
    let ridge_y = eave + d * 0.5 * tan_p;
    let plinth_h = s.plinth_height;
    let wall_t = s.wall_thickness;
    let house = Frame::yaw(Vec3::new(s.position[0], 0.0, s.position[1]), s.yaw_deg.to_radians());

    let has_front_glass = s.windows.iter().any(|o| o.wall == WallSide::Front);
    let mirrored = s.reflections && has_front_glass && ctx.mirror.is_none();
    if s.reflections && !mirrored && ctx.mirror.is_some() {
        log::warn!("only one reflective house per garden is supported; extra reflections ignored");
    }
    let tex = ctx.textures.clone();
    let glass_desc = |mirror: bool| MaterialDesc {
        name: "glass".into(),
        base_factor: Vec4::new(0.006, 0.008, 0.009, 1.0),
        rough: 0.02,
        f0: 0.06, // old single/double glazing
        planar_mirror: mirror,
        ..Default::default()
    };
    let m = Mats {
        siding: material(ctx.assets, &tex, "siding", &s.materials.walls),
        trim: material(ctx.assets, &tex, "trim", &s.materials.trim),
        glass: ctx.assets.add_material(glass_desc(false)),
        mirror_glass: ctx.assets.add_material(glass_desc(mirrored)),
        interior: solid(ctx.assets, "interior", Vec3::new(0.045, 0.04, 0.035), 0.9, 0.04),
        curtain: solid(ctx.assets, "curtains", Vec3::new(0.42, 0.4, 0.36), 0.95, 0.03),
        plinth: material(ctx.assets, &tex, "plinth", &s.materials.plinth),
        steps: material(ctx.assets, &tex, "steps", &s.materials.steps),
        dark: solid(ctx.assets, "gutters", Vec3::new(0.035, 0.036, 0.038), 0.35, 0.05),
    };
    let roof = material(ctx.assets, &tex, "roof", &s.materials.roof);
    let chimney_mat = material(ctx.assets, &tex, "chimney", &s.materials.chimney);
    let door_mats: Vec<usize> = s
        .doors
        .iter()
        .map(|dr| solid(ctx.assets, "door", Vec3::from(dr.color), 0.4, 0.04))
        .collect();

    // Wall spaces: origin at the wall centre, z inwards.
    let wall_frame = |o: Vec3, ex: Vec3| {
        let ez = ex.cross(Vec3::Y);
        let rot = Mat3::from_cols(ex, Vec3::Y, ez);
        Frame { m: Mat4::from_translation(o) * Mat4::from_mat3(rot), rot }
    };
    let walls = [
        Wall { side: WallSide::Front, len: w, gable: false, frame: wall_frame(Vec3::ZERO, Vec3::X) },
        Wall { side: WallSide::Back, len: w, gable: false, frame: wall_frame(Vec3::new(0.0, 0.0, d), Vec3::NEG_X) },
        Wall { side: WallSide::Left, len: d, gable: true, frame: wall_frame(Vec3::new(-w * 0.5, 0.0, d * 0.5), Vec3::NEG_Z) },
        Wall { side: WallSide::Right, len: d, gable: true, frame: wall_frame(Vec3::new(w * 0.5, 0.0, d * 0.5), Vec3::Z) },
    ];

    let mut geo = Geo::default();
    for wall in &walls {
        let mut holes: Vec<Hole> = s
            .windows
            .iter()
            .filter(|o| o.wall == wall.side)
            .map(|o| Hole {
                x0: -o.x - o.width * 0.5,
                x1: -o.x + o.width * 0.5,
                y0: o.bottom,
                y1: o.top,
                window: Some((o.casements.max(1), o.rows.max(1))),
                door: None,
            })
            .collect();
        holes.extend(s.doors.iter().enumerate().filter(|(_, dr)| dr.wall == wall.side).map(|(k, dr)| Hole {
            x0: -dr.x - dr.width * 0.5,
            x1: -dr.x + dr.width * 0.5,
            y0: plinth_h,
            y1: plinth_h + dr.height,
            window: None,
            door: Some(k),
        }));
        let mut wg = Geo::default();
        build_wall(&mut wg, s, wall, &holes, &m, &door_mats, ridge_y, mirrored);
        geo.merge(wg, &wall.frame);
    }

    // ---------------------------------------------------------------- plinth and interior
    {
        let (v, i) = geo.g(m.plinth);
        let (x0, x1) = (-w * 0.5, w * 0.5);
        add_box(v, i, Vec3::new(x0 + 0.01, -0.15, 0.01), Vec3::new(x1 - 0.01, plinth_h, d - 0.01));
    }
    {
        // Dark rooms behind the glass, so the reveals never show the sky.
        let (v, i) = geo.g(m.interior);
        let z = wall_t + 0.01;
        let (x0, x1) = (-w * 0.5 + z, w * 0.5 - z);
        quad(v, i, Vec3::new(x1, 0.0, z), Vec3::new(x0 - x1, 0.0, 0.0), Vec3::new(0.0, eave, 0.0), Vec3::NEG_Z);
        quad(v, i, Vec3::new(x0, 0.0, d - z), Vec3::new(x1 - x0, 0.0, 0.0), Vec3::new(0.0, eave, 0.0), Vec3::Z);
        for (x, n) in [(x0, Vec3::X), (x1, Vec3::NEG_X)] {
            quad(v, i, Vec3::new(x, 0.0, z), Vec3::new(0.0, 0.0, d - 2.0 * z), Vec3::new(0.0, eave, 0.0), n);
            let b = v.len() as u32;
            for p in [Vec3::new(x, eave, z), Vec3::new(x, eave, d - z), Vec3::new(x, ridge_y - z, d * 0.5)] {
                v.push(vtx(p, n, Vec2::new(p.z, -p.y)));
            }
            if n.x > 0.0 {
                i.extend_from_slice(&[b, b + 1, b + 2]);
            } else {
                i.extend_from_slice(&[b, b + 2, b + 1]);
            }
        }
        // Ceiling of the ground floor.
        quad(v, i, Vec3::new(x0, eave - 0.05, z), Vec3::new(x1 - x0, 0.0, 0.0), Vec3::new(0.0, 0.0, d - 2.0 * z), Vec3::NEG_Y);
    }

    // ---------------------------------------------------------------- roof
    let rx0 = -w * 0.5 - s.gable_overhang;
    let rx1 = w * 0.5 + s.gable_overhang;
    let len = rx1 - rx0;
    let thick = 0.16;
    let ov = s.overhang;
    let ridge_z = d * 0.5;
    let slopes = [
        (Vec3::new(0.0, eave - ov * tan_p, -ov), Vec3::new(0.0, ridge_y, ridge_z)),
        (Vec3::new(0.0, eave - ov * tan_p, d + ov), Vec3::new(0.0, ridge_y, ridge_z)),
    ];
    let slope_n = |e: Vec3, r: Vec3| {
        let up = r - e;
        let n = Vec3::new(0.0, up.z.abs(), -up.z.signum() * up.y).normalize();
        (up, if n.y < 0.0 { -n } else { n })
    };
    {
        let (v, i) = geo.g(roof);
        for (e, r) in slopes {
            let (up, n) = slope_n(e, r);
            quad(v, i, Vec3::new(rx0, e.y, e.z) + n * thick, Vec3::new(len, 0.0, 0.0), up, n);
            // Tile edge seen from the gable ends.
            for x in [rx0, rx1] {
                let side = if x < 0.0 { Vec3::NEG_X } else { Vec3::X };
                quad(v, i, Vec3::new(x, e.y, e.z) + n * (thick - 0.04), up, n * 0.06, side);
            }
        }
        let top = ridge_y + thick / s.roof_pitch_deg.to_radians().cos();
        add_box(v, i, Vec3::new(rx0 - 0.02, top - 0.09, ridge_z - 0.15), Vec3::new(rx1 + 0.02, top + 0.07, ridge_z + 0.15));
    }
    {
        // Soffits, fascia boards and barge boards (vindskivor) in white.
        let (v, i) = geo.g(m.trim);
        for (e, r) in slopes {
            let (up, n) = slope_n(e, r);
            quad(v, i, Vec3::new(rx0, e.y, e.z), Vec3::new(len, 0.0, 0.0), up, -n);
            let out = if e.z < ridge_z { -1.0 } else { 1.0 };
            let (za, zb) = (e.z - out * 0.01, e.z + out * 0.025);
            add_box(v, i, Vec3::new(rx0, e.y - 0.05, za.min(zb)), Vec3::new(rx1, e.y + thick + 0.03, za.max(zb)));
            let ul = up.length();
            let ud = up / ul;
            for x in [rx0 - 0.0175, rx1 + 0.0175] {
                let c = Vec3::new(x, e.y, e.z) + up * 0.5 + n * (thick * 0.5 - 0.02);
                obox(v, i, c, [Vec3::X, ud, n], Vec3::new(0.0175, ul * 0.5 + 0.06, thick * 0.5 + 0.07));
            }
        }
    }
    {
        // Gutters and downpipes.
        let (v, i) = geo.g(m.dark);
        for (e, _) in slopes {
            let out = if e.z < ridge_z { -1.0 } else { 1.0 };
            let gz = e.z + out * 0.1;
            let (za, zb) = (gz.min(gz - out * 0.12), gz.max(gz - out * 0.12));
            add_box(v, i, Vec3::new(rx0 + 0.05, e.y - 0.07, za), Vec3::new(rx1 - 0.05, e.y + 0.04, zb));
        }
        let eave_y = eave - ov * tan_p;
        for (px, gz, wz) in [(w * 0.5 - 0.12, -ov - 0.04, -0.06), (-w * 0.5 + 0.12, d + ov + 0.04, d + 0.06)] {
            let (z0, z1) = (gz.min(wz), gz.max(wz));
            add_box(v, i, Vec3::new(px - 0.04, eave_y - 0.45, gz - 0.04), Vec3::new(px + 0.04, eave_y, gz + 0.04));
            add_box(v, i, Vec3::new(px - 0.04, eave_y - 0.55, z0 - 0.04), Vec3::new(px + 0.04, eave_y - 0.45, z1 + 0.04));
            add_box(v, i, Vec3::new(px - 0.04, 0.05, wz - 0.04), Vec3::new(px + 0.04, eave_y - 0.5, wz + 0.04));
        }
    }
    if let Some([cx, cz, cw, cd]) = s.chimney {
        let roof_y = |z: f32| eave + (d * 0.5 - (z - d * 0.5).abs()) * tan_p;
        let top = (roof_y(cz) + 0.9).max(ridge_y + 0.5);
        let (a, b) = (Vec3::new(cx - cw * 0.5, eave - 0.5, cz - cd * 0.5), Vec3::new(cx + cw * 0.5, top, cz + cd * 0.5));
        geo.bx(chimney_mat, a, b);
        geo.bx(m.dark, Vec3::new(a.x - 0.04, top, a.z - 0.04), Vec3::new(b.x + 0.04, top + 0.06, b.z + 0.04));
    }

    for (mat, (mut v, i)) in geo.0 {
        house.apply(&mut v);
        ctx.add_static(mat, v, i);
    }

    // Soft occluders: the house blocks part of the sky near its walls.
    let n = (w / 3.5).ceil().max(1.0) as usize;
    for k in 0..n {
        let x = -w * 0.5 + w * (k as f32 + 0.5) / n as f32;
        for z in [d * 0.3, d * 0.7] {
            let c = house.point(Vec3::new(x, eave * 0.55, z));
            ctx.occluders.push((c.extend(eave * 0.55), 0.6));
        }
    }
    // Plants keep off the walls.
    for k in 0..=((w / 0.8) as usize) {
        let x = -w * 0.5 + k as f32 * 0.8;
        for z in [0.0, d] {
            let p = house.point(Vec3::new(x, 0.0, z));
            ctx.obstacles.push((Vec2::new(p.x, p.z), 0.4));
        }
    }

    if mirrored {
        let normal = house.vector(Vec3::NEG_Z);
        let p_glass = house.point(Vec3::new(0.0, 0.0, GLASS_DEPTH));
        // Clip in front of the trim so the house never appears in its own windows.
        let p_clip = house.point(Vec3::new(0.0, 0.0, -0.12));
        let ymax = s.windows.iter().filter(|o| o.wall == WallSide::Front).map(|o| o.top).fold(0.0, f32::max);
        let (lo, hi) = house.aabb(Vec3::new(-w * 0.5, 0.0, GLASS_DEPTH - 0.2), Vec3::new(w * 0.5, ymax, GLASS_DEPTH + 0.01));
        ctx.mirror = Some(MirrorPlane { normal, d_glass: normal.dot(p_glass), d_clip: normal.dot(p_clip), lo, hi });
    }
}

#[allow(clippy::too_many_arguments)]
fn build_wall(g: &mut Geo, s: &CottageSpec, wall: &Wall, holes: &[Hole], m: &Mats, door_mats: &[usize], ridge_y: f32, mirrored: bool) {
    let half = wall.len * 0.5;
    let eave = s.eave_height;
    let profile = |x: f32| if wall.gable { eave + (ridge_y - eave) * (1.0 - x.abs() / half).max(0.0) } else { eave };
    let y0 = s.plinth_height - 0.06;
    let (bspace, bw, bd) = match s.battens {
        Some([a, b, c]) => (a, b, c),
        None => (0.0, 0.0, 0.0),
    };
    let tz = bd + 0.01; // trim stands proud of the battens
    let tw = s.trim_width;
    let cw = s.corner_board_width;
    let wall_t = s.wall_thickness;

    // ------------------------------------------------------------ siding with holes
    {
        let (v, i) = g.g(m.siding);
        let mut xs: Vec<f32> = vec![-half, half];
        if wall.gable {
            xs.push(0.0);
        }
        for h in holes {
            xs.extend([h.x0, h.x1]);
        }
        xs.sort_by(f32::total_cmp);
        xs.dedup();
        for c in xs.windows(2) {
            let (xa, xb) = (c[0], c[1]);
            let cover: Vec<&Hole> = holes.iter().filter(|h| h.x0 <= xa && h.x1 >= xb).collect();
            let mut ys = vec![y0];
            for h in &cover {
                ys.extend([h.y0, h.y1]);
            }
            ys.sort_by(f32::total_cmp);
            ys.dedup();
            ys.push(f32::MAX);
            for k in 0..ys.len() - 1 {
                let (ya, yb) = (ys[k], ys[k + 1]);
                if yb < f32::MAX {
                    let ym = (ya + yb) * 0.5;
                    if cover.iter().any(|h| ym > h.y0 && ym < h.y1) {
                        continue;
                    }
                    quad(v, i, Vec3::new(xb, ya, 0.0), Vec3::new(xa - xb, 0.0, 0.0), Vec3::new(0.0, yb - ya, 0.0), Vec3::NEG_Z);
                } else {
                    trap(v, i, xa, xb, ya, profile(xa), profile(xb));
                }
            }
        }
    }

    // ------------------------------------------------------------ battens (lockpanel)
    if bspace > 0.0 {
        let (v, i) = g.g(m.siding);
        let n = ((wall.len - 2.0 * cw) / bspace).floor() as i32;
        let start = -(n as f32 - 1.0) * bspace * 0.5;
        for k in 0..n {
            let x = start + k as f32 * bspace;
            let (xa, xb) = (x - bw * 0.5, x + bw * 0.5);
            let top = profile(xa).min(profile(xb)) - 0.005;
            let mut cuts: Vec<(f32, f32)> = holes
                .iter()
                .filter(|h| h.x0 - tw < xb && h.x1 + tw > xa)
                .map(|h| (if h.window.is_some() { h.y0 - 0.05 - tw * 0.8 } else { y0 - 1.0 }, h.y1 + tw * 1.2 + 0.03))
                .collect();
            cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut y = y0;
            for (c0, c1) in cuts.into_iter().chain([(top, top)]) {
                if c0 > y + 0.02 {
                    add_box(v, i, Vec3::new(xa, y, -bd), Vec3::new(xb, c0.min(top), 0.0));
                }
                y = y.max(c1);
            }
        }
    }

    // ------------------------------------------------------------ corner boards (knutar)
    {
        let (v, i) = g.g(m.trim);
        for sgn in [-1.0f32, 1.0] {
            let (xa, xb) = if sgn < 0.0 { (-half - tz, -half + cw) } else { (half - cw, half + tz) };
            add_box(v, i, Vec3::new(xa, y0, -tz), Vec3::new(xb, eave, 0.0));
        }
        // Gable: a horizontal board under the gable triangle, and boards along the eaves.
        if wall.gable {
            add_box(v, i, Vec3::new(-half, eave - 0.02, -tz), Vec3::new(half, eave + 0.12, 0.0));
        }
    }

    // ------------------------------------------------------------ openings
    for h in holes {
        let (x0, x1, hy0, hy1) = (h.x0, h.x1, h.y0, h.y1);
        let (wd, ht) = (x1 - x0, hy1 - hy0);
        let dz = Vec3::new(0.0, 0.0, wall_t);
        {
            let (v, i) = g.g(m.trim);
            // Reveals (smygar).
            quad(v, i, Vec3::new(x0, hy0, 0.0), dz, Vec3::new(0.0, ht, 0.0), Vec3::X);
            quad(v, i, Vec3::new(x1, hy0, 0.0), dz, Vec3::new(0.0, ht, 0.0), Vec3::NEG_X);
            quad(v, i, Vec3::new(x0, hy1, 0.0), Vec3::new(wd, 0.0, 0.0), dz, Vec3::NEG_Y);
            quad(v, i, Vec3::new(x0, hy0, 0.0), Vec3::new(wd, 0.0, 0.0), dz, Vec3::Y);
            // Surrounds (foder) with a crown board and drip cap on top.
            let bot = if h.window.is_some() { hy0 - 0.05 } else { y0 };
            add_box(v, i, Vec3::new(x0 - tw, bot, -tz), Vec3::new(x0, hy1, 0.0));
            add_box(v, i, Vec3::new(x1, bot, -tz), Vec3::new(x1 + tw, hy1, 0.0));
            add_box(v, i, Vec3::new(x0 - tw - 0.03, hy1, -tz), Vec3::new(x1 + tw + 0.03, hy1 + tw * 1.2, 0.0));
            add_box(v, i, Vec3::new(x0 - tw - 0.05, hy1 + tw * 1.2, -tz - 0.035), Vec3::new(x1 + tw + 0.05, hy1 + tw * 1.2 + 0.03, 0.0));
            if h.window.is_some() {
                // Sloping sill board and the apron below it.
                add_box(v, i, Vec3::new(x0 - tw - 0.04, hy0 - 0.05, -tz - 0.05), Vec3::new(x1 + tw + 0.04, hy0, 0.06));
                add_box(v, i, Vec3::new(x0 - tw, hy0 - 0.05 - tw * 0.8, -tz), Vec3::new(x1 + tw, hy0 - 0.05, 0.0));
            }
        }
        if let Some((cas, rows)) = h.window {
            let fw = 0.075; // frame + sash
            let (fz0, fz1) = (0.04, 0.12);
            let (v, i) = g.g(m.trim);
            add_box(v, i, Vec3::new(x0, hy0, fz0), Vec3::new(x0 + fw, hy1, fz1));
            add_box(v, i, Vec3::new(x1 - fw, hy0, fz0), Vec3::new(x1, hy1, fz1));
            add_box(v, i, Vec3::new(x0, hy1 - fw, fz0), Vec3::new(x1, hy1, fz1));
            add_box(v, i, Vec3::new(x0, hy0, fz0), Vec3::new(x1, hy0 + fw * 1.2, fz1));
            let (ix0, ix1, iy0, iy1) = (x0 + fw, x1 - fw, hy0 + fw * 1.2, hy1 - fw);
            let cwid = (ix1 - ix0) / cas as f32;
            for k in 1..cas {
                let x = ix0 + cwid * k as f32;
                add_box(v, i, Vec3::new(x - fw, hy0, fz0 - 0.005), Vec3::new(x + fw, hy1, fz1));
            }
            // Glazing bars (spröjs) across each casement.
            let bar = 0.024;
            for r in 1..rows {
                let y = iy0 + (iy1 - iy0) * r as f32 / rows as f32;
                add_box(v, i, Vec3::new(ix0, y - bar * 0.5, fz0 + 0.01), Vec3::new(ix1, y + bar * 0.5, GLASS_DEPTH));
            }
            let glass = if mirrored && wall.side == WallSide::Front { m.mirror_glass } else { m.glass };
            let (v, i) = g.g(glass);
            quad(v, i, Vec3::new(x1, hy0, GLASS_DEPTH), Vec3::new(-wd, 0.0, 0.0), Vec3::new(0.0, ht, 0.0), Vec3::NEG_Z);
            // Light curtains drawn to the sides inside.
            let (v, i) = g.g(m.curtain);
            let cwc = (wd * 0.18).min(0.3);
            let zc = (wall_t + 0.005, wall_t + 0.03);
            add_box(v, i, Vec3::new(x0 - 0.05, hy0 - 0.03, zc.0), Vec3::new(x0 + cwc, hy1 + 0.05, zc.1));
            add_box(v, i, Vec3::new(x1 - cwc, hy0 - 0.03, zc.0), Vec3::new(x1 + 0.05, hy1 + 0.05, zc.1));
        }
        if let Some(k) = h.door {
            let dm = door_mats[k];
            let fw = 0.06;
            {
                let (v, i) = g.g(m.trim);
                add_box(v, i, Vec3::new(x0, hy0, 0.03), Vec3::new(x0 + fw, hy1, 0.13));
                add_box(v, i, Vec3::new(x1 - fw, hy0, 0.03), Vec3::new(x1, hy1, 0.13));
                add_box(v, i, Vec3::new(x0, hy1 - fw, 0.03), Vec3::new(x1, hy1, 0.13));
            }
            let (lx0, lx1, ly0, ly1) = (x0 + fw, x1 - fw, hy0 + 0.01, hy1 - fw);
            let lh = ly1 - ly0;
            let (v, i) = g.g(dm);
            add_box(v, i, Vec3::new(lx0, ly0, 0.07), Vec3::new(lx1, ly1, 0.11));
            // Two raised panels below, a glazed panel above with its moulding.
            let m_in = 0.11;
            let mid = ly0 + lh * 0.52;
            for (a, b) in [(ly0 + 0.15, ly0 + lh * 0.25), (ly0 + lh * 0.25 + 0.08, mid - 0.05)] {
                add_box(v, i, Vec3::new(lx0 + m_in, a, 0.055), Vec3::new(lx1 - m_in, b, 0.07));
            }
            let (gx0, gx1, gy0, gy1) = (lx0 + m_in, lx1 - m_in, mid + 0.05, ly1 - 0.12);
            for (a, b) in [
                (Vec3::new(gx0 - 0.03, gy0 - 0.03, 0.05), Vec3::new(gx1 + 0.03, gy0, 0.07)),
                (Vec3::new(gx0 - 0.03, gy1, 0.05), Vec3::new(gx1 + 0.03, gy1 + 0.03, 0.07)),
                (Vec3::new(gx0 - 0.03, gy0, 0.05), Vec3::new(gx0, gy1, 0.07)),
                (Vec3::new(gx1, gy0, 0.05), Vec3::new(gx1 + 0.03, gy1, 0.07)),
                (Vec3::new(gx0, (gy0 + gy1) * 0.5 - 0.012, 0.055), Vec3::new(gx1, (gy0 + gy1) * 0.5 + 0.012, 0.068)),
                (Vec3::new((gx0 + gx1) * 0.5 - 0.012, gy0, 0.055), Vec3::new((gx0 + gx1) * 0.5 + 0.012, gy1, 0.068)),
            ] {
                add_box(v, i, a, b);
            }
            let (v, i) = g.g(m.glass);
            quad(v, i, Vec3::new(gx1, gy0, 0.068), Vec3::new(gx0 - gx1, 0.0, 0.0), Vec3::new(0.0, gy1 - gy0, 0.0), Vec3::NEG_Z);
            // Handle, and a lantern beside the door.
            let (v, i) = g.g(m.dark);
            let hx = lx1 - 0.09;
            add_box(v, i, Vec3::new(hx - 0.02, ly0 + 1.0, 0.03), Vec3::new(hx + 0.02, ly0 + 1.1, 0.07));
            add_box(v, i, Vec3::new(hx - 0.07, ly0 + 1.04, 0.015), Vec3::new(hx + 0.02, ly0 + 1.065, 0.03));
            let lxc = x1 + tw + 0.3;
            add_box(v, i, Vec3::new(lxc - 0.08, hy1 - 0.45, -tz - 0.15), Vec3::new(lxc + 0.08, hy1 - 0.1, -tz));
            // Granite steps up to the threshold.
            let n = s.doors[k].steps.max(1);
            let rise = s.plinth_height / n as f32;
            let (v, i) = g.g(m.steps);
            for st in 0..n {
                let top = s.plinth_height - rise * st as f32;
                let run = 0.34 * (st + 1) as f32 + 0.04;
                let ext = 0.25 + 0.06 * st as f32;
                add_box(v, i, Vec3::new(x0 - ext, -0.1, -run), Vec3::new(x1 + ext, top, 0.02));
            }
        }
    }
}
