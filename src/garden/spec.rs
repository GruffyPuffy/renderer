//! Garden description as stored in `gardens/*.jsonc`. All lengths are metres, angles degrees.
//! The ground is the plane y = 0; 2D points are `[x, z]`.
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GardenSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Seed for all procedural placement.
    #[serde(default = "d_seed")]
    pub seed: u64,
    pub environment: Environment,
    pub camera: CameraSpec,
    pub ground: GroundSpec,
    #[serde(default)]
    pub grass: GrassSpec,
    #[serde(default)]
    pub objects: Vec<Object>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Environment {
    /// Poly Haven HDRI id (assets/hdri/<id>.hdr).
    pub hdri: String,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub exposure_ev: f32,
    #[serde(default = "one")]
    pub wind: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSpec {
    pub position: [f32; 3],
    /// 0 looks towards -z, positive turns right.
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub pitch_deg: f32,
    #[serde(default = "d_fov")]
    pub fov_deg: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Lawn,
    Soil,
    Paving,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundSpec {
    pub materials: GroundMaterials,
    /// Size of one ground-map texel.
    #[serde(default = "d_ground_res")]
    pub resolution_m: f32,
    /// Painted in order; later areas cover earlier ones. Outside all areas the ground is a
    /// plain turf underlay without grass blades.
    pub areas: Vec<Area>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundMaterials {
    pub lawn: TextureRef,
    pub soil: TextureRef,
    pub paving: TextureRef,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureRef {
    /// Poly Haven texture id (assets/textures/<id>/).
    pub texture: String,
    /// Size of one texture repeat.
    #[serde(default = "two")]
    pub scale_m: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Area {
    pub surface: Surface,
    /// Exactly one of `rect`, `polygon`, `circle`.
    #[serde(default)]
    pub rect: Option<[[f32; 2]; 2]>,
    #[serde(default)]
    pub polygon: Option<Vec<[f32; 2]>>,
    #[serde(default)]
    pub circle: Option<Circle>,
    /// Irregular, hand-cut edge.
    #[serde(default)]
    pub wobble: Option<Wobble>,
}

impl Area {
    pub fn shape(&self) -> anyhow::Result<Shape> {
        match (&self.rect, &self.polygon, &self.circle) {
            (Some(r), None, None) => Ok(Shape::Rect(*r)),
            (None, Some(p), None) => Ok(Shape::Polygon(p.clone())),
            (None, None, Some(c)) => Ok(Shape::Circle(*c)),
            _ => anyhow::bail!("ground area needs exactly one of \"rect\", \"polygon\" or \"circle\""),
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Circle {
    pub center: [f32; 2],
    pub radius: f32,
}

/// A 2D region, written as `{"rect": [[x0, z0], [x1, z1]]}`, `{"polygon": [[x, z], ...]}`
/// or `{"circle": {"center": [x, z], "radius": r}}`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Shape {
    Rect([[f32; 2]; 2]),
    Polygon(Vec<[f32; 2]>),
    Circle(Circle),
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wobble {
    pub amplitude: f32,
    #[serde(default = "d_wavelength")]
    pub wavelength: f32,
    #[serde(default)]
    pub seed: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GrassSpec {
    /// Mean blade height (Swedish lawn: 4-8 cm).
    pub height_m: f32,
    /// Spacing of the blade grid (0.0065 m is ~24k blades per m²).
    pub cell_m: f32,
    /// Full blade density within this distance of the camera, thinned beyond.
    pub lod_distance: f32,
}
impl Default for GrassSpec {
    fn default() -> Self {
        GrassSpec { height_m: 0.062, cell_m: 0.0065, lod_distance: 2.8 }
    }
}

/// Surface material for procedural geometry: either a texture set or a plain colour.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    #[serde(default)]
    pub texture: Option<String>,
    #[serde(default = "two")]
    pub scale_m: f32,
    /// Multiplies the texture (or is the colour), linear RGB.
    #[serde(default = "white")]
    pub tint: [f32; 3],
    /// Overrides the roughness map.
    #[serde(default)]
    pub roughness: Option<f32>,
    #[serde(default = "d_f0")]
    pub f0: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Object {
    Model(ModelSpec),
    Hedge(HedgeSpec),
    Wall(WallSpec),
    SteppingStones(StonesSpec),
    House(HouseSpec),
    Scatter(ScatterSpec),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Poly Haven model id (assets/models/<id>/<id>.gltf).
    pub asset: String,
    pub position: [f32; 3],
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "one")]
    pub scale: f32,
    /// Sway in the wind (0 = rigid).
    #[serde(default)]
    pub wind: f32,
    #[serde(default = "one")]
    pub flutter: f32,
    /// Trees: add soft sky-occluder spheres around the canopy.
    #[serde(default)]
    pub canopy_occluder: bool,
    /// Keep scattered plants this far from the origin (trunks).
    #[serde(default)]
    pub plant_clearance: f32,
    /// Remove grass blades around the origin: `[radius, softness]`.
    #[serde(default)]
    pub grass_clearance: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Face {
    /// Left of the from->to direction.
    Front,
    Back,
    Top,
    /// The `from` end.
    Start,
    End,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HedgeSpec {
    pub from: [f32; 2],
    pub to: [f32; 2],
    pub height: f32,
    pub thickness: f32,
    /// Faces covered with leaves (the others are hidden against walls or other hedges).
    #[serde(default = "all_faces")]
    pub faces: Vec<Face>,
    #[serde(default = "d_leaf_density")]
    pub leaf_density: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WallSpec {
    pub from: [f32; 2],
    pub to: [f32; 2],
    pub height: f32,
    pub thickness: f32,
    #[serde(default = "d_wall_base")]
    pub base_y: f32,
    pub material: MaterialSpec,
    #[serde(default)]
    pub coping: Option<CopingSpec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CopingSpec {
    pub height: f32,
    pub overhang: f32,
    pub material: MaterialSpec,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StonesSpec {
    /// Bezier control points of the path (2 = straight line, 3 = quadratic, ...).
    pub path: Vec<[f32; 2]>,
    pub count: u32,
    /// Half-size ranges across and along the path.
    pub radius_x: [f32; 2],
    pub radius_z: [f32; 2],
    #[serde(default = "d_jitter")]
    pub jitter: f32,
    pub material: MaterialSpec,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HouseSpec {
    /// Centre of the facade's outer face at ground level.
    pub position: [f32; 2],
    /// 0: the facade faces -z (the house extends towards +z).
    #[serde(default)]
    pub yaw_deg: f32,
    pub width: f32,
    pub depth: f32,
    pub eave_height: f32,
    #[serde(default = "d_pitch")]
    pub roof_pitch_deg: f32,
    #[serde(default = "d_overhang")]
    pub overhang: f32,
    #[serde(default = "d_gable_overhang")]
    pub gable_overhang: f32,
    #[serde(default = "d_wall_t")]
    pub wall_thickness: f32,
    #[serde(default = "d_plinth")]
    pub plinth_height: f32,
    /// Window glass mirrors the scene (planar reflection; one house per garden).
    #[serde(default = "yes")]
    pub reflections: bool,
    pub openings: Vec<OpeningSpec>,
    /// `[x, y]` of a wall lantern on the facade.
    #[serde(default)]
    pub lantern: Option<[f32; 2]>,
    #[serde(default = "yes")]
    pub downpipe: bool,
    pub materials: HouseMaterials,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpeningSpec {
    /// Centre, along the facade from its middle (positive = right when facing the house).
    pub x: f32,
    pub width: f32,
    pub bottom: f32,
    pub top: f32,
    #[serde(default = "d_panes")]
    pub panes: u32,
    #[serde(default)]
    pub transom: Option<f32>,
    /// Stone sill below (windows); `false` gives a door threshold.
    #[serde(default = "yes")]
    pub sill: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HouseMaterials {
    pub walls: MaterialSpec,
    pub roof: MaterialSpec,
    pub plinth: MaterialSpec,
    pub sills: MaterialSpec,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScatterSpec {
    /// Model ids; one is chosen at random per plant.
    pub assets: Vec<String>,
    /// Use each root node of the glTFs as its own variant (Poly Haven plant packs).
    #[serde(default)]
    pub variants: bool,
    pub count: u32,
    pub scale: [f32; 2],
    /// Footprint radius used for spacing.
    pub radius: f32,
    /// Plants keep `(r1 + r2) * spacing` apart.
    #[serde(default = "d_spacing")]
    pub spacing: f32,
    #[serde(default = "d_surface_soil")]
    pub surface: Surface,
    /// Minimum distance inside the surface (away from lawn edges, paving, hedges...).
    #[serde(default)]
    pub margin: f32,
    /// Restrict to a region.
    #[serde(default)]
    pub within: Option<Shape>,
    #[serde(default)]
    pub wind: f32,
    #[serde(default = "one")]
    pub flutter: f32,
}

fn d_seed() -> u64 { 42 }
fn one() -> f32 { 1.0 }
fn two() -> f32 { 2.0 }
fn yes() -> bool { true }
fn white() -> [f32; 3] { [1.0; 3] }
fn d_fov() -> f32 { 55.0 }
fn d_ground_res() -> f32 { 0.02 }
fn d_wavelength() -> f32 { 6.0 }
fn d_f0() -> f32 { 0.04 }
fn all_faces() -> Vec<Face> { vec![Face::Front, Face::Back, Face::Top, Face::Start, Face::End] }
fn d_leaf_density() -> f32 { 3800.0 }
fn d_wall_base() -> f32 { -0.1 }
fn d_jitter() -> f32 { 0.06 }
fn d_pitch() -> f32 { 38.0 }
fn d_overhang() -> f32 { 0.45 }
fn d_gable_overhang() -> f32 { 0.3 }
fn d_wall_t() -> f32 { 0.3 }
fn d_plinth() -> f32 { 0.45 }
fn d_panes() -> u32 { 1 }
fn d_spacing() -> f32 { 0.8 }
fn d_surface_soil() -> Surface { Surface::Soil }
