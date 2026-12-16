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
    /// Half-size of the finite ground underlay. Beyond it, the HDRI is visible down to the
    /// lower horizon instead of being hidden by an endless flat plane.
    #[serde(default = "d_ground_extent")]
    pub ground_extent: f32,
    /// If set, size the ground around the garden-map bounds instead of the world origin.
    /// This lets the HDRI start a few metres outside an off-centre garden.
    #[serde(default)]
    pub ground_margin: Option<f32>,
    /// Place the HDRI on a finite sphere around this garden. Zero/omitted means an
    /// infinite direction-only background, as used by conventional image-based lighting.
    #[serde(default)]
    pub backdrop_radius: Option<f32>,
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default)]
    pub exposure_ev: f32,
    #[serde(default = "one")]
    pub wind: f32,
}

fn d_ground_extent() -> f32 { 250.0 }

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
    /// Low-frequency garden relief. `x` is maximum height (m), `y` is wavelength (m).
    /// Paving and the house pad remain flat.
    #[serde(default)]
    pub relief: Option<[f32; 2]>,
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
    Cottage(CottageSpec),
    Tree(TreeSpec),
    Fence(FenceSpec),
    Scatter(ScatterSpec),
    Terrain(TerrainSpec),
    Road(RoadSpec),
    Forest(ForestSpec),
    Meadow(MeadowSpec),
    Flagpole(FlagpoleSpec),
    Woodpile(WoodpileSpec),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Poly Haven model id (assets/models/<id>/<id>.gltf).
    pub asset: String,
    /// Use only this root node of the model (trees ship as several variants).
    #[serde(default)]
    pub variant: Option<usize>,
    /// Draw simplified copies beyond this camera distance (heavy photoscanned plants).
    #[serde(default)]
    pub lod_distance: Option<f32>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Species {
    /// Silver birch (Betula pendula): slender white trunk, weeping twigs.
    Birch,
    /// Apple (Malus domestica): short trunk, gnarled spreading crown.
    Apple,
    /// Pedunculate oak (Quercus robur): massive trunk, wide crooked limbs.
    Oak,
    /// Norway spruce (Picea abies): conical conifer, whorled limbs with hanging branchlets;
    /// needle sprays are generated (no atlas).
    Spruce,
}

/// Procedurally grown tree.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TreeSpec {
    pub species: Species,
    pub position: [f32; 3],
    #[serde(default)]
    pub yaw_deg: f32,
    /// Overall size relative to the species' typical garden size.
    #[serde(default = "one")]
    pub scale: f32,
    /// Shape seed (defaults to one drawn from the garden seed).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Bark texture; may be omitted for birch (a white birch bark is generated).
    #[serde(default)]
    pub bark: Option<MaterialSpec>,
    #[serde(default)]
    pub leaves: LeafSpec,
    /// Apples hanging in the crown.
    #[serde(default)]
    pub fruit: u32,
    #[serde(default = "d_tree_wind")]
    pub wind: f32,
    #[serde(default = "one")]
    pub flutter: f32,
    #[serde(default = "yes")]
    pub canopy_occluder: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeafSpec {
    /// ambientCG leaf atlas id (assets/textures/<id>/color.jpg, opacity.jpg, normal.jpg).
    /// Required for deciduous species; spruce needles are generated.
    #[serde(default)]
    pub atlas: Option<String>,
    /// Leaves in the atlas: columns, rows.
    #[serde(default = "d_grid")]
    pub grid: [u32; 2],
    /// Length of one leaf spray, the twig card composed from the atlas (defaults per species).
    #[serde(default)]
    pub size_m: Option<f32>,
    /// Multiplies the species' leaf count.
    #[serde(default = "one")]
    pub density: f32,
    #[serde(default = "white")]
    pub tint: [f32; 3],
}

impl Default for LeafSpec {
    fn default() -> Self {
        Self { atlas: None, grid: d_grid(), size_m: None, density: 1.0, tint: [1.0; 3] }
    }
}

/// Picket fence (staket) along a polyline.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FenceSpec {
    pub points: Vec<[f32; 2]>,
    #[serde(default = "d_fence_h")]
    pub height: f32,
    #[serde(default = "d_post_spacing")]
    pub post_spacing: f32,
    /// Centre-to-centre distance of the pickets.
    #[serde(default = "d_picket_spacing")]
    pub picket_spacing: f32,
    #[serde(default = "d_picket_w")]
    pub picket_width: f32,
    /// Openings along the fence: `[distance from the start, width]`.
    #[serde(default)]
    pub gaps: Vec<[f32; 2]>,
    #[serde(default = "d_fence_mat")]
    pub material: MaterialSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WallSide {
    /// The facade (faces -z at yaw 0).
    #[default]
    Front,
    Back,
    /// -x end (gable) at yaw 0.
    Left,
    /// +x end (gable).
    Right,
}

/// Swedish timber cottage: board-and-batten siding (Falu red), white corner boards, window
/// surrounds and glazing bars, gable roof with white barge boards, chimney.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CottageSpec {
    /// Centre of the front wall's outer face at ground level.
    pub position: [f32; 2],
    /// 0: the front faces -z (the house extends towards +z).
    #[serde(default)]
    pub yaw_deg: f32,
    pub width: f32,
    pub depth: f32,
    pub eave_height: f32,
    #[serde(default = "d_pitch")]
    pub roof_pitch_deg: f32,
    #[serde(default = "d_cottage_overhang")]
    pub overhang: f32,
    #[serde(default = "d_cottage_overhang")]
    pub gable_overhang: f32,
    #[serde(default = "d_wall_t")]
    pub wall_thickness: f32,
    #[serde(default = "d_cottage_plinth")]
    pub plinth_height: f32,
    /// Vertical battens over the boards (lockpanel): `[spacing, width, depth]`.
    #[serde(default = "d_battens")]
    pub battens: Option<[f32; 3]>,
    #[serde(default = "d_corner_w")]
    pub corner_board_width: f32,
    #[serde(default = "d_trim_w")]
    pub trim_width: f32,
    /// Front-window glass mirrors the scene (planar reflection; one house per garden).
    #[serde(default = "yes")]
    pub reflections: bool,
    pub windows: Vec<WindowSpec>,
    #[serde(default)]
    pub doors: Vec<DoorSpec>,
    /// `[x, z, width, depth]` from the front-wall centre; reaches above the ridge.
    #[serde(default)]
    pub chimney: Option<[f32; 4]>,
    pub materials: CottageMaterials,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowSpec {
    #[serde(default)]
    pub wall: WallSide,
    /// Centre along the wall from its middle (positive = right when facing the wall).
    pub x: f32,
    pub width: f32,
    pub bottom: f32,
    pub top: f32,
    /// Casements side by side.
    #[serde(default = "d_casements")]
    pub casements: u32,
    /// Panes stacked in each casement (glazing bars between them).
    #[serde(default = "d_rows")]
    pub rows: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DoorSpec {
    #[serde(default)]
    pub wall: WallSide,
    pub x: f32,
    #[serde(default = "d_door_w")]
    pub width: f32,
    #[serde(default = "d_door_h")]
    pub height: f32,
    /// Linear RGB of the door leaf.
    #[serde(default = "d_door_col")]
    pub color: [f32; 3],
    /// Granite steps up to the threshold.
    #[serde(default = "d_steps")]
    pub steps: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CottageMaterials {
    pub walls: MaterialSpec,
    pub roof: MaterialSpec,
    pub plinth: MaterialSpec,
    /// Corner boards, window surrounds, barge boards (white).
    #[serde(default = "d_trim_mat")]
    pub trim: MaterialSpec,
    pub chimney: MaterialSpec,
    /// Door steps.
    pub steps: MaterialSpec,
}

/// Countryside around the garden: a terrain mesh from the garden edge out to `extent`, with
/// gentle hills that start `hills_from` metres outside the garden. Objects outside the garden
/// stand on it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainSpec {
    pub material: MaterialSpec,
    /// The garden (kept flat at y = 0, no terrain mesh). Default: bounds of the ground areas.
    #[serde(default)]
    pub hole: Option<[[f32; 2]; 2]>,
    /// Half-size of the terrain square.
    #[serde(default = "d_extent")]
    pub extent: f32,
    /// Hill height and wavelength.
    #[serde(default = "d_hills")]
    pub hills: [f32; 2],
    /// Hills rise from this distance outside the hole, reaching full height `hills_ramp` later.
    #[serde(default = "d_hills_from")]
    pub hills_from: f32,
    #[serde(default = "d_hills_ramp")]
    pub hills_ramp: f32,
    /// Level pads (building plots); `flat_margin` blends them into the hills.
    #[serde(default)]
    pub flat: Vec<Shape>,
    #[serde(default = "d_flat_margin")]
    pub flat_margin: f32,
    #[serde(default)]
    pub seed: u32,
}

/// A gravel road: a ribbon along a smoothed polyline that follows the terrain.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadSpec {
    pub points: Vec<[f32; 2]>,
    #[serde(default = "d_road_w")]
    pub width: f32,
    pub material: MaterialSpec,
    /// Grass strip along the middle (grässträng), as a fraction of the width (0 = none).
    #[serde(default)]
    pub centre_grass: f32,
}

/// One species in a forest mix.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForestTree {
    /// A procedural species, or
    #[serde(default)]
    pub species: Option<Species>,
    /// a Poly Haven tree model whose root nodes are variants (e.g. "fir_tree_01").
    #[serde(default)]
    pub asset: Option<String>,
    #[serde(default = "one")]
    pub weight: f32,
    #[serde(default)]
    pub bark: Option<MaterialSpec>,
    #[serde(default)]
    pub leaves: LeafSpec,
    #[serde(default = "one_two")]
    pub scale: [f32; 2],
    #[serde(default = "d_tree_wind")]
    pub wind: f32,
}

/// Many trees planted in a region with a few shared low-detail variants per species.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForestSpec {
    pub trees: Vec<ForestTree>,
    /// Region to plant in.
    pub within: Shape,
    /// Regions to keep clear (the garden, fields...).
    #[serde(default)]
    pub exclude: Vec<Shape>,
    pub count: u32,
    /// Minimum distance between trunks.
    #[serde(default = "d_forest_spacing")]
    pub spacing: f32,
    /// Grown variants per species.
    #[serde(default = "d_variants")]
    pub variants: u32,
    /// Foliage detail of the variants (1 = like a single tree).
    #[serde(default = "d_detail")]
    pub detail: f32,
    #[serde(default)]
    pub seed: u32,
}

/// Uncut grass and wild flowers (äng) as instanced tufts on the terrain outside the garden.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeadowSpec {
    /// Region to cover.
    pub within: Shape,
    #[serde(default)]
    pub exclude: Vec<Shape>,
    /// Tufts per m² at `distance[0]` from the garden and at `distance[1]`; none beyond.
    pub density: [f32; 2],
    pub distance: [f32; 2],
    /// Tuft height range.
    #[serde(default = "d_tuft_h")]
    pub height: [f32; 2],
    /// Flowers per tuft card (0..1): buttercups, clover, daisies, cow parsley, harebells.
    #[serde(default = "d_flowers")]
    pub flowers: f32,
    #[serde(default = "white")]
    pub tint: [f32; 3],
    #[serde(default = "d_meadow_wind")]
    pub wind: f32,
}

/// Flagpole with a waving Swedish flag (or any two-colour Nordic cross).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlagpoleSpec {
    pub position: [f32; 2],
    #[serde(default = "d_pole_h")]
    pub height: f32,
    /// Flag length (along the fly); the height is 5/8 of it.
    #[serde(default = "d_flag_len")]
    pub flag_length: f32,
    #[serde(default = "d_flag_field")]
    pub field: [f32; 3],
    #[serde(default = "d_flag_cross")]
    pub cross: [f32; 3],
    /// Direction the flag flies (degrees, 0 = +x).
    #[serde(default)]
    pub wind_deg: f32,
}

/// A stack of split firewood (vedtrave) under a small roof against a wall.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WoodpileSpec {
    pub position: [f32; 2],
    #[serde(default)]
    pub yaw_deg: f32,
    #[serde(default = "d_pile_len")]
    pub length: f32,
    #[serde(default = "d_pile_h")]
    pub height: f32,
    /// Log length (= pile depth).
    #[serde(default = "d_log_len")]
    pub log_length: f32,
    #[serde(default = "yes")]
    pub roof: bool,
}

fn d_extent() -> f32 { 600.0 }
fn d_hills() -> [f32; 2] { [3.0, 90.0] }
fn d_hills_from() -> f32 { 8.0 }
fn d_hills_ramp() -> f32 { 40.0 }
fn d_flat_margin() -> f32 { 10.0 }
fn d_road_w() -> f32 { 3.2 }
fn one_two() -> [f32; 2] { [0.8, 1.15] }
fn d_forest_spacing() -> f32 { 3.0 }
fn d_variants() -> u32 { 3 }
fn d_detail() -> f32 { 0.35 }
fn d_tuft_h() -> [f32; 2] { [0.35, 0.7] }
fn d_flowers() -> f32 { 0.5 }
fn d_meadow_wind() -> f32 { 0.6 }
fn d_pole_h() -> f32 { 8.0 }
fn d_flag_len() -> f32 { 1.6 }
fn d_flag_field() -> [f32; 3] { [0.0, 0.16, 0.4] }
fn d_flag_cross() -> [f32; 3] { [0.95, 0.68, 0.0] }
fn d_pile_len() -> f32 { 2.4 }
fn d_pile_h() -> f32 { 1.5 }
fn d_log_len() -> f32 { 0.4 }

fn d_tree_wind() -> f32 { 0.8 }
fn d_grid() -> [u32; 2] { [3, 2] }
fn d_fence_h() -> f32 { 0.95 }
fn d_post_spacing() -> f32 { 2.0 }
fn d_picket_spacing() -> f32 { 0.12 }
fn d_picket_w() -> f32 { 0.07 }
fn d_fence_mat() -> MaterialSpec {
    MaterialSpec { texture: None, scale_m: 2.0, tint: [0.78, 0.78, 0.75], roughness: Some(0.6), f0: 0.04 }
}
fn d_trim_mat() -> MaterialSpec {
    MaterialSpec { texture: None, scale_m: 2.0, tint: [0.8, 0.8, 0.77], roughness: Some(0.55), f0: 0.04 }
}
fn d_cottage_overhang() -> f32 { 0.4 }
fn d_cottage_plinth() -> f32 { 0.4 }
fn d_battens() -> Option<[f32; 3]> { Some([0.2, 0.045, 0.022]) }
fn d_corner_w() -> f32 { 0.15 }
fn d_trim_w() -> f32 { 0.1 }
fn d_casements() -> u32 { 2 }
fn d_rows() -> u32 { 3 }
fn d_door_w() -> f32 { 0.95 }
fn d_door_h() -> f32 { 2.05 }
fn d_door_col() -> [f32; 3] { [0.75, 0.75, 0.72] }
fn d_steps() -> u32 { 2 }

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
