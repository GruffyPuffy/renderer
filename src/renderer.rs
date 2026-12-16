//! Frame rendering: shadow cascades, the lit main pass (MRT), and the post chain.
use crate::assets::{self, AssetStore, ImageData, TexKind};
use crate::camera::Camera;
use crate::env::{self, EnvData, Ibl};
use crate::gpu::{self, Tex};
use crate::garden::{self, GardenSpec, Scene};
use anyhow::Result;
use glam::{Mat4, Vec3};
use std::path::{Path, PathBuf};
use wgpu::ShaderStages as S;
use wgpu::TextureUsages as U;

const SHADOW_RES: u32 = 4096;
const CASCADES: usize = 4;
const SHADOW_DEPTH_RANGE: f32 = 200.0;
const MAX_BLADES: u32 = 5_000_000;
const BLOOM_LEVELS: usize = 6;
/// Planar reflection (window glass): fixed-size target, separate grass buffer.
const REFL_W: u32 = 1280;
const REFL_H: u32 = 720;
const MAX_REFL_BLADES: u32 = 1_500_000;
const REFL_GRASS_LOD: f32 = 1.6;
const PASS_REFL: usize = CASCADES;
const PASS_MAIN: usize = CASCADES + 1;

fn frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let (r0, r1, r2, r3) = (vp.row(0), vp.row(1), vp.row(2), vp.row(3));
    let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2];
    let mut out = [[0.0f32; 4]; 6];
    for (i, p) in planes.iter().enumerate() {
        let l = p.truncate().length();
        out[i] = if l > 1e-6 { (*p / l).into() } else { [0.0, 0.0, 0.0, 1.0] };
    }
    out
}

fn aabb_visible(planes: &[[f32; 4]; 6], lo: Vec3, hi: Vec3) -> bool {
    planes.iter().all(|p| {
        let n = Vec3::new(p[0], p[1], p[2]);
        let far = Vec3::new(if n.x > 0.0 { hi.x } else { lo.x }, if n.y > 0.0 { hi.y } else { lo.y }, if n.z > 0.0 { hi.z } else { lo.z });
        n.dot(far) + p[3] >= 0.0
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    view_proj_nj: [[f32; 4]; 4],
    cascade_vp: [[[f32; 4]; 4]; 4],
    cascade_splits: [f32; 4],
    cascade_texel: [f32; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    screen: [f32; 4],
    jitter: [f32; 4],
    wind: [f32; 4],
    params: [f32; 4],
    env: [f32; 4],
    misc: [f32; 4],
    post: [f32; 4],
    frustum: [[f32; 4]; 6],
    sh: [[f32; 4]; 9],
    occluders: [[f32; 4]; 64],
    occluder_opacity: [[f32; 4]; 16],
    counts: [u32; 4],
    refl_view_proj: [[f32; 4]; 4],
    ground_map: [f32; 4],
    ground_scale: [f32; 4],
    backdrop: [f32; 4],
    relief: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialGpu {
    base_factor: [f32; 4],
    uv_xform: [f32; 4],
    params: [f32; 4],
    params2: [f32; 4],
    tint: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GrassParams {
    origin: [f32; 2],
    cell: f32,
    max_blades: u32,
    dims: [u32; 2],
    exclusion_count: u32,
    height: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub taa: bool,
    pub ssao: bool,
    pub bloom: bool,
    pub exposure_ev: f32,
    pub env_yaw: f32,
    pub wind: f32,
    pub sharpen: f32,
    pub debug: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { taa: true, ssao: true, bloom: true, exposure_ev: 0.0, env_yaw: 280f32.to_radians(), wind: 1.0, sharpen: 0.5, debug: 0 }
    }
}

struct Material {
    bind_group: wgpu::BindGroup,
    alpha_test: bool,
}

struct Targets {
    w: u32,
    h: u32,
    direct: Tex,
    indirect: Tex,
    normal: Tex,
    motion: Tex,
    depth: Tex,
    #[allow(dead_code)] // keeps the TAA history textures alive for the bind groups
    history: [Tex; 2],
    bg_ssao: wgpu::BindGroup,
    bg_blur: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
    bg_taa: [wgpu::BindGroup; 2],
    bg_down: Vec<[wgpu::BindGroup; 2]>,
    bg_up: Vec<wgpu::BindGroup>,
    bloom_sizes: Vec<(u32, u32)>,
    bg_exposure: wgpu::BindGroup,
    bg_tonemap: [wgpu::BindGroup; 2],
    bg_tonemap_nobloom: [wgpu::BindGroup; 2],
}

struct ReflTargets {
    direct: Tex,
    indirect: Tex,
    normal: Tex,
    motion: Tex,
    depth: Tex,
}

struct ReflGrass {
    gen0: wgpu::BindGroup,
    gen1: wgpu::BindGroup,
    clamp: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    args: wgpu::Buffer,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    globals_buf: wgpu::Buffer,
    globals: Globals,
    lit_bg0: wgpu::BindGroup,
    // planar reflection
    lit_bg0_refl: wgpu::BindGroup,
    refl_globals_buf: wgpu::Buffer,
    refl_globals: Globals,
    refl: ReflTargets,
    refl_grass: ReflGrass,
    refl_active: bool,
    shadow_bg0: wgpu::BindGroup,
    shadow_views: Vec<wgpu::TextureView>,
    // meshes
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    inst_bg: wgpu::BindGroup,
    materials: Vec<Material>,
    prefabs: Vec<assets::Prefab>,
    scene: Scene,
    p_mesh: wgpu::RenderPipeline,
    p_mesh_masked: wgpu::RenderPipeline,
    p_shadow: wgpu::RenderPipeline,
    p_shadow_masked: wgpu::RenderPipeline,
    // hedge
    leaf_bg: wgpu::BindGroup,
    leaf_count: u32,
    p_hedge: wgpu::RenderPipeline,
    p_hedge_shadow: wgpu::RenderPipeline,
    // grass
    grass_args: wgpu::Buffer,
    grass_params: GrassParams,
    p_grass_gen: wgpu::ComputePipeline,
    p_grass_clamp: wgpu::ComputePipeline,
    bg_grass_gen0: wgpu::BindGroup,
    bg_grass_gen1: wgpu::BindGroup,
    bg_grass_clamp: wgpu::BindGroup,
    bg_grass_draw: wgpu::BindGroup,
    p_grass: wgpu::RenderPipeline,
    // ground + sky
    ground_bg: wgpu::BindGroup,
    p_ground: wgpu::RenderPipeline,
    p_sky: wgpu::RenderPipeline,
    // post
    p_ssao: wgpu::ComputePipeline,
    p_blur: wgpu::ComputePipeline,
    p_composite: wgpu::ComputePipeline,
    p_taa: wgpu::ComputePipeline,
    p_down_first: wgpu::ComputePipeline,
    p_down: wgpu::ComputePipeline,
    p_up: wgpu::ComputePipeline,
    p_exposure: wgpu::ComputePipeline,
    p_tonemap: wgpu::RenderPipeline,
    p_tonemap_shot: wgpu::RenderPipeline,
    tonemap_layout: wgpu::BindGroupLayout,
    exposure_buf: wgpu::Buffer,
    lin_clamp: wgpu::Sampler,
    ibl: Ibl,
    black: Tex,
    targets: Option<Targets>,
    // environment
    sun_env: Vec3,
    sun_color: Vec3,
    sun_radius: f32,
    sh: [Vec3; 9],
    // frame state
    frame: u64,
    time: f32,
    prev_view_proj: Mat4,
    /// Culling frusta: shadow cascades 0..3, reflection, main view.
    pass_frusta: [[[f32; 4]; 6]; CASCADES + 2],
    lod_cam: Vec3,
    reset_history: bool,
    pub grass_lod: f32,
    ground_map_xf: [f32; 4],
    ground_scale: [f32; 4],
    backdrop: [f32; 4],
    relief: [f32; 4],
}

/// Storage buffers must not be empty.
fn non_empty<T: bytemuck::Zeroable + Copy>(v: &[T]) -> Vec<T> {
    if v.is_empty() { vec![T::zeroed()] } else { v.to_vec() }
}

fn rotate_y(d: Vec3, c: f32, s: f32) -> Vec3 {
    Vec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
}

fn halton(mut i: u32, b: u32) -> f32 {
    let mut f = 1.0;
    let mut r = 0.0;
    while i > 0 {
        f /= b as f32;
        r += f * (i % b) as f32;
        i /= b;
    }
    r
}

fn color_target(format: wgpu::TextureFormat) -> Option<wgpu::ColorTargetState> {
    Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })
}

const GBUF_FORMATS: [wgpu::TextureFormat; 4] = [
    wgpu::TextureFormat::Rgba16Float,
    wgpu::TextureFormat::Rgba16Float,
    wgpu::TextureFormat::Rgba16Float,
    wgpu::TextureFormat::Rg16Float,
];

struct PipeDesc<'a> {
    label: &'a str,
    layout: &'a wgpu::PipelineLayout,
    module: &'a wgpu::ShaderModule,
    vs: &'a str,
    fs: Option<&'a str>,
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    topology: wgpu::PrimitiveTopology,
    cull: Option<wgpu::Face>,
    shadow: bool,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    constants: &'a [(&'a str, f64)],
}

fn make_pipeline(device: &wgpu::Device, d: PipeDesc) -> wgpu::RenderPipeline {
    let targets: Vec<Option<wgpu::ColorTargetState>> =
        if d.shadow { vec![] } else { GBUF_FORMATS.iter().map(|f| color_target(*f)).collect() };
    let opts = wgpu::PipelineCompilationOptions { constants: d.constants, zero_initialize_workgroup_memory: true };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(d.label),
        layout: Some(d.layout),
        vertex: wgpu::VertexState {
            module: d.module,
            entry_point: Some(d.vs),
            compilation_options: opts.clone(),
            buffers: d.buffers,
        },
        primitive: wgpu::PrimitiveState { topology: d.topology, cull_mode: d.cull, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: gpu::DEPTH,
            depth_write_enabled: Some(d.depth_write),
            depth_compare: Some(d.depth_compare),
            stencil: Default::default(),
            bias: if d.shadow {
                wgpu::DepthBiasState { constant: 2, slope_scale: 2.5, clamp: 0.0 }
            } else {
                Default::default()
            },
        }),
        multisample: Default::default(),
        fragment: d.fs.map(|fs| wgpu::FragmentState {
            module: d.module,
            entry_point: Some(fs),
            compilation_options: opts.clone(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Renderer {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        output_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        root: &Path,
        spec: &GardenSpec,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        // ------------------------------------------------------------ CPU loading in parallel
        let env_path = root.join("assets/hdri").join(format!("{}.hdr", spec.environment.hdri));
        let env_thread = std::thread::spawn(move || env::load_env(&env_path));
        let mut store = AssetStore::default();
        let scene = garden::build_scene(spec, &mut store, root)?;
        let grass_lod = scene.grass.lod_distance;
        // Ground textures (fixed slots: lawn, soil, paving).
        let (lawn, soil, paving) = (&scene.ground.lawn.0, &scene.ground.soil.0, &scene.ground.paving.0);
        let ground_reqs: Vec<(PathBuf, TexKind)> = vec![
            (lawn.join("diff.jpg"), TexKind::Srgb),
            (lawn.join("nor.png"), TexKind::Normal),
            (lawn.join("arm.jpg"), TexKind::Linear),
            (soil.join("diff.jpg"), TexKind::Srgb),
            (soil.join("nor.png"), TexKind::Normal),
            (soil.join("arm.jpg"), TexKind::Linear),
            (soil.join("disp.png"), TexKind::Linear),
            (paving.join("diff.jpg"), TexKind::Srgb),
            (paving.join("nor.png"), TexKind::Normal),
            (paving.join("arm.jpg"), TexKind::Linear),
            (paving.join("disp.png"), TexKind::Linear),
        ];
        let ground_ids: Vec<usize> = ground_reqs.into_iter().map(|(p, k)| store.texture(p, k, None, 4096)).collect();
        log::info!("decoding {} textures...", store.tex_requests.len());
        let images = assets::load_images_parallel(&store.tex_requests)?;
        log::info!("textures decoded in {:.1}s", t0.elapsed().as_secs_f32());
        let env_data: EnvData = env_thread.join().unwrap()?;

        // ------------------------------------------------------------ textures + samplers
        let textures: Vec<Tex> = images
            .iter()
            .enumerate()
            .map(|(i, img): (usize, &ImageData)| {
                let fmt = match img.kind {
                    TexKind::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
                    _ => wgpu::TextureFormat::Rgba8Unorm,
                };
                gpu::upload_mips(&device, &queue, &format!("tex{i}"), img.w, img.h, fmt, 4, &img.mips)
            })
            .collect();
        drop(images);
        let solid = |label: &str, px: [u8; 4], fmt| gpu::upload_mips(&device, &queue, label, 1, 1, fmt, 4, &[px.to_vec()]);
        let white = solid("white", [255, 255, 255, 255], wgpu::TextureFormat::Rgba8UnormSrgb);
        let flat = solid("flat normal", [128, 128, 255, 255], wgpu::TextureFormat::Rgba8Unorm);
        let arm_default = solid("arm", [255, 255, 0, 255], wgpu::TextureFormat::Rgba8Unorm);
        let black = solid("black", [0, 0, 0, 255], wgpu::TextureFormat::Rgba8Unorm);

        let aniso = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aniso"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let lin_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let shadow_cmp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow cmp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let ibl = env::build_ibl(&device, &queue, &env_data);

        // Ground map: signed distances to lawn / paving / soil (see garden::ground_map).
        let gmap = &scene.ground_map;
        let ground_map = gpu::upload_mips(
            &device,
            &queue,
            "ground map",
            gmap.w,
            gmap.h,
            wgpu::TextureFormat::Rgba16Float,
            8,
            &[bytemuck::cast_slice(&gmap.to_rgba16f()).to_vec()],
        );
        let map_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ground map"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let ground_map_xf = [gmap.origin.x, gmap.origin.y, 1.0 / (gmap.w as f32 * gmap.texel), 1.0 / (gmap.h as f32 * gmap.texel)];
        let ground_scale = [
            scene.ground.lawn.1,
            scene.ground.soil.1,
            scene.ground.paving.1,
            spec.environment.ground_margin.map_or(spec.environment.ground_extent, |m| -m.max(0.0)),
        ];

        // ------------------------------------------------------------ layouts
        let vf = S::VERTEX | S::FRAGMENT;
        let lit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lit g0"),
            entries: &[
                gpu::uniform_entry(0, vf | S::COMPUTE, false),
                gpu::tex_entry(1, S::FRAGMENT, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
                gpu::sampler_entry(2, S::FRAGMENT, wgpu::SamplerBindingType::Comparison),
                gpu::tex_entry(3, S::FRAGMENT, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::Cube),
                gpu::float_tex_entry(4, S::FRAGMENT),
                gpu::sampler_entry(5, S::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                gpu::float_tex_entry(6, S::FRAGMENT),
                gpu::float_tex_entry(8, S::FRAGMENT),
                gpu::float_tex_entry(9, S::FRAGMENT),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow g0"),
            entries: &[gpu::uniform_entry(0, vf, false), gpu::uniform_entry(7, S::VERTEX, true)],
        });
        let storage_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("storage"),
            entries: &[gpu::storage_ro_entry(0, S::VERTEX_FRAGMENT)],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &[
                gpu::uniform_entry(0, vf, false),
                gpu::float_tex_entry(1, S::FRAGMENT),
                gpu::float_tex_entry(2, S::FRAGMENT),
                gpu::float_tex_entry(3, S::FRAGMENT),
                gpu::sampler_entry(4, S::FRAGMENT, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let mut ground_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..11).map(|i| gpu::float_tex_entry(i, S::FRAGMENT)).collect();
        ground_entries.push(gpu::sampler_entry(11, S::FRAGMENT, wgpu::SamplerBindingType::Filtering));
        ground_entries.push(gpu::float_tex_entry(12, S::VERTEX_FRAGMENT));
        ground_entries.push(gpu::sampler_entry(13, S::VERTEX_FRAGMENT, wgpu::SamplerBindingType::Filtering));
        let ground_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground"),
            entries: &ground_entries,
        });
        let pl = |bgls: &[Option<&wgpu::BindGroupLayout>]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: bgls,
                immediate_size: 0,
            })
        };
        let pl_mesh = pl(&[Some(&lit_layout), Some(&storage_layout), Some(&material_layout)]);
        let pl_mesh_shadow = pl(&[Some(&shadow_layout), Some(&storage_layout), Some(&material_layout)]);
        let pl_storage = pl(&[Some(&lit_layout), Some(&storage_layout)]);
        let pl_storage_shadow = pl(&[Some(&shadow_layout), Some(&storage_layout)]);
        let pl_ground = pl(&[Some(&lit_layout), None, Some(&ground_layout)]);
        let pl_sky = pl(&[Some(&lit_layout)]);

        // ------------------------------------------------------------ shared buffers
        let globals: Globals = bytemuck::Zeroable::zeroed();
        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut sp_data = vec![0u32; 64 * CASCADES];
        for c in 0..CASCADES {
            sp_data[c * 64] = c as u32;
        }
        let shadow_pass_buf = gpu::buffer_init(&device, "shadow pass", bytemuck::cast_slice(&sp_data), wgpu::BufferUsages::UNIFORM);

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow map"),
            size: wgpu::Extent3d { width: SHADOW_RES, height: SHADOW_RES, depth_or_array_layers: CASCADES as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu::DEPTH,
            usage: U::RENDER_ATTACHMENT | U::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_array = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_views = (0..CASCADES as u32)
            .map(|c| {
                shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: c,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        use wgpu::BindingResource as R;
        let refl_globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("reflection globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rt = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let refl = ReflTargets {
            direct: gpu::tex2d(&device, "refl direct", REFL_W, REFL_H, 1, gpu::HDR, rt),
            indirect: gpu::tex2d(&device, "refl indirect", REFL_W, REFL_H, 1, gpu::HDR, rt),
            normal: gpu::tex2d(&device, "refl normal", REFL_W, REFL_H, 1, gpu::HDR, rt),
            motion: gpu::tex2d(&device, "refl motion", REFL_W, REFL_H, 1, wgpu::TextureFormat::Rg16Float, rt),
            depth: gpu::tex2d(&device, "refl depth", REFL_W, REFL_H, 1, gpu::DEPTH, rt),
        };
        let lit_group = |label: &str, g: &wgpu::Buffer, r_direct: &wgpu::TextureView, r_indirect: &wgpu::TextureView| {
            gpu::bind_group(
                &device,
                label,
                &lit_layout,
                &[
                    (0, g.as_entire_binding()),
                    (1, R::TextureView(&shadow_array)),
                    (2, R::Sampler(&shadow_cmp)),
                    (3, R::TextureView(&ibl.spec_cube)),
                    (4, R::TextureView(&ibl.brdf_lut.view)),
                    (5, R::Sampler(&lin_clamp)),
                    (6, R::TextureView(&ibl.equirect.view)),
                    (8, R::TextureView(r_direct)),
                    (9, R::TextureView(r_indirect)),
                ],
            )
        };
        let lit_bg0 = lit_group("lit g0", &globals_buf, &refl.direct.view, &refl.indirect.view);
        // The reflection pass must not sample its own targets; glass is clipped away there anyway.
        let lit_bg0_refl = lit_group("lit g0 refl", &refl_globals_buf, &black.view, &black.view);
        let shadow_bg0 = gpu::bind_group(
            &device,
            "shadow g0",
            &shadow_layout,
            &[
                (0, globals_buf.as_entire_binding()),
                (
                    7,
                    R::Buffer(wgpu::BufferBinding { buffer: &shadow_pass_buf, offset: 0, size: wgpu::BufferSize::new(16) }),
                ),
            ],
        );

        // ------------------------------------------------------------ meshes
        let vbuf = gpu::buffer_init(&device, "vertices", bytemuck::cast_slice(&store.vertices), wgpu::BufferUsages::VERTEX);
        let ibuf = gpu::buffer_init(&device, "indices", bytemuck::cast_slice(&store.indices), wgpu::BufferUsages::INDEX);
        let inst_buf =
            gpu::buffer_init(&device, "instances", bytemuck::cast_slice(&non_empty(&scene.instances)), wgpu::BufferUsages::STORAGE);
        let inst_bg = gpu::bind_group(&device, "instances", &storage_layout, &[(0, inst_buf.as_entire_binding())]);
        log::info!("meshes: {} vertices, {} indices", store.vertices.len(), store.indices.len());

        let materials: Vec<Material> = store
            .materials
            .iter()
            .map(|m| {
                let data = MaterialGpu {
                    base_factor: m.base_factor.into(),
                    uv_xform: [m.uv_scale.x, m.uv_scale.y, m.uv_offset.x, m.uv_offset.y],
                    params: [m.rough, m.metal, m.normal_scale, m.cutoff],
                    params2: [m.uv_set as f32, m.translucency, m.world_uv_scale, m.ao_strength],
                    tint: [m.trans_tint.x, m.trans_tint.y, m.trans_tint.z, m.f0],
                    extra: [if m.planar_mirror { 1.0 } else { 0.0 }, m.up_bias, 0.0, 0.0],
                };
                let ub = gpu::buffer_init(&device, &m.name, bytemuck::bytes_of(&data), wgpu::BufferUsages::UNIFORM);
                let t = |id: Option<usize>, def: &Tex| -> wgpu::TextureView {
                    id.map(|i| textures[i].view.clone()).unwrap_or_else(|| def.view.clone())
                };
                let (b, n, a) = (t(m.base_tex, &white), t(m.normal_tex, &flat), t(m.arm_tex, &arm_default));
                let bg = gpu::bind_group(
                    &device,
                    &m.name,
                    &material_layout,
                    &[
                        (0, ub.as_entire_binding()),
                        (1, R::TextureView(&b)),
                        (2, R::TextureView(&n)),
                        (3, R::TextureView(&a)),
                        (4, R::Sampler(&aniso)),
                    ],
                );
                Material { bind_group: bg, alpha_test: m.alpha_test }
            })
            .collect();

        let globals_src = include_str!("shaders/globals.wgsl");
        let lighting_src = include_str!("shaders/lighting.wgsl");
        let mesh_mod = gpu::shader(&device, "mesh", &[globals_src, lighting_src, include_str!("shaders/mesh.wgsl")]);
        let vlayout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<assets::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x2, 4 => Float32x2],
        };
        let base = |label, layout, module, vs, fs, buffers, shadow, constants| PipeDesc {
            label,
            layout,
            module,
            vs,
            fs,
            buffers,
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull: None,
            shadow,
            depth_write: true,
            depth_compare: if shadow { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Greater },
            constants,
        };
        let vbl = [Some(vlayout)];
        let at: &[(&str, f64)] = &[("ALPHA_TEST", 1.0)];
        let p_mesh = make_pipeline(&device, base("mesh", &pl_mesh, &mesh_mod, "vs_main", Some("fs_main"), &vbl, false, &[]));
        let p_mesh_masked =
            make_pipeline(&device, base("mesh masked", &pl_mesh, &mesh_mod, "vs_main", Some("fs_main"), &vbl, false, at));
        let p_shadow = make_pipeline(&device, base("shadow", &pl_mesh_shadow, &mesh_mod, "vs_shadow", None, &vbl, true, &[]));
        let p_shadow_masked = make_pipeline(
            &device,
            base("shadow masked", &pl_mesh_shadow, &mesh_mod, "vs_shadow", Some("fs_shadow_masked"), &vbl, true, &[]),
        );

        // ------------------------------------------------------------ hedge
        let hedge_mod = gpu::shader(&device, "hedge", &[globals_src, lighting_src, include_str!("shaders/hedge.wgsl")]);
        let leaf_buf = gpu::buffer_init(&device, "leaves", bytemuck::cast_slice(&non_empty(&scene.leaves)), wgpu::BufferUsages::STORAGE);
        let leaf_bg = gpu::bind_group(&device, "leaves", &storage_layout, &[(0, leaf_buf.as_entire_binding())]);
        let p_hedge = make_pipeline(&device, base("hedge", &pl_storage, &hedge_mod, "vs_hedge", Some("fs_hedge"), &[], false, &[]));
        let p_hedge_shadow =
            make_pipeline(&device, base("hedge shadow", &pl_storage_shadow, &hedge_mod, "vs_hedge_shadow", None, &[], true, &[]));

        // ------------------------------------------------------------ grass
        let gen_mod = gpu::shader(&device, "grass gen", &[globals_src, include_str!("shaders/grass_gen.wgsl")]);
        let grass_mod = gpu::shader(&device, "grass", &[globals_src, lighting_src, include_str!("shaders/grass.wgsl")]);
        let gs = &scene.grass;
        let dims = [(gs.size.x / gs.cell).ceil() as u32, (gs.size.y / gs.cell).ceil() as u32];
        let grass_params = GrassParams {
            origin: gs.origin.into(),
            cell: gs.cell,
            max_blades: MAX_BLADES,
            dims,
            exclusion_count: scene.exclusions.len() as u32,
            height: gs.height,
        };
        let gp_buf = gpu::buffer_init(&device, "grass params", bytemuck::bytes_of(&grass_params), wgpu::BufferUsages::UNIFORM);
        let excl_buf = gpu::buffer_init(&device, "exclusions", bytemuck::cast_slice(&non_empty(&scene.exclusions)), wgpu::BufferUsages::STORAGE);
        let blade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blades"),
            size: MAX_BLADES as u64 * 48,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grass_args = gpu::buffer_init(
            &device,
            "grass args",
            bytemuck::cast_slice(&[9u32, 0, 0, 0]),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let p_grass_gen = gpu::compute_pipeline(&device, &gen_mod, "cs_generate");
        let p_grass_clamp = gpu::compute_pipeline(&device, &gen_mod, "cs_clamp");
        let bg_grass_gen0 =
            gpu::bind_group(&device, "grass gen0", &p_grass_gen.get_bind_group_layout(0), &[(0, globals_buf.as_entire_binding())]);
        let bg_grass_gen1 = gpu::bind_group(
            &device,
            "grass gen1",
            &p_grass_gen.get_bind_group_layout(1),
            &[
                (0, blade_buf.as_entire_binding()),
                (1, grass_args.as_entire_binding()),
                (2, gp_buf.as_entire_binding()),
                (3, excl_buf.as_entire_binding()),
                (4, R::TextureView(&ground_map.view)),
                (5, R::Sampler(&map_sampler)),
            ],
        );
        let bg_grass_clamp = gpu::bind_group(
            &device,
            "grass clamp",
            &p_grass_clamp.get_bind_group_layout(1),
            &[(1, grass_args.as_entire_binding()), (2, gp_buf.as_entire_binding())],
        );
        let bg_grass_draw = gpu::bind_group(&device, "grass draw", &storage_layout, &[(0, blade_buf.as_entire_binding())]);

        // Second, sparser lawn for the reflection camera.
        let refl_gp = GrassParams { max_blades: MAX_REFL_BLADES, ..grass_params };
        let refl_gp_buf = gpu::buffer_init(&device, "refl grass params", bytemuck::bytes_of(&refl_gp), wgpu::BufferUsages::UNIFORM);
        let refl_blade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("refl blades"),
            size: MAX_REFL_BLADES as u64 * 48,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let refl_grass_args = gpu::buffer_init(
            &device,
            "refl grass args",
            bytemuck::cast_slice(&[9u32, 0, 0, 0]),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let refl_grass = ReflGrass {
            gen0: gpu::bind_group(&device, "refl grass gen0", &p_grass_gen.get_bind_group_layout(0), &[(0, refl_globals_buf.as_entire_binding())]),
            gen1: gpu::bind_group(
                &device,
                "refl grass gen1",
                &p_grass_gen.get_bind_group_layout(1),
                &[
                    (0, refl_blade_buf.as_entire_binding()),
                    (1, refl_grass_args.as_entire_binding()),
                    (2, refl_gp_buf.as_entire_binding()),
                    (3, excl_buf.as_entire_binding()),
                    (4, R::TextureView(&ground_map.view)),
                    (5, R::Sampler(&map_sampler)),
                ],
            ),
            clamp: gpu::bind_group(
                &device,
                "refl grass clamp",
                &p_grass_clamp.get_bind_group_layout(1),
                &[(1, refl_grass_args.as_entire_binding()), (2, refl_gp_buf.as_entire_binding())],
            ),
            draw: gpu::bind_group(&device, "refl grass draw", &storage_layout, &[(0, refl_blade_buf.as_entire_binding())]),
            args: refl_grass_args,
        };
        let p_grass = make_pipeline(
            &device,
            PipeDesc {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..base("grass", &pl_storage, &grass_mod, "vs_grass", Some("fs_grass"), &[], false, &[])
            },
        );

        // ------------------------------------------------------------ ground + sky
        let ground_mod = gpu::shader(&device, "ground", &[globals_src, lighting_src, include_str!("shaders/ground.wgsl")]);
        let mut ground_res: Vec<(u32, R)> =
            ground_ids.iter().enumerate().map(|(i, &id)| (i as u32, R::TextureView(&textures[id].view))).collect();
        ground_res.push((11, R::Sampler(&aniso)));
        ground_res.push((12, R::TextureView(&ground_map.view)));
        ground_res.push((13, R::Sampler(&map_sampler)));
        let ground_bg = gpu::bind_group(&device, "ground", &ground_layout, &ground_res);
        let p_ground = make_pipeline(&device, base("ground", &pl_ground, &ground_mod, "vs_ground", Some("fs_ground"), &[], false, &[]));
        let sky_mod = gpu::shader(&device, "sky", &[globals_src, lighting_src, include_str!("shaders/sky.wgsl")]);
        let p_sky = make_pipeline(
            &device,
            PipeDesc {
                depth_write: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                ..base("sky", &pl_sky, &sky_mod, "vs_sky", Some("fs_sky"), &[], false, &[])
            },
        );

        // ------------------------------------------------------------ post
        let ssao_mod = gpu::shader(&device, "ssao", &[globals_src, include_str!("shaders/ssao.wgsl")]);
        let comp_mod = gpu::shader(&device, "composite", &[globals_src, include_str!("shaders/composite.wgsl")]);
        let taa_mod = gpu::shader(&device, "taa", &[globals_src, include_str!("shaders/taa.wgsl")]);
        let post_mod = gpu::shader(&device, "post", &[globals_src, include_str!("shaders/post.wgsl")]);
        let tm_mod = gpu::shader(&device, "tonemap", &[globals_src, include_str!("shaders/tonemap.wgsl")]);
        let p_ssao = gpu::compute_pipeline(&device, &ssao_mod, "cs_ssao");
        let p_blur = gpu::compute_pipeline(&device, &ssao_mod, "cs_blur");
        let p_composite = gpu::compute_pipeline(&device, &comp_mod, "cs_composite");
        let p_taa = gpu::compute_pipeline(&device, &taa_mod, "cs_taa");
        let p_down_first = gpu::compute_pipeline(&device, &post_mod, "cs_down_first");
        let p_down = gpu::compute_pipeline(&device, &post_mod, "cs_down");
        let p_up = gpu::compute_pipeline(&device, &post_mod, "cs_up");
        let p_exposure = gpu::compute_pipeline(&device, &post_mod, "cs_exposure");
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
            entries: &[
                gpu::uniform_entry(0, S::FRAGMENT, false),
                gpu::float_tex_entry(1, S::FRAGMENT),
                gpu::float_tex_entry(2, S::FRAGMENT),
                gpu::sampler_entry(3, S::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl_tm = pl(&[Some(&tonemap_layout)]);
        let tm_pipe = |fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tonemap"),
                layout: Some(&pl_tm),
                vertex: wgpu::VertexState {
                    module: &tm_mod,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &tm_mod,
                    entry_point: Some("fs_tonemap"),
                    compilation_options: Default::default(),
                    targets: &[color_target(fmt)],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let p_tonemap = tm_pipe(output_format);
        let p_tonemap_shot = tm_pipe(wgpu::TextureFormat::Rgba8UnormSrgb);
        let exposure_buf = gpu::buffer_init(
            &device,
            "exposure",
            bytemuck::cast_slice(&[0.0f32, 1.0, 0.0, 0.0]),
            wgpu::BufferUsages::STORAGE,
        );

        let mut r = Renderer {
            targets: None,
            device,
            queue,
            globals_buf,
            globals,
            lit_bg0,
            lit_bg0_refl,
            refl_globals_buf,
            refl_globals: bytemuck::Zeroable::zeroed(),
            refl,
            refl_grass,
            refl_active: false,
            shadow_bg0,
            shadow_views,
            vbuf,
            ibuf,
            inst_bg,
            materials,
            prefabs: store.prefabs.clone(),
            scene,
            p_mesh,
            p_mesh_masked,
            p_shadow,
            p_shadow_masked,
            leaf_bg,
            leaf_count: 0,
            p_hedge,
            p_hedge_shadow,
            grass_args,
            grass_params,
            p_grass_gen,
            p_grass_clamp,
            bg_grass_gen0,
            bg_grass_gen1,
            bg_grass_clamp,
            bg_grass_draw,
            p_grass,
            ground_bg,
            p_ground,
            p_sky,
            p_ssao,
            p_blur,
            p_composite,
            p_taa,
            p_down_first,
            p_down,
            p_up,
            p_exposure,
            p_tonemap,
            p_tonemap_shot,
            tonemap_layout,
            exposure_buf,
            lin_clamp,
            ibl,
            black,
            sun_env: env_data.sun_dir,
            sun_color: env_data.sun_color,
            sun_radius: env_data.sun_radius,
            sh: env_data.sh,
            frame: 0,
            time: 0.0,
            prev_view_proj: Mat4::IDENTITY,
            pass_frusta: [[[0.0; 4]; 6]; CASCADES + 2],
            lod_cam: Vec3::ZERO,
            reset_history: true,
            grass_lod,
            ground_map_xf,
            ground_scale,
            backdrop: [
                0.0,
                0.0,
                0.0,
                spec.environment.backdrop_radius.unwrap_or(0.0).max(0.0),
            ],
            relief: spec.ground.relief.map_or([0.0; 4], |r| [r[0], r[1], 0.0, 0.0]),
        };
        r.leaf_count = r.scene.leaves.len() as u32;
        drop(env_data);
        r.resize(w, h);
        log::info!("renderer ready in {:.1}s", t0.elapsed().as_secs_f32());
        Ok(r)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        let (w, h) = (w.max(16), h.max(16));
        if let Some(t) = &self.targets {
            if t.w == w && t.h == h {
                return;
            }
        }
        self.targets = Some(self.create_targets(w, h));
        self.reset_history = true;
    }

    fn create_targets(&self, w: u32, h: u32) -> Targets {
        use wgpu::BindingResource as R;
        let d = &self.device;
        let rt = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let st = U::STORAGE_BINDING | U::TEXTURE_BINDING;
        let direct = gpu::tex2d(d, "direct", w, h, 1, gpu::HDR, rt);
        let indirect = gpu::tex2d(d, "indirect", w, h, 1, gpu::HDR, rt);
        let normal = gpu::tex2d(d, "normal", w, h, 1, gpu::HDR, rt);
        let motion = gpu::tex2d(d, "motion", w, h, 1, wgpu::TextureFormat::Rg16Float, rt);
        let depth = gpu::tex2d(d, "depth", w, h, 1, gpu::DEPTH, rt);
        let ao_a = gpu::tex2d(d, "ao a", w, h, 1, wgpu::TextureFormat::Rgba8Unorm, st);
        let ao_b = gpu::tex2d(d, "ao b", w, h, 1, wgpu::TextureFormat::Rgba8Unorm, st);
        let hdr = gpu::tex2d(d, "hdr", w, h, 1, gpu::HDR, st);
        let history = [gpu::tex2d(d, "history0", w, h, 1, gpu::HDR, st), gpu::tex2d(d, "history1", w, h, 1, gpu::HDR, st)];
        let g = self.globals_buf.as_entire_binding();
        let bg_ssao = gpu::bind_group(
            d,
            "ssao",
            &self.p_ssao.get_bind_group_layout(0),
            &[(0, g.clone()), (1, R::TextureView(&depth.view)), (2, R::TextureView(&normal.view)), (3, R::TextureView(&ao_a.view))],
        );
        let bg_blur = gpu::bind_group(
            d,
            "blur",
            &self.p_blur.get_bind_group_layout(0),
            &[
                (0, g.clone()),
                (1, R::TextureView(&depth.view)),
                (2, R::TextureView(&normal.view)),
                (3, R::TextureView(&ao_b.view)),
                (4, R::TextureView(&ao_a.view)),
            ],
        );
        let bg_composite = gpu::bind_group(
            d,
            "composite",
            &self.p_composite.get_bind_group_layout(0),
            &[
                (0, g.clone()),
                (1, R::TextureView(&direct.view)),
                (2, R::TextureView(&indirect.view)),
                (3, R::TextureView(&ao_b.view)),
                (4, R::TextureView(&depth.view)),
                (5, R::TextureView(&hdr.view)),
                (6, R::TextureView(&self.ibl.equirect.view)),
                (7, R::Sampler(&self.lin_clamp)),
            ],
        );
        let taa_bg = |i: usize| {
            gpu::bind_group(
                d,
                "taa",
                &self.p_taa.get_bind_group_layout(0),
                &[
                    (0, g.clone()),
                    (1, R::TextureView(&hdr.view)),
                    (2, R::TextureView(&history[1 - i].view)),
                    (3, R::TextureView(&motion.view)),
                    (4, R::TextureView(&depth.view)),
                    (5, R::TextureView(&history[i].view)),
                    (6, R::Sampler(&self.lin_clamp)),
                ],
            )
        };
        let bg_taa = [taa_bg(0), taa_bg(1)];

        // Bloom chain.
        let mut down = Vec::new();
        let mut bloom_sizes = Vec::new();
        for i in 0..BLOOM_LEVELS {
            let (bw, bh) = ((w >> (i + 1)).max(1), (h >> (i + 1)).max(1));
            bloom_sizes.push((bw, bh));
            down.push(gpu::tex2d(d, "bloom down", bw, bh, 1, gpu::HDR, st));
        }
        let up: Vec<Tex> = (0..BLOOM_LEVELS - 1)
            .map(|i| gpu::tex2d(d, "bloom up", bloom_sizes[i].0, bloom_sizes[i].1, 1, gpu::HDR, st))
            .collect();
        let mut bg_down = Vec::new();
        for i in 0..BLOOM_LEVELS {
            let mk = |src: &wgpu::TextureView, pipe: &wgpu::ComputePipeline| {
                gpu::bind_group(
                    d,
                    "bloom down",
                    &pipe.get_bind_group_layout(0),
                    &[(1, R::TextureView(src)), (2, R::TextureView(&down[i].view)), (3, R::Sampler(&self.lin_clamp))],
                )
            };
            if i == 0 {
                bg_down.push([mk(&history[0].view, &self.p_down_first), mk(&history[1].view, &self.p_down_first)]);
            } else {
                let b = mk(&down[i - 1].view, &self.p_down);
                bg_down.push([b.clone(), b]);
            }
        }
        let mut bg_up = Vec::new();
        for i in 0..BLOOM_LEVELS - 1 {
            let src = if i + 1 == BLOOM_LEVELS - 1 { &down[i + 1].view } else { &up[i + 1].view };
            bg_up.push(gpu::bind_group(
                d,
                "bloom up",
                &self.p_up.get_bind_group_layout(0),
                &[
                    (1, R::TextureView(src)),
                    (2, R::TextureView(&up[i].view)),
                    (3, R::Sampler(&self.lin_clamp)),
                    (4, R::TextureView(&down[i].view)),
                ],
            ));
        }
        let bg_exposure = gpu::bind_group(
            d,
            "exposure",
            &self.p_exposure.get_bind_group_layout(0),
            &[
                (0, g.clone()),
                (3, R::Sampler(&self.lin_clamp)),
                (5, self.exposure_buf.as_entire_binding()),
                (6, R::TextureView(&down[2].view)),
            ],
        );
        let tm_bg = |i: usize, bloom: &wgpu::TextureView| {
            gpu::bind_group(
                d,
                "tonemap",
                &self.tonemap_layout,
                &[
                    (0, g.clone()),
                    (1, R::TextureView(&history[i].view)),
                    (2, R::TextureView(bloom)),
                    (3, R::Sampler(&self.lin_clamp)),
                    (4, self.exposure_buf.as_entire_binding()),
                ],
            )
        };
        let bg_tonemap = [tm_bg(0, &up[0].view), tm_bg(1, &up[0].view)];
        let bg_tonemap_nobloom = [tm_bg(0, &self.black.view), tm_bg(1, &self.black.view)];
        Targets {
            w,
            h,
            direct,
            indirect,
            normal,
            motion,
            depth,
            history,
            bg_ssao,
            bg_blur,
            bg_composite,
            bg_taa,
            bg_down,
            bg_up,
            bloom_sizes,
            bg_exposure,
            bg_tonemap,
            bg_tonemap_nobloom,
        }
    }

    pub fn reset_history(&mut self) {
        self.reset_history = true;
    }

    fn update_globals(&mut self, cam: &Camera, s: &Settings, dt: f32) {
        let t = self.targets.as_ref().unwrap();
        let (w, h) = (t.w as f32, t.h as f32);
        let aspect = w / h;
        let view = cam.view();
        let proj_nj = cam.proj(aspect);
        let idx = (self.frame % 16) as u32 + 1;
        let jitter = if s.taa {
            glam::Vec2::new((halton(idx, 2) - 0.5) * 2.0 / w, (halton(idx, 3) - 0.5) * 2.0 / h)
        } else {
            glam::Vec2::ZERO
        };
        let mut proj = proj_nj;
        proj.z_axis.x += jitter.x;
        proj.z_axis.y += jitter.y;
        let vp = proj * view;
        let vp_nj = proj_nj * view;
        if self.frame == 0 {
            self.prev_view_proj = vp_nj;
        }

        let (cy, sy) = (s.env_yaw.cos(), s.env_yaw.sin());
        let sun = rotate_y(self.sun_env, cy, sy).normalize();

        // ---- cascades
        let splits = [5.0f32, 13.0, 30.0, 70.0];
        let inv_view = view.inverse();
        let tan_half = (cam.fov_y * 0.5).tan();
        let up = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let light_view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, -sun, up);
        let mut cascade_vp = [[[0.0f32; 4]; 4]; 4];
        let mut texel = [0.0f32; 4];
        for c in 0..CASCADES {
            let near = if c == 0 { cam.near } else { splits[c - 1] };
            let far = splits[c];
            let mut corners = Vec::with_capacity(8);
            for z in [near, far] {
                let hh = z * tan_half;
                let hw = hh * aspect;
                for (sx, sy2) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    corners.push(inv_view.transform_point3(Vec3::new(sx * hw, sy2 * hh, -z)));
                }
            }
            let mut centre = corners.iter().fold(Vec3::ZERO, |a, b| a + *b) / 8.0;
            let mut radius = corners.iter().map(|p| (*p - centre).length()).fold(0.0, f32::max);
            if c == CASCADES - 1 {
                // The last cascade covers the whole scene, so off-screen areas (seen in the
                // window reflections) still get shadows.
                let (lo, hi) = self.scene.bounds;
                centre = (lo + hi) * 0.5;
                radius = (hi - lo).length() * 0.5;
            }
            radius = (radius * 4.0).ceil() / 4.0;
            let t = 2.0 * radius / SHADOW_RES as f32;
            let mut cl = light_view.transform_point3(centre);
            cl.x = (cl.x / t).floor() * t;
            cl.y = (cl.y / t).floor() * t;
            let dist = -cl.z;
            let ortho = glam::camera::rh::proj::directx::orthographic(
                cl.x - radius,
                cl.x + radius,
                cl.y - radius,
                cl.y + radius,
                dist - SHADOW_DEPTH_RANGE * 0.5,
                dist + SHADOW_DEPTH_RANGE * 0.5,
            );
            cascade_vp[c] = (ortho * light_view).to_cols_array_2d();
            self.pass_frusta[c] = frustum_planes(ortho * light_view);
            texel[c] = t;
        }

        // ---- frustum planes (unjittered)
        let frustum = frustum_planes(vp_nj);
        self.pass_frusta[PASS_MAIN] = frustum;
        self.lod_cam = cam.pos;

        // ---- planar reflection camera for the window glass (mirror about the glass plane)
        let mirror = self.scene.mirror.unwrap_or(garden::MirrorPlane {
            normal: Vec3::Z,
            d_glass: 0.0,
            d_clip: 0.0,
            lo: Vec3::ZERO,
            hi: Vec3::ZERO,
        });
        let mn = mirror.normal;
        self.refl_active = self.scene.mirror.is_some()
            && mn.dot(cam.pos) > mirror.d_glass + 0.02
            && aabb_visible(&frustum, mirror.lo, mirror.hi);
        let fwd = cam.forward();
        let r_pos = cam.pos - 2.0 * (mn.dot(cam.pos) - mirror.d_glass) * mn;
        let r_fwd = fwd - 2.0 * mn.dot(fwd) * mn;
        let r_up = Vec3::Y - 2.0 * mn.dot(Vec3::Y) * mn;
        let r_view = glam::camera::rh::view::look_to_mat4(r_pos, r_fwd, r_up);
        // Oblique near plane (Lengyel) just in front of the facade, so the house itself is clipped
        // away. Reverse-Z: z_clip = w_clip - k * dist_to_plane gives depth 1 at the plane, less beyond.
        let plane_view = r_view.inverse().transpose() * mn.extend(-mirror.d_clip);
        let mut pt = proj_nj.transpose();
        pt.z_axis = pt.w_axis - plane_view * 0.4;
        let r_proj = pt.transpose();
        let r_vp = r_proj * r_view;
        let r_vp_plain = proj_nj * r_view;

        let mut sh = [[0.0f32; 4]; 9];
        for i in 0..9 {
            sh[i] = self.sh[i].extend(0.0).into();
        }
        let mut occluders = [[0.0f32; 4]; 64];
        let mut occ_op = [[0.0f32; 4]; 16];
        for (i, (o, op)) in self.scene.occluders.iter().enumerate() {
            occluders[i] = (*o).into();
            occ_op[i / 4][i % 4] = *op;
        }
        let reset = self.reset_history || self.frame == 0;
        let wind_dir = glam::Vec2::new(0.8, -0.6).normalize();
        self.globals = Globals {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            inv_proj: proj.inverse().to_cols_array_2d(),
            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
            view_proj_nj: vp_nj.to_cols_array_2d(),
            cascade_vp,
            cascade_splits: splits,
            cascade_texel: texel,
            cam_pos: cam.pos.extend(cam.near).into(),
            sun_dir: sun.extend(self.sun_radius).into(),
            sun_color: self.sun_color.extend(0.0).into(),
            screen: [w, h, 1.0 / w, 1.0 / h],
            jitter: [jitter.x, jitter.y, 0.0, 0.0],
            wind: [wind_dir.x, wind_dir.y, s.wind, 0.0],
            params: [self.time, dt.max(1e-4), self.frame as f32, s.exposure_ev],
            env: [cy, sy, 1.0, 1.0],
            misc: [SHADOW_DEPTH_RANGE, if s.ssao { 1.0 } else { 0.0 }, s.debug as f32, self.grass_lod],
            post: [
                if s.taa { 1.0 } else { 0.0 },
                if reset { 1.0 } else { 0.0 },
                if s.bloom { 0.05 } else { 0.0 },
                if s.taa { s.sharpen } else { 0.0 },
            ],
            frustum,
            sh,
            occluders,
            occluder_opacity: occ_op,
            counts: [self.scene.occluders.len() as u32, self.refl_active as u32, 0, 0],
            refl_view_proj: r_vp.to_cols_array_2d(),
            ground_map: self.ground_map_xf,
            ground_scale: self.ground_scale,
            backdrop: self.backdrop,
            relief: self.relief,
        };
        if self.refl_active {
            let mut rg = self.globals;
            rg.view_proj = r_vp.to_cols_array_2d();
            rg.inv_view_proj = r_vp_plain.inverse().to_cols_array_2d();
            rg.view = r_view.to_cols_array_2d();
            rg.proj = r_proj.to_cols_array_2d();
            rg.inv_proj = r_proj.inverse().to_cols_array_2d();
            rg.prev_view_proj = rg.view_proj;
            rg.view_proj_nj = rg.view_proj;
            // Everything uses the whole-scene cascade: the others are fitted to the main view.
            rg.cascade_splits = [-1.0, -1.0, -1.0, 1e9];
            rg.cam_pos = r_pos.extend(cam.near).into();
            rg.screen = [REFL_W as f32, REFL_H as f32, 1.0 / REFL_W as f32, 1.0 / REFL_H as f32];
            rg.jitter = [0.0; 4];
            rg.misc[3] = REFL_GRASS_LOD;
            rg.frustum = frustum_planes(r_vp_plain);
            self.pass_frusta[PASS_REFL] = rg.frustum;
            rg.counts[1] = 0;
            self.refl_globals = rg;
            self.queue.write_buffer(&self.refl_globals_buf, 0, bytemuck::bytes_of(&self.refl_globals));
        }
        self.queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&self.globals));
        self.prev_view_proj = vp_nj;
    }

    fn draw_meshes<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, masked: bool, shadow: bool, which: usize) {
        let pipe = match (masked, shadow) {
            (false, false) => &self.p_mesh,
            (true, false) => &self.p_mesh_masked,
            (false, true) => &self.p_shadow,
            (true, true) => &self.p_shadow_masked,
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(1, &self.inst_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let planes = &self.pass_frusta[which];
        for d in &self.scene.draws {
            if !aabb_visible(planes, d.lo, d.hi) {
                continue;
            }
            let dist = (self.lod_cam.clamp(d.lo, d.hi) - self.lod_cam).length();
            let Some(&(prefab, _)) = d.lods.iter().find(|l| dist <= l.1) else { continue };
            for part in &self.prefabs[prefab].parts {
                let mat = &self.materials[part.material];
                if mat.alpha_test != masked {
                    continue;
                }
                pass.set_bind_group(2, &mat.bind_group, &[]);
                pass.draw_indexed(
                    part.first_index..part.first_index + part.index_count,
                    part.base_vertex,
                    d.first_instance..d.first_instance + d.count,
                );
            }
        }
    }

    /// Render one frame. `out` is the swapchain view (may be None in headless mode);
    /// `capture` saves a PNG of this frame.
    pub fn render(&mut self, cam: &Camera, s: &Settings, dt: f32, out: Option<&wgpu::TextureView>, capture: Option<&Path>) {
        self.time += dt;
        self.update_globals(cam, s, dt);
        let hist = (self.frame % 2) as usize;
        let (w, h) = { let t = self.targets.as_ref().unwrap(); (t.w, t.h) };
        self.queue.write_buffer(&self.grass_args, 0, bytemuck::cast_slice(&[9u32, 0, 0, 0]));
        let mut enc = self.device.create_command_encoder(&Default::default());

        // ---- grass generation
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.p_grass_gen);
            pass.set_bind_group(0, &self.bg_grass_gen0, &[]);
            pass.set_bind_group(1, &self.bg_grass_gen1, &[]);
            pass.dispatch_workgroups(gpu::div_up(self.grass_params.dims[0], 16), gpu::div_up(self.grass_params.dims[1], 16), 1);
            pass.set_pipeline(&self.p_grass_clamp);
            pass.set_bind_group(1, &self.bg_grass_clamp, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        // ---- shadow cascades
        for c in 0..CASCADES {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_views[c],
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.shadow_bg0, &[(c * 256) as u32]);
            self.draw_meshes(&mut pass, false, true, c);
            self.draw_meshes(&mut pass, true, true, c);
            pass.set_pipeline(&self.p_hedge_shadow);
            pass.set_bind_group(1, &self.leaf_bg, &[]);
            pass.draw(0..12, 0..self.leaf_count);
        }

        // ---- planar reflection for the window glass
        if self.refl_active {
            self.queue.write_buffer(&self.refl_grass.args, 0, bytemuck::cast_slice(&[9u32, 0, 0, 0]));
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.p_grass_gen);
                pass.set_bind_group(0, &self.refl_grass.gen0, &[]);
                pass.set_bind_group(1, &self.refl_grass.gen1, &[]);
                pass.dispatch_workgroups(gpu::div_up(self.grass_params.dims[0], 16), gpu::div_up(self.grass_params.dims[1], 16), 1);
                pass.set_pipeline(&self.p_grass_clamp);
                pass.set_bind_group(1, &self.refl_grass.clamp, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let r = &self.refl;
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("reflection"),
                color_attachments: &[
                    clear_attachment(&r.direct.view),
                    clear_attachment(&r.indirect.view),
                    clear_attachment(&r.normal.view),
                    clear_attachment(&r.motion.view),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &r.depth.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.lit_bg0_refl, &[]);
            self.draw_meshes(&mut pass, false, false, PASS_REFL);
            pass.set_pipeline(&self.p_hedge);
            pass.set_bind_group(1, &self.leaf_bg, &[]);
            pass.draw(0..12, 0..self.leaf_count);
            self.draw_meshes(&mut pass, true, false, PASS_REFL);
            pass.set_pipeline(&self.p_grass);
            pass.set_bind_group(1, &self.refl_grass.draw, &[]);
            pass.draw_indirect(&self.refl_grass.args, 0);
            pass.set_pipeline(&self.p_ground);
            pass.set_bind_group(2, &self.ground_bg, &[]);
            pass.draw(0..6 * 64 * 64, 0..1);
            pass.set_pipeline(&self.p_sky);
            pass.draw(0..3, 0..1);
        }

        // ---- main lit pass
        {
            let t = self.targets.as_ref().unwrap();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[clear_attachment(&t.direct.view), clear_attachment(&t.indirect.view), clear_attachment(&t.normal.view), clear_attachment(&t.motion.view)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.lit_bg0, &[]);
            self.draw_meshes(&mut pass, false, false, PASS_MAIN);
            pass.set_pipeline(&self.p_hedge);
            pass.set_bind_group(1, &self.leaf_bg, &[]);
            pass.draw(0..12, 0..self.leaf_count);
            self.draw_meshes(&mut pass, true, false, PASS_MAIN);
            pass.set_pipeline(&self.p_grass);
            pass.set_bind_group(1, &self.bg_grass_draw, &[]);
            pass.draw_indirect(&self.grass_args, 0);
            pass.set_pipeline(&self.p_ground);
            pass.set_bind_group(2, &self.ground_bg, &[]);
            pass.draw(0..6 * 64 * 64, 0..1);
            pass.set_pipeline(&self.p_sky);
            pass.draw(0..3, 0..1);
        }

        // ---- post
        let t = self.targets.as_ref().unwrap();
        let (gx, gy) = (gpu::div_up(w, 8), gpu::div_up(h, 8));
        gpu::dispatch(&mut enc, &self.p_ssao, &[&t.bg_ssao], gx, gy, 1);
        gpu::dispatch(&mut enc, &self.p_blur, &[&t.bg_blur], gx, gy, 1);
        gpu::dispatch(&mut enc, &self.p_composite, &[&t.bg_composite], gx, gy, 1);
        gpu::dispatch(&mut enc, &self.p_taa, &[&t.bg_taa[hist]], gx, gy, 1);
        for i in 0..BLOOM_LEVELS {
            let (bw, bh) = t.bloom_sizes[i];
            let pipe = if i == 0 { &self.p_down_first } else { &self.p_down };
            gpu::dispatch(&mut enc, pipe, &[&t.bg_down[i][hist]], gpu::div_up(bw, 8), gpu::div_up(bh, 8), 1);
        }
        for i in (0..BLOOM_LEVELS - 1).rev() {
            let (bw, bh) = t.bloom_sizes[i];
            gpu::dispatch(&mut enc, &self.p_up, &[&t.bg_up[i]], gpu::div_up(bw, 8), gpu::div_up(bh, 8), 1);
        }
        gpu::dispatch(&mut enc, &self.p_exposure, &[&t.bg_exposure], 1, 1, 1);

        let tm_bg = if s.bloom { &t.bg_tonemap[hist] } else { &t.bg_tonemap_nobloom[hist] };
        let tonemap = |enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipe: &wgpu::RenderPipeline| {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, tm_bg, &[]);
            pass.draw(0..3, 0..1);
        };
        if let Some(view) = out {
            tonemap(&mut enc, view, &self.p_tonemap);
        }
        let mut readback = None;
        if capture.is_some() {
            let shot = gpu::tex2d(
                &self.device,
                "shot",
                w,
                h,
                1,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                U::RENDER_ATTACHMENT | U::COPY_SRC,
            );
            tonemap(&mut enc, &shot.view, &self.p_tonemap_shot);
            let bpr = (w * 4).div_ceil(256) * 256;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: (bpr * h) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &shot.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            readback = Some((buf, bpr));
        }
        self.queue.submit([enc.finish()]);
        if let (Some((buf, bpr)), Some(path)) = (readback, capture) {
            let slice = buf.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            let data = slice.get_mapped_range().expect("map readback");
            let mut px = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                let row = &data[(y * bpr) as usize..(y * bpr + w * 4) as usize];
                px.extend_from_slice(row);
            }
            drop(data);
            buf.unmap();
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            match image::save_buffer(path, &px, w, h, image::ColorType::Rgba8) {
                Ok(()) => log::info!("saved {}", path.display()),
                Err(e) => log::error!("screenshot failed: {e}"),
            }
        }
        self.reset_history = false;
        self.frame += 1;
    }
}

fn clear_attachment(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
    })
}
