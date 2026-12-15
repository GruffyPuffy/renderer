//! Environment lighting: HDRI loading, sun extraction, SH irradiance and GPU IBL prefiltering.
use crate::gpu::{self, Tex};
use anyhow::{Context, Result};
use glam::Vec3;
use rayon::prelude::*;
use std::f32::consts::PI;
use std::path::Path;

pub struct EnvData {
    pub w: u32,
    pub h: u32,
    pub pixels: Vec<[f32; 3]>,
    /// Direction to the sun in environment space.
    pub sun_dir: Vec3,
    /// Sun irradiance (perpendicular), same units as the HDR radiance.
    pub sun_color: Vec3,
    pub sun_radius: f32,
    /// Irradiance SH9 divided by pi (multiply by albedo for diffuse radiance).
    pub sh: [Vec3; 9],
}

pub fn equirect_dir(u: f32, v: f32) -> Vec3 {
    let phi = (u - 0.5) * 2.0 * PI;
    let theta = v * PI;
    let st = theta.sin();
    Vec3::new(phi.sin() * st, theta.cos(), -phi.cos() * st)
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    let (x, y, z) = (d.x, d.y, d.z);
    [
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3.0 * z * z - 1.0),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ]
}

pub fn load_env(path: &Path) -> Result<EnvData> {
    let t0 = std::time::Instant::now();
    let img = image::open(path).with_context(|| format!("loading {}", path.display()))?.to_rgb32f();
    let (w, h) = img.dimensions();
    let mut pixels: Vec<[f32; 3]> = img.pixels().map(|p| p.0).collect();
    log::info!("HDRI {}x{} decoded in {:.1}s", w, h, t0.elapsed().as_secs_f32());

    // ---- find the sun: brightest luminance-weighted spot in the upper hemisphere.
    let (mut best, mut best_i) = (0.0f32, 0usize);
    for y in 0..h / 2 {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let l = lum(pixels[i]);
            if l > best {
                best = l;
                best_i = i;
            }
        }
    }
    let px_dir = |i: usize| {
        let x = (i as u32 % w) as f32 + 0.5;
        let y = (i as u32 / w) as f32 + 0.5;
        equirect_dir(x / w as f32, y / h as f32)
    };
    let peak_dir = px_dir(best_i);
    let px_solid = |y: u32| (2.0 * PI / w as f32) * (PI / h as f32) * (PI * (y as f32 + 0.5) / h as f32).sin();

    // Ring around the sun (3..5 degrees) gives the local sky radiance that replaces the sun.
    let cos_in = (3.0f32).to_radians().cos();
    let cos_out = (5.0f32).to_radians().cos();
    let peak_y = best_i as u32 / w;
    let span = ((6.0f32).to_radians() / PI * h as f32) as i32 + 2;
    let y0 = (peak_y as i32 - span).max(0) as u32;
    let y1 = (peak_y as i32 + span).min(h as i32 - 1) as u32;
    let mut ring = [0.0f32; 3];
    let mut ring_n: f32 = 0.0;
    for y in y0..=y1 {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let c = px_dir(i).dot(peak_dir);
            if c < cos_in && c > cos_out {
                for k in 0..3 {
                    ring[k] += pixels[i][k];
                }
                ring_n += 1.0;
            }
        }
    }
    for r in &mut ring {
        *r /= ring_n.max(1.0);
    }
    let ring_l = lum(ring);
    // Sun pixels: within 3 degrees and much brighter than the surrounding sky.
    let thresh = (ring_l * 4.0).max(best * 0.002);
    let mut sun_e = Vec3::ZERO;
    let mut sun_dir_acc = Vec3::ZERO;
    let mut replaced = 0;
    for y in y0..=y1 {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let d = px_dir(i);
            if d.dot(peak_dir) < cos_in {
                continue;
            }
            let l = lum(pixels[i]);
            if l > thresh {
                let excess = Vec3::new(
                    (pixels[i][0] - ring[0]).max(0.0),
                    (pixels[i][1] - ring[1]).max(0.0),
                    (pixels[i][2] - ring[2]).max(0.0),
                );
                let e = excess * px_solid(y);
                sun_e += e;
                sun_dir_acc += d * (e.x + e.y + e.z);
                pixels[i] = ring;
                replaced += 1;
            }
        }
    }
    let sun_dir = sun_dir_acc.normalize_or(peak_dir);
    log::info!(
        "sun: dir {:?} irradiance {:?} ({} px replaced, ring lum {:.2}, peak {:.0})",
        sun_dir,
        sun_e,
        replaced,
        ring_l,
        best
    );

    {
        let mut e_sky = 0.0f32;
        let mut e_halo = 0.0f32;
        let cos12 = (12.0f32).to_radians().cos();
        for y in (0..h / 2).step_by(2) {
            for x in (0..w).step_by(2) {
                let i = (y * w + x) as usize;
                let d = px_dir(i);
                let e = lum(pixels[i]) * d.y.max(0.0) * px_solid(y) * 4.0;
                e_sky += e;
                if d.dot(peak_dir) > cos12 {
                    e_halo += lum(pixels[i]) * d.y.max(0.0) * px_solid(y) * 4.0;
                }
            }
        }
        log::info!(
            "horizontal irradiance: sky {:.2} (of which <12deg around sun {:.2}), sun {:.2}",
            e_sky,
            e_halo,
            lum(sun_e.into()) * sun_dir.y
        );
    }
    // ---- SH9 irradiance from the sun-free map (subsampled).
    let step = (w / 1024).max(1);
    let rows: Vec<[Vec3; 9]> = (0..h / step)
        .into_par_iter()
        .map(|yy| {
            let y = yy * step;
            let mut acc = [Vec3::ZERO; 9];
            let dw = px_solid(y) * (step * step) as f32;
            for xx in 0..w / step {
                let x = xx * step;
                let i = (y * w + x) as usize;
                let d = px_dir(i);
                let c = Vec3::from(pixels[i]);
                let b = sh_basis(d);
                for k in 0..9 {
                    acc[k] += c * b[k] * dw;
                }
            }
            acc
        })
        .collect();
    let mut sh = [Vec3::ZERO; 9];
    for r in rows {
        for k in 0..9 {
            sh[k] += r[k];
        }
    }
    let band = [PI, 2.0 * PI / 3.0, 2.0 * PI / 3.0, 2.0 * PI / 3.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0, PI / 4.0];
    for k in 0..9 {
        sh[k] *= band[k] / PI;
    }

    Ok(EnvData { w, h, pixels, sun_dir, sun_color: sun_e, sun_radius: 0.0055, sh })
}

pub struct Ibl {
    pub equirect: Tex,
    pub spec_cube: wgpu::TextureView,
    pub brdf_lut: Tex,
}

const CUBE_SIZE: u32 = 1024;
const SPEC_SIZE: u32 = 512;
const SPEC_MIPS: u32 = 7;

/// Box-filtered f16 mip chain of the equirect map.
fn equirect_mips(env: &EnvData) -> Vec<Vec<u8>> {
    let mut levels: Vec<(u32, u32, Vec<[f32; 4]>)> =
        vec![(env.w, env.h, env.pixels.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect())];
    while levels.len() < 6 {
        let (w, h, src) = levels.last().unwrap();
        let (w, h) = (*w, *h);
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let dst: Vec<[f32; 4]> = (0..nw * nh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % nw, i / nw);
                let mut a = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let s = src[(((2 * y + dy).min(h - 1)) * w + (2 * x + dx).min(w - 1)) as usize];
                    for k in 0..4 {
                        a[k] += s[k] * 0.25;
                    }
                }
                a
            })
            .collect();
        levels.push((nw, nh, dst));
    }
    levels
        .into_par_iter()
        .map(|(_, _, px)| {
            let mut out = Vec::with_capacity(px.len() * 8);
            for p in px {
                for c in p {
                    out.extend_from_slice(&half::f16::from_f32(c.min(65000.0)).to_le_bytes());
                }
            }
            out
        })
        .collect()
}

pub fn build_ibl(device: &wgpu::Device, queue: &wgpu::Queue, env: &EnvData) -> Ibl {
    use wgpu::TextureUsages as U;
    let mips = equirect_mips(env);
    let equirect = gpu::upload_mips(device, queue, "env equirect", env.w, env.h, gpu::HDR, 8, &mips);

    let module = gpu::shader(device, "ibl", &[include_str!("shaders/ibl.wgsl")]);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ibl sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });

    let cube_mips = CUBE_SIZE.ilog2() + 1;
    let cube_desc = |label, size, mips| wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: gpu::HDR,
        usage: U::TEXTURE_BINDING | U::STORAGE_BINDING,
        view_formats: &[],
            texture_binding_view_dimension: None,
    };
    let cube = device.create_texture(&cube_desc("env cube", CUBE_SIZE, cube_mips));
    let spec = device.create_texture(&cube_desc("env spec", SPEC_SIZE, SPEC_MIPS));
    let lut = gpu::tex2d(device, "brdf lut", 256, 256, 1, gpu::HDR, U::TEXTURE_BINDING | U::STORAGE_BINDING);

    let p_eq = gpu::compute_pipeline(device, &module, "cs_equirect_to_cube");
    let p_down = gpu::compute_pipeline(device, &module, "cs_downsample");
    let p_pref = gpu::compute_pipeline(device, &module, "cs_prefilter");
    let p_lut = gpu::compute_pipeline(device, &module, "cs_brdf_lut");
    let arr = wgpu::TextureViewDimension::D2Array;

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let bg = gpu::bind_group(
            device,
            "eq->cube",
            &p_eq.get_bind_group_layout(0),
            &[
                (0, wgpu::BindingResource::TextureView(&equirect.view)),
                (1, wgpu::BindingResource::Sampler(&sampler)),
                (2, wgpu::BindingResource::TextureView(&gpu::mip_view(&cube, 0, arr))),
            ],
        );
        gpu::dispatch(&mut enc, &p_eq, &[&bg], CUBE_SIZE / 8, CUBE_SIZE / 8, 6);
    }
    for m in 1..cube_mips {
        let size = (CUBE_SIZE >> m).max(1);
        let bg = gpu::bind_group(
            device,
            "cube mip",
            &p_down.get_bind_group_layout(0),
            &[
                (3, wgpu::BindingResource::TextureView(&gpu::mip_view(&cube, m - 1, arr))),
                (4, wgpu::BindingResource::TextureView(&gpu::mip_view(&cube, m, arr))),
            ],
        );
        gpu::dispatch(&mut enc, &p_down, &[&bg], gpu::div_up(size, 8), gpu::div_up(size, 8), 6);
    }
    let cube_view = cube.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    let mut keep = Vec::new();
    for m in 0..SPEC_MIPS {
        let size = SPEC_SIZE >> m;
        let rough = m as f32 / (SPEC_MIPS - 1) as f32;
        let params = [rough, CUBE_SIZE as f32, 0.0, 0.0];
        let ub = gpu::buffer_init(device, "prefilter params", bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
        let bg = gpu::bind_group(
            device,
            "prefilter",
            &p_pref.get_bind_group_layout(0),
            &[
                (1, wgpu::BindingResource::Sampler(&sampler)),
                (5, wgpu::BindingResource::TextureView(&cube_view)),
                (6, wgpu::BindingResource::TextureView(&gpu::mip_view(&spec, m, arr))),
                (7, ub.as_entire_binding()),
            ],
        );
        gpu::dispatch(&mut enc, &p_pref, &[&bg], gpu::div_up(size, 8), gpu::div_up(size, 8), 6);
        keep.push(ub);
    }
    {
        let bg = gpu::bind_group(
            device,
            "lut",
            &p_lut.get_bind_group_layout(0),
            &[(8, wgpu::BindingResource::TextureView(&lut.view))],
        );
        gpu::dispatch(&mut enc, &p_lut, &[&bg], 256 / 8, 256 / 8, 1);
    }
    queue.submit([enc.finish()]);
    let spec_cube = spec.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    Ibl { equirect, spec_cube, brdf_lut: lut }
}
