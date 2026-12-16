mod assets;
mod camera;
mod env;
mod garden;
mod gpu;
mod renderer;

use anyhow::{Context, Result};
use camera::Camera;
use renderer::{Renderer, Settings};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct Args {
    headless: bool,
    shot: Option<PathBuf>,
    frames: u32,
    size: (u32, u32),
    camera: Camera,
    settings: Settings,
    garden: garden::GardenSpec,
    /// Start camera of the garden (R resets to it).
    home: Camera,
}

/// Camera and settings from the garden file.
fn spec_view(g: &garden::GardenSpec) -> (Camera, Settings) {
    let c = &g.camera;
    let cam = Camera {
        pos: glam::Vec3::from(c.position),
        yaw: c.yaw_deg.to_radians(),
        pitch: c.pitch_deg.to_radians(),
        fov_y: c.fov_deg.to_radians(),
        ..Camera::default()
    };
    let e = &g.environment;
    let s = Settings { env_yaw: e.yaw_deg.to_radians(), exposure_ev: e.exposure_ev, wind: e.wind, ..Settings::default() };
    (cam, s)
}

fn parse_args() -> Result<Args> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let root = root_dir();
    // The garden is loaded first so the other options can override its camera and settings.
    let mut garden_arg = garden::DEFAULT_GARDEN.to_string();
    for (i, a) in argv.iter().enumerate() {
        match a.as_str() {
            "--garden" => garden_arg = argv.get(i + 1).context("--garden needs a name or path")?.clone(),
            "--list-gardens" => {
                for (name, desc) in garden::list(&root) {
                    println!("{name:16} {desc}");
                }
                std::process::exit(0);
            }
            _ => {}
        }
    }
    let path = garden::resolve(&root, &garden_arg);
    if !path.exists() {
        let names: Vec<String> = garden::list(&root).into_iter().map(|g| g.0).collect();
        anyhow::bail!("garden '{garden_arg}' not found ({}); available: {}", path.display(), names.join(", "));
    }
    let spec = garden::load(&path)?;
    log::info!("garden: {} ({})", spec.name, path.display());
    let (camera, settings) = spec_view(&spec);
    let mut a = Args { headless: false, shot: None, frames: 48, size: (1920, 1080), camera, settings, garden: spec, home: camera };
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        let mut val = || it.next().context("missing value");
        match arg.as_str() {
            "--headless" => a.headless = true,
            "--garden" => {
                val()?;
            }
            "--shot" => a.shot = Some(PathBuf::from(val()?)),
            "--frames" => a.frames = val()?.parse()?,
            "--size" => {
                let v = val()?;
                let (w, h) = v.split_once('x').context("size must be WxH")?;
                a.size = (w.parse()?, h.parse()?);
            }
            "--cam" => {
                let v: Vec<f32> = val()?.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
                anyhow::ensure!(v.len() == 5, "--cam x,y,z,yaw_deg,pitch_deg");
                a.camera.pos = glam::Vec3::new(v[0], v[1], v[2]);
                a.camera.yaw = v[3].to_radians();
                a.camera.pitch = v[4].to_radians();
            }
            "--fov" => a.camera.fov_y = val()?.parse::<f32>()?.to_radians(),
            "--sun-yaw" => a.settings.env_yaw = val()?.parse::<f32>()?.to_radians(),
            "--ev" => a.settings.exposure_ev = val()?.parse()?,
            "--debug" => a.settings.debug = val()?.parse()?,
            "--no-taa" => a.settings.taa = false,
            "--no-ssao" => a.settings.ssao = false,
            "--no-bloom" => a.settings.bloom = false,
            "-h" | "--help" => {
                println!(
                    "garden [--garden NAME|FILE] [--list-gardens] [--headless --shot out.png --frames N] [--size WxH] \
                     [--cam x,y,z,yaw,pitch] [--fov deg] [--sun-yaw deg] [--ev stops] [--no-taa] [--no-ssao] [--no-bloom]\n\
                     Gardens are JSONC files in gardens/ (default: {}).",
                    garden::DEFAULT_GARDEN
                );
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    Ok(a)
}

fn root_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap();
    if cwd.join("assets").exists() {
        return cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

async fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
            compatible_surface: surface,
        })
        .await
        .context("no suitable GPU adapter")?;
    log::info!("adapter: {:?}", adapter.get_info());
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        })
        .await?;
    device.on_uncaptured_error(Arc::new(|e| {
        log::error!("wgpu error: {e}");
        std::process::exit(1);
    }));
    Ok((adapter, device, queue))
}

fn run_headless(args: Args) -> Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let (_adapter, device, queue) = pollster::block_on(request_device(&instance, None))?;
    let (w, h) = args.size;
    let mut r = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8UnormSrgb, w, h, &root_dir(), &args.garden)?;
    let shot = args.shot.unwrap_or_else(|| PathBuf::from("screenshots/headless.png"));
    let t0 = Instant::now();
    for i in 0..args.frames {
        let cap = if i + 1 == args.frames { Some(shot.as_path()) } else { None };
        r.render(&args.camera, &args.settings, 1.0 / 60.0, None, cap);
    }
    let _ = r.device().poll(wgpu::PollType::wait_indefinitely());
    log::info!("{} frames in {:.2}s", args.frames, t0.elapsed().as_secs_f32());
    Ok(())
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

struct App {
    args: Args,
    gfx: Option<Gfx>,
    keys: HashSet<KeyCode>,
    looking: bool,
    last: Instant,
    fps_timer: Instant,
    fps_frames: u32,
    shot_request: bool,
    speed: f32,
}

impl App {
    fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
        let attrs = Window::default_attributes()
            .with_title("garden")
            .with_inner_size(winit::dpi::PhysicalSize::new(self.args.size.0, self.args.size.1));
        let window = Arc::new(el.create_window(attrs)?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(
            el.owned_display_handle(),
        )));
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = pollster::block_on(request_device(&instance, Some(&surface)))?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.remove_srgb_suffix() != *f).unwrap_or(caps.formats[0]);
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: Default::default(),
        };
        surface.configure(&device, &config);
        let renderer = Renderer::new(device, queue, format, config.width, config.height, &root_dir(), &self.args.garden)?;
        window.request_redraw();
        self.gfx = Some(Gfx { window, surface, config, renderer });
        self.last = Instant::now();
        Ok(())
    }

    fn update_camera(&mut self, dt: f32) {
        let k = |code| self.keys.contains(&code);
        let c = &self.args.camera;
        let fwd = c.forward();
        let mut mv = glam::Vec3::ZERO;
        if k(KeyCode::KeyW) {
            mv += fwd;
        }
        if k(KeyCode::KeyS) {
            mv -= fwd;
        }
        if k(KeyCode::KeyD) {
            mv += c.right();
        }
        if k(KeyCode::KeyA) {
            mv -= c.right();
        }
        if k(KeyCode::KeyE) {
            mv += glam::Vec3::Y;
        }
        if k(KeyCode::KeyQ) {
            mv -= glam::Vec3::Y;
        }
        let speed = self.speed * if k(KeyCode::ShiftLeft) || k(KeyCode::ShiftRight) { 4.0 } else { 1.0 };
        let yaw_d = (k(KeyCode::BracketRight) as i32 - k(KeyCode::BracketLeft) as i32) as f32;
        let ev_d = (k(KeyCode::Equal) as i32 - k(KeyCode::Minus) as i32) as f32;
        let cam = &mut self.args.camera;
        cam.pos += mv.normalize_or_zero() * speed * dt;
        cam.pos.y = cam.pos.y.max(0.05);
        let s = &mut self.args.settings;
        s.env_yaw += yaw_d * dt * 0.5;
        s.exposure_ev += ev_d * dt;
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.1);
        self.last = now;
        self.update_camera(dt);
        let shot = if std::mem::take(&mut self.shot_request) {
            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
            Some(root_dir().join(format!("screenshots/garden_{ts}.png")))
        } else {
            None
        };
        let Some(g) = &mut self.gfx else { return };
        let frame = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                g.surface.configure(g.renderer.device(), &g.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&Default::default());
        g.renderer.render(&self.args.camera, &self.args.settings, dt, Some(&view), shot.as_deref());
        g.window.pre_present_notify();
        g.renderer.queue().present(frame);
        self.fps_frames += 1;
        let el = self.fps_timer.elapsed().as_secs_f32();
        if el > 0.5 {
            let s = &self.args.settings;
            log::debug!("{:.1} fps", self.fps_frames as f32 / el);
            g.window.set_title(&format!(
                "garden — {:.0} fps ({:.2} ms) | speed {:.1} m/s | TAA {} SSAO {} bloom {} | EV {:+.1}",
                self.fps_frames as f32 / el,
                el * 1000.0 / self.fps_frames as f32,
                self.speed,
                s.taa as u8,
                s.ssao as u8,
                s.bloom as u8,
                s.exposure_ev
            ));
            self.fps_frames = 0;
            self.fps_timer = Instant::now();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            if let Err(e) = self.init(el) {
                log::error!("init failed: {e:?}");
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            // Key releases are lost while unfocused; forget held keys so the camera can't run away.
            WindowEvent::Focused(false) => self.keys.clear(),
            WindowEvent::Resized(size) => {
                if let Some(g) = &mut self.gfx {
                    g.config.width = size.width.max(1);
                    g.config.height = size.height.max(1);
                    g.surface.configure(g.renderer.device(), &g.config);
                    g.renderer.resize(g.config.width, g.config.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                if event.state == ElementState::Pressed {
                    if !event.repeat {
                        let s = &mut self.args.settings;
                        match code {
                            KeyCode::Escape => el.exit(),
                            KeyCode::KeyT => s.taa = !s.taa,
                            KeyCode::KeyO => s.ssao = !s.ssao,
                            KeyCode::KeyB => s.bloom = !s.bloom,
                            KeyCode::F12 | KeyCode::KeyP => self.shot_request = true,
                            KeyCode::KeyR => {
                                self.args.camera = self.args.home;
                                self.speed = 1.5;
                                if let Some(g) = &mut self.gfx {
                                    g.renderer.reset_history();
                                }
                            }
                            _ => {}
                        }
                    }
                    self.keys.insert(code);
                } else {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Right, .. } => {
                self.looking = state == ElementState::Pressed;
                if let Some(g) = &self.gfx {
                    use winit::window::CursorGrabMode;
                    let mode = if self.looking { CursorGrabMode::Locked } else { CursorGrabMode::None };
                    if g.window.set_cursor_grab(mode).is_err() && self.looking {
                        let _ = g.window.set_cursor_grab(CursorGrabMode::Confined);
                    }
                    g.window.set_cursor_visible(!self.looking);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                // One small step per wheel event: smooth-scroll mice and touchpads send many
                // large deltas, which previously sent the speed straight to the cap.
                let y = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                if y != 0.0 {
                    self.speed = (self.speed * 1.15f32.powf(y.signum())).clamp(0.1, 10.0);
                }
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
                if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: winit::event::DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.looking {
                let c = &mut self.args.camera;
                c.yaw += delta.0 as f32 * 0.0025;
                c.pitch = (c.pitch - delta.1 as f32 * 0.0025).clamp(-1.5, 1.5);
            }
        }
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"),
    )
    .init();
    let args = parse_args()?;
    let root = root_dir();
    anyhow::ensure!(
        root.join("assets").exists(),
        "assets not found in {}; download them first with: python3 tools/fetch_assets.py",
        root.join("assets").display()
    );
    if args.headless {
        return run_headless(args);
    }
    let el = EventLoop::new()?;
    let mut app = App {
        args,
        gfx: None,
        keys: HashSet::new(),
        looking: false,
        last: Instant::now(),
        fps_timer: Instant::now(),
        fps_frames: 0,
        shot_request: false,
        speed: 1.5,
    };
    el.run_app(&mut app)?;
    Ok(())
}
