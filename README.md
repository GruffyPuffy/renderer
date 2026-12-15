# garden — a realistic real-time garden renderer in Rust

A small walled garden behind a house (dense Swedish-style lawn, two trees, clipped hedges, a brick
wall, ferns/shrubs/periwinkle, stepping stones, a bench and a patio) rendered in real time with
[wgpu](https://wgpu.rs), in the spirit of the "Chlorophyll" demos.

![hero](docs/hero.jpg)

| | |
|---|---|
| ![closeup](docs/closeup.jpg) | ![house](docs/house.jpg) |

## Setup

Requirements: Rust (stable, edition 2024), Python 3 (standard library only), and a GPU with
Vulkan, Metal or DX12. It was developed on an RTX 4070 SUPER, where it runs at about 100 fps
at 1080p.

```sh
python3 tools/fetch_assets.py      # ~1.3 GB of CC0 assets from Poly Haven into assets/ (git-ignored)
cargo run --release                # interactive window
```

The asset script is incremental: it skips files that are already downloaded. Use `--tex-res 2k` or
`--hdri-res 4k` for smaller downloads.

Screenshots without a window:

```sh
cargo run --release -- --headless --shot out.png --size 3840x2160 --frames 64 \
    --cam 0.5,0.45,-2,-20,-12      # x,y,z,yaw°,pitch°
```

Other flags: `--fov deg`, `--sun-yaw deg` (rotates the HDRI and sun), `--ev stops`,
`--no-taa`, `--no-ssao`, `--no-bloom`, `--debug 1|2|3` (direct / indirect / AO).

## Controls

| Key | Action |
|---|---|
| WASD, Q/E | fly in the view direction, down/up (Shift = 4× faster) |
| Mouse wheel | adjust fly speed (0.1–10 m/s, R resets) |
| Right mouse drag | look |
| `[` / `]` | rotate sun + environment |
| `-` / `=` | exposure |
| T / O / B | toggle TAA / SSAO / bloom |
| P or F12 | screenshot to `screenshots/` |
| R | reset camera |
| Esc | quit |

## What's in it

- **Lighting:** 8K HDRI image-based lighting (SH9 diffuse, prefiltered GGX specular cube, BRDF LUT).
  The sun is extracted from the HDRI into an analytic directional light, so shadows are sharp and the
  sky isn't counted twice.
- **Shadows:** 4 cascaded 4096² shadow maps with PCSS contact-hardening soft shadows.
- **Grass:** a Swedish-style lawn of about 24k blades/m², generated on the GPU each frame (compute
  culling and LOD, indirect draw). It mixes fine red fescue (about 1 mm), wider ryegrass/meadow grass and
  dead thatch blades, 4–8 cm tall and leaning in random directions, with patchy dry areas, translucency
  and turf self-occlusion. Wind moves only the hedge, plants and trees; the short turf barely flutters.
- **House:** a procedural two-storey rendered facade with recessed windows, sliding patio doors,
  a clay-tile gable roof, gutters and a brick plinth.
- **Window reflections:** real planar reflections. The scene is re-rendered from a camera mirrored in
  the glass plane, using an oblique near plane to clip the house, into a 1280×720 target with its own
  sparser lawn. It only renders when the facade is in view.
- **Hedge:** about 390k individually instanced leaves with depth AO and wind.
- **Vegetation and props:** Poly Haven glTF trees, plants and bench with alpha-tested leaves,
  translucency and wind sway.
- **Ground:** parallax-occlusion-mapped pavers and soil beds.
- **Occlusion:** analytic canopy and hedge sky occlusion plus SSAO with multi-bounce.
- **Post-processing:** TAA with sharpening, bloom, auto-exposure, AgX tonemapping and aerial haze.

Code: `src/renderer.rs` (frame graph), `src/scene.rs` (layout), `src/env.rs` (HDRI/IBL),
`src/house.rs` (house), `src/assets.rs` (glTF/textures), `src/shaders/*.wgsl`.

## License

The code is under the MIT license; see [LICENSE](LICENSE). The assets are not included in this
repository. They are downloaded from [Poly Haven](https://polyhaven.com) and are
[CC0](https://polyhaven.com/license).
