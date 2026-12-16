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
python3 tools/fetch_assets.py      # ~2 GB of CC0 assets from Poly Haven and ambientCG into assets/ (git-ignored)
cargo run --release                # interactive window, default garden (villa)
cargo run --release -- --list-gardens
cargo run --release -- --garden swedish            # by name (gardens/swedish.jsonc) ...
cargo run --release -- --garden ~/my_garden.jsonc  # ... or by path
```

The asset script reads the garden files and fetches every model, texture and HDRI they reference
(`--garden NAME` limits it to one garden). It is incremental: files that are already downloaded are
skipped. Use `--tex-res 2k`, `--hdri-res 4k` or `--atlas-res 1K` for smaller downloads.
Generated textures (birch bark, leaf and needle sprays) are cached in `assets/generated/` on the first
run.

Screenshots without a window:

```sh
cargo run --release -- --headless --shot out.png --size 3840x2160 --frames 64 \
    --cam 0.5,0.45,-2,-20,-12      # x,y,z,yaw°,pitch°
```

The camera, sun and exposure come from the garden file; `--cam`, `--fov`, `--sun-yaw` and `--ev`
override them. Other flags: `--fov deg`, `--sun-yaw deg` (rotates the HDRI and sun), `--ev stops`,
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
| R | reset camera to the garden's start view |
| Esc | quit |

## Garden files

A garden is a JSONC file (JSON with comments and trailing commas) in `gardens/`. It has these parts:

- **environment:** the HDRI, its rotation (the sun) and the exposure.
- **camera:** the start view.
- **ground:** the ground surfaces. Lawn, soil and paving areas are rects, polygons or circles, with
  optional wavy edges, painted in order.
- **grass:** blade height and density.
- **objects:** a list of typed objects.

| `type` | What it is |
|---|---|
| `model` | a Poly Haven glTF placed at a position (trees, furniture), with wind, canopy occlusion and grass clearance |
| `hedge` | a clipped hedge between two points (instanced leaves, chosen faces) |
| `wall` | a textured wall between two points, with optional coping |
| `stepping_stones` | stones along a Bezier curve |
| `house` | a parametric house with openings (windows and doors), a roof and optional real glass reflections |
| `cottage` | a Swedish timber cottage: Falu-red board-and-batten siding, white corner boards and window surrounds, glazing bars, a panelled door with granite steps, gable roof, chimney, gutters |
| `tree` | a procedurally grown tree (`birch`, `apple`, `oak`, `spruce`) with leaf sprays built from an ambientCG leaf atlas, optional apples |
| `fence` | a white picket fence along a polyline, with gaps for gates |
| `scatter` | plants scattered randomly on a surface, inside an optional shape, kept clear of earlier objects |

[`gardens/villa.jsonc`](gardens/villa.jsonc) documents every field. Unknown fields are reported as
errors with line numbers.

To add an object type:

1. Add a variant to `Object` in `src/garden/spec.rs`.
2. Write a builder module in `src/garden/` that emits meshes, instances, leaves, occluders or grass
   exclusions through `BuildContext`.
3. Call it from `build_scene` in `src/garden/build.rs`.

The renderer only sees the resulting `Scene` and does not need to change.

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
- **Swedish cottage:** a parametric *falurött med vita knutar* house: vertical boards with battens
  around the window and door surrounds, white corner boards, two-casement windows with glazing bars,
  curtains, a panelled door with a lantern, granite steps and real reflections in the front windows.
- **Procedural trees:** silver birch, apple, oak and Norway spruce grown recursively from species
  presets (phyllotaxis, tropism, root flare). The bark tubes use parallel-transport frames. Foliage is
  alpha-tested leaf-spray cards whose textures are composed at load time from ambientCG single-leaf
  atlases; spruce needles are drawn procedurally. There are three crown-depth shade groups, wind sway,
  and generated white birch bark with lenticels and a dark fissured base.
- **Hedge:** about 390k individually instanced leaves with depth AO and wind.
- **Vegetation and props:** Poly Haven glTF trees, plants and bench with alpha-tested leaves,
  translucency and wind sway.
- **Ground:** parallax-occlusion-mapped pavers and soil beds. The layout is baked from the garden file
  into a signed-distance "ground map" texture, which the ground and grass shaders share.
- **Occlusion:** analytic canopy and hedge sky occlusion plus SSAO with multi-bounce.
- **Post-processing:** TAA with sharpening, bloom, auto-exposure, AgX tonemapping and aerial haze.

Code:

- `src/garden/`: garden files.
  - `spec.rs`: the format.
  - `build.rs`: turns a spec into a `Scene`.
  - `ground_map.rs`: the surface distance field.
  - One builder per object type.
- `src/renderer.rs`: the frame graph.
- `src/env.rs`: HDRI and IBL.
- `src/assets.rs`: glTF and textures.
- `src/shaders/*.wgsl`: the shaders.

## License

The code is under the MIT license; see [LICENSE](LICENSE). The assets are not included in this
repository. They are downloaded from [Poly Haven](https://polyhaven.com) and
[ambientCG](https://ambientcg.com) (leaf atlases), both [CC0](https://polyhaven.com/license).
