# athenea

[![docs](https://github.com/jesusluque/athenea/actions/workflows/pages.yml/badge.svg)](https://jesusluque.github.io/athenea/)
[![release](https://img.shields.io/github/v/release/jesusluque/athenea)](https://github.com/jesusluque/athenea/releases/latest)
[![licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
![platforms](https://img.shields.io/badge/GPU-Metal%20%7C%20Vulkan%20%7C%20CUDA%20%7C%20D3D12-555)

**Relightable Gaussian splats from production USD.** athenea is a Slang
renderer with a Hydra 2.0 delegate. It converts USD assets (meshes with real
materials) into Gaussian splats that keep how the asset responds to light: a
path tracer records it once, and the splats are drawn in milliseconds under
any sky. Every step over scene data runs on the GPU (Metal, Vulkan, CUDA).

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#measured-against-the-path-trace">Quality</a> ·
  <a href="#integrations">Integrations</a> ·
  <a href="#downloads">Downloads</a> ·
  <a href="https://jesusluque.github.io/athenea/">Documentation</a> ·
  <a href="https://jesusluque.github.io/athenea/paper/">Paper</a>
</p>

## Highlights

- **The TX bake.** `athenea mesh2splat --transfer` path traces, once, how each
  gaussian answers light from every direction: sky visibility, the bounce off
  the rest of the asset, the reflected field. A frame relights the cloud under
  any HDRI or lamp in milliseconds, so one file serves a studio and a sunset.
- **Subsurface scattering.** Marble, jade and wax carry the light that
  diffuses inside them: a diffusion solve over the part, after VolS-GS, done in
  the bake and free at draw time.
- **Measured against a path trace.** Every conversion can validate itself
  (`--validate`): the source meshes path traced and the cloud rasterised through
  the same camera, the error per material written beside the cloud.
- **Levels of detail and streaming.** `.athc` and `.athz` hold merged levels
  over the cloud and stream them by pages into a fixed GPU budget: the whole
  Corvette, 149 M gaussians, plays on an iPhone.
- **Where you work.** A command line, a Hydra delegate for any USD
  application, Blender 5.3, Nuke and Natron (OpenFX), Unreal Engine 5.8, a
  browser (WebGPU) and an MCP server for agents.
- **GPU only.** One Slang source for Metal, Vulkan, CUDA and D3D12. Decoding,
  sorting, culling, baking and image comparison are compute kernels.

## Measured against the path trace

![Sixteen MaterialX materials: path trace on the left half of each ball, athenea's raster on the right](docs/media/gallery-vs-pathtrace.jpg)

*The sixteen MaterialX example materials (Apache-2.0) on MaterialX's shader
ball, under the `autoshop_01` HDRI (Poly Haven, CC0). Each ball is split: the
path trace of its source mesh at 256 paths a pixel on the left, athenea's
raster of the baked cloud on the right, with the relMSE between them. Diffuse,
textured and coated materials come within 0.01 to 0.12; sharp mirrors and
clear glass are where a gaussian's transfer departs most. These balls are the
gallery of the [athenea Samples for Unreal](https://jesusluque.github.io/athenea/tutorials/unreal-samples/).*

## Subsurface scattering

![The marble pawn backlit: athenea without the subsurface solve and with it](docs/media/sss-backlit.jpg)

*The ASWF Open Chess Set pawn in white marble, backlit, drawn by athenea's
raster from the cloud baked without the subsurface solve and with it: the
light that enters the far side leaves through the stem and the base. Against
Cycles' random walk on the marble, relMSE 0.372 without the solve and 0.085
with it; side-lit under a 14-degree sun, 0.041 and mean 0.97 of Cycles (0.8.2). The solve
adds 2.3 s to a 120 s bake, and nothing to a frame
([§4.5.1](https://jesusluque.github.io/athenea/paper/04-transfer/#451-scattering-inside-the-body-subsurface)).*

## Live in the browser

athenea's web side runs at [sparkwebgpu.lucab.co.uk](https://sparkwebgpu.lucab.co.uk) (WebGPU: Chrome, Edge or Safari 26+): the web format streamed by pages and relit as you watch.

| | | |
|:---:|:---:|:---:|
| [![The whole Corvette, streamed](docs/media/web-corvette-5120.jpg)](https://sparkwebgpu.lucab.co.uk/pieces.html?set=car-compact-tx) | [![The relightable pawn](docs/media/web-pawn.jpg)](https://sparkwebgpu.lucab.co.uk/pawn.html) | [![The animated sparrow](docs/media/web-sparrow.jpg)](https://sparkwebgpu.lucab.co.uk/sparrow.html) |
| **[The whole Corvette, streamed](https://sparkwebgpu.lucab.co.uk/pieces.html?set=car-compact-tx)**<br>149 M Gaussians in pages by level of detail; switch the HDRI and paint, chrome and glass follow. | **[The relightable pawn](https://sparkwebgpu.lucab.co.uk/pawn.html)**<br>1.4 M Gaussians with a glass head that acts as a lens. | **[The animated sparrow](https://sparkwebgpu.lucab.co.uk/sparrow.html)**<br>1.5 M skinned Gaussians, 12 animations, relit as it moves. |

## A render whose result is gaussians

`athenea neural-scene shoot` path traces a USD stage along a walk of views and
what it leaves is not pictures but the scene itself, as gaussians: each frame
adds what it found, laid over the coarser gaussians a farther look left, with
its material, its normal and the lights it was found under. The scene is then
drawn from any view in milliseconds, cut to a level of detail, relit by groups
of lights, and exported for the web.

Scenes found that way, growing frame by frame, are at
[neural.lucab.co.uk](https://neural.lucab.co.uk): Intel's Sponza with the ASWF
Open Chess Set's knight in glass is 2.36 M gaussians from 60 frames at 960x540
(414 s of path tracing on an Apple M5 Pro), with levels of 0.91 M, 0.50 M and
0.25 M for a phone. The player is
[`scripts/examples/neural-scene-viewer`](scripts/examples/neural-scene-viewer),
the commands are in [`docs/operations.md`](docs/operations.md) §2.3.4 and
§2.3.5, and the directory a scene is kept in (`.aths`) is in
[`docs/formats.md`](docs/formats.md) §6.

## Where athenea comes from

athenea comes from NVIDIA's [Falcor](https://github.com/NVIDIAGameWorks/Falcor).
It follows Falcor's design: one Slang shader source compiled for whichever GPU
the machine has, a frame drawn as techniques over a visibility buffer that every
route fills alike, and a reference renderer the fast paths are tested against.
It was written anew on that shape, not built from Falcor's code, with its scene
coming from OpenUSD through a Hydra 2.0 render delegate.

From a splat renderer it has grown into a relight baker: the light transport
path traced into every Gaussian, levels of detail, a compressed web format, and
the Blender and OpenFX integrations. It takes what a stage means from the
[OpenUSD specification](https://openusd.org/release/spec.html), and the
mesh-to-Gaussian conversion from Electronic Arts'
[mesh2splat](https://github.com/electronicarts/mesh2splat).
The subsurface term of the TX bake follows VolS-GS by Junyeong Ahn and Jaegul
Choo, KAIST AI ([arXiv 2610.04007](https://arxiv.org/abs/2610.04007),
[project](https://justin4ai.github.io/VolS-GS/)), reimplemented from the paper
as compute kernels: diffusion solved on a
grid over the part, with the medium of Chiang, Kutz and Burley's random walk.
[docs/background.md](docs/background.md) details what it owes to each.

## Unreal Engine 5

![The chess endgame of the athenea Samples in Unreal Engine 5.8: every piece and the board a TX cloud, relit by the level's sky light](docs/media/ue-chess.jpg)

*The chess endgame of the athenea Samples in Unreal Engine 5.8: the ASWF
Open Chess Set baked by athenea into TX clouds and relit by the level's sky
light, over a shadow catcher.*

The [atheneaUE5 plugin](https://github.com/jesusluque/atheneaUE5) (Unreal
Engine 5.8 and 5.9) imports athenea's clouds (USD `ParticleField3DGaussianSplat`,
`.athc`, `.athz`, `.spz`, `.ply`) and relights TX clouds with the level's sky
light and local lights, over athenea's shadow and light catchers. A sun is
counted once on a part that scatters inside, as in athenea, and a frame of the
plugin is checked against athenea's frame of the same stage.

The *athenea Samples* project is five levels of baked clouds (the material
gallery, a chess endgame with the marble pawn, objects under a studio sky,
under an outdoor sky and under lamps); how each cloud was baked, with the
commands and the error of each against a path trace, is in the
[samples guide](https://jesusluque.github.io/athenea/tutorials/unreal-samples/).

## A render engine for Blender

![The pawn in Blender 5.3, drawn by athenea under the Venice sunset HDRI](docs/media/blender-addon-venice.jpg)

*Blender 5.3 with the athenea add-on: the pawn's Gaussians relit by the World's
HDRI (Venice sunset, Poly Haven, CC0) in the viewport, the glass head carrying the city upside
down. Render Engine: Athenea.*

- **athenea as Blender's render engine**: the viewport and F12 draw the
  Gaussians, relit by the World's sky.
- **Meshes into relightable Gaussians** inside Blender (mesh2splat with the
  path traced transfer), a shadow catcher for the ground, and export to SPZ,
  PLY, glTF and USD.
- **Every cloud athenea reads, brought in** (*File > Import > Gaussian Splats
  (Athenea)*): a USD cloud, a `.athc` or `.athz`, a capture (`.ply`, `.splat`,
  `.spz`, `.sog`) or a neural scene.
- **Neural scenes**: the scene path traced from its camera into a `.aths`,
  rendered from it and brought in with the rest of the scene.
- **Compare with Cycles** from the panel, measured on the GPU, and the AOFX
  effects run over the last render.
- **Download** (0.8.4, Blender 5.3):
  [macOS, Apple silicon](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-macos-arm64.zip),
  [Windows x64](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-windows-x64.zip),
  [Linux x64](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-linux-x64.zip),
  installed from *Edit > Preferences > Get Extensions > Install from Disk*.
- [Install](https://jesusluque.github.io/athenea/install/),
  [tutorial](https://jesusluque.github.io/athenea/tutorials/blender/).

<p align="center"><img src="docs/media/pawn-venice.jpg" width="440" alt="F12 of the pawn under the Venice sunset, drawn by athenea in Blender"></p>

## A node for Nuke and Natron

![Natron with the Athenea 3DGS node: the node graph, its parameters and the pawn under the Venice sunset](docs/media/natron-ui.jpg)

*Natron with the Athenea 3DGS OpenFX node: Athenea3DGS into the Viewer, its
parameters (cloud, camera, sky and its rotation, output) and the pawn relit by
the Venice sunset.*

![What the node outputs: RGBA, depth, P and Cryptomatte](docs/media/ofx-outputs.jpg)

*One render, every layer compositing needs: RGBA relit and premultiplied,
depth, P (world position) and Cryptomatte (the body and the glass head).
The engine runs out of process, so a GPU fault never takes the compositor
down. [OpenFX node](https://jesusluque.github.io/athenea/ofx/).*

- **Any file athenea reads**: a USD stage with its meshes, lights and
  gaussians, a capture, a `.athc`, `.athz`, `.athv`, `.vdb` or a neural scene
  (`.aths`), rasterised or path traced.
- **The node's camera or the stage's**, stereo views, and a plate under the
  render when one is wired to the node's input.
- **Shoot to .aths**: a neural scene made from the node's view.
- **Athenea Effect**: a second node that runs an AOFX effect as a filter.
- **Download** (0.8.4, `Athenea.ofx.bundle`):
  [macOS, Apple silicon](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-macos-arm64.zip),
  [Windows x64](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-windows-x86_64.zip),
  [Linux x86_64](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-linux-x86_64.tar.gz).

### Every parameter a Gaussian carries, seen from the camera

![Sixteen views of the pawn, one per Gaussian parameter](docs/media/splat-channels.jpg)

*`athenea:splatView` draws one parameter in place of the light, blended by
opacity as the light is, so every view is aligned with the lit frame: the
material (albedo, roughness, metallic, transmission, ior, normal, opacity,
size) and the baked transfer (sky visibility, bounce, open cells, reflected
field). The pawn has no emission, and its material roughness reads as zero.*

## Seen moving

Click a clip for the full video.

| | |
|:---:|:---:|
| [![The pawn: Gaussians against the path trace](docs/media/clip-relight.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/relight-reel.mp4) | [![The whole Corvette on an iPhone](docs/media/clip-iphone.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/corvette-iphone.mp4) |
| **The path trace's light, in real time.** The pawn's Gaussians beside the path traced meshes. | **The whole Corvette on an iPhone**, 149 M Gaussians streamed by pages, relit. |
| [![The Corvette as the sky turns](docs/media/clip-corvette-sky.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/corvette-sky-turns.mp4) | [![The sparrow in flight with its shadow](docs/media/clip-sparrow.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/sparrow-flight.mp4) |
| **The sky turns, the same file follows.** The Corvette relit at draw time. | **A skinned sparrow in flight** (by Nestaeric, [Fab](https://www.fab.com/listings/63e05d9a-2421-4c79-98f0-bf577b55403f)), motion blur and a shadow caught on an invisible ground. |

## Example and test material: the pawn

[athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) (601 MB) holds the pawn of the ASWF Open Chess Set
as source meshes and as the relightable cloud athenea baked from them, with a
camera and two skies, ready to render, compare, and open in Blender, Nuke or
Natron. The cloud keeps every side, so it can be orbited:

```sh
athenea stage pawn_gs.usda   --camera /World/Cam -o gs.exr                                 # the cloud
athenea stage pawn_mesh.usda --camera /World/Cam --technique rt --path-total 64 -o pt.exr  # the meshes, path traced
athenea compare gs.exr pt.exr                                                              # PSNR 30 dB here; 35.6 dB at 1024 paths
athenea stage pawn_gs_venice.usda --camera /World/Cam -o venice.exr                        # relit under another sky
```

## Two products from one bake

| | Production master | Web format |
|---|---|---|
| Goal | fidelity | size and speed |
| File | USDC: `ParticleField3DGaussianSplat` plus `athenea:splat:*` primvars, at full precision | `.athc`: derived from the master, compressed, streamed by pages |
| Read by | the engine, Nuke and Natron (OFX), Blender | a browser, desktop or phone ([live demos](https://sparkwebgpu.lucab.co.uk)) |
| Made by | `athenea mesh2splat --transfer` (the bake) | a separate conversion of the master |

Improvements are made in the master, and the web format is derived again. The
[architecture page](https://jesusluque.github.io/athenea/architecture/) and the
[paper](https://jesusluque.github.io/athenea/paper/) describe both processes.

## Kinds of gaussians

Every cloud is the same record on the GPU; what kind it is, is a flag on the
prim, and the kinds combine (a skinned TX cloud of surfels in levels of detail
is one cloud). The [operations manual](docs/operations.md), §8.2.1, has the
primvars and the commands that make each.

| By | Kinds |
|---|---|
| Shape | 3D gaussians (3DGS); surfels (2DGS: flat discs met by the ray, so they do not swell edge on); hard surfels (a falloff from gaussian to nearly a box); volumetric gaussians (a medium, from `vdb2splat`); fibres (chains of gaussians along linear curves, from `mesh2splat --fibres`) |
| Light | radiance (spherical harmonics as captured or baked); relit (a PBR material a gaussian, shaded by the stage's lights); **TX** (the light transport path traced once, relit by any sky in real time); emissive (lamps, in groups); shadow catchers; **subsurface** (marble, wax, jade: the light that diffuses inside a material, solved once in the TX bake and free at draw time) |
| Motion | still; skinned (a skeleton, occlusion baked by part); time-sampled; sequences (SPZ pages or `.athv` HEVC video) |
| Size | whole; levels of detail streamed by chunks (`.athc`, `.athz`); one cloud drawn many times (a `PointInstancer` or native instances of a ParticleField) |
| Files read | `.ply`, `.splat`, `.spz`, `.sog`, `.asg`, `.athc`, `.athz`, USD `ParticleField3DGaussianSplat`; a neural scene (`.aths`) |
| Files written | USD, `.athc`, `.athz`, `.athv`, `.aths`, and through `flatten` 3DGS `.ply`, `.spz` and glTF `KHR_gaussian_splatting` |

## Integrations

| Where | What | Folder |
|---|---|---|
| Command line | `athenea`: render, stage, view, mesh2splat, vdb2splat, flatten, neural-scene, video-encode, stream, convert, decimate, compare, aofx, … | `apps/athenea` |
| Any USD application | `hdAthenea`, the Hydra render delegate (`PXR_PLUGINPATH_NAME=<build>/plugin/usd`) | `modules/usd` |
| Blender 5.3 | an add-on: athenea as a render engine, mesh2splat, import and export of clouds, neural scenes, AOFX effects | `integrations/blender` |
| Nuke, Natron | an OpenFX node: a stage or any file athenea reads through the shot camera, rasterised or path traced, with RGBA, depth, P and Cryptomatte; a second node runs AOFX effects | `integrations/ofx` |
| Unreal Engine 5.8, 5.9 | the [atheneaUE5](https://github.com/jesusluque/atheneaUE5) plugin: athenea's clouds imported and relit by the level's lights, with catchers | separate repository |
| AI agents | `athenea-mcp`, an MCP server over a warm stage: it opens any file athenea reads, runs the commands in its own process, and hands frames to another process | `apps/athenea-mcp` |
| AOFX hosts | effect bundles (mesh2splat, vdb2splat, measure, …) at ABI 26 | `plugins/` |

## Platforms

| | macOS (Apple silicon) | Linux (x86_64) | Windows (x64) |
|---|---|---|---|
| Engine and CLI | Metal | CUDA, Vulkan | Vulkan, CUDA, D3D12 (native MSVC build) |
| Tested for 0.8.4 | the whole `ctest` and the slow gates (710 tests; 705 pass and 5 skip, the matx glass row measured again against the new path trace) | the whole `ctest` without the slow gates, on CUDA under WSL (482 pass, 224 skipped for rasterisation and ray queries, none failed) | the whole `ctest` without the slow gates, on Vulkan (still running at release: 506 of the first 508 passed, 2 skipped, the denoiser's four among them) |
| Blender add-on (5.3) | yes | yes (an F12 opens a new engine: seconds before its frame on CUDA, [#42](https://github.com/jesusluque/athenea/issues/42)) | yes (the same, [#42](https://github.com/jesusluque/athenea/issues/42)) |
| OpenFX node | yes; its frame equal to `athenea stage`'s, and run in Natron | yes; its frame equal to `athenea stage`'s, not run in Natron | yes; its frame equal to `athenea stage`'s, and run in Natron |

No test is known to fail on any of the three. The node has not been run in
Nuke. On Windows a command that draws opens Vulkan first and a bake opens CUDA
first; `athenea --backend` sets the order. The status per platform, with the
test counts, is in [CHANGELOG.md](CHANGELOG.md) and `docs/decisions.md`.

## Building

```sh
git clone --recursive https://github.com/jesusluque/athenea
cmake --preset macos-arm64-release        # or linux-x86_64-*, windows-x64-*
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-debug          # GPU tests skip on a machine without a device
```

The toolchain (Slang, OpenUSD 26.08 with MaterialX and OpenVDB, Open Image
Denoise, OpenColorIO) is built once per machine by `scripts/build-*.sh`, or
`scripts\build-*.ps1` on Windows. The
[installation page](https://jesusluque.github.io/athenea/install/) covers each
system. The `genlock` submodule is private and is skipped by a clone; without it
everything builds except `athenea live`.

## Downloads

[Release 0.8.4](https://github.com/jesusluque/athenea/releases/tag/v0.8.4)
carries archives, not installers: each is unpacked and run from where it is.
`SHA256SUMS` checks them (`shasum -a 256 -c SHA256SUMS`).

| | macOS (Apple silicon, Metal) | Windows (x64, NVIDIA) | Linux (x86_64, NVIDIA) |
|---|---|---|---|
| The programs (`athenea`, `athenea-mcp`), the Hydra plugin, the AOFX bundles, shaders and libraries | [athenea-0.8.4-macos-arm64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-0.8.4-macos-arm64.zip) | [athenea-0.8.4-windows-x64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-0.8.4-windows-x64.zip) | [athenea-0.8.4-linux-x86_64.tar.gz](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-0.8.4-linux-x86_64.tar.gz) |
| The OpenFX bundle | [athenea-ofx-0.8.4-macos-arm64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-macos-arm64.zip) | [athenea-ofx-0.8.4-windows-x86_64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-windows-x86_64.zip) | [athenea-ofx-0.8.4-linux-x86_64.tar.gz](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-ofx-0.8.4-linux-x86_64.tar.gz) |
| The Blender 5.3 add-on | [athenea_hydra-0.8.4-macos-arm64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-macos-arm64.zip) | [athenea_hydra-0.8.4-windows-x64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-windows-x64.zip) | [athenea_hydra-0.8.4-linux-x64.zip](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea_hydra-0.8.4-linux-x64.zip) |

The source of the tag, without its submodules, is
[athenea-0.8.4-src.tar.gz](https://github.com/jesusluque/athenea/releases/download/v0.8.4/athenea-0.8.4-src.tar.gz), and the checksums are
[SHA256SUMS](https://github.com/jesusluque/athenea/releases/download/v0.8.4/SHA256SUMS). The
[installation page](https://jesusluque.github.io/athenea/install/) says where
each goes.

## Using it

```sh
athenea info                                               # device, capabilities, Slang, shader path
athenea mesh2splat pawn.usda --transfer -o pawn_gs.usdc    # the bake: meshes into relightable gaussians
athenea stage pawn_gs.usdc --camera /World/Camera -o out.exr
athenea stage shot.usda --technique rt --path-total 96 --denoise -o pt.exr   # the path traced reference
athenea compare out.exr pt.exr                             # measured on the GPU
athenea view  pawn_gs.usdc                                 # a window on it
athenea neural-scene shoot shot.usda scene.aths --views walk.txt --size 960x540 --samples 32 --bounces 3   # a scene found by rendering
athenea neural-scene export scene.aths --by-frame --levels 1000000,500000 -o web/scenes/shot   # for the web player
```

## Documentation

- [Site](https://jesusluque.github.io/athenea/) (English and Spanish):
  installation, architecture, tutorials, the OpenFX node, the paper,
  presentations.
- [`docs/operations.md`](docs/operations.md): every subcommand, option,
  `athenea:*` setting, schema and error.
- [`docs/development.md`](docs/development.md): how the engine is made and
  changed, and the bake end to end.
- [`docs/formats.md`](docs/formats.md): athenea's own file formats byte by
  byte (`.athc`, `.athz`, `.athv`, `.aths`), for an independent reader.
- [`docs/decisions.md`](docs/decisions.md): why each subsystem is the way it
  is, with the measurements and what is not done.
- [`docs/background.md`](docs/background.md): what athenea owes to Falcor and
  mesh2splat, where the USD specification ends and the engine begins, and the
  assets it is shown with.

The manuals are also in Spanish (`*.es.md`).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Work is tracked in the
[athenea project](https://github.com/users/jesusluque/projects/3) by area.

## Licence

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The third-party code
it holds, compiles in or links is listed with each licence in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). `athenea mesh2splat` and
`plugins/mesh2splat` derive from Electronic Arts'
[mesh2splat](https://github.com/electronicarts/mesh2splat) (BSD 3-Clause with a
clause on EA's marks); EA does not endorse this project.
