# Changelog

Every version is a tag `vX.Y.Z` on `main`, made only after the whole `ctest`
passes with the GPU present (a test that skips for want of a device is not a
pass). The version lives in one place, the top-level `project()` line, and is
what `athenea --version` and `athenea info` print. A minor version is a set of
merged work; a patch version fixes what a minor one shipped.

## 0.8.4 — 2026-12-27

The branches `sss-detail`, `vdb-tutorial`, `neural` (to 5157bd5a) and `caustics`, on 0.8.3.

- **A textured stone keeps its veins and its carving under the subsurface
  solve**: what left the grid was divided by each gaussian's own base colour,
  which cancelled the texture, and the light that comes back out within half
  a cell of where it went in was spread like the rest. What leaves is now
  divided by the part's mean base colour, and that near share of Burley's
  profile stays with the gaussian's own light. The marble bust with all its
  maps went from relMSE 0.113 to 0.080 against the path trace (the mesh on
  the raster route: 0.084); a skin head from 0.066 to 0.054 (mesh 0.053).
  0.8.3's bust figures were measured with its roughness map missing.
- **A subsurface weight a graph computes is read**: it read as its constant,
  0, and such a part had no solve. The bake now reads the weight back from
  the material with the colour and the radius, the solve takes the part's
  mean, and the cloud's subsurface table says it
  (`mesh2splat_subsurface_weight_graph`).
- **Light through solid glass is counted once**: with glass shadows on, a
  lamp seen straight through a solid by the shadow ray was counted again by
  the material's rays bent through it, and that second count was the
  fireflies around a glass piece under a small lamp. The shadow ray is now
  the one estimator for those paths (`ATHENEA_SOLID_GLASS_ONCE=0` restores
  the old count), and a smooth vertex counts the lights its delta lobes
  meet whole (`ATHENEA_SMOOTH_HITS=0`). Sponza with the glass knight: relMSE
  1.08 to 0.24 at 16 paths, 0.31 to 0.06 at 64; the view without the knight
  0.18 to 0.04; 4-5 % more time. With glass shadows on, the knight's focused
  caustic is now the straight tinted shadow that model draws.
  `matx_gate`'s glass row was measured again against the new path trace
  (relMSE 3.50 to 3.72; the mesh raster's moved by as much).
- **Tutorials**: a marble bust (Poly Haven, CC0) and its subsurface solve; a
  concept car (Khronos glTF sample, CC BY 4.0), 23 materials in 4.4 million
  gaussians, 110 ms a frame at 1920 x 1080; an OpenVDB cloud (JangaFX, CC0)
  into gaussians against its path trace. EN and ES.
- **Recorded, not fixed**: an open sheet of glass with transmission and no
  volume is thin to `mesh2splat`, as glTF means it, and one interface to the
  path tracer unless the material says thin-walled; the car tutorial's stage
  says so (`docs/decisions.md`).

- `neural-scene shoot`: a wall behind a disc that overhangs an edge is held where
  the scene has it beside. A scene shot again over the same views with nothing
  changed made 15 711 gaussians of 539 089 and now 5 834, and 971 the time after;
  the views not taken read the same.
- `neural-scene shoot`: a surface held too coarse was made again at every pass
  where a wider gaussian stood in front of the finer ones laid over it. A pixel's
  width is now how fine it is drawn, and a wide gaussian is taken out where finer
  ones are or are about to be: Sponza shot again over the same views makes 26 351
  gaussians for 182 550, and stands at 1 884 022 for 2 173 195 after one pass,
  the views not taken within a tenth of a dB.
- `neural-scene shoot`: nothing is made behind what the scene has in front of a
  look's surface -- a sheet was made again at every pass where a fringe of
  something nearer stood before it. Sponza's passes over the same views make
  12 496 and 6 400 gaussians for 26 351 and 20 086, the views not taken the same.
- `neural-scene shoot --skip-held`: no path is traced where the scene already
  holds the view's surface -- the pixel is the scene's, and only what the scene
  lacks or what moved is path traced (`StageRenderer::setPathHeld`). A view of
  Sponza shot again takes 1.28 s for 3.42 s (its path passes 0.11 s for 2.36 s),
  the views not taken the same. Off unless asked.
- The time QA shoots with `--repaint 0.2` (0.3): its last frame reads 33.17 dB
  for 31.60 at 1.36 s a frame for 1.20.
- `neural-scene shoot --inside-turned` is 0.25 by default (off): a surface
  seen aslant was half covered and dark (a floor 0.94, a cube's side 0.67).
  The stage that moves reads 35.82 to 31.60 dB for 34.85 to 31.29.
- `neural-scene shoot` and `render`: a surface's gaussians at a pixel share
  its colour by how near their centres are and not by the order of the blend
  (`--surface-nearest`, 1; `RenderSettings::surfaceNearest`). The stage that
  moves reads 34.85 to 31.29 dB for 29.10 to 28.25; Sponza's views taken
  29.74, 26.72, 22.46, 24.44 for 28.81, 26.27, 22.39, 24.43.
- `neural-scene shoot --repaint`: a change narrower than five pixels is seen
  (a pixel against the nine round it), and a gaussian left in the air where a
  thing stood is taken out. The stage that moves reads 28.74 to 28.28 dB for
  28.49 to 27.58.
- `neural-scene shoot`: a look's rounds of taking out what is gone end when a
  round takes under a twentieth of the first. The stage that moves: a frame
  1.26 s for 1.80 s, within 0.06 dB.
- `neural-scene shoot --skip-held` with `--repaint`, by probes (`--probe`, 4):
  one held pixel in four each way is path traced, and where a tile of them reads
  apart from the scene the tile is traced whole. The stage that moves: a frame's
  path passes 0.62 s for 1.24 s, the frames within 0.2 dB.
- A stage's texture files are read and decompressed by threads of their own
  (four at most: `ATHENEA_TEXTURE_THREADS`, `ATHENEA_TEXTURE_AHEAD_MB`) and given
  to the device in the order they were asked for. Sponza's materials are
  prepared in 17 s for 37 s, its first path traced frame in 25 s for 46 s.
- `ATHENEA_SHOOT_TIMES`: `neural-scene shoot` says where each look's time went.

## 0.8.3 — 2026-12-27

The branch `sss-graph`, on 0.8.2.

- **The subsurface solve reads its medium from the material**: where a graph
  or a map gives `subsurface_color`, `subsurface_radius` or its scale -- as
  Blender and Poly Haven exports write them -- the diffusion solve took the
  defaults, a mean free path of 1 m and a colour of 0.8, and a textured
  marble bust came out 2.2 to 2.9 times too bright. The bake now reads the
  subsurface's colour and radius back from the material at each gaussian,
  and the solve takes each part's mean by area. The marble bust's relMSE
  against the path trace went from 2.50 to 0.13, a skin head's from 1.38 to
  0.09. The log line says which medium the solve took.

## 0.8.2 — 2026-12-26

The branch `sss-viewless`, on 0.8.1.

- **A sun is counted once on a scattering part, in the raster too**: 0.8.1
  took a sun's direct diffuse down by the part's subsurface weight where a
  frame shades a splat, but the raster keeps the transfer's view-independent
  terms a splat each (`splatTransferViewless`) and reads them in place of
  that shading, and the pass that keeps them did not read the subsurface
  table. Under a kept sky the weight came to 0 and the sun was counted twice
  still. The pass now reads the table, and the kept terms are worked out
  again when the override rows change. The OpenChessSet marble pawn against
  Cycles, side-lit under a 14-degree sun: mean 1.15 of Cycles in 0.8.1, 0.97
  now; relMSE 0.075 and 0.041 (under a 24-degree sun 0.055 and 0.049).
  Backlit is unchanged, since the sun does not reach the faces seen. The
  0.8.1 figures above for this item (relMSE 0.323 before, 0.075 after) were
  measured with this fault in place. Frame median at 1024²: 53.9 ms in
  0.8.1, 53.2 ms now (M5 Pro).
- **A test of it**: `stage_subsurface_sun_once` draws the marble cube of
  `mesh2splat_subsurface_energy` under a sky with a 5-degree sun, with its
  table and with the table's weight made 0, and wants the first under 0.95 of
  the second.
- **Documentation**: a tutorial on how the athenea Samples for Unreal were
  baked (`tutorials/unreal-samples`, English and Spanish), with each cloud's
  commands, its error against a path trace and its size, and how a stage
  streams a `.athz` with the prim values the file does not hold. The README
  gains the material gallery against the path trace, the subsurface pawn and
  the Unreal plugin, and its downloads point at 0.8.1.
- **References**: VolS-GS is cited by its title, *Relightable Gaussian Splatting
  with Volumetric Subsurface Scattering*, with its authors (Junyeong Ahn and
  Jaegul Choo, KAIST AI) and its project page; 0.8.1 gave a description in place
  of the title.
- **Paper**: §4.5.1 gains Figure 13, the marble pawn backlit and side-lit drawn
  from the cloud baked without the subsurface solve and with it
  (`figures/img-subsurface.jpg`); the figures after it are renumbered 14 to 20,
  in English and Spanish.

## 0.8.1 — 2026-12-26

The branch `sss-diffusion`, on 0.8.0.

- **Subsurface scattering in the TX bake** (`athenea mesh2splat --transfer`):
  a part whose material scatters inside (standard_surface `subsurface`,
  OpenPBR `subsurface_weight`) has its transfer redone by a diffusion solve
  on a grid over the part, after VolS-GS (arXiv 2610.04007), with the medium
  Cycles' random walk takes from `subsurface_color` and
  `subsurface_radius` (Chiang, Kutz and Burley 2016). Light that enters on
  one side leaves on another, so a marble backlit glows and its shadows
  soften; any sky relights it, and a frame pays nothing for it. Options
  `--subsurface-grid` (64; 0 off) and `--subsurface-sweeps` (1500). The
  OpenChessSet pawn in white marble against Cycles' random walk, relMSE on
  the marble: backlit 0.372 without the solve, 0.085 with it; side-lit 0.153
  and 0.055. The solve adds 2.3 s to a 120 s bake (M5 Pro); the frame median
  is unchanged (49 ms with it, 54 ms without, 1024²).
- **A sun is counted once on a scattering part**: the cloud carries the
  subsurface weight per Cryptomatte id
  (`primvars:athenea:splat:subsurfaceIds`, `subsurfaceWeights`), and the
  frame takes a sun's and a lamp's direct diffuse down by that weight,
  since the transfer already brings their light through the medium.
  Under a sky whose 14-degree patch the dome takes as a sun, side-lit:
  relMSE 0.323 before, 0.075 after; mean 1.56 of Cycles before, 1.15 after.
- **The solve gives back no more than the medium's colour**: diffusion does
  not hold where absorption wins, and OpenPBR's ketchup came 10 to 21 times
  too bright in `matx_gate` until the energy was held to what Chiang, Kutz
  and Burley's medium sends back. `matx` bakes without the solve, its
  reference path tracer taking subsurface as diffuse.
- Not done: the grid's rings show on thin stems at 64³; backlit, the marble
  stays at about 0.63 of Cycles; a textured `subsurface_color` takes its
  default; a decimated cloud drops the table.

The whole `ctest` on the branch, 26 Dec, **Metal** (Apple M5 Pro): 699 of 701
pass, 4 of them skipped for a feature or a file the machine has not; the two
that failed, `matx_gate` and `matx_sampled`, were the ketchup above, and both
pass after the fix, with the new `mesh2splat_subsurface_energy`. Vulkan and
CUDA were not run for this version.

No test is known to fail.

## 0.8.0 — 2026-12-25

The branch `splat-override-maps`, on 0.7.0.

The whole `ctest` on the merged tree, 25 Dec, **Metal** (Apple M5 Pro): 700
of 700 pass, 5 of them skipped for a feature or a file the machine has not,
the four slow gates (`tx_gate_corvette`, `catcher_gate_corvette`,
`matx_gate`, `matx_sampled`) among the passes. Vulkan and CUDA were not run
for this version.

No test is known to fail.

- **A prim's override lays images on by three planes**: an override row
  (`--splat-override`) takes an albedo, a roughness and a normal map
  (`athenea stage --splat-override-map PRIM:albedo=…,roughness=…,normal=…`,
  with `scale`, `rotate`, `sharpness`, `normal-strength` and
  `mode=replace|multiply`), projected in world space by three planes and
  filtered by the size of each gaussian, so the image does not shimmer as
  the camera moves. The rasteriser and the ray tracer read the same rows.
  Frame medians on a captured gallery at 1280x720: 37.26 ms without maps,
  36.81 ms with them; the first frame with maps takes 6 s, for the textures'
  upload. Not done: a panel in the viewer, maps in object space, runs on
  CUDA and Vulkan.

## 0.7.0 — 2026-12-13

The branches `m2s-budget-sampling`, `density`, `matx-sample`, `einar-hair`,
`proxy-bake`, `t22`, `p017u`, `static-fast`, `perf-bake`, `p021`,
`dcc-render`, `txf`, `facing-seam` and `web-athv`, carried onto
0.6.0 on 2026-12-12. `vol-debug` and `c2-no-host-waits` were in the trunk
already; `o2b-working-space` does not apply to it and stays a branch.

The whole `ctest` on the merged tree, 13 Dec:

- **Metal** (Apple M5 Pro): 697 of 697 without the slow gates, 5 of them
  skipped for a feature or a file the machine has not; the four slow gates
  (`tx_gate_corvette`, `catcher_gate_corvette`, `matx_gate`, `matx_sampled`)
  pass; the Blender add-on's tests (module, GPU, scenes) pass in Blender 5.3.
- **Vulkan** (RTX 3070, Windows): 696 without the slow gates, 686 pass and 10
  skip (four are Metal's, two are Windows' by design, one needs a device that
  reads host memory in place, three want a file or a build the machine has
  not). The slow gates skip there, their stages not being on the machine.
- **CUDA** (the same card under WSL, no OptiX): 696 without the slow gates,
  476 pass and 220 skip, 205 of them for the rasteriser, the ray queries or
  the ray tracing pipeline the device has not. The slow gates were not run.
- **What is built beside the program**, each tested from its unpacked
  archive: the package and the OpenFX bundle on the three systems (the
  bundle's frame against `athenea stage`: p99 0, max 0, raster and path
  traced; Natron on Windows); the Blender add-on on the three
  systems (`test_module` 38, `tx_module` 16, `viewport_readback` 2 on
  Windows and Linux). The Unreal plugin builds against UE 5.8.4 and its 16
  tests pass with no GPU (`-nullrhi`); it was not given files this version
  wrote.

No test is known to fail.

- **athenea as a renderer inside a compositor and Blender** (`dcc-render`):
  the OpenFX node draws any file athenea reads -- a USD stage, a cloud, an
  `.athc`, `.athz`, `.athv`, `.vdb` or a neural scene -- by the rasteriser or
  path traced, with the stage's camera and sky, stereo views and a `Bg`
  under it; it shoots a neural scene from its camera; AOFX effects are nodes.
  The Blender add-on shoots, draws and imports neural scenes and every cloud
  format. An `.aths` frame through the server takes 113 ms where the
  program took 3319 ms (Apple M5 Pro). Checked in Natron on macOS and Windows and in
  Blender 5.3 on the three systems; Nuke was not run.
- **Where a path stops** (`p021`): Russian roulette past
  `--roulette-depth` bounces and a limit on each kind of bounce (diffuse,
  glossy, transmission, volume), both off unless asked for; a dome's image
  is sampled by its own distribution, built on the device. `two_balls` at
  960x540, 8 paths of 8 bounces: 347.68 ms a frame in 0.6.0, 301.75 ms as it
  defaults (the same frame bit for bit), 196.19 ms with `--roulette-depth 3`.
  A frame with a medium takes neither yet.
- **mesh2splat**: linear curves become chains of fibre gaussians
  (`einar-hair`; `--fibre-plain-bake`, `--budget-in-order`,
  `athenea stage --splat-view`); a mesh under an instanceable prim is
  converted, once an instance (`m2s-budget-sampling`); finer cells where
  sharp curved metal, clear glass or a busy albedo ask for them, off unless
  named (`density`); the measuring kernel offered to the host
  (`matx-sample`); `--device-mb` sets the device pool; a panorama laid on a
  proxy's depth, and its gaussians (`proxy-bake`).
- **Skinning** (`t22`): a rig's joints and weights go up as the file holds
  them and are packed on the device, eight bytes an influence; a skinned
  gaussian's elastic term is held to what its weights can do across it.
- **A material bound to a ParticleField** says what its gaussians are made
  of (`p017u`), and a ParticleField read as OpenUSD writes one. A
  ParticleField with a bound material is relit unless it authors `relight`.
- **The bake on CUDA** (`perf-bake`, `static-fast`): the JIT held to 128
  registers for a bake, the trees walked front to back, automatic visibility
  through the pipeline's rays where a device traces only there; the path
  tracer compiles the kernel a frame traces with and nothing before it.
- **Flatten and the web** (`txf`, `facing-seam`, `web-athv`): a flattened
  version under any HDR, in a unit Spark keeps, says how it was made;
  `flatten --facing` keeps a gaussian facing away when the point sees its
  footprint; a glTF of gaussians is read from its document; a relightable
  stream carries albedo and occlusion planes and is lit by the player's sky
  (`--relightable`, not with `--geometry-video`).
- The server's `render` takes the raster mesh layer's settings
  (`meshAntialias`, `meshLightSamples`, `screenSpaceReflections`,
  `screenSpaceRefraction`) and scales the lights (`skyIntensity`,
  `lightScale`).
- **Repaired, what 0.6.0 listed as known:**
  - A thin sheet of glass converted with a transfer reflects by its own
    index and its Fresnel exact: a pane at 1.16 draws 97% of the path
    traced frame's light where it drew 66% (`sheet_glass_draws_whole`), and
    the Corvette's windshield adds 0.023 over its dark cabin where the path
    traced one adds 0.021 (0.011 in 0.6.0).
  - A flat gaussian's polish is no more open than its harmonics say up to
    a turn of 0.015 rad: the Corvette's wiper arm loses a highlight the
    path traced frame does not have (`tx_gate_corvette`,
    `Metal_Rough_Black` 0.449 to 0.335 against the first transfer's 0.369).
  - A frame path traced through a medium is the same frame from two
    renderers on Metal: a stage with media has every kernel compiled with
    its locals defined. The fog stage of the test at 1920x1080 takes
    1221.6 ms a frame of 8 paths where it took 1121.6 ms, and 56.0 ms
    rasterised where 54.3 ms; a stage with no media is what it was.
  - The frame clock's tests pass when a background job runs them
    (`platform::leaveBackground`).
  - `matx_gate` has its baseline (`bench/matx/baseline.csv`) and runs.
- **Repaired, what the three systems' runs found:**
  - On CUDA a buffer a recorded batch bound is held until the batch has run
    (a slang-rhi patch): the first mesh of a stage was built at times from a
    buffer already given away, and mesh2splat wrote no gaussians or twice
    as many -- 72 of 220 conversions on Windows and 11 of 30 under WSL
    before, none of 40 on each after. mesh2splat's scan stores a cell's
    offset after every use of its count.
  - A CUDA fence is signalled from the stream, not at the submit's return;
    a CUDA heap gives back the memory of its pages when its device goes,
    and a constant buffer page that could not be allocated is not kept: 36
    renderers opened one after another hold 1651 MiB of the card at most
    where they ran its 8 GB out and crashed
    (`tx_conversions_render_like_the_mesh`).
  - A dispatch the device could not record fails its batch (`the GPU could
    not record <kernel>`) instead of leaving its output unwritten.
  - The quad route of the splat rasteriser is taken only where the device
    rasterises; a test asks for what it tests (the module cache), creates
    only what fits the card, and skips by what the device has.
  - On Windows a frame is waited for with a high resolution timer and the
    last 2 ms spun: the two clock tests pass 10 of 10.
  - The live stream's test paces its producer by the frames drawn, not by
    a clock a hot card cannot keep.
  - The Linux build compiles (`<cmath>`, the window's headers in order);
    against Blender's OpenUSD on Linux no program is built, since none
    could load.
  - The macOS package carries MuJoCo, zstd and WebP and names nothing of
    Homebrew's; `THIRD_PARTY_NOTICES.md` has QuickJS-ng and MuJoCo.

## 0.6.0 — 2026-12-12

The `neural` branch (merged on 2026-11-22) and, on 2026-12-12, the branches
`athz`, `cuda-bake`, `equirect`, `flexo-glass`, `live-bridge`, `lod-stagger`,
`m2s-budget-fix`, `splat-uv`, `ssf`, `webgpu`, `win-installer` and
`gs-instancing`.

The whole `ctest` on the merged tree, 12 Dec:

- **Metal** (Apple M5 Pro): 659 of 662 without the slow gates. The two clock
  tests (`running free, frames are waited for to within a millisecond`,
  `following a PTP master on loopback`) fail under the GPU queue's background
  priority and pass run by hand; the third is `sheet_glass_draws_whole`
  (below). Of the slow gates, `catcher_gate_corvette` and `matx_sampled`
  pass, `matx_gate` skips and `tx_gate_corvette` fails (below).
- **Vulkan** (RTX 3070, Windows): 652 of 654 without the slow gates, on the
  tree before the last three shader changes; the tests those touch (108:
  sheets, glass, instances, relight, transfer) were run again after them and
  pass but `sheet_glass_draws_whole`. The two that fail of the 654 (`every
  module of the shader tree loads once in a session that keeps Slang's binary
  modules`, `a kernel's thread keeps an array of sixteen kilobytes as it wrote
  it`) lose the device and fail on 0.5.0's trunk too.
- **Known**: `tx_gate_corvette` fails on one material, `Metal_Rough_Black`
  (the wiper arm, 67 pixels: 0.449 against the first transfer's 0.369); it
  was 0.360 before this version's change to the sharp polish, which is what
  makes `tx_conversions_render_like_the_mesh` and the gate's Chrome pass.
  `sheet_glass_draws_whole` fails (a pane at 1.16 draws 66% of the path
  trace's brightness): scaling a sheet's reflection at its own index made it
  pass and put the Corvette's windshield and headlight cover out of the gate,
  so it is not in this version. The slow gates were not run on Vulkan.
  An instanced cloud reads no per-prim material override.
  `third_party/genlock` is pinned at the commit its remote holds; its
  LICENSE and NOTICE commit is not published yet.

- **One cloud drawn many times** (`gs-instancing`): a PointInstancer of
  gaussians is drawn as instances in one dispatch, each with its place, tint,
  grade and level of detail.

- `athenea stage` prints a path traced image's progress on standard error (paths of the total, the pass, the
  time, what is left); `--quiet` or `ATHENEA_PROGRESS=0` keeps it silent. `StageRenderer::setProgress` for a host.
- The Blender add-on references a USD file that names no default prim by its first root prim (the Empty stood
  for nothing); `tests/blender/run.sh scenes` opens gaussian scenes written elsewhere as their README says.
- **Scenes found by rendering** (`athenea neural-scene`, `.aths`): a scene
  kept in pieces. `shoot` path traces a USD stage along a walk of views and
  what it leaves is gaussians, found as the frames gather, each laid over the
  coarser ones a farther look left; `render` draws the scene from any view,
  glass and mirrors by the eye; `export` writes it for the web with levels of
  detail a phone can hold, a part a frame and its history; lights in groups
  that can be relit; `bake` freezes it into an `.athc`. The format is in
  `docs/formats.md`.
- `neural-scene shoot` takes 16 paths a view in passes of 8 and denoises the
  frame unless `--no-denoise` (it took 64 in passes of 1, not denoised): on
  Sponza 30 % of the views' time, 0.30 dB and 0.052 of SSIM nearer the stage.
- **A web player** for those scenes (`scripts/examples/neural-scene-viewer`).
- **`neural-fit`, `wall-fit`, `lift`**: a cloud's colours learnt by a latent a
  gaussian and one network; where each gaussian reads an LED wall's picture;
  a mask carried to the gaussians and keyed from another camera.
- **Path tracer**: paths that land on glass are continued in a dispatch of
  their own on Metal; a lobe is 128 bytes; OpenPBR, Standard Surface and glTF
  PBR are one node each, held to MaterialX's graphs by tests. An image is its
  own: a view's first pass no longer takes the pixel offset of the view drawn
  before it, and a view rendered twice is the same image twice.
- **The path tracer's light, chosen where the point stands**
  (`athenea:lightChoice`, `--light-choice` of `stage` and `neural-scene
  shoot`; `seen` by default, `reach`, `power` as it was): by what each light
  lays at the point and by how much of it the image's own paths have seen
  get through. A lamp in a room under a sky was asked for twice in a hundred
  samples; sixteen paths now draw what sixty-four did not (12 to 24 dB
  before the denoiser on a flat Sponza with its lamps; on the textured one,
  32 paths, 16 to 28 dB before it and 32 to 34 after, for a twentieth more
  time at eight bounces). For 2 to 16 lights, with no light tree and no medium.
- **A bridge to another process**: `render_subscribe` hands each frame's AOVs
  over where they lie on the device (shared memory, Metal shared events as
  fences), `camera_set` queues cameras with their PTP instants and frames are
  drawn from the pose at their own instant, and live pages may come from the
  other process's device; a steady subscription frame waits for the device 0
  times.
- **A glass sheet lets through what is behind it.** Its gaussians are drawn at
  an opacity floor so they survive the cull, and each took a tenth of what
  was behind; they take their own opacity's share now (a pane before a dark
  room: 43% of the path trace's brightness to 66%).
- **`athenea render` frames a capture by its core.** Where a cloud's few far
  outliers make its box over four times the box of its central 96 %, the
  default camera frames that core (sorted on the device): botanics.sog and
  nessundet-bru.sog showed a dot or nothing, and show the scene now.
- **The OptiX pipeline build says it is building.** The path tracer's pipeline
  on CUDA can take minutes the first time a set of materials is seen (750 s
  for a transfer bake on Windows), in silence; it is announced and timed now.
- **`athenea render` draws a cloud with far outliers.** The framed eye of a
  capture with a few splats thousands of units out sat past the fixed far
  clip and drew nothing; the far plane now reaches past the whole cloud.
- **Normal maps no longer add light in the path tracer.** A reflection under a
  normal map's tilted normal was taken for a glass crossing and left inside
  the mesh; a normal-mapped sphere grew brighter with every bounce (2.8 where
  Cycles reads 0.6). Reflections stay on the triangle's side now.
- **A skinned cloud's view-dependent colour turns with it.** Its harmonics
  were read along the posed eye direction, not the one carried back into the
  bind pose they were trained in: a turned limb showed its rest pose's colour.
- **Vulkan knows the card's memory.** The device's budget on Vulkan is what
  `VK_EXT_memory_budget` reports, so streamed assets and splat shadows are
  sized to the card as on Metal, and an allocation past it is refused with
  the budget's message.
- **Two zonal lobes fit what two lobes hold.** The zonal transfer's second
  lobe is refined jointly with the first (per-band least squares, several
  starts) instead of two alternating refits: the fit's residual at p99 went
  from 4.4 % to 0.33 %.
- **`athenea flatten`'s roughness floor is 0.594, not 1.** The lobe it measures
  was integrated with a stray `1 / cos` toward the back, so no candidate ever
  passed and every flattened cloud had its roughness clamped to 1: highlights
  blurred far past what degree 3 harmonics can hold.
- **OpenGL for Storm and usdImagingGL on Windows.** The headless context
  that Storm and `UsdImagingGLEngine` need is made through WGL on Windows as
  through EGL on Linux; without it the host test crashed.
- **Video planes on Vulkan.** A block's box, rounded outward to halves, was
  not rounded on Vulkan (the compiler took the half round trip for the float
  itself) and a few splats fell outside it, up to 8 steps off. The half is
  decoded by integer arithmetic now.
- **A `.athc` keeps its source's Mip-Splatting fit.** SPZ says whether a
  cloud was trained with the filter; a `.athc` dropped it, so an `.spz` fitted
  without the filter was drawn with the compensation once converted (cat.spz
  at full detail: 31.6 dB against the `.spz`, now 54.6). It travels in page
  0's padding at offset 136, which older files hold as zeros ("unsaid") and
  older readers skip.
- **The path tracer draws bump materials on CUDA.** OptiX refused the
  quad read a bump's screen derivatives take (a shuffle over the whole warp
  rather than its active lanes), so on CUDA any stage with a bump gave no
  path traced frame. CUDA now shuffles over the active lanes.
- **A camera path with nothing at it is an error.** `--camera` naming a path
  where the stage has no prim (Blender can export a camera's Xform with no
  Camera under it) aborted the program with an uncaught USD exception; it now
  stops with `no camera at '<path>'`, as a prim that is not a camera did.
- **Windows reads `.spz` and `.sog`.** The 0.5.0 package was built without
  zstd and libwebp and refused both. Where the system has neither, CMake now
  fetches zstd 1.5.7 and libwebp 1.5.0 and builds them as static libraries
  (`ATHENEA_FETCH_CODECS`, on by default), so a package carries no more files.
  Mac and Linux keep the system's.
- **Blender**: a spot light in the Athenea add-on has its cone. Blender's
  Hydra scene delegate gives the cone as `inputs:shaping:cone:angle`, and
  hdAthenea read only `shaping:cone:angle`, so the spot lit everything round
  it (ten times Cycles' light on the floor); every light parameter is now read
  under either name. A spot alone in Blender 5.3.0 reads 43.4 dB against
  Cycles, where it read 4.8.
- **Windows: Vulkan draws by default.** `render`, `bench`, `stage`, `view`,
  `lights` and the Hydra delegate open Vulkan, then CUDA, then D3D12: Vulkan
  has inline ray queries, and the path tracer took half CUDA's time on the
  Cornell box with the same image. Commands whose device gpe or the NVIDIA
  codecs share (`aofx`, `compare`, `mesh2splat`, `vdb2splat`, `flatten`,
  `lightmap`, `video-*`, `stream`) still open CUDA first. CUDA is the
  compatibility setting: `ATHENEA_BACKEND=cuda`, or the new
  `athenea --backend cuda` before the subcommand. `athenea info --backend`
  takes `d3d12` too.
- **video-encode**: with geometry in the video (`--geometry-video`), a frame
  is cut into slices by the planes it really has: the check that a whole
  frame fits one picture counted the plain layout's planes (14 at degree 0
  against 31 folded), so a frame too tall for the size asked for went out as
  one picture.
- **Formats**: `docs/formats.md` (and `.es.md`) specifies `.athc`, `.athz`
  and `.athv` to the byte, with the messages a `.athv` stream carries.

## 0.5.0 — 2026-11-08

- **D3D12**: the engine runs on Direct3D 12 with DXC (carried in the Windows
  archive). Nested constant buffers are bound (a patch to slang-rhi), render
  targets are cleared as they are made, a buffer is never both read and
  written in one dispatch, and a device buffer holds at least 2048 bytes so
  no placeholder is a view of no element. 8-bit sRGB textures go through the
  decode kernel there. Every `gpu`, `render`, `technique`, `lights`,
  `material` and LOD test passes on D3D12 but `mesh2splat`'s, whose gpe has no
  D3D12 backend. No denoiser on D3D12 (OIDN has none).
- **.asg**: anchored surfel gaussians (3Dspace's bitstream v1, revision 2)
  are decoded on the device by `athenea convert`, with the header's unit,
  index of refraction, linear and relit flags and Cryptomatte manifest.
- **Glass**: a smooth dielectric is picked by its exact Fresnel, so a path
  held in a glass by total internal reflection is no longer multiplied into a
  firefly; a raster lobe sample that went into a glass passes that glass on
  its way to the sky, so a glass ball no longer rasterises black.
- **mesh2splat**: a mesh with no material converts with its displayColor,
  else Hydra's grey, as the renderer draws it.
- **Relit clouds**: a stored shading normal is put on the eye's side where
  the disc's short axis is not the surface's (no more dark freckles).
- **Levels of detail**: a merged level's f16 transfer is held within the
  range it averages.
- **Mesh edges antialiased by default** where a person looks: `athenea stage`
  and `athenea view` (`--mesh-antialias`, 4) and the Blender add-on. The render
  setting `athenea:meshAntialias` stays 0 unless a host sets it, since the AOVs
  and light groups stay one sample a pixel and only then sum to the beauty.
- **Blender**: the render panel holds every setting the delegate declares,
  in subpanels (Raster, Path Tracing, Gaussians, Cloud Shadows, Volumes,
  Advanced); the viewport takes the raster's, *Mesh antialias* among them;
  a path traced F12 gathers the paths it is asked for (whole-number settings were read as `int` only, and Blender's arrive
  wider), and Blender no longer ends with 0xC0000409 on Windows on its way
  out (the process GPU context is never destroyed).
- **Packages**: the Blender add-on for macOS, Linux and Windows, one zip a
  system. On Linux the archive and the add-on open CUDA with the driver alone:
  they carry NVRTC and its headers and the engine points `CUDA_PATH` at them.
  On Windows CUDA opens inside Blender too (the package's `bin` goes on
  `PATH`, where NVRTC finds its builtins), and the archive stops without DXC
  rather than leave D3D12 out.
- **Known**: on Metal, nine tests fail as they did in 0.4.1, with the same
  values (the zonal transfers' two, the posed cloud's refit, flatten's floor
  and PLY/SPZ, the cloud shadow's floor, `sheet_glass_draws_whole`,
  `tx_conversions_render_like_the_mesh`, `matx_sampled`); `tx_gate_corvette`
  was not run to its end.

## 0.4.1 — 2026-11-08

- **Windows without a CUDA toolkit**: the archive carries CUDA 12.9's runtime
  and the headers NVRTC compiles against, and the engine points `CUDA_PATH` at
  the package, so CUDA opens on a machine with only the driver. 0.4.0 carried
  12.6's runtime, which a 12.9 NVRTC found through `CUDA_PATH` could not open
  a device with, and the engine fell back to D3D12.
- **OptiX's headers on such a machine**: NVIDIA's licence keeps them out of
  the package; the engine finds them in the package's `include` once a machine
  fetches them there (optix-dev, `v9.0.0`), or through `ATHENEA_OPTIX_INCLUDE`.
- **OIDN on Vulkan on Windows**: Vulkan's memory reaches OIDN's CUDA device as
  a Win32 handle, so a Vulkan frame is denoised there too, with no OptiX.

## 0.4.0 — 2026-11-07

- **splat-transfer**: a TX transfer baked onto a cloud with no mesh, tracing
  the stage's own clouds; a solid glass baked through itself, as the path
  tracer bakes one, and its lens taken as a ball or a slab from the far faces
  its field meets (`primvars:athenea:splat:curvature`).
- **Several views from one load**: `athenea stage --cameras FILE` and
  `--turntable N`.
- **Glass and denoising**: a thin-walled `standard_surface` glass is a thin
  wall, as OpenPBR's; the denoiser's guides are a kernel of their own.
- **Volumes**: OpenVDB and Field3D fields through Hydra, every field a volume
  names (up to eight) in its own value type, level sets read as fogs,
  instanced volumes, light linking in a medium, a least recently used grid
  cache (`athenea:volumeCacheMB`), and trilinear lookups by default
  (`athenea:volumeFilter`). A stage of volumes alone is framed by its volumes.
- **vdb2splat**: a volume into volumetric gaussians on the device (`athenea
  vdb2splat` and the Vdb2Splat effect) -- splits where the fit is worst,
  temperature and a simulation's velocity, sequences, a compact record of 24
  or 20 bytes a gaussian, the way back to a grid (`--back`, `--measure`), and
  grids larger than the device fitted a brick at a time.
- **A medium of gaussians in the raster**: drawn by its exact optical depth,
  lit, shadowed both ways and glowing as a black body.
- **Mesh lights**: emitting meshes and `MeshLightAPI` prims sampled by the
  path tracer through a tree, in closed form in the raster and for relit
  gaussians; emission groups and their baked indirect light
  (`mesh2splat --light-groups`).
- **Live streams**: a stage names a live stream (`AtheneaLiveSourceAPI`); pages
  pushed from another process through MCP and shared memory, or played from a
  sequence (`athenea stream`); SPZ, PLY and `.splat` records widened on the
  device.
- **Splats as video** (`modules/video`): frames through the hardware HEVC
  encoder and decoder (VideoToolbox; NVENC and NVDEC on CUDA) as `.athv`
  (`athenea video-encode`, `athenea video-decode`), with a stable order, an
  exact or predicted geometry layer, renditions for the web player, and media
  streams for volumes.
- **Meshes**: unlit frames skip the lit kernels, edges resolved from the
  neighbourhood's triangles (`athenea:meshAntialias`), a frame waits for the
  device once; shadow catchers take every light and reach further with a ring
  of coarser cells.
- **Nuke and Natron**: an OpenFX node (`integrations/ofx`) draws a stage through
  the shot camera with RGBA, depth, P (world position) and Cryptomatte planes,
  and an HDRI the artist picks and rotates; the engine runs out of process
  (`athenea-mcp`), one server per host process.
- **Blender 5.3**: an add-on (`integrations/blender`) with athenea as a render
  engine, mesh2splat and export operators; macOS.
- **A transfer the stage turns**: a TX cloud under a transform reads its sky in
  its own frame (`splat/sky_turn.slang`), so turned glass no longer fragments.
- **The parameters, drawn**: `athenea:splatView` draws a gaussian parameter
  (albedo, normal, roughness, sky visibility, bounce, …) in place of its light.
- **A public clone builds**: the gpe and aopenfx pins are pushed with their
  branches; genlock is optional (`ATHENEA_WITH_GENLOCK`), and without it only
  `athenea live` is missing.
- **The repository**: the paper and presentations are release assets
  (`docs-2026-10-19`); CONTRIBUTING, SECURITY and a code of conduct; the
  README's long sections move to `docs/background.md`; merged branches are
  tagged `archive/*`. The macOS package identifier is `uk.co.lucab.athenea`.

## 0.3.0 — 2026-10-13

The relight baker over Gaussian splats, and the engine on three systems:
macOS (Metal), Linux (CUDA) and Windows (CUDA, natively with MSVC). 433 tests.

- **Pieces into main**: the transfer baked per gaussian (TX: a field in each
  gaussian's frame, zonal lobes for skinned clouds), glass that covers fully
  under a dome and opens against Fresnel, thin lenses, and the bake's validate
  stage (`mesh2splat --validate`).
- **Gaussian reduction** (`simplify`): adaptive emission, pruning by what the
  frames show, merges kept as a tree with coverage, pages by error and a
  shared occlusion codebook (`decimate --tree-*`, `--cut-*`,
  `--occlusion-*`).
- **A merge's second moment about its own centre** (`b1d6959`): float32 moments
  about the origin lost the cross variance of thin gaussians, and a tree built
  again from its leaves drops the old tree's bookkeeping (`3a0a6f8`).
- **Windows, natively**: MSVC builds the engine, the tests and the plugins
  (`windows-x64-*` presets, `scripts/*.ps1` for the dependencies); `Platform`
  maps files, finds its module and replaces files atomically; aopenfx loads
  bundles with `LoadLibrary`; CUDA is preferred, with OptiX.
- **CUDA**: a buffer made without data starts at zero; a texture is read
  through the sampler its view was made with (the sky's poles, the
  prefilter's levels); a dome's residual is stored as its format; a bake runs
  on the OptiX pipeline and is refused where there is no ray tracing (WSL2).
- **A release's layout**: AOFX bundles are found in `aofx/` beside the
  executable's folder; `athenea info` counts TBB on Windows.
- **The same frame on all three** (`75f10ec`): on CUDA a material's lobe
  stack was overwritten while it was built, so MaterialX materials shaded
  wrong and bakes came out black there. A frame now reads the same under
  CUDA, Vulkan and Metal (an OpenPBR ground: 0.274467 0.245033 0.215593 on
  each). Raster glass still differs on CUDA, which has no inline ray queries
  to refract with; the path traced frame does not.
- **Bakes on CUDA through OptiX**: the engine built the ray tracing structure
  only for a device with inline ray queries, so the path tracer's OptiX
  pipeline traced against nothing and a bake found no surface. It is built
  for the pipeline too, and a transfer bake (TX) is right on CUDA. A radiance
  bake is not yet: OptiX does not compile its pipeline (an NVIDIA L4, driver
  596.36), and the bake says so.
- **Bakes on Vulkan, with gpe**: gpe has a Vulkan backend
  (`-DGPE_BACKEND_WANTED=Vulkan`) that shares slang-rhi's device, so
  `mesh2splat` and the other AOFX effects run on Vulkan and a Windows bake
  needs neither OptiX nor CUDA (a transfer bake of 283669 gaussians in 159 s
  on an RTX 3070 Laptop GPU). Such a build tries Vulkan first.

Tests: macOS 422 of 433, Linux 431 of 433, Windows 407 of 430 before the bake
fix; on Windows with OptiX (an L4) the radiance bakes fail as above. Failing on every system and before this merge, so not caused by it: the
zonal transfer's fit and turn (two tests), and on macOS a refit's single
pixel, many lights as one, and a texture floor's p99. The clock tests fail
where the machine is loaded.

## 0.2.0 — 2026-10-03

The day's tasks merged. 354 tests, all passing on Metal (Apple M5 Pro); the
same two skip on purpose as in 0.1.0.

- **UsdLux units** (`6686626`): a `DistantLight` is radiance, and `normalize`
  divides by π·sin²θ.
- **Every gaussian blends in linear light** (`1155dc6`); a cloud says whether
  it was captured in sRGB, and sRGB is applied only at the display.
- **Emission per gaussian** (`48cc5e3`), stored as RGB9E5 in `.athc` v2.
- **OpenColorIO on the GPU** (`2fadf32`): the `colour` module compiles colour
  spaces into Slang kernels; textures decode their input space on the device.
- **The sparrow as a mesh** (`e947962`): raster shading, shadows and material
  passes that match the path tracer; feathers cut by stochastic coverage.
- **Partial opacity is the real coverage** (`125043e`).
- **mesh2splat on the GPU**: materials per `GeomSubset`, the budget shared
  between meshes, bake bounds and rays on the device, `.athc` written
  directly, atomic writes.
- **A skinned cloud refits its ray structure** instead of rebuilding it each
  frame.
- **Review fixes**: `exitThrough` precedence, cofactor normals,
  `metersPerUnit` in convert and decimate, `.athc` v1 without blocks.
- **Gaussian stats in `athenea view`**: what is drawn this frame, in a panel.
- **Blender**: the generic plugin path, and Blender's native splats arrive as
  splats.
- **The exact skinning Jacobian** (`eb3822b`): a skinned gaussian deforms by
  the whole derivative of its blend, with weight gradients from mesh2splat.
- **The Measure effect** (`83b7ff0`): an AOFX bundle that measures and compares
  images on the GPU; `athenea compare` runs on it with identical output.
- **Out of GPU memory is an error, not an abort** (`0397b8c`): a slang-rhi
  patch reports failed command buffers; allocations are admitted against a
  budget (`ATHENEA_GPU_BUDGET`, else Metal's working set, and never past the
  machine's free memory minus 1.5 GiB); the engine drops splat shadows and
  LOD levels and retries; the viewer stays open; the CLI exits with code 3.
- **`.athc` readers refuse flag bits they do not know** (`2b17427`).

## 0.1.0 — 2026-10-03

The engine that was lucabRTrender, under its own name, with the day's first
fixes. 293 tests, all passing on Metal (Apple M5 Pro); two skip on purpose:
openFXplayer's installed bundles are AOFX ABI 25 and this host speaks 26, and
one ray generation case that needs a pipeline this device route does not use.

- **Athenea** (`e8ef1eb`): lucabRTrender's `engine`, `dev`, `ios` and `sparrow`
  brought together and renamed: `lrt` → `athenea`, `hdLrt` → `hdAthenea`,
  `Lrt*` schemas → `Athenea*`, `lrt:*` → `athenea:*`, `LRT_*` → `ATHENEA_*`,
  `.lrtc` → `.athc`. `athenea compare` measures images on the GPU.
- **A bake gives no more light than any path saw** (`3ed0aa2`): the bands of a
  dark, glossy surface no longer blow up (the pawn's glass head at degree 2
  went from 1094 to 1.67, at degree 3 from infinity to 1.55). The written cloud
  carries `metersPerUnit`; `athenea` registers its own USD plugins.
- **A converted glass bends** (`84a450c`): mesh2splat writes the cloud's index;
  the lighting schema is applied.
- **A material is read in its own words** (`ebb684a`): gltf_pbr, OpenPBR,
  standard_surface and UsdPreviewSurface at their own defaults; a packed map's
  missing channel; a preview opacity as a thin wall.
- **A normal map in the frame its UVs give** (`b5bb5bd`).
- **A shading normal per gaussian** (`2bd3390`), skinned, through LOD,
  decimate and `.athc` v2.
- **aofx** (`c954b10`): an effect runner is given this engine's capabilities
  (three crashes in the Invert bundle).
- **Glass** (`b1b33fa`): a ray inside a glass meets its far face (the mesh's
  path tracer culled it); a glass cloud's far face keeps its Fresnel and tints
  again; the room through rough glass is sharper than its reflection. The
  pawn, transferred, against the mesh: relMSE 0.0498 → 0.0057.
- **`athenea migrate`** (`6ecae0d`): lucabRTrender's files read again.
- **For Blender** (`dc9cf6e`): shaders found beside the loaded plugin
  (`moduleDir`), and the material compiler's own MaterialX libraries.
- **Versions** (this release): `athenea --version`, `athenea info` and this
  file.
