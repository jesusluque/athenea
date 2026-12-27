English · [Español](development.es.md)

# Working on athenea

This document is for the person who changes the engine: how it is shaped, what
rules it holds to and what each one is there to prevent, how to work in the
tree, how to add the things that are added often, how a gaussian is baked, and
how any of it is checked.

| Document | Answers |
|---|---|
| [`README.md`](../README.md) | why the engine exists, and one invocation of each thing |
| [`operations.md`](operations.md) | how it is run, and how a scene is authored for it |
| **this one** | how it is made, and how it is changed |
| [`decisions.md`](decisions.md) | why it is so, against what, and what was measured |

This document links freely into the source and into the decisions record. It
cites a decision by the title of its section, never by a line number, and it
cites a specification that already lives in a header rather than copying it.
The rules themselves are in [`CLAUDE.md`](../CLAUDE.md), which is the
enforceable copy; §2 here says what each one is for. Keep this file up to
date: a module, a rule, a way of adding something or a step of the bake that
changes, changes this file and its Spanish translation in the same commit.

## 1. The shape of the engine

### 1.1 The modules, and the header that specifies each

`modules/<name>` is a static library `athenea::<name>`. They are listed in
`modules/CMakeLists.txt` in dependency order, and each links only the ones
above it. `CLAUDE.md` has the table of what each holds; what follows is the
other half of it — for each module, the header whose comment is that
subsystem's actual specification. When one of them disagrees with this
document, the header is right.

| # | Module | Read this first |
|---|---|---|
| 1 | core | `core/Result.h` (the error convention), `core/Platform.h` (the whole OS surface), `core/Hash.h` |
| 2 | ui | `ui/Controls.h` (what a panel is), `ui/ViewerPanels.h` (the viewer's panels), `ui/GaussianPanel.h` and `ui/GaussianReport.h` (the Gaussians panel, and the record the engine fills for it) — described once, drawn by `athenea view` and the iOS app |
| 3 | sched | `sched/FrameClock.h` — genlock, PTP and ST 2059-1 alignment |
| 4 | image | `image/Image.h` — the host-side image the AOFX host passes about |
| 5 | io | `io/Sog.h`, `io/Exr.h`, `io/Vdb.h` — one per format, each with its own layout; `io/SplatWriters.h` for the standard files `athenea flatten` writes |
| 6 | gpu | `gpu/Device.h` (backends, the shader directory, the cache), `gpu/ComputeKernel.h` (binding by name), `gpu/AsyncReadback.h` (numbers from a frame without waiting for it) |
| 7 | gpu_host | `gpu_host/Context.h` — one device, two runtimes on it, one thread that talks to it |
| 8 | colour | `colour/ColourCompiler.h` (OpenColorIO as a compiler of Slang functions and LUTs), `colour/ColourNames.h` (what a colour space's name means) |
| 9 | scene | `scene/GpuClouds.h` — the cloud layout every renderer reads; `scene/SplatInfluences.h` — a rig's influences, packed on the device |
| 10 | render | `render/TileRasterizer.h` and `shaders/athenea/splat/frame.slang` (the pipeline), `render/GaussianRayTracer.h`, `render/Flatten.h` (a TX cloud as standard harmonics), `render/SplatVolume.h` (a medium of gaussians, §6.14) |
| 11 | geom | `geom/Skinner.h`, `geom/Subdivision.h` |
| 12 | material | `material/MaterialCompiler.h` — MaterialX into Slang |
| 13 | light | `light/LightTable.h` — a light on the device; the mesh lights' region at the front of its light words, laid out in `shaders/athenea/light/mesh_lights.slang`; `light/LtcTable.h` — the LTC table, fitted on the device (`ltc_fit.slang`), and `ltc.slang`, a polygon's form factor and LTC integral |
| 14 | world | `world/GpuScene.h` — the scene as every technique reads it; `world/VolumeSplats.h` — volumetric gaussians and the grids they come from and go back to (§6.13) |
| 15 | technique | `technique/PathTracer.h`, `technique/SplatVisibility.h`, `technique/Environment.h`, `technique/DisplayTransform.h`, `technique/MaterialPrograms.h`, `technique/MeshLights.h` (emitting meshes as lights: a rebuild that clusters them, a refit a frame, and their rectangles and per-cell cuts as textures the relit splats read, `render::SplatLights::meshRects`), `technique/VolumeSplatShading.h` (what a medium's gaussians send to the camera, §6.14) |
| 16 | lod | `lod/Athc.h` — **the only specification of the `.athc` format**, as a page map; `lod/Athz.h` — the same for `.athz` (pages a GPU decodes: layers, rANS, the page table), with `shaders/athenea/lod/athz_common.slang` for the coding itself; `shaders/athenea/lod/lod_decimate.slang` for what a decimation keeps, `lod_attributes.slang` for what it carries (`usd::decimateStage` is the whole of it); `lod/Lod.h`'s `SolidLayer` and `common/packing.slang`'s `packSolidBlob`/`packAnchor` for the SSF solid layer; `lod/SolidField.h` and `lod/ssf_field.slang` for its field and the Morton-cell neighbour grid; `lod/Solidify.h` and `lod/ssf_solidify.slang` for solidifying a cloud, `lod/ssf_splat.slang` for drawing the layer as gaussians (Mode A) |
| 17 | usd | `usd/MeshStage.h` (reading a stage without Hydra), `src/Engine.h` (the frame), `usd/Migrate.h` (what lucabRTrender's names became, and `athenea migrate`), `usd/ShadowCatcher.h` (where a shadow catcher stands: the ground found, the patch on it -- a light catcher's too), `usd/LightGroups.h` (a car's lamps: the stage's groups and states, their weights a frame, and `athenea lights merge`) |
| 18 | mcp | `mcp/Server.h` — the JSON-RPC transport and what a tool is |
| 19 | aofx | `aofx/Features.h`, `aofx/Version.h` — the ABI, copied verbatim from its own repository |
| 20 | view | `view/Viewer.h` — the window's options |
| 13 | light | `light/LightTable.h` — a light on the device |
| 14 | world | `world/GpuScene.h` — the scene as every technique reads it |
| 15 | technique | `technique/PathTracer.h`, `technique/SplatVisibility.h`, `technique/Environment.h`, `technique/DisplayTransform.h`, `technique/MaterialPrograms.h` |
| 16 | lod | `lod/Athc.h` — **the only specification of the `.athc` format**, as a page map; `lod/ChunkSource.h` (where a streamed cloud's chunks come from, and which thread may do what), `lod/SplatStream.h` (live streams: pages pushed in epochs); `shaders/athenea/lod/lod_decimate.slang` for what a decimation keeps, `lod_attributes.slang` for what it carries (`usd::decimateStage` is the whole of it) |
| 17 | video | `video/Planes.h` (a cloud as video planes, and the kernels' host side: `shaders/athenea/scene/video_planes_*.slang`), `video/Athv.h` — **the only specification of the `.athv` format**, `video/Codec.h` (the hardware codec as input and output, and where each platform stands), `video/VideoStream.h` (a video played into a live stream through `lod/DevicePages.h`) |
| 18 | bridge | `bridge/Frames.h` — **the only specification of the frame ring** another process reads (render_subscribe), and which thread does what; `bridge/CameraQueue.h` (cameras with their instants, what is refused), `bridge/ClientPages.h` (live pages another process's device wrote); `gpu/SharedFence.h` for the fences the two processes share |
| 19 | usd | `usd/MeshStage.h` (reading a stage without Hydra), `src/Engine.h` (the frame), `usd/Migrate.h` (what lucabRTrender's names became, and `athenea migrate`), `usd/ShadowCatcher.h` (where a shadow catcher stands: the ground found, the patch on it -- a light catcher's too), `usd/LightGroups.h` (a car's lamps: the stage's groups and states, their weights a frame, and `athenea lights merge`) |
| 20 | mcp | `mcp/Server.h` — the JSON-RPC transport and what a tool is; `src/FrameLoop.h` (the session's frame thread: every tool that reaches the device, and a subscription's frames) |
| 21 | aofx | `aofx/Features.h`, `aofx/Version.h` — the ABI, copied verbatim from its own repository |
| 22 | view | `view/Viewer.h` — the window's options |

One thing that looks like a violation and is not: `render` (10) links
`aofx::aofx` (21). That target is headers only, an `INTERFACE` library, and
what `render` takes from it is `Mat4` and `Vec3`. The ordering rule is about
compiled libraries.

### 1.2 One GPU, one thread

Hydra's `Sync` runs on whatever thread the host gives it, and may run several
at once. It never touches the device: it takes the lock and hands the engine
CPU-side records. The render pass thread then commits them — uploads, opens
`.athc` files, builds acceleration structures — and draws. So the device has
exactly one caller, and everything about ordering follows from that.

`gpu_host::Context` is where the other runtime fits: gpe adopts the device
slang-rhi opened, so one `MTLDevice`, one CUDA context or one `VkDevice`
and queue serves both and buffers are shared without copies. gpe has one
backend per build (Metal, CUDA or Vulkan); a render device it has no backend
for leaves the context without gpe, and aofx with it. The crossing itself -- adopting, a
slang-rhi view of a gpe buffer, a gpe handle on a slang-rhi buffer -- is
three free functions in `gpu_host/Views.h`, on the bare device and pool; the
context's methods call them, and so does a program that has a GPU thread and
a pool of its own and wants only the crossing.

The same rule holds inside the engine wherever threads meet: **one thread
calls the device, the frame thread**. A `lod::StreamingPool` is the model.
Its frame thread is the one that opened it (`core/FrameThread.h`), and every
call that records a command asks first and refuses any other thread with an
error, in every build. Its loader threads read and decompress, and copy into
a staging buffer the frame thread mapped once at open; they never reach the
device. Producers -- a network receiver, another process, a file played --
only push `lod::PageUpdate`s onto a `lod::PageQueue`. A new function that
belongs to one of these says which in its comment (frame thread, loader
threads, any thread), and a test calls it from the wrong one.

**Across processes the order is the devices'.** What another process writes
for the engine, or reads from it, is ordered by a fence the two share
(`gpu::SharedFence`): the device that reads waits on it, the device that
wrote raises it, and no host waits for either. On Metal that is an
`MTLSharedEvent` carried as a Mach port (`platform::HandleServer`); an event
slang-rhi did not make is tied to one it did by an event chain, so nothing
depends on the order command buffers start in. In the MCP server the frame
thread is the session's (`mcp/src/FrameLoop.h`): every tool that touches the
stage or the device runs there between frames, and only the tools that queue
(`stream_commit`, `camera_set`) answer from the server's thread.

### 1.3 A frame, rasterised

1. `Engine::render` takes the projection, the settings and the AOV request.
   Before the light table is set, `technique::MeshLights::plan` decides
   whether the emitting meshes are clustered again (a rebuild, which waits
   for the counts it sizes the region by) and the table reserves that region
   in front of its light words; after, `MeshLights::write` rebuilds or
   refits it, the refit recorded with no wait.
2. Meshes: `world::GpuScene` holds the pools and the instance records;
   a visibility route writes `(instance + 1, triangle)` per pixel into the
   visibility buffer. Three routes write the same thing —
   `VisibilityRaster`, `VisibilityTrace`, `VisibilityBvh` — and a test holds
   them to it.
3. `technique::MaterialShading` (or `HeadlightShading`) rebuilds the surface
   from that buffer and shades it. Where the device traces rays it is three
   kernels: `drawLobes` evaluates the material and writes its lobe samples'
   directions, `traceShadows` traces every light and lobe sample's shadow ray
   into a bit, and `shadeMaterials` lights the pixel by those bits. A kernel
   that evaluates a material holds no ray query: on Metal the two together
   wrote rows of garbage. The mesh lights add two kernels in closed form:
   `meshLightCut` takes each tile's cut of their tree, and `meshShadowFilter`
   filters the shadow ratio `traceShadows` measured beside its bits
   (`shaders/athenea/light/mesh_light_cut.slang`). `AovShading` rebuilds the same surface for
   the ids, the normals and the primvars; `CryptoShading` for the matte's id
   plane.
4. Points, where there are any, are rasterised into a layer of their own and
   composited with the meshes by view z (`layers_nearest.slang`).
5. That opaque layer is handed to `render::TileRasterizer` as its `under`,
   and the splats are projected, sorted, tiled and blended over it, in linear
   light like the layer under them. The pipeline's stages are named in
   `shaders/athenea/splat/frame.slang`.
   While a panel asks (`RenderSettings::countSplats`), four small kernels
   count what the projection did -- why each culled splat was culled, which
   the projection leaves in the culled slot's depth key, and each cloud's
   share -- and `gpu::AsyncReadback` copies the counts out with the frame's
   own submit and a fence. A frame that asks for them waits for them, so
   they are that frame's when it returns (on CUDA a fence is the host's own
   value, set at submit, and never says a copy has finished); a frame that
   does not ask waits for nothing on their account.
   A cloud drawn many times (`SplatInstance::instanceRows`, a ParticleField
   under an instancer) is one projection over pairs of an instance and a
   gaussian: `splat_instances.slang` first decides each instance's place and
   how many gaussians it draws (frustum, its size on the screen, the budget,
   two prefix sums) and writes its record, and the projection's thread finds
   its pair in those records. So the projection takes where a cloud stands --
   its object-to-view, object-to-world and shutter rows, the eye in its space
   -- from per-thread values `loadObject` fills, never from `params` directly:
   a reader of them added to `splat_project.slang` reads `gM*`, `gW*`, `gS*`,
   `gEye`, `gEyeWorld`. An instanced cloud's slots are its reserved pairs
   (`render::splatSlotsOf`), which is what every count of slots in a frame
   adds.
6. Domes are painted behind, exposure is applied, and the frame is done.
   `technique::DisplayTransform` is what turns it into something to look at,
   and only a viewer or a preview calls it.
7. Nothing between the passes waits for the device. Each pass submits its
   batch and the next is submitted after it on the one queue, which is all
   the ordering they need; the frame waits once, at the end of
   `StageRenderer::execute`, where a host takes the image. What still waits
   inside a frame is what reads a number back to decide what comes next --
   a splat frame's visible and pair counts, which size its buffers -- and
   `ATHENEA_STAGES`, which waits to time. `ATHENEA_SYNC_TRACE=1` names every
   wait by its line, and `athenea_usd_tests "[sync]"` counts a steady frame's
   waits on every mesh route (`Device::syncs()`): a pass that adds one fails
   there. A structure built in world space -- the ray tracing top level --
   stands while `GpuScene::placementRevision()` does, so a camera that moves
   rebuilds nothing of it.

### 1.3.1 What a rasterised frame of splats can also keep, and be drawn by

Four things ride on the splat rasteriser without changing a frame that asks
for none of them (the `neural` branch; `docs/decisions.md`, 11 Nov, has what
each measured):

- **One surface's gaussians by the nearest** (`RenderSettings::surfaceNearest`, in
  `splat_blend.slang`): over 0, the gaussians that follow one another within
  5 % of a depth are one surface at that pixel; what they cover is the
  blend's, and the colour is theirs weighed by opacity and by how near each
  centre is to the pixel. Only the colour changes -- weights, depth, mattes
  and lifts are the blend's. `neural-scene shoot` and `render` set it for a
  scene made of frames' pixels; nothing else does.
- **The trace** (`RenderSettings::trace`, `shaders/athenea/splat/splat_trace.slang`):
  each pixel's four heaviest gaussians by slot, weight and depth, with what
  the list had no room for and what closed the walk. Kept by the blend's
  traced entry points; `ReferenceRenderer` keeps the exact walk's, which is
  what `[trace]` holds it to.
- **A lift** (`render/SplatLift.h`, `splat_lift.slang`): a mask over a frame
  carried to the gaussians -- through the trace, or while the frame blends
  (`contributionMode` 3) -- and drawn as a matte from another frame's trace.
  `athenea lift` is its command.
- **A neural appearance** (`render/NeuralAppearance.h`, `render/NeuralFit.h`,
  `shaders/athenea/neural/`): a cloud's colours from a latent a gaussian and
  one perceptron, decoded once a gaussian in view after its projection
  (`SplatInstance::neural`), lit or not; fitted on the device by
  `NeuralFit::step`, whose backward pass is written by hand and whose colour
  gradients the blend carries back (`contributionMode` 4); kept beside the
  cloud as a `.athn` (`io/NeuralFile.h`). `athenea neural-fit` fits one and
  `athenea render --neural` draws by it. A decoder once a pixel
  (`RenderSettings::neuralFeatures`, `neural_pixel.slang`) is there to be
  timed and is fitted by nothing.
  A split cloud (`NeuralCloud::split`) has two networks, the first never told
  the view; with `RenderSettings::neuralKeep` the rasteriser keeps that
  first answer a gaussian (`neuralMatt`) and says it again only for the
  chunks of 1024 gaussians the cloud stamped as changed (`NeuralCloud::touch`)
  or when the frame's lights are others. Whoever writes a cloud's latents
  outside a fit calls `touch`.
  A still frame (`RenderSettings::still`) keeps the last frame's geometry --
  what is in view, its order, the tiles' lists -- and runs only the kernels
  that write colours and the blend, for a camera and clouds that have not
  moved; the rasteriser checks the projection and each cloud and otherwise
  draws the frame whole (`FrameStats::still` says which it did).
- **A wall of light as a texture** (`render/NeuralWall.h`,
  `shaders/athenea/neural/neural_wall.slang`): each gaussian's reads of an LED
  wall's picture -- u, v, a mip level and the log of a gain a channel, six
  numbers a read -- added to its colour after the projection
  (`SplatInstance::wall`), whatever the cloud is otherwise drawn by. The wall's
  pictures are pyramids in one buffer (`NeuralWall::pattern`, `picture`);
  `NeuralWall::step` fits the reads through the read's own derivatives, the
  blend carrying the error back as it does for a neural appearance.
  `athenea wall-fit` is its command.
  In place of reads a gaussian may keep a grid: a weight a texel of a coarse
  level of the wall and a gain a channel (`NeuralWall::start`'s `gridLevel`),
  which is the shape of what a matt thing takes. A fitted wall is made finer
  (`NeuralWall::finer`) to show pictures of the wall's real resolution.
  The clouds a fit learns from are one mesh's under one light each and must
  stay gaussian for gaussian: `scene::CloudLoader::keepFaint` keeps the
  records a bake emptied in their place.
- **A neural scene** (`io/NeuralScene.h`, `apps/athenea/src/CmdNeuralScene.cpp`):
  a directory of pieces, each its gaussians and its own neural appearance,
  under a manifest (`scene.json`) that the reader and the writer frame and do
  not compute. To add something a scene holds -- a wall's reads, a light's
  shadow field -- give the piece or the scene a key in `NeuralScene`'s
  structs, read it with a default so that older manifests still load, and
  raise `kVersion` only when an older reader would draw the scene wrong.
  `render/Discovery.h` (`shaders/athenea/neural/scene_discover.slang`) is what
  a look is made of: it stamps the gaussians a frame's contributions say were
  seen, counts them, and hands back a piece with the unseen ones given no
  opacity, which is how the scene as it is known is drawn. `Discovery::fromFrame`
  (`scene_frame.slang`) makes gaussians from a frame's colour and depth, a
  disc a pixel the scene does not already hold, as the records of a 3DGS PLY.
  `Discovery::fromRender` (`scene_render.slang`) is the same look taken by the
  engine's own path tracer, which hands it more than a picture: the planes of
  `technique::PathAux` (`pathGuides` in `PathTracer.cpp`) -- the surface's
  normal, what it is made of, and where it lets the eye through what stands
  behind it. Its records are its own (`Discovery::renderEncoding`, 26 floats)
  and stay on the device. To give a gaussian something more of its surface,
  write it in `pathGuides` into a plane (raise `PathAux::kPlanes`), read it in
  `renderPack`, and give the record a field: one `io::SplatEncoding` names
  where the loader has a use for it, or one after those, which only the file
  keeps. `athenea neural-scene shoot` (`CmdNeuralScene.cpp`) is the loop: a
  pass of the render at a time, and a look whenever a footprint's paths are in.
  A gaussian's width is its level of detail: what a finer look is laid over
  is stamped refined and not gone (`frameSeenThrough`'s `only`, a record of
  its own), each finer gaussian keeps its parent's width in its record, and
  `Discovery::cut` (`discoverCut`) chooses a gaussian or what was laid over
  it by their widths on the screen, with no tree walked and none stored.
  `render/SceneGlass.h` (`scene_glass.slang`) is what solid glass shows from
  a view: what a gaussian is made of is gathered into the cut's cloud beside
  it (`pbr` and `normals` as every cloud keeps them, and `matter`: the tint
  of a crossing and the index), and `see` writes each glass gaussian's colour
  from two rays cast through the tree the gaussian ray tracer builds over
  that cloud (`GaussianRayTracer::treeOf`, `rt/rt_glass.slang`'s walks). A
  kernel that wants a ray through a cloud's gaussians takes the tree from
  there; it does not build one.
  What `neural-scene export` hands on is chosen on the device too:
  `Discovery::recordsOf` (`scene_level.slang`) gathers a piece's records by
  kind -- lens, mirror, the rest -- where a cut draws them, and
  `Discovery::worldWidths` is the projection under which that cut is a level
  of detail in the scene's own units, whatever the eye.
  Which prim a gaussian was made from (`scene_matte.slang`) is the engine's
  Cryptomatte id at its cell's middle pixel, kept beside the piece's records
  and loaded as the cloud's `crypto`: a matte by object is then the
  rasteriser's own Cryptomatte of the scene drawn, summed over the ids asked
  for (`Discovery::matte`). What gathers a cut's gaussians gathers their ids
  (`gatherPrims`); a per-gaussian array added to a found scene goes the same
  way, a file index by index and a gather beside `gatherCut`.
  A change to how a look makes or takes out gaussians is qualified with
  `scripts/examples/neural-scene-qa`: `make_materials_stage.py` (fourteen
  balls of one material each) with `qa.py`, and `make_animated_stage.py` (a
  stage that moves) with `qa_time.py`; `qa_options.py` shoots one walk once
  an option of `shoot`, `qa.py --frame` takes any stage, framed by the
  engine, and `qa_relight.py` writes a file of lamps as UsdLux lights over the
  stage, path traces that and compares the scene drawn with `--lamps` there. Two rows a dB apart are not told apart by it: which frame of a walk
  each gaussian is left from moves the figure that much. They run the engine
  and lay what it prints in a table; both the holes of 14 Nov and the path tracer that did not
  restart were found by looking at the pictures they leave, not by a figure.

A kernel that adds to `shaders/athenea/neural/neural_appearance.slang` adds to
both passes: the forward one and, by hand, the backward one beside it, and
`[neural]`'s central differences are what say the two still agree.

### 1.4 A frame, path traced

The difference begins at step 3: `technique::PathTracer` integrates from the
same visibility buffer, so the two routes shade the same surface built the
same way, and can be compared pixel for pixel. Splats are still composited by
the rasteriser over what the tracer produced. A frame of splats and nothing
else is traced whole by `render::GaussianRayTracer`, whose two routes
(hardware acceleration structures, compute BVH) share
`shaders/athenea/rt/rt_integrate.slang`.

The path tracer's own rays -- a bounce, a shadow ray, a bake's -- go one of
three ways, and its generated kernel carries exactly one: inline ray queries
where the device has them (Metal, Vulkan, D3D12); the scene's compute BVHs
(`world::BvhScene`, traversed by `technique/bvh_rays.slang`) where it has not
and the frame brings them (`MaterialFrame::bvh`), which is what the engine
does on CUDA; and an OptiX pipeline only for a caller that hands a CUDA
device no BVH. `PathSettings::computeBvh` takes the BVH route on a device
with inline rays too, which is how the two are checked against each other.

### 1.5 The shader layer

`shaders/athenea/<area>` mirrors the modules: `common`, `algo`, `scene`, `splat`,
`rt`, `points`, `reference`, `lod`, `geom`, `world`, `material`, `light`,
`technique`, `volume`, `usd`, `view`, and `test` for the check kernels.

- **The cross-module contract is `common/packing.slang`**: how a splat's
  opacity, scale, quaternion and DC colour are packed into four words, the
  optional shading normal into one (`packNormal`), the optional emission
  into one (`packRgb9e5`) and the optional layers over the base -- specular,
  coat, sheen -- into three (`packLobes`), and the optional lamps' layers
  into one a group (`packRgb9e5` times `kLightLayerScale`). Anything that
  writes a cloud and anything that reads one goes through it. An optional
  buffer of `GpuSplats` (`pbr`, `normals`, `emission`, `lobes`,
  `lightLayers`) is bound whether or not the cloud has it --
  the shape in its place -- and a flag in the parameters says which.
- **A splat's index is not its record's.** Validation drops what cannot be
  drawn; `GpuSplats::origin` says which record each kept splat came from.
  Anything else a file keeps a gaussian and a kernel reads by splat goes
  through `CloudLoader::keptOnly`, and back through `toRecords` to be written.
- **Every splat is blended in linear light**, linear Rec.709, as meshes,
  points and lights are; sRGB appears only where an image is shown
  (`DisplayTransform`, OpenColorIO). A cloud says which space its colours are
  in (`GpuSplats::linear`, `primvars:athenea:splat:linear`): a capture's are
  the sRGB it was trained in and are made linear a splat at a time, right
  after the harmonics are evaluated (`common/color.slang`, `cloudLight`), in
  every projection -- the rasteriser's, the ray tracer's shade, the
  references'. Nothing after that decodes or encodes a colour: not the
  blend, not relighting, not a grade, not a bake. Anything that copies a
  cloud copies the flag.
- A file declares `module <basename>;` matching its filename. A sibling is
  imported bare (`import frame;`), another area by its dotted path (`import
  athenea.common.packing;`). Anything another module uses is `public`, buffers
  included.
- C++ names a module by its path with slashes: `ComputeKernel::create(library,
  "athenea/technique/crypto_ids", "cryptoIdsPass")`.
- A kernel that evaluates materials must walk its pixels in quad order
  (`atheneaQuadPixel`), because bump takes its screen derivatives from the
  thread's quad. A kernel that walks them in raster order gets flat bump and
  nothing says so.
- A MaterialX node that pushes a lobe (`atheneaPushLobe`) is listed in
  `lobesPushed` (`technique/src/MaterialPrograms.cpp`) with how many it
  pushes: the lobe stacks are as deep as the frame's materials can push, and
  a node the count does not know pushes nothing into it -- its lobes are
  dropped, and nothing says so. A surface whose graph is one node
  (`athenea_preview_bsdf`, five; `athenea_open_pbr_bsdf`, eleven;
  `athenea_standard_surface_bsdf` and `athenea_gltf_pbr_bsdf`, eight each) is
  listed with all it pushes.
- OpenPBR Surface's, Standard Surface's and glTF PBR's one node are each
  written by hand
  from MaterialX's nodegraph, and a MaterialX whose graph has changed leaves
  them as they were. When MaterialX is updated: (1) `python3
  scripts/materialx/make_surface_node_mtlx.py <root>/libraries` writes
  `shaders/athenea/material/mx/athenea_open_pbr_surface.mtlx`,
  `athenea_standard_surface.mtlx` and `athenea_gltf_pbr.mtlx` again -- MaterialX's graph with its BSDF
  and VDF nodes taken out and the one node put in -- and their diff shows a
  node the closures read that has changed; (2) build, so the shaders are
  copied; (3) `athenea_material_tests "[openpbr]"`, `"[standardsurface]"`
  and `"[gltfpbr]"` compile the surface by both routes
  (`MaterialCompilerOptions::openPbr`, `standardSurface`, `gltfPbr`) and
  compare, on the device, the lobe stacks they build over nineteen,
  twenty-six and twenty-five parameter sets, with and without the marks a
  bake asks for (`kAtheneaMarkLobes`). Those tests are what say whether
  `athenea_open_pbr_bsdf.slang`, `athenea_standard_surface_bsdf.slang` and
  `athenea_gltf_pbr_bsdf.slang` still match: a count, a kind, a flag or a value beyond 1e-5 off fails
  them, and the line they print says which set and which of them.
- A surface gets its one node by the same steps: its lobes, weights and
  marks read off a generated module of MaterialX's graph
  (`ATHENEA_SHADER_DUMP`) and written as `athenea_<surface>_bsdf.slang` over
  the steps the nodes share (`athenea_surface_node.slang`: a closure's push,
  a layer's and a colour multiply's effect on one lobe); an entry in
  `make_surface_node_mtlx.py` (the node's inputs, its nodedef) and in
  `kSurfaceNodes` (`material/src/MaterialCompiler.cpp`: the graph it
  replaces, its file, its environment variable, its option); its count in
  `lobesPushed`; and a test case over `compareRoutes`
  (`tests/material/test_material_compiler.cpp`) whose sets reach every lobe
  and combinator of the graph.
- **A kernel of the splat raster stays WGSL.** An atomic is an `Atomic<T>`
  (`.add`, `.max`, `.load`, `.store`), in group memory too, never
  `InterlockedAdd` on a plain value: WGSL has atomics only as a type, and the
  same source gives Metal and CUDA their own. A barrier sits only under
  control flow that is the same for the whole group -- bounds from
  `SV_GroupID` rather than the pixel, a decision from group memory read
  through `workgroupUniformLoad` -- or Tint refuses the kernel.
  `scripts/wgsl-report.py` checks all of them.

## 2. The rules, and what each is there to prevent

The rules are stated in [`CLAUDE.md`](../CLAUDE.md). Here is the failure each
came out of, because a rule whose reason is forgotten is a rule that gets
argued with.

**No CPU arithmetic on scene data.** Not a defect but a design: a CPU path
that exists is a CPU path that gets used, and then two implementations drift
and the slow one becomes the oracle. So `SLANG_RHI_ENABLE_CPU` is off, the
ground truth is a GPU renderer (`render::ReferenceRenderer`), the comparison
is a kernel (`compareImages`), and a test reads back counters, not pixels.
The CPU reads files, parses headers, decompresses and keeps counts.

**Shader parameters are bound by name.** Binding by slot means counting slots,
and counting slots is how openFXplayer's D30 bugs happened: a parameter added
in the middle of a structure moves every one after it, and nothing fails to
compile. `cursor["name"].setBinding(...)` fails loudly instead.

**An `import` names its module whole.** `import athenea.rt.rt_common;`, never
`import rt_common;` from a file beside it. Slang tells the two spellings apart
by name and makes them one module only by the file they were found at; with
its binary modules kept in a folder of their own (`ATHENEA_MODULE_CACHE`) they
are found at different files, the module loads twice, and every name it brings
is an "ambiguous reference" -- 169 of the usd suite's 189 cases the night the
cache was first run under it. The `shader_imports_whole` test fails on a bare
import.

**A struct a shader function only reads is taken `__constref`.** Slang hands a
plain parameter over by copy: the whole struct is copied into a local before
each call, and a kernel that carries a large one -- a lobe stack, a shading
state, a material's inputs, a light's record -- spends its time copying it
(the path tracer: 17.1 s a bounce down to 7.1 s, the same picture). A
function that changes its parameter as a working copy keeps it plain
(`atheneaPushLobe`): Slang does not refuse a write to a `__constref`
parameter, Metal's compiler does, and another backend may write through to
the caller's variable instead.

**A kernel keeps in a thread's memory only what it reads again.** A local
struct is thread memory, and a kernel that shades holds several of the
largest there are (a shading state is a lobe stack and what the path reads
again of a material's inputs, 1.2 KB). It is also what a kernel copies: the
path tracer's bounces went a fifth faster when a lobe went from 224 bytes to
128 on Metal -- a `float3` beside a `float` is a `float4` there, read through
properties (`lobes.slang`'s `Lobe`), since Metal gives a `float3` sixteen bytes
of its own. So a state is written where it is kept, not into a local and
copied, and `scripts/kernel-memory.py` says what each generated kernel keeps
(section 3.2).

**A kernel that shades is held to drawing the same thing twice, and a change
to one is not right until every variant of it does.** On Metal a change that
alters no meaning has made a kernel draw other values: the path tracer's
frames differed from run to run on a stage of OpenPBR materials, a run of
pixels a SIMD group wide here and there, and a line that changed nothing made
it half the frame; a `Found` zeroed where it is declared, and later the copy
chosen between two of them replaced by a write, made the kernel with media
draw garbage while the plain kernel drew the same picture bit for bit. It is
not the size of what a thread keeps: an array of 128 KB in a thread's memory
reads back as written and at 256 KB Metal refuses the pipeline
(`athenea_gpu_tests "[threadmemory]"`), where these kernels keep 15 to 35 KB
(`docs/decisions.md`, "What a thread's memory bears" and "A lobe of 128
bytes"). For the kernel with media the kind of cause is known and the place
is not: it reads a local nobody wrote. With Apple's compiler told to
initialise every local (`ATHENEA_METAL_LOCALS=zero`) that kernel is right at
every optimisation level and from either text, and a fog stage drawn by a
build of another arrangement is the same picture three times where it
differed on 6,200 pixels of 129,600; no single
initialiser in the kernel's own text does that, and fast math, the
optimisation level and Metal's validation each only move it
(`docs/decisions.md`, "The kernel with media reads an undefined local"). So a
local is not zeroed "to be safe" -- an initialiser that mends one arrangement
is not a mend -- and `athenea_usd_tests "[repeat]"` renders with each kernel
that shades -- the paths with and without a medium, the raster, the guides, a
bake -- from two renderers and asks for not a bit apart, beside the tests
that hold each to its closed form.

**What the path tracer's kernel gains is kept out of the one with media
until `[repeat]` passes with it in.** The choice of a light by its reach and
by what was seen of it (`reachOn()`, 4 Dec) draws one picture twice in the
plain kernel, and in the kernel with media two runs of a frame through a fog
parted in thousands of floats; which of the two it is -- what a thread's
memory bears, or something of the counts' own that only that kernel shows --
was not looked for. A constant keeps it out (`!kVolumes`): the kernel with
media is the text it was. Whoever adds to the kernel runs `[repeat]`
before anything else, and guards the same way what it will not bear.

**`ATHENEA_METAL_LOCALS=zero|pattern` tells an undefined local from a real
cause.** It is a developer's discriminator, read where the device is made
(`modules/gpu/src/Device.cpp`) and off unless asked for: on Metal every
kernel is compiled with `-ftrivial-auto-var-init`, its locals zeroes or a
pattern before they are written. A kernel that changes between two loads, or
with an edit of no meaning, and is right and the same twice under `zero`
reads an undefined local; one that still changes has another cause (the
flat Sponza with the glass knight still changes a pixel between loads under
it, cause unknown). It is not a way to run: the materials stage paid 8 % a view for it
and the flat Sponza with glass five minutes of compiling where 50 s. The
shader cache knows nothing of it, so it wants an empty `ATHENEA_SHADER_CACHE`.
And Vulkan and CUDA have no such net: a kernel has to be right without it.

**A stage with media has every kernel compiled with its locals defined.**
From the first volume a stage hands the engine, its `ShaderLibrary` links
every kernel with `-ftrivial-auto-var-init=zero` on Metal
(`ShaderLibrary::defineLocals`, asked by `Engine::setVolume`), and the
materials' dispatch module is named apart, so the kernels named after it are
made again. A kernel so linked is composed with a module of one export
(`athenea_locals_defined`) and is another program to the shader cache than
the one linked without. That is the switch above, kept to the stages whose
frames need it: the kernel with media alone compiled so
(`loadSource`'s `definedLocals`) still parted between two loads, and so did
it with the materials' kernels beside it; `[repeat]`'s frame through a fog
is bit for bit with every kernel of the stage so compiled
(`docs/decisions.md`, "A stage with media has every kernel compiled with its
locals defined", which has what it costs). A stage with no media compiles
what it did. A kernel its owner made before the first volume came stays as
it was linked.

**A test that measures time leaves the background.** A test started by a
job that runs in the background (`taskpolicy -b`, as the GPU queue's jobs
are) has its timers held back by tens of milliseconds, and one that asks a
wake within a millisecond fails for that alone. `platform::leaveBackground()`
returns the process to the foreground band where it was put in the
background, and does nothing elsewhere; the frame clock's tests call it
first.

**`Result<T>` and `ATHENEA_TRY`, no exceptions.** A renderer that throws through a
command buffer leaves the device in a state nobody can describe. Where a
dependency throws — OpenUSD does — the exception is caught at that module's
boundary and turned into an `Error`.

**The operating system lives in `core/Platform`.** Every OS call the engine
makes outside its dependencies is behind one header, so the Windows port has
one file to start from rather than a search. The one other place a framework is called
is the hardware video codec (`modules/video/src/VideoToolbox.mm` on Apple,
`modules/video/src/Nvenc.cpp` and `Nvdec.cpp` elsewhere, the CUDA driver's
entry points they share in `Cuda.h`): the encoder and the decoder are
fixed-function input and output, like a file read, and the decoded picture is
handed to the device as a texture where the decoder left it (on CUDA copied
on the device into one: a CUDA array cannot alias linear memory); nothing
there computes on a value. NVENC, NVDEC and the CUDA driver are not linked: they
are opened at run time through `platform::SharedLibrary` (the way to reach any
driver library the engine does not link), with the API's types from the
vendored MIT headers in `third_party/nv-codec-headers`. A file a command writes for
another step to read is written through `platform::writeAtomically`: under a
partial name beside it, renamed when complete, so a failure leaves no half
file under the name asked for.

**aofx changes only additively.** openFXplayer's bundles must keep loading, so
the SDK headers are copied verbatim from their own repository and frozen by
`aofx_sdk_manifest`, which hashes every header and fails on any edit,
addition or removal. A parameter is added by appending a `ParamDesc`, never by
changing one.

**One Slang, one slang-rhi, one TBB.** Two TBBs in a process is two thread
pools fighting over the same cores, and it is invisible until something is
mysteriously slow. `athenea info` counts them and the `single_tbb` test asserts
the count.

**`docs/decisions.md` is updated with the change.** The record is what makes a
decision arguable a year later: what was decided, against what, what it was
measured at, what is not done.

## 3. Working in the tree

### 3.1 Build and test

```sh
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug                     # every test, one at a time
ctest --test-dir build/macos-arm64-debug -R lod      # the ones whose name matches
build/macos-arm64-debug/bin/athenea_lod_tests "chunks*"  # one case, or a [tag]
cmake --build build/macos-arm64-debug --target athenea_render_tests
```

The prerequisites, their versions and prefixes, and the four presets are in
the README's *Building*. Tests run one at a time because they share one GPU:
every test preset sets `jobs: 1`, and running two suites at once is how a
timing becomes meaningless.

**The TX gate.** A change to shading or to the conversion runs the gate
before anything else: `ctest -L tx_gate` (and `tx_conversions_render_like_the_mesh`,
whose glass ball is held to the first transfer too). It converts the pawn of
the OpenChessSet under its workshop sky (`ATHENEA_BENCH_DIR`) and the
Corvette (`ATHENEA_ASSETS_DIR`, labelled `slow`) with `--transfer` and with
the first transfer, through `--validate`, and fails where a material comes
out more than 5% worse in TX (`tests/regress/tx_against_first.cmake`); its
GT|mesh|cloud pictures stay under `build/<preset>/tests/tx_gate`. A machine
without those assets skips it.

**The material gate.** `bench/matx` measures TX material by material on
MaterialX's shader ball: every MaterialX example of the OpenPbr,
StandardSurface and DisneyPrincipled families (phase 1) and the OpenPBR
examples of proposal 086 (phase 2, fetched at a pinned commit), each bound
to the whole ball on a grey ground, converted with `--transfer` and
measured through `--validate` under the autoshop sky and goegap. The
generated stages, the converted ball and the downloads are not in git;
the scripts rebuild them on the CPU:

```sh
cd bench/matx
python3 build_ball.py && bash fetch_phase2.sh && python3 build_stages.py   # CPU
MATX_BIN=../../build/<preset>/bin/athenea python3 run_matx.py --phase 1     # GPU, resumable
python3 report_matx.py                                                      # tables, contact sheets
python3 compare_matx.py                                                     # against baseline.csv
```

`ctest -L matx` runs six of them, one a lobe class, under both skies
(about ten minutes) and fails where TX's relMSE is more than 5% worse than
`baseline.csv` or a channel's mean ratio moved by more than 0.05.
`matx_sampled` (same label) converts the five whose base colour only the
material can say -- brick, brass, wood, marble, onyx, copper -- and holds their
colour against the path traced mesh (`check_sampled.py`). A metal among
them is held by its hue only, while its level waits on TX's light under a
compact sun: each channel over green within 5% of the GT's in two fixed
windows of the ball (the body's sky-facing side, the hollow's core; the
means are the Measure effect's), and the mean's 1.25 rule where every
channel is at least 0.70 of the GT's -- below that it is listed as pending
TX's level and does not fail. A window is pending in the same way where its
own level is under 0.90 of the GT's (the hue moves with the level there) and
holds otherwise. `METAL_LEVEL_WAITS_ON_TX`
returns metals to the full rule once TX's fix lands.
`compare_matx.py --write-baseline` rewrites the baseline from a sweep (with
`--gate`, the gate's six materials alone); it
changes in the commit whose effect it records. `MATX_MX_RESOURCES`,
`MATX_AUTOSHOP`, `MATX_WORK` and `MATX_OUT` say where the inputs are and
where the outputs go (`matx_common.py`). The path traced GT is cached a
material and a sky, keyed by the stage, the frame, the paths and the path
tracer's shaders, so every run measures against the same GT; `GT_EPOCH` in
`matx_common.py` is bumped by the commit that changes the path tracer's C++.

### 3.2 A shader-only change

Shaders are compiled at run time, not embedded, so a change to an existing
`.slang` file needs the copy step that any build performs and no C++ rebuild
at all. A **new** shader file needs a CMake re-configure, because the glob
that copies them is `CONFIGURE_DEPENDS`.

One file is not copied as it is: `nanovdb/PNanoVDB.h`, which the volume
shaders include, comes from the USD prefix through
`cmake/PatchPNanoVDB.cmake`, which reads its table of grid type constants
through a function indexed by literals only. Indexed dynamically, Slang
leaves that table as an array on a Metal thread's stack, and kernels that
kept several drew wrong values. A `slangc` check against the prefix's own
header therefore does not compile what the engine compiles; point `-I` at
`build/<preset>/shaders` for that.

To check that a shader compiles without building anything:

```sh
~/tools/slang/bin/slangc shaders/athenea/<dir>/<file>.slang -I shaders \
    -target metal -entry <entry> -stage compute -o /dev/null
```

For WGSL, what a browser compiles, `-target wgsl` does the same for one
kernel, and `scripts/wgsl-report.py --markdown` for every kernel of the splat
raster and the Measure effect at once: whether each compiles, its storage
buffers and workgroup bytes against the web's limits, and Naga's and Tint's
verdicts (Tint through Dawn's null backend, `scripts/wgsl-tint.cpp`). All on
the CPU. Naga alone is not a check: it took a barrier under a branch on group
memory that Tint refuses.

**The web viewer** (`docs/operations.md` 3.6) is `web/` -- the page, the
engine and its modules in JavaScript -- and the kernels it dispatches:
`shaders/athenea/web/` for those whose native counterparts are over the web's
limits (decode, the SPZ records, project, blend, present, the LOD's reorder
and list), and the engine's own for the rest (prefix, compact, the chunked
radix sort, gather, emit, ranges, bounds, the LOD's build and cut), compiled
by `scripts/web-kernels.py`. A module is `web/lib/modules/<id>.js`: its
manifest (081's fields: tier, requires, arenas, hooks, flags, ui) and its
hooks (`load`, `prepare`, `set`, `after`, `stats`, `dispose`); a new one is
added to `MODULES` in `lib/engine.js` and its kernels to the script's list.
`lib/engine.js` repeats the order of `TileRasterizer::render`,
`RadixSort::sort` (the chunked route), `PrefixSum::apply` and `LodBuilder::build`
until W-host is the engine's C++ in wasm: a change to a dispatch there, or to
a kernel the web uses (its bindings' names, its uniform), is a change there
too, and `node check.mjs` on a rebuilt directory says whether they still
agree. It runs on the CPU over a WebGPU stand-in that validates what a
browser validates and computes nothing.

Generated shaders — the materials, the shading and path-tracing kernels — are
written out by `ATHENEA_SHADER_DUMP=<dir>`, and compile with `slangc -I shaders -I
<dir>`, which is how a kernel's compile time is measured outside the process.
`scripts/kernel-memory.py <dir>` reads from the same dump what each kernel
keeps in a thread's memory, with no device: slangc to Metal, Apple's front end
to LLVM IR (`xcrun metal -S -emit-llvm`), and every local that stays memory
added up -- the entry's own, the deepest chain of calls, and every function
it reaches (`-v` lists the largest and what they hold).

### 3.3 Looking inside a run

| Variable | What it does |
|---|---|
| `ATHENEA_SHADER_DUMP` | write every generated Slang module to this directory |
| `ATHENEA_MTLX_DUMP` | write the MaterialX document handed to the generator, one per material |
| `ATHENEA_OPENPBR_GRAPH` | set to anything: OpenPBR Surface is compiled from MaterialX's own graph of BSDF nodes instead of the engine's one node (`athenea_open_pbr_bsdf`), to compare the two routes in one build (pictures and timings; `athenea_material_tests "[openpbr]"` compares their lobe stacks without it, through `MaterialCompilerOptions::openPbr`, which it sets where the caller leaves the choice to the environment) |
| `ATHENEA_STANDARD_SURFACE_GRAPH` | the same for Autodesk Standard Surface: MaterialX's graph instead of the engine's one node (`athenea_standard_surface_bsdf`); `athenea_material_tests "[standardsurface]"` compares the two without it, through `MaterialCompilerOptions::standardSurface` |
| `ATHENEA_GLTF_PBR_GRAPH` | the same for glTF PBR: MaterialX's graph instead of the engine's one node (`athenea_gltf_pbr_bsdf`); `athenea_material_tests "[gltfpbr]"` compares the two without it, through `MaterialCompilerOptions::gltfPbr` |
| `ATHENEA_SHADOW_DEBUG` | log the cloud shadow maps: casters, lights, texels, mean transmittance |
| `ATHENEA_VISIBILITY_DEBUG` | log the per-part visibility factors |
| `ATHENEA_CUDA_LDG` | `=1` leaves CUDA's read-only cache path in place, reproducing a defect the prelude otherwise works around |
| `ATHENEA_OPTIX_INCLUDE` | the OptiX headers handed to nvrtc, overriding the build-time path |
| `ATHENEA_TEST_DUMP` | a directory for the images tests dump; without it they dump nothing |
| `ATHENEA_VIEW_SWITCH_AT` | `=N`: the viewer flips its technique at frame N, as a click would, for reproducible `--frames` runs |
| `ATHENEA_VIEW_ORBIT` | `=R`: the viewer's free camera turns R radians about its target every frame, as a drag would, to time a moving camera with `--frames` |
| `ATHENEA_STAGES` | `=1`: a line a rasterised frame of splats saying where it went -- commit, per-part visibility, project, counts, depth sort, emit, tile sort, blend -- and, with meshes, a line for the mesh layer -- its preparation and the cloud shadow map in it, visibility, lobe directions, shadow rays, shading, the domes read prefiltered --; each stage waited for, so the frame is slower for it |
| `ATHENEA_SYNC_TRACE` | `=1`: a line each time the host waits for the device -- a batch submitted and waited for, a buffer read back, a buffer made from data where that copy waits (CUDA, over 16 MiB) -- with the file and line that asked; a steady frame of meshes waits once |
| `ATHENEA_PORTABLE_SORT` | `=1`: every radix sort takes the chunked passes, as before the tiled route existed; to set a backend's tiled route aside |
| `ATHENEA_ORACLE_*` | the Storm side-by-side oracle's inputs; seven of them, documented where the test reads them |
| `HDX_MSAA_SAMPLE_COUNT` | must be `1` for the Storm oracle; ctest sets it, and the test fails with an explanation if it is not |

`ATHENEA_BACKEND` runs the whole suite on one backend: `cuda`, `vulkan`, `metal`,
`d3d12`. Without it a test's device is the platform's drawing order, which on
Windows starts with Vulkan; a device that gpe or the NVIDIA codecs will share
is asked for with `gpu::DevicePurpose::Shared` (CUDA first there), as
`gpu_host::Context` and the video commands do.

### 3.4 A release

A version is the `project()` line and a `CHANGELOG.md` entry, tagged `vX.Y.Z`
on `main` (the changelog's own rules). Its files are built from the tagged
commit on each system, from a release preset's build tree:

| Step | macOS | Linux | Windows |
|---|---|---|---|
| archive | `scripts/package.sh <build> <out>` (`.zip`) | `scripts/package.sh <build> <out>` (`.tar.gz`, needs `patchelf`) | `scripts\package.ps1 <build> <out>` (`.zip`); the per-user package is `cpack` over the install (3.6) |
| installer | `scripts/installer-macos.sh <folder>` (`.pkg`) | `scripts/installer-linux.sh <folder>` (`.deb`) | `scripts\installer-windows.ps1 <folder>` (`.exe`, Inno Setup 6) |
| Blender add-on | `scripts/package-blender-addon.sh` from `macos-arm64-blender` | `scripts/package-blender-addon.sh` from `linux-x86_64-blender` (`BLENDER_LIB`) | `scripts\package-blender-addon.ps1` from `windows-x64-blender` (`BLENDER_DIR`) |

`ATHENEA_CUDA_RUNTIME` names the CUDA runtime the archive carries. On Linux it
is a folder with `lib/` (`libnvrtc.so` among its libraries, the name
slang-rhi asks for) and `include/`; the package carries both and the engine
points `CUDA_PATH` at it, as on Windows, and without it the libraries come
from the build's toolkit with no headers. On Windows it is a folder with
`bin\` and `include\`, such as NVIDIA's redistributable
archives of NVRTC, nvJitLink and cudart unpacked together; without it the
runtime DLLs come from the toolkit the build used, with no headers, and a
machine without a toolkit cannot open CUDA. `ATHENEA_DXC` names a folder with
DXC's `dxcompiler.dll` and `dxil.dll`, which D3D12 compiles kernels with, and
the licences of that DXC release (`LICENSE-MS.txt`, which lets `dxil.dll` be
distributed, `LICENSE-LLVM.txt`, `LICENCE-MIT.txt`); the archive carries them
from there, and stops if one is missing. `package.*` copies the libraries from the prefixes the build found
(`CMakeCache.txt`) and makes their paths relative to each program: `rpath`
`@executable_path/../lib` on macOS (then signs ad hoc), `$ORIGIN/../lib` on
Linux, every DLL beside the programs on Windows. The release is published
with `gh release create vX.Y.Z` and the nine files.

### 3.5 Another machine

`scripts/remote-test.sh user@host [preset] [branch]` pushes the branch,
builds and runs the suite there, and brings `LastTest.log` back into
`build/remote/<preset>/`. The host is the first argument or `ATHENEA_REMOTE`,
and the checkout there is `ATHENEA_REMOTE_DIR` (default `~/athenea`). It parses the skip messages out of the log, because
a skip is not a pass.

### 3.6 The install

`cmake --install` lays the prefix out as the build tree is laid out --
`bin/`, `plugin/usd/`, `aofx/`, with the shaders in `share/athenea/shaders`
where the tree has `shaders/` -- so every path the code looks along is
relative to the image that looks and holds for both (operations.md §1.1 has
the table). The rules sit beside what they install: the programs in
`apps/*/CMakeLists.txt`, hdAthenea and the schemas in `modules/usd`, the
bundles in `AofxBundle.cmake`, the shaders, `genlock-cli` and the licence
files at the top. A file a binary reads at run time therefore needs three
things in the same commit: an install rule, a lookup from
`platform::executableDir()` or `platform::moduleDir()` that finds it in both
layouts (`gpu::findShaderDirectory` asks `shaders` and then
`share/athenea/shaders` at each level; the commands that load bundles ask
`<exe>/../aofx` before the build tree's), and its line in that table. The toolchain's libraries are
not copied: `INSTALL_RPATH` starts at `<prefix>/lib`, then `SLANG_ROOT` (Slang
is loaded at run time, so nothing links it), then what
`CMAKE_INSTALL_RPATH_USE_LINK_PATH` adds -- the USD, OIDN and OpenColorIO
directories the binary was linked against. A program's `BUILD_RPATH` starts
with the same `<prefix>/lib` entry, because on macOS the install rewrites only
the entries that differ and appends the new ones last.

Every rule after the dependencies is the `athenea` component
(`CMAKE_INSTALL_DEFAULT_COMPONENT_NAME`, set before the first one), because
the FetchContent dependencies bring rules of their own (expat's headers and
CMake configs) that a package must not hold; `cmake/Package.cmake` packs that
component alone (`CPACK_COMPONENTS_ALL`, one ZIP). On Windows it adds what the
programs load: `cmake/InstallRuntime.cmake`, an install script, copies the
toolchain's DLLs, OpenUSD's `lib/usd`, `plugin/usd` and MaterialX's
`libraries`, CUDA's NVRTC and nvJitLink and the licence files of each, and
`InstallRequiredSystemLibraries` the MSVC runtime after them; the script then
runs `file(GET_RUNTIME_DEPENDENCIES)` (dumpbin) over the installed programs,
hdAthenea and the bundles and fails the install on a DLL that resolves
neither in `bin/` nor under the Windows folder. A DLL loaded by name at run
time, which no import table shows (Slang's compiler, NVRTC, OIDN's devices),
is copied by its folder or its pattern, never found by the check: a new one
needs its line in that script. `packaging/windows/` holds what the package
carries at its root -- `install.ps1`, `uninstall.ps1`, `INSTALL.md` -- and
`ATHENEA_PACKAGE_BLENDER_ADDON` names the add-on's zip
(`scripts/package-blender-addon.ps1`, from a `windows-x64-blender` build) to
carry in `blender/`. The two installers stay apart on purpose: `install.ps1`
writes only the user's environment (`HKCU\Environment`) and records what it
wrote in `<prefix>\install.json`, which `uninstall.ps1` undoes; the Inno
Setup one (3.4) installs for the machine. A setup program for the per-user
route would be WiX or Inno Setup with `PrivilegesRequired=lowest`, over the
same folder.

## 4. How to add something

### 4.1 A compute kernel

1. Write `shaders/athenea/<area>/<name>.slang`: `module <name>;`, the buffers it
   declares, a `ConstantBuffer<Params>`, and `[shader("compute")]
   [numthreads(...)] void <entry>(uint3 tid: SV_DispatchThreadID)`. The entry
   must not be called `main`; Metal reserves it.
2. `gpu::ComputeKernel::create(library, "athenea/<area>/<name>", "<entry>")`.
3. Dispatch it with **threads**, not groups — the group count comes from the
   reflected `[numthreads]`, so the kernel bounds-checks itself:

```cpp
kernel.dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor cursor) {
    cursor["positions"].setBinding(cloud.positions.rhi());
    cursor["params"]["count"].setData(count);
});
ATHENEA_TRY(batch.submit(true));
```

Every name the shader declares must be bound, whether or not the kernel reads
it this time. That is what the placeholder buffers in the rasteriser are for.

### 4.2 A test

Add sources to an existing `athenea_test(...)` in `tests/CMakeLists.txt`, or a new
one. The helper links Catch2, depends on the shader copy, sets
`ATHENEA_SHADER_DIR`, and registers the cases. One label per binary: `gpu` (the
default), `gpe` (needs gpe's device), `display` (needs a window), so a machine
without one excludes it by label rather than reading its skips as passes.

In the test body:

```cpp
ATHENEA_REQUIRE_GPU(gpu);                        // or SKIP("no GPU device")
gpu::Buffer stats = test::uintBuffer(*gpu->device, 8, "check.stats");
gpu::ComputeKernel check = test::kernel(*gpu, "athenea/test/thing_check");
// dispatch, submit, then read back counters — never pixels
std::array<uint32_t, 8> row = test::reduceStats(*gpu, stats, rows);
```

A test of something that shares the device with gpe or the video codecs
(NVENC, NVDEC) takes `ATHENEA_REQUIRE_SHARED_GPU(gpu)` instead: the device
those programs open (`DevicePurpose::Shared`), CUDA on Windows where the test
device is Vulkan.

`test::dumpPpm` and the EXR dumps write only when `ATHENEA_TEST_DUMP` names a
directory, and nothing is asserted on them: they are for a human to look at.

The first tag is the area (`[render]`, `[usd]`, `[technique]`), and the rest
narrow it (`[crypto]`, `[mis]`, `[chi2]`).

### 4.3 An AOV

Five places, and a name missing from any of them fails silently:

| Where | What to add |
|---|---|
| `modules/usd/src/Engine.h` | a value in `enum class AovKind` |
| `modules/usd/src/Engine.cpp`, `Engine::aovView` | where it lives on the device: buffer, source kind, stride, offset |
| `modules/usd/src/RenderPass.cpp` | the Hydra token (or prefix) to `AovSource`, and what the frame must compute in `AovRequest` |
| `modules/usd/src/RenderDelegate.cpp`, `GetDefaultAovDescriptor` | the format Hydra allocates and its clear value. Missing here, the buffer is never allocated |
| `modules/usd/src/StageRenderer.cpp`, `displaySource` | the name to a `DisplaySource::Kind`, for `athenea view --aov` and the MCP preview |

Two more places carry the list as prose and will go stale quietly: the MCP
tool's help string in `modules/mcp/src/Tools.cpp`, and the comment on
`StageRenderer::displaySource`.

### 4.4 A codeless schema

Two hand-written files, no generated C++:

- `modules/usd/schemas/generatedSchema.usda` — the class, written in
  `usdGenSchema`'s output form. Every property is a `primvars:athenea:*` so it
  inherits down the hierarchy and the delegate reads it as a primvar.
- `modules/usd/schemas/plugInfo.json` — a `Types` entry with
  `schemaKind: "singleApplyAPI"` and `bases: ["UsdAPISchemaBase"]`.

Both are copied beside `hdAthenea` into `<build>/plugin/usd/atheneaSchemas/resources/`,
so one `PXR_PLUGINPATH_NAME` finds the delegate and the schemas together. The
prim adapter that reads the new primvars goes in `modules/usd/src/`.

### 4.5 A module

Add it to `modules/CMakeLists.txt` **in dependency order** and give it
`athenea_add_module(<name> SOURCES ...)`. Its public headers go in
`modules/<name>/include/athenea/<name>/`, its private ones beside its sources.
Write the header comment that will be its specification: this document's §1.1
table is the index of those, and a module without one is a module nobody can
read.

### 4.6 A CLI subcommand

`apps/athenea/src/Cmd<Name>.cpp` with a `void add<Name>(CLI::App&)`, declared in
`Commands.h` and called from `main.cpp`; the file goes into the
`athenea_commands` library (`apps/athenea/CMakeLists.txt`), which the
`athenea` program is `main.cpp` over and `athenea-mcp` links too. Options are registered on the
subcommand and read in its callback; an error is printed to stderr and the
callback throws `CLI::RuntimeError(1)`. Then document it: an option that is
not in [`operations.md`](operations.md) does not exist for whoever runs the
engine.

A command prints through `cli::out` and `cli::err` (`Output.h`), printf's
format, not `std::printf`: in the binary they are stdout and stderr, and run
inside another program they go to that host's sink. `athenea mesh2splat`,
`athenea flatten`, `athenea compare`, `athenea neural-scene`, `athenea
convert` and `athenea aofx` are built into hdAthenea as well when
`ATHENEA_HYDRA_COMMANDS` is on (the default for the Blender build):
`Embedded.cpp` exports `athenea_embedded_abi()` (3), and
`athenea_mesh2splat`, `athenea_flatten`, `athenea_compare`,
`athenea_neural_scene`, `athenea_convert` and `athenea_aofx`, each
`(argc, argv, sink, user)`: the command's arguments without `athenea
<command>`, its exit code back (2 when another command is already running,
4 when it was stopped), its lines to `sink(error, text, user)`.
`athenea_request_cancel()` asks the running command to stop from any thread:
a command looks with `cli::cancelRequested()` between its batches (mesh2splat
between the transfer's slices and between levels of detail) and fails with
`ErrorCode::Cancelled`; the flag is cleared when the next command begins. A
long loop in a command that a host runs looks too. That is how a host with
one USD of its own (Blender) converts without loading a second: the stage it
reads and writes is the plugin's USD, which is the host's. hdAthenea then
compiles `StageRenderer`, `Export`, `MeshStage`, `ShadowCatcher` and
`BindingPurposes` beside the delegate's sources, and links `aofx_host` and
CLI11.

### 4.7 An aofx plugin

A bundle under `plugins/<name>` built by the SDK's CMake helper. The effect
declares its inputs and parameters and is handed pictures and numbers — it
never sees USD, a scene or a device API, which is exactly why the same binary
runs in openFXplayer. `athenea mesh2splat` is the largest example in the tree, and
§5 of this document is what it does. `plugins/measure` is the smallest that
replaces engine code: `athenea compare` runs it through the host
(`aofx_host::renderEffect`) instead of calling `render::imageStats`,
`compareHdr` and `compareImages`, so the command and a compositor's QC node
are one implementation. Its kernels are those three's, rewritten for binding
by order -- the same sums in the same order, so the digits printed are the
same -- and `athenea_aofx_tests "[measure]"` holds every number it attaches to
theirs. A port of engine kernels into a bundle is held to the originals that
way: the originals stay, as the tests' reference. `plugins/vdb2splat` is a fit run as
many passes, its working buffers the host's scratch and its thresholds bisected on counts it reads back
(§6.13): an effect may loop, as long as what it reads is counts.

## 5. The test suite

Nineteen binaries, one per area, all under `tests/`.

| Binary | Covers |
|---|---|
| `athenea_core_tests` | the hash Cryptomatte names things by, and its manifest |
| `athenea_gpu_tests` | prefix sum, radix sort, textures, uniforms |
| `athenea_scene_tests` | loading and decoding clouds |
| `athenea_render_tests` | the rasteriser against the reference, points, ray tracing, motion, lens, SPZ, SOG |
| `athenea_geom_tests` | meshes, skinning, curves, subdivision |
| `athenea_material_tests` | the texture store, the lobes, the MaterialX compiler |
| `athenea_technique_tests` | visibility, display, materials, lights, splat shadows and visibility |
| `athenea_lod_tests` | building levels, cut selection, `.athc` and its solid layer (`test_athc_solid.cpp`, checked by `test/ssf_check.slang`), the solid field (`test_ssf_field.cpp`, `test/ssf_field_check.slang`), solidifying (`test_solidify.cpp`, `test/ssf_solidify_check.slang`), `.athz` (`[athz]`: bit-exact round trip, tables, CRC, prefixes, the pool, SPZ export) |
| `athenea_video_tests` | video planes through a mosaic and through the hardware codec (skipped where there is none; the round trip through NVDEC on CUDA), an encoder that reads device memory against its host input (NVENC on CUDA), `.athv` |
| `athenea_volume_tests` | volumes |
| `athenea_usd_tests` | the delegate end to end |
| `athenea_storm_oracle_tests` | Storm as the geometry oracle; its own process and device, and `HDX_MSAA_SAMPLE_COUNT=1` |
| `athenea_mcp_tests` | the JSON-RPC server and its tools; the bridge: handles by token, fences shared, frames read in place, and athenea-mcp started as a second process and fed and read; `[formats]`: a capture, a `.athc` and a `.aths` drawn as the stage or command they are made through |
| `athenea_host_tests` | the plugin through `UsdImagingGLEngine`; **links no `athenea::usd` on purpose** |
| `athenea_view_tests` | the viewer; label `display` |
| `athenea_gpu_host_tests` | gpe adopting slang-rhi's device; label `gpe` |
| `athenea_aofx_tests` | the SDK, the host, the mesh2splat effect, and the Measure effect against render's comparison; label `gpe` |
| `athenea_coverage_tests` | what a converted surface covers against its mesh (`tests/data/coverage`); needs the `mesh2splat_coverage` fixture, which ctest runs first, and skips without it; label `gpe` |
| `athenea_sched_tests` | the frame clock and PTP |

Plus ten tests that are not Catch2: `aofx_sdk_manifest` (the SDK's hashes),
`literal_pieces_fit_msvc` (every raw string piece the kernels are generated
from under MSVC's 16380 characters, `tests/CheckLiteralPieces.cmake`),
`single_tbb` (one TBB in the process), the two `mesh2splat_density_*`
that run the real CLI and assert on the line it prints, the four
`compare_cli_*`, which run `athenea compare` on two fixture renders
(`tests/data/compare`) and hold what it prints to the text it printed before
it ran the Measure effect (`tests/aofx/CheckCompare.cmake`), and
`mesh2splat_coverage`, the real CLI converting the planes
`athenea_coverage_tests` measures (a fixture: `athenea_test(... FIXTURES
<name>)` makes every case of a binary require one). And one Catch2 case
ctest runs on its own, `materialx_root`: `athenea_usd_tests
"[materialx_root]"` with `ATHENEA_MATERIALX_ROOT` set, since the engine reads
the variable once a process. The case is hidden (`[.materialx_root]`), so the
discovery that registers every other case leaves it out. Two more run as a
pair: `volume_ply_bake` (`athenea_usd_tests "[ply]"`, which bakes a stage of
two media into two PLYs through `ATHENEA_VOLUME_PLY`, set from the case with
`platform::setEnv`, into the directory `ATHENEA_TEST_VOLUME_PLY_DIR` names) is
the fixture of `volume_ply_encode`, the real `athenea video-encode --volume
--cells --check` over those two files.

**Why `athenea_host_tests` links nothing.** It drives the plugin the way a host
does, by name. Were it to link `athenea::usd` as well, a template instantiated in
both — the `make_shared` of the render pass — would bind to the executable's
copy, and the pass would stop recognising the plugin's render buffers. The
test exists to catch exactly that.

**The oracle pattern.** A test generates its input with a kernel, checks the
result with a kernel, and reads back a handful of numbers. A check kernel
lives in `shaders/athenea/test/`, takes the buffers it is checking plus a `stats`
buffer, and `InterlockedAdd`s a counter per property it tests — so a failure
says how many pixels were wrong, not merely that something was.

A timing worth keeping goes in `decisions.md` with the hardware and the
preset in its caption, not in a comment.

**Validating a conversion** (`athenea mesh2splat --validate`,
`apps/athenea/src/Mesh2SplatValidate.cpp`). `usd::stageMaterialGroups`
reads the stage's bindings (meshes and their GeomSubsets) on the processor;
the conversion runs once a group with every other mesh in `--hide`, through
the same `runConversion` the command runs once; the frames are
`StageRenderer`'s; the mask, the masking and the side-by-side pictures are
`athenea/usd/m2s_validate.slang`; the numbers are the Measure effect's, over
the mask's box, divided by the mask's sum.

## 6. Baking a gaussian, in full

Three different things are called baking here, and they happen in this order:
the **conversion** of a mesh into gaussians, the **light bake** that fills
those gaussians with the radiance leaving the surface, and the **visibility
bake** that records what a skinned cloud casts on itself. The first two are
`athenea mesh2splat`; the third is `athenea visibility`. What follows is all three,
from the boundary inwards.

### 6.1 The boundary: a host, and an effect that has never heard of USD

The conversion is an AOFX effect. It is handed a picture of triangles, up to
three maps, and a handful of numbers, and it writes gaussian records into the
picture it is given. That is all an AOFX effect can be handed — and it is
exactly why the same binary runs unchanged inside openFXplayer.

So the stage is the host's work, in `apps/athenea/src/CmdMesh2Splat.cpp`: open it,
read its meshes, triangulate them on the device, pack the triangles into a
picture, turn every texture a material names into rows of linear float4, run
the effect once per mesh, and write what comes back as a
`UsdVolParticleField3DGaussianSplat`.

The pictures live in the AOFX host's own image storage, which on a device with
unified memory is the memory a kernel reads. The triangles are written where
the effect will read them and nothing is copied. The records stay on the
device from there to the file: each run's picture is laid out into the
cloud's own buffers by `athenea/usd/mesh2splat_gather` (records, the bake's
rays, the joints), the rays' offset is set from the cloud's box by
`mesh2splat_span`, the bake answers into a device buffer that
`mesh2splat_bake` writes into the records, and the export decodes them where
they are (`usd::DeviceSplatRecords`). What crosses to the processor is counts
and, at the end, the values a USD array holds — which are the processor's
business by definition.

### 6.2 One gaussian's life, in fifteen lines

1. A mesh is triangulated on the device and packed into a picture: six
   `float4` an entry — position with `u`, normal with `v`, three times.
2. Its box is reduced on the device, and the cell size follows from it.
3. One thread takes one triangle. It projects the triangle onto the two axes
   its normal points along least, and walks the cells of that projection its
   bounding box covers.
4. A cell whose centre falls inside the triangle, and that a cut-out map does
   not erase, is one gaussian.
5. A prefix scan over triangles turns those counts into the slot each
   triangle's gaussians will occupy.
6. The emit walks the same cells again. At each one it interpolates the
   position, the normal and both sets of texture coordinates, and samples the
   maps there.
7. The gaussian's two sizes across the surface are one cell wide, scaled by
   `--sigma`; its third is a fraction of them.
8. Its frame is the triangle's longest edge, the surface normal, and their
   cross product; that frame becomes a quaternion.
9. Its opacity is the material's times whatever the cut-out map reads.
10. Its colour is the material's colour times the albedo map, tinted towards
    the transmission colour.
11. Its metallic and roughness are the material's times the map's.
12. Its id is the Cryptomatte hash of the prim it came from.
13. The record is written, and the slot moves on.
14. Afterwards, unless `--no-bake`, a ray is traced from the gaussian along
    its shading normal and the light that comes back is fitted to harmonics.
15. The whole cloud is laid out in the order of its surface -- by mesh, then
    along a Hilbert curve over st -- and written to a USD stage, with the
    primvars and schemas that say what it carries and where on its source
    each gaussian stands.

### 6.3 Reading the stage, without Hydra

`usd::MeshStage` opens the stage directly. Hydra is a renderer's interface to
a scene, and this is not rendering: it wants the meshes as authored, their
materials narrowed to what a gaussian can carry, and nothing composed for a
frame.

`geom::MeshBuilder` triangulates on the device, in `HdMeshUtil`'s order, so a
converted cloud's faces correspond to what Hydra would have drawn.

**A mesh of several materials.** The GeomSubsets of a mesh's `materialBind`
family are read with the material each binds (`StageMesh::subsets`) and
handed to the builder, which says on the device which subset every triangle
is in (`GpuMesh::triangleSubsets`). The conversion then runs a *piece* at a
time: each subset's triangles, listed in the mesh's order by
`athenea/usd/mesh2splat_subset` (a flag, a prefix sum, a scatter) and packed
as a mesh of their own (`mesh_pack`'s `listed`), with that subset's material;
and the triangles no subset claims, with the mesh's. A piece's gaussians keep
the mesh's Cryptomatte id: the matte names prims as Hydra does.

The triangle picture (`shaders/athenea/usd/mesh_pack.slang`) is six `float4` an
entry: for each of the three corners, the position with the first texture
coordinate in `w`, then the normal with the second in `w`. A second UV set,
where the material uses one, travels in a picture of its own.

Textures become rows of linear `float4` through `material::TextureStore`. A
map travels as sixteen bytes a texel where the file holds one, so a 4k map is
268 MB on the device and a car with fifteen of them does not fit at all. The
conversion samples a map once a cell, and at `--resolution 512` the model is
512 cells across, so most of a 4k map is thrown away before it is read:
`--texture-size` caps them at 1024 by default, and `0` reads them as they are.

A texture read through a sampler other than slot 0's (repeat, linear) is
paired with it by `TextureStore::sampleWith(id, sampler)` where the sampler is
chosen. On CUDA the texture is read through the sampler its view was made
with, and the table makes each view with the one named there; without the
pairing it wraps and reads level 0 only (`docs/decisions.md`, the CUDA port).

A material's displacement is read as a height: UsdPreviewSurface's
`displacement` through UsdUVTexture's `scale` and `bias` on the connected
channel (`StageTexture::scale`, `bias`), or a MaterialX `ND_displacement_float`
named by the material's displacement terminal, times its `scale`. The result
is `StageMaterial::displacementMap`, `displacementScale` and
`displacementBias`; `StageMesh::displacementUnit` is the cube root of the
transform's volume, since a height is authored in the mesh's own units.

**The cells and the budget, before anything is converted.** What each piece
will walk is worked out on the device over the boxes the packing folded
(`athenea/usd/mesh2splat_cells`): the model's cell, the bounds derived per
mesh, the cell each piece walks -- from `--cell-from-camera`'s camera where
one is given -- and what the effect is handed for it. Then every piece is
counted (a run with room for one gaussian: the effect counts everything a run
would write), and where the total is over `--max-splats` the budget is shared
in proportion to what each wants and the cells are worked out again with each
piece coarsened by `sqrt(wanted / share)`. The host does the shares' integer
arithmetic -- counts and slots -- and relays the kernel's numbers to the
effect.

### 6.4 The one kernel: count, scan, emit

`plugins/mesh2splat/mesh2splat.slang` is derived from mesh2splat
(Electronic Arts, BSD 3-Clause with a clause on EA's marks), ported from its
OpenGL pipeline into one compute kernel. Theirs is a
geometry shader and a fragment shader; there is no rasteriser here, so the
fragments are walked — the same samples the rasteriser would have produced, at
the same density, keeping the atomic append that makes the output's order
nobody's business.

**The projection.** A triangle is projected onto the two axes its normal
points along least — their triplanar choice — with the position taken relative
to the box and divided by a range. That is what their render target
rasterises, so one cell of it is `range / resolution` of the world.

**The Jacobian.** `J = V (O)^-1`, the map from that projection to space. Its
columns are how far a step of one projection unit moves in the world; a step
of one cell is that over the resolution, and a gaussian is `--sigma` of one
cell wide.

**Which box, and how big a cell.** `range` is where the two densities differ.
Per model it is the wider of the projection plane's two extents, which makes a
cell depend on which way a triangle faces: on a car 0.77 wide, 1.92 long and
0.60 tall, a panel facing forward walked a cell 2.5 times finer than the
bonnet. Per mesh, `cellByLongest` measures every triangle against its own
mesh's longest side, so a mesh has one cell whatever its triangles do. Then
the cell is held in world units between `--cell-min` and `--cell-max`, and
`perCell` is recomputed **only where a bound bites**, so an unbounded run
keeps `1 / resolution` exactly and its cell centres where they were.

`decisions.md: "The density is a mesh's own, not the stage's"` has the
measurements: a sixteen-unit ground plane gave a 1.9-unit car an eighth of the
cells it converts alone with.

**A gaussian cannot be bigger than the triangle it stands on.** The Jacobian's
columns carry `1 / determinant`, and a sliver seen almost edge on by its own
projection has a determinant just above the floor, so the columns run away: on
the bmw27 car 1859 such triangles drew white spikes metres long across the
frame. The two sizes are clamped to the triangle's longest edge, which is the
bound that is always true whatever the projection did.

**Count.** One thread a triangle, over the cells of its bounding box in the
projection grid, testing each cell's centre against the triangle and against
the cut-out map. `--max-cells` caps how many cells one triangle may walk; what
it could not walk is reported, so a ceiling that bites is visible.

**Scan.** A prefix sum over the triangles turns the counts into offsets, in
one workgroup of 256 threads and three phases: each thread sums its slice,
thread zero runs the slice totals into a running sum, and each thread walks
its slice again laying its own running sum down. A serial scan in one thread
was the other option; the pawn has 42 892 triangles and the fox has more.

The scan is also where the budget is applied: slots are a prefix in mesh
order, so a budget too small keeps the first triangles whole and cuts at a
triangle boundary, never in the middle of one. The first triangle it cuts into
is recorded, and the host's next slice starts there.

**Slices.** A mesh whose triangles want more than the budget or the ceiling
allows is converted in slices: the host runs the effect again starting at the
triangle the cut recorded, until everything fits or nothing more can. And when
a run wants more gaussians than the first guess gave it, the host runs that
mesh again with the exact count it asked for — the log says how many meshes
had to be run twice, which is the cheapest indicator that a guess is badly
tuned.

**Emit.** The same walk again, writing the records. A triangle that caught no
cell at all — smaller than a cell, or awkwardly placed — still gets one
gaussian at its centroid: a surface that exists must be drawn, and the count
and the emit must agree about that or the slots a triangle was given do not
match the slots it fills.

They are still two kernels, and the compiler contracts each its own way: a
cell centre exactly on the edge two triangles share can be inside for one and
outside for the other. So the emit writes exactly the slots the count gave it
— from its start to the next triangle's — stops at the last, and writes a slot
it has nothing for as a clear gaussian at the triangle's middle.

**Relief.** Where the material displaces, each cell measures how far the
relief stretches it along each projection axis — the raised surface's tangent
against the flat one's, by central differences half a cell wide — and the count
and the emit both split it into `ceil(0.8 * stretch)` gaussians along each
axis, capped at `--displace-refine`. A cell that wanted more is counted in the
sixth counter. The relief is read at the sub-cell's own point, off the
triangle too: the triangle's plane, normals and texture coordinates go on past
its edge, and clamped back a sub-cell read the height of a point it was not
at.

**Blocks.** With `simplify`, the count and the emit both walk the triangle
through `m2sWalkBlocks`: a tree of blocks aligned to the cell grid, 2^levels
cells a side at the top, taken depth first on a stack of sixteen (so five
levels at most). A block is one gaussian (`m2sBlockIsOne`) when it and a block
past each side lie inside the triangle, with a margin at the corners, and
every cell centre over that reach agrees within the tolerance on colour,
metallic and roughness, cut-out (above the cut everywhere), shading normal and
relief normal, with no cell the relief would split. The block is read before
its surround: it is where a block most often fails. Otherwise its four
children are pushed, and a single cell is what it always was. A triangle the
walk finds nothing in falls through to the one gaussian at its middle.

**Where it stands, and the order that follows.** With `writeSource` the
effect writes one entry more a record, the last: the triangle (of the run's
picture), the cell its point falls in counted from the first cell of the
triangle's walk (a block's or a split cell's is the cell its centre is in),
and its rank among the triangle's gaussians -- bits, not numbers. The gather
(`mesh2splat_gather`) turns it into the cloud's source coordinates: the mesh's
rank among the stage's meshes by prim path, the mesh's own triangle (a
subset's listed triangle taken back to the mesh's numbering), the cell, the
rank, and the `st` of the point, which the record already carried (NaN where
the mesh has none). When every run is in, `mesh2splat_order` keys each
gaussian (`shaders/athenea/common/source_order.slang`): the mesh's rank, then
the `st`'s unit tile and its Hilbert index at 2^16 a unit, or without `st` the
triangle and the Morton index of its cell; a gaussian a reader would drop
(no finite position, no valid size, an opacity under one step of eight bits)
takes the largest key. A stable radix sort of the keys is the permutation every
buffer a gaussian long goes through on the device -- the records, the rays,
the joints and their gradients, the samplings, the shape operators, the source
coordinates -- and the lists the host keeps a gaussian long (the Cryptomatte
ids, thin walls, closed shells, Schlick metals, the material's roughness) go
through it as words. So the order is a function of the surface alone: index i
is the same point in every run, every frame a skinned cloud is posed or
flattened in, and a coarser conversion's order is the finer one's restricted
to it (`docs/decisions.md`, "A gaussian's place on its source"). It is also
where a 64-bit id comes from, the mesh's path hashed with the triangle, the
cell and the rank: the same in every run at one density, a check on the
order rather than the order itself.

### 6.5 What a gaussian carries

**Position** is the barycentric blend of the triangle's corners at the cell's
centre.

**The three sizes.** Two are the Jacobian's columns times `--sigma` over the
resolution — the gaussian is as wide as a cell is, measured in the world. The
third is `--flatness` times the smaller of those two, and being a *fraction*
rather than a length is the point: mesh2splat writes `1e-7` there, a number in
the model's own units, so how thin a gaussian is would depend on how big the
model happens to be. The chess pawn is 66 mm across and traced fine; the
Khronos fox is a hundred units long, which makes the same `1e-7` fifteen
hundred times more extreme, and the ray tracer — which integrates density
along the ray rather than projecting an ellipse — saw a ghost where the
rasteriser saw a fox.

**The frame.** The tangent is the triangle's longest edge, the short axis is
the surface normal (or the normal map's, with `--normal-map-turns`), and the
third is square to both. Not the Jacobian's columns: the gaussian is a disc in
the triangle's plane however that plane happened to be parametrised. The frame
becomes a quaternion, and a frame that collapses writes no gaussian.

**Opacity** is `--opacity` times what the cut-out map reads, and the map's
value **is** the opacity rather than a yes or a no. A feather's barb is a
texel of alpha 0.3, and a gaussian of opacity 0.3 blends the way the card did;
cut at a half, every barb was either a whole gaussian or nothing.
`--opacity-cut` is where the map stops meaning *thin* and starts meaning
*absent*.

**Colour** is the material's colour times the albedo map, and then taken
towards the transmission colour by the material's transmission. Their
conversion has no channel for transmission at all, so glass came out as an
opaque white gaussian.

**Metallic and roughness** are the material's values times the map's, blue and
green as glTF packs them. Theirs defaulted to (0.1, 0.5) and ignored the
material, so every conversion came out of the same plastic.

**The normal map**, where there is one, is read in the tangent frame and
becomes the gaussian's shading normal — and, with `--normal-map-turns`, its
short axis as well. The shading normal is written whatever the flag says
(`primvars:athenea:splat:normal`, three floats more a record): a relit cloud is
lit with it and keeps the relief, while the disc stays on the face.

**Transmission** goes into a channel of its own rather than lowering the
opacity. A translucent material is not a transparent one, and lowering the
opacity here would say that it was.

**Emission**, where some material of the stage gives off light: the
material's colour times its weight (`StageMaterial::emission`, read in each
of the four vocabularies), times its map where there is one -- the effect's
`Emission` clip, read as rgb or on one channel (`emissionChannel`) --
written by the effect in a record entry of its own, the last, and by the host
into `record[20..22]` (`primvars:athenea:splat:emission`; the harmonics start
at 23). Relit and transferred clouds add it when drawn; the bake meets it at
its first vertex and keeps it in the colours. Adding a material input a
gaussian carries means the same five places: `StageMaterial` and `materialOf`,
a clip or a parameter of the effect, the kernel's `m2sWrite` (and `m2sLookAt`,
so `--simplify` compares it), the record layout in `convert`/`recordFloats`,
and the encoding field the export and the decode read.

**What the material layers over its base**, where some material of the stage
layers anything (`StageMaterial::layered`): the specular's weight, colour and
index, the coat's weight, roughness and index, the sheen's colour and
roughness, the coat's darkening, constants of the material, sent to the
effect as `writeLobes` and nine parameters -- and the maps on them as clips
`Layer0`..`Layer2`, each with the input it stands for (`layer<k>Target`),
sampled per gaussian by `m2sLayersAt` -- and written in four entries of
their own after everything else; the gather puts them in the record's last
thirteen floats, after the
harmonics (`io::SplatEncoding::lobes`, packing.slang's `SplatLobes` order).
On the device they are `GpuSplats::lobes`, three words a splat
(`packLobes`), and `splat_relight` reads them for both routes
(`splatLobesOf`): the coat and the specular are the same GGX it already had,
the sheen the lobe library's Imageworks, each layered by MaterialX's `layer`
rule (`splatLayers`). The plain lobes (`plainLobes`) are what a cloud without
them reads, and must reflect bit for bit as before (the lobes check).

**The bake's metalness.** The gather also writes a quarter of each gaussian's
metalness into the w of its third ray entry (`1 + m/4` raised, `m/4` flat), so
`w > 0.5` still says raised; `bakeBody` reads it (`bakeMetalness`) and keeps a
Schlick lobe as the metal it is wherever the material is metal at all and was
not written with a conductor, whatever its reflectivity.

**Fibres** (`mesh2splat --fibres`, proposal 106). `usd::MeshStage` reads a
linear `BasisCurves` as a `StageMesh` with `fibres` set: each segment a
triangle (a, b, b), the curve's `UVMap` as `st`, its `widths` as `st2`
(width, 0) -- bookkeeping only. The effect's `fibre` mode
(`m2sFibreEmit`) counts and writes `fibrePerSegment` gaussians a segment in
closed form, first axis on the tangent, sigma across `w / (o √(2π))`, and
puts the strand's radius in the w of the record's sizes. The gather reads that
w as the flag: the third ray entry becomes the tangent with w minus the
radius, and the tracer's bake (`bakeFibre`, `bakeFacingOf`) turns each
sample's normal about the tangent among eight strata and comes down onto the
strand from that side, so a fibre's transfer is the azimuthal average of a
Lambert (Kajiya-Kay's diffuse). A fibre piece is never `closed`, and its
count is its own budget.

**Joints and weights**, with `--skinned`: four of each a gaussian, blended
from the triangle's corners, so the cloud deforms with the skeleton that
carried the mesh; and how those weights change across the gaussian, so it
stretches across a bend as its triangle does (§6.7).

**Where on its source it stands**: its mesh's rank, its triangle, its cell,
its `st` and its id (§6.4), written as `primvars:athenea:splat:source*`. It
is what the cloud's order is made of, and what lays its video planes out as a
texture (`athenea video-encode --layout uv`).

**The Cryptomatte id** is the hash of the source prim's path, inherited by
every gaussian the conversion makes from that prim's triangles. It is what
lets a converted car be named part by part in a matte rather than as one
cloud; `decisions.md: "A pixel says which prims it saw: Cryptomatte"`.

**The relief**, where the material displaces: the gaussian stands at the flat
point plus the normal times the height, its short axis is the relief's normal
(the cross product of the two raised tangents) and its first axis the raised
tangent along u, and its two sizes are the flat cell's times the stretch over
the split — no more than 1.25 cells' worth where the split was capped, since
the pole of a sphere's texture coordinates stretches without bound and sized
by that a gaussian was a spike across the frame. Three entries more a record
carry what the bake and a later move of the relief need: the flat point with
the height, the flat normal, and the relief's normal.

**What only the material can say.** The record's material fields are read on
the processor off the stage (§6.3): a constant, or a map the effect samples.
An input a graph computes, a tiled map, an unknown surface shader or a coat
colour cannot be carried so, and `MeshStage` marks which fields
(`StageMaterial::sampled`) and warns. A TX bake of such a material reads them
back from the material itself: the path tracer's first vertex evaluates the
compiled material at the gaussian anyway, and with `BakePoints::material` it
reduces that lobe stack to the gaussian's numbers
(`athenea/material/material_sample`) and averages them over the samples into
six planes after the transfer's; `m2sTransferInto` writes the fields the
gaussian's `samplings` word names into its record. The last two planes are
the subsurface's medium -- the colour and the mean free path a lobe marked
`kFlagSubsurface` carries -- which go to a buffer of their own
(`sssSampled`), since a record has no room for them, and which the
diffusion solve averages over each part by area (`sssMediumSum`,
`sssMedium`). A surface node that adds a subsurface lobe pushes it with
`athenea_node_subsurface`, radius and all. The reduction reads two
things the closures leave on each lobe: the colours `multiply` nodes put on
it (`lobeTint`, how a coat colour reaches the base) and how many `layer`
nodes it is the base of (`lobeLayersOver`, how a coat is told from the
specular), in a kernel that exports `kAtheneaMarkLobes` true -- a link-time
constant, false everywhere else, so no other kernel grows by it. A material
of constants and plain maps samples nothing.

### 6.6 The light bake

Unless `--no-bake`, the conversion is followed by a path trace whose camera is
a list of rays rather than a frame.

**Where a ray starts.** From the gaussian's position, along the shading
normal, offset by `1e-4` of the **model's** diagonal. As a fraction of the
scene's unit instead — a thousandth, floored at one — the chess pawn, 66 mm
tall in a stage whose unit is a metre, began its rays a millimetre off the
surface: thicker than the gold ring under the glass ball and high enough to
start inside the ball, so the ray came down onto the wrong surface and the
ring baked grey, the marble body's colour, where the mesh reads gold
(`decisions.md: "The bake's ray started a millimetre off the model"`).

**Over a footprint.** The `w` of a point's normal, where it is not zero, is
the gaussian's width, and each of its samples comes down onto a point of a
disc half that wide instead of onto the centre. The conversion sets it when
`--simplify` is on, so a block's gaussian carries the block's light.

**What traces them.** `StageRenderer::bakePoints` takes two `float4` a point —
the point with its offset, then its normal — and dispatches the path tracer
over them as though they were pixels. `bakePointsOnDevice` is the same with
the rays already on the device in the kernel's three-`float4` layout and the
answer left there, a point's entries together (`athenea/usd/bake_gather`);
the conversion opens the renderer on its own device and uses that one. It
traces in passes of at most `StageRenderer::kBakeBatch` points (2^19), so
the tracer's planes and sums are sized by the pass and the answer is the only
buffer the size of the cloud; each pass draws its own paths, so a batch
changes an answer's noise, not its mean. It is the same integrator a frame uses,
compiled with its bake constant true: not a second implementation.

**The bake in two halves.** What the conversion calls is
`StageRenderer::bakeSplitOnDevice`: the same tracer with `BakePoints::split`,
which fits nothing and writes sums -- each harmonic against the direct light
(emission at the first vertex, next event estimation from it, and what its
own sample met of a light, MIS on both sides) and against the indirect, then
the brightest sample, the luminance's moments and the steps the paths took
(`athenea/usd/bake_resolve` has the layout). Sums add, so a second pass at the
gaussians that need it is added on (`allotBakePasses`: sqrt(relative
variance / cost) per gaussian, MARS with the gaussian as the cell), and the
fit (`common/bake_fit.slang`, the tracer's own, moved out of it) is made once
over every path a gaussian took, each half on its own. Between the fit and
`combineBake`, which adds the halves and bounds them as the tracer's bake
does, the conversion may hand the halves to the splat bake filter
(`plugins/splatbakefilter`, an AOFX effect: a-trous over a hash grid of the
gaussians, weighed by tangent-plane distance, normal, Cryptomatte id and each
one's noise), packed into pictures and back by `athenea/usd/bake_filter_io`.
`bakePointsOnDevice` stays what it was, the fit in the tracer, for a transfer
and for the tests that ask for it. A TX transfer's answer goes through the
same filter before it is written (`athenea/usd/transfer_filter_io`): the
indirect half's rgb and the reflected field, with a variance handed to the
filter that never stops it, since a transfer keeps no moments.

**The emission groups' light** (`mesh2splat --light-groups`,
`lightmap --light-groups`) is one more bake through the same rays:
`StageRenderer::bakeGroupsOnDevice` asks the frame for the groups as light
group outputs (`BakeRequest::lightGroups`), so the tracer adds each path's
light from a group's emitters into that group's plane of its sums, and the
plain bake's branch writes their means beside the colour; the engine copies
the planes out and `bake_gather` lays them a point's groups together. With
`groupsIndirect` a group takes only what came after a bounce: emission met
from the second bounce on, and a light step chosen at a vertex past the
first. `athenea/usd/mesh2splat_layers` repacks the answer into a layer a
group for the file; the lightmap scatters each group into an atlas of its
own (`lightmapScatterGroup`), with the groups at level 0 in the main atlas.

**A raised gaussian** is baked from the flat point under it, down the flat
normal — a ray from where it stands would start under the surface wherever the
relief sank it — with a third entry, its facing, laid out beside the two.
The hit's shading normal becomes the facing, so its material, normal map
included, is lit as the relief turns it, and the directions projected are the
facing's hemisphere. A bounce from that first vertex under the flat surface is
closed: it would meet the flat mesh, lit, where the relief stands. The
relief's shadow on itself is not baked; nothing in the tracer stands there.

**The directions are stratified, not drawn.** The radiance leaving a glossy
surface swings by orders of magnitude across the hemisphere, so directions
taken at random leave one gaussian in the mirror of the sun and its neighbour
nowhere near it — salt and pepper that more paths barely touch. A grid with a
jitter in each cell covers it evenly, and the same count then answers a
different question.

**What is kept, and what is dropped.** At the first vertex the material's lobe
stack is reduced to its *body*: the diffuse lobes, which carry the texture and
the light that reached it, what the material transmits, and a conductor's
reflection — a metal has no body but that, and dropping it would leave gold
black. What is dropped is the dielectric polish and the sheen, which the
renderer puts back at frame time from the metallic and roughness the gaussian
carries, and puts back *with a direction in it*. A reflection is exactly the
part of a surface that one colour cannot hold: baked in, it is the same from
every direction, and the chess set's marble came back as smooth grey plastic
with its veining gone, the texture buried under three percent of a specular.

A metal is not always a `conductor_bsdf`. MaterialX writes OpenPBR's metal —
and Standard Surface's — as a generalized Schlick, the same reflection under
another node. Dropped as polish, a metal authored that way bakes to nothing:
every one of a Mustang's 27 016 chrome gaussians stored the DC that decodes to
black, against the mesh's 0.19. What tells the two apart is the reflectivity
at normal incidence: a dielectric's is what its index of refraction gives,
0.04 at 1.5 and 0.17 at diamond's 2.42, while a conductor's is half the light
or more. So a Schlick whose F0 stands above a fifth is the metal it stands
for.

**The fit.** The result is projected onto spherical harmonics of the degree
`--bake-degree` asks for, over the half of the sphere the surface faces. The
basis is orthonormal over the whole sphere and over nothing else, so fitted a
coefficient at a time over a hemisphere each one explains the same light again
and their sum overshoots — measured, the pawn came back ten times too bright.
The fit is a small linear solve instead, with a floor under the Cholesky pivot
so that the direction the data could not see is bounded rather than amplified.
`decisions.md: "The bake fits the harmonics, and no longer projects them"` has
the arithmetic and what each attempt measured.

**A gaussian the bake found nothing under** gets its opacity set to zero, not
a colour of zero. The coefficients come back as zeros, and zero is not "no
colour": the constant term is kept shifted to where 3DGS trains it, so a zero
there decodes as black. A cloud out of mesh2splat is nearly all discs, so one
of those seen edge on at a silhouette is a black splinter — which is what the
pawn's gold ring had a fringe of, forty-four of them in 729 073.

**The fit is taken in linear light, and stays there**: a cloud is blended in
linear light, so the bake writes light and the file says so
(`primvars:athenea:splat:linear`). What `bakeEncode` still does is bound the
series: read back over the fitted half of the sphere, clamped between nothing
and the brightest sample the paths returned, mirrored onto the far half and
projected on the whole sphere. While clouds were blended in sRGB the fit was
encoded too — sample by sample once, which is a different quantity (the
curve is concave, so a point beside a wall with half its hemisphere blocked
was fitted at 0.2098 against the 0.309 of light on it), then to the fit as a
whole. Neither encoding exists now.

**A bake that measures the sky instead of the light.** `--transfer` runs the
same rays with a third variant of the kernel, `kTransfer`. The first vertex is
not the material's: the surface is taken as a white Lambert, the direction is
the stratified sample's own, and what a path is worth is `2 cos(theta)` — a
uniform hemisphere of density `1/2pi` against an estimator that wants
`cos/pi`. A path that escapes pays the basis read where it left,
`Y_k(omega)`; a path that does not pays nothing. There is no fit, because the
accumulation is the projection.

Two halves come out of the same rays: a path that escaped from the first
vertex is the direct transfer, which is geometry and has no colour, and one
that escaped after bouncing carries the colour of what it bounced off, which
is the cloud's static global illumination. Nine scalars and twenty-seven
floats a gaussian, f16, written as two primvars. What a frame then does is
`<T, L_SH>` with the nine coefficients of the sky the cloud is actually under
(`technique::Environment`), times the albedo, and a metal has no body at all
and goes entirely to the prefiltered reflection with `f0 = albedo`. That
reflection reads a mip chain of the dome: eight octahedral levels whose base
follows the sky's own resolution -- 2048 a side for a 4k image, 256 for a dome
that is only a colour -- and which roughness walks as its square root, so a
level's texels are about as wide as the lobe it holds.

**The sun.** `technique::Environment` also finds each dome's brightest source
and hands it over as a direction and an irradiance (`env_sun.slang`), leaving
it out of the nine coefficients (`env_project` skips its cone) and adding it
back on the body in `relitByDome`. Both sides sum the same lat-long texels with
the same measure, which is what keeps the swap energy-neutral. Its visibility
is `splatSunOpen`: where the cloud carries `shadowBits` -- sixty-four bits a
gaussian that `kTransfer` traces once, at the first sample, one ray a cell of
an 8 x 8 octahedral grid, written as a plane after the coverage -- the four
cells around the sun weighed bilinearly, leaving out cells below the
gaussian's horizon; otherwise `splatSunShare`, the transfer read along that
direction over the same truncation of an open hemisphere, exactly one where
nothing occludes. The polish keeps the map's own sun and takes the share that
does not get through back out as an analytic GGX lobe, clamped at zero, so a
metal is shadowed too. A cloud with no transfer gets the sun back unshadowed.

**The TX transfer's cells** (docs/decisions.md, task TX). `BakePoints::cellSide`
16 or 32 (`path.transfer` 2 or 3 in the kernel) replaces the 64 rays with one
a cell of a 16 x 16 or 32 x 32 octahedral grid over the whole sphere, the far
half included -- `pathOccluded` starts a ray below the surface from its far
side -- written four words a plane, a plane for every 128 cells, as they are
traced, so nothing the size of the grid sits in registers
(`technique::transferPlanes` says how many planes follow the coefficients).
`m2sTransferInto` writes them as 8 or 32 ints a gaussian, and every reader
tells the layout by that count (`GpuSplats::shadowWords`, the frame's
`shadowBits` parameter). `splat_relight` reads them through `splatCellsOpen`
(four cells bilinear, those behind an axis left out), `splatLobeOpen` (the
lobe's centre and a ring at the angle its roughness spreads) and
`splatOpenToward` (a light's direction).

**The reflected field.** In the same mode a path that escapes after its
first bounce also adds, to sixteen rgb sums, the throughput past its first
vertex (the radiance that arrived along its first direction under a white
sky) times `Y_j` of that first direction and `2 pi`: a projection of the
incoming bounced light by arrival direction. The sums are the bake split's
indirect ones, which a transfer does not use, and leave as sixteen planes
after the cells. A transfer's values a gaussian are one run whose count is
its layout (`athenea/common/transfer_layout.slang`): 9 or 16 direct, three
times that indirect, 48 of field. `splatFieldCoupling` scales the field to a
sky, `splatFieldAlong` reads it narrowed to a lobe, `splatIndirectAlong`
reads the indirect half along a light (the sun's bounce).

**Degree 3.** `technique::Environment` projects sixteen coefficients of each
sky (`kEnvCoefficients`, `kEnvironmentCoefficients`), one thread each as
before, so the first nine are the same sums; the irradiance and the first
transfer read those nine (`kEnvIrradianceCoefficients`). A transfer of
sixteen direct coefficients is dotted with all sixteen, as is its indirect
half of forty-eight.

**Lights that are not the sky.** `relitSplat` gives a light other than a dome,
on a cloud with the cells, the bits' share over the cone it subtends
(`splatConeOpen`, `lightHalfAngle`) as its shadow -- the darker of that and a
measured one -- and adds `splatLightBounce`: the indirect half read along the
light, on the body and the sheen, and the reflected field scaled to it where
the base's and the coat's lobes are closed.

**Glass in the transfer.** At a TX transfer's first vertex the kernel notes
whether the material transmits (a lobe that does not only reflect, read
before `bakeBody` drops the dielectric as polish); if it does, the first
direction is drawn over the whole sphere (`bakeSphereDirection`, density
`1/4pi`, the front's estimator `4 cos`), and a sample drawn behind feeds the
field alone. `relitByDome` reads, for a transmitting gaussian with the field
and nothing traced, the sky where the bits behind are open and the field
where they are closed, along `-wo`. The kernels give a transmitting gaussian
its own index from its layers when the cloud bends at all.

**Saying otherwise about a prim.** The Cryptomatte id a gaussian carries is
also a selection -- everything that came from one prim -- so
`render::SplatOverride` is a row keyed on it: metallic, roughness,
transmission and a tint, in a buffer both shading kernels walk
(`shaders/athenea/common/splat_override.slang`). A negative value leaves what the
gaussian carries, and `replaceColour` makes the tint the colour rather than a
factor on it; `athenea stage --splat-override` writes rows by prim path through
the manifest. `render::measureSplatId` answers the other direction, with a
kernel that counts the gaussians of an id and the bounds of what they hold.
Neither touches the file: the table is the frame's, and clearing it puts the
cloud back.

A row may also lay images on its prim (`albedoMap`, `roughnessMap`,
`normalMap`): projected along the world's three axes and mixed by the shading
normal, since a captured cloud has no texture coordinates. The projection is
at Metal's thirty-one bindings, so the images are not a texture table: the
engine writes each one's mip chain into the same override buffer, after the
rows, with `usd/texture_rows` (its `base` is where a level starts), and the
shading reads it with its own bilinear taps. The level a gaussian reads is
set by its own size, not by the camera. `athenea stage --splat-override-map`
names them.

**A thin wall.** A dielectric under a `surface` whose `thin_walled` is on
(OpenPBR's `geometry_thin_walled`; standard_surface's own `thin_walled`,
which its graph does not wire to the constructor, so the constructor takes
the graph's input when its own has no connection) is a sheet:
`kFlagThinWalled`, set by
`atheneaPushLobe` from `gAtheneaThinWalled`, which the compiled surface constructor
sets before its BSDF. It reflects `2R / (1 + R)` and sends the rest straight
through along a delta. A gaussian converted from one (`thinWalled`, bit 24
of `pbr`) is as transparent as the sheet: `scene::thinWallOpacity` sets its
opacity, and the frame shades its reflection alone, scaled by `1/R0`.

**A cloud under a shutter.** Two things move a gaussian over it: a skeleton
(`motion`, from `splat_skin.slang`) and object-to-view (`viewStep`). The
second is `V_close M_close - V_open M_open`: `ParticleField` samples the
prim's transform over the shutter and hands `Engine` the step, and the camera's
ends come from the projection. Both reach the rasteriser's one rank-one term;
the tracer draws a cloud at the frame's instant.

**What the cloud then is.** Baked, its colours are the light on the material's
body and the frame adds the polish: that is `relight` with `litBody`. Not
baked, they are an albedo and the frame lights them whole: `relight` alone.
Either way the cloud is written as relit, because a converted mesh is not a
capture and its colours were never radiance somebody photographed.

### 6.7 Skinning

`--skinned` builds the gaussians in the bind pose and gives each one the four
joints and weights blended from the triangle it stands on. A mesh that nothing
carries still takes its place in the rig: a stage's skinned meshes are rarely
all of them, and the influences have to stay one to one with the gaussians or
the cloud and its rig disagree about who is who. Those gaussians get four
joints of no weight, which the skinner reads as *leave this one where the bind
pose put it*.

The file carries the rig, not the frames: the joints' transforms are one
matrix a joint, sampled over the range `--range` asks for, and everything else
is static. On a bird of 4 269 858 gaussians only that array has time samples,
and it is 609 matrices — which is what makes an animated cloud cost kilobytes
a frame instead of tens of megabytes.

Each gaussian also keeps its weights' gradients: the quotient rule over the
four kept weights, from the triangle's barycentric gradients, along the
gaussian's two rest axes, for the first three joints (the fourth's is minus
their sum) — a ninth record entry, and `jointWeightGradients` in the file.
The skinner carries the frame by the whole Jacobian of the blend with them,
the joints' linear parts and `sum (X_k q) grad w_k`, and takes the posed
in-plane covariance's exact eigenvectors for the two axes rather than
squaring them up, which would drop the shear. A cloud without them is carried
by the joints' linear parts alone.

The skinner turns the shading normal with the frame, by the same Jacobian and
as a normal (`(J a) x (J b)` for two directions `a`, `b` in its surface, which
is the inverse transpose up to scale), so a limb's relief bends with it.

A bake is refused with `--skinned`, because light baked in one pose is wrong in
every other.

**A transfer that turns with the gaussian** (proposal 014 B). A transfer is
not refused: with `--skinned` (or `--transfer-lobes`) it is kept as zonal
lobes in each gaussian's own frame, which a pose turns. The steps, in
`Converter::transfer`:

1. `framesForBake` decodes the records as a frame decodes them
   (`CloudLoader`), so the frame the lobes are written against is the packed
   quaternion a renderer reads. For a skinned cloud it then poses the cloud at
   `--time` with `SplatSkinner` -- the joints' transforms at that instant,
   `MeshStage::skeletonTransforms` -- and moves each bake ray with its
   gaussian (`athenea/usd/transfer_zonal_io`, `zonalPoseRays`: the posed point,
   and the turn from the rest frame to the posed one), because the stage the
   bake traces is posed at `--time` and the cloud was built in the bind pose.
2. `kTransfer` bakes the nine harmonics as for any transfer, the direct half
   alone.
3. `fitZonal` packs them, the bits and each gaussian's frame into a picture
   (`zonalPack`) for the `SplatTransferZonal` bundle
   (`plugins/splattransferzonal`, an AOFX effect), which fits one or two lobes
   by searching the axis that keeps most of the harmonics' energy and
   projecting onto it, refits the two against each other, writes the axes in
   the gaussian's frame, lays the sixty-four bits out over that frame, and
   attaches a histogram of its relative error; `zonalUnpack` writes the answer
   as `transferZonal` (ten floats a gaussian) and the bits.

The frame reads them through `splatTransferFrame` (`splat_relight.slang`),
which both shading kernels call with the gaussian's current rotation and the
instance's rows: each axis goes to the world by the frame and the rows, the
lobes become nine harmonics (`z_l sqrt(4 pi / (2l + 1)) Y_lm(a)`, closed), and
everything after it -- the body's dot with the sky, the sun's share, the
openness -- reads those as it read the stored ones. `splatSunOpen` looks the
sun up in the frame where the bits are the frame's. `transferCount` 10 is what
says a cloud's transfer is zonal (`GpuSplats::isZonal`).

### 6.8 The visibility bake

A skinned cloud cannot carry one baked visibility, because the wing moves and
takes its shadow with it. But one part of a body changes shape very little
between poses, so `athenea visibility` gives each part a field of its own: over a
grid of probes (`--grid` a side), in every direction (an octahedral map
`--octave` a side), how much of a ray leaving that probe the part's gaussians
stop, baked in the pose the cloud was bound in. A ray stops when transmittance
falls under `--cut`.

The parts come from the rig: the joint hierarchy is cut into `--parts`
subtrees, and a subtree with fewer than `--min-joints` joints stays with its
parent's. Each gaussian belongs to the part whose joint carries most of it.

At render time a gaussian asks each part, in that part's own current frame,
and multiplies the answers: a table read a part a light a gaussian, and no ray
at all. What it gives up is that a part is taken as rigid and that parts
occlude independently. `decisions.md: "A cloud shadows itself by part: baked
once, read every frame, no ray"`.

### 6.9 What is written to the file

A `UsdVolParticleField3DGaussianSplat` at `/World/Splats`, with the standard
attributes — positions, orientations, scales, opacities, the harmonic degree
and its coefficients, the extent — and a camera framing it unless
`--no-camera`.

Beside them, the primvars that say what this engine needs and the schemas that
declare them: `AtheneaSplatLightingAPI` (`relight`, `litBody`, `linear` --
every conversion's colours are linear light -- and metallic, roughness,
transmission, the shading normal and the emission a gaussian), `AtheneaSplatSkinningAPI` where the cloud
is skinned, `AtheneaSplatCryptomatteAPI` with an id a gaussian and the manifest
that names them, the source coordinates (`sourceMesh`, `sourceTriangle`,
`sourceCell`, `sourceUv` where any mesh has `st`, `sourceId`, and the
constant `sourceMeshes` and `sourceOrder`), and `AtheneaSplatVisibilityAPI`
once `athenea visibility` has run.
A shadow catcher says `catcher`, a light catcher `lightCatcher`; `athenea
lights merge` adds a `lightLayer:<group>` a group of lamps to a copy.
[`operations.md §4.3`](operations.md#43-the-api-schemas) is the attribute
reference.

Every slot is written, whether or not a gaussian survived in it: an empty one
holds an opacity of zero and does not stretch the cloud's extent to wherever
it stands. The order puts every empty slot last, so a reader that drops them
keeps every other gaussian at its index. Keeping the slots means the per-gaussian arrays stay index for
index alike, which is what lets the skinning influences, the ids and the
harmonics all be read by the same index.

**Or a `.athc`.** With `-o x.athc` the records go from the device into a
cloud on the device (`CloudLoader::upload` of a device buffer), into levels
of detail there (`lod::LodBuilder`), and out as the file's bytes
(`lod::writeAthc`). A `.athc` keeps positions, shape, harmonics and the
shading normals; it has no room for the material a relit cloud reflects with,
the Cryptomatte ids, a glass's index, the up axis and unit, a rig or a
transfer -- the last two are refused, the rest said. Its levels are in Morton
order, not in the order of the surface, and it carries no source coordinates.

### 6.10 How each phase is checked, and what it measured

| Phase | Checked by | What it asserts |
|---|---|---|
| the projection and the cell | `athenea_aofx_tests "[mesh2splat]"` | a unit quad at a known resolution yields a known count, and each gaussian is a known width |
| the bounded cell | the same, `[cell]` cases | a bound that bites changes the count, and one that does not leaves it bit for bit |
| per-mesh density | `ctest -R mesh2splat_density` | the small plane of a two-mesh stage gets tens of gaussians per model and hundreds per mesh |
| GeomSubsets | `athenea_mesh2splat_tests` (after the `mesh2splat_outputs` fixture) | two faces bound red and blue on a green mesh convert to red and blue, as many of each, no green |
| the budget | the same | two equal meshes under a budget half what they want keep about half each |
| the cell from a camera | the same | the card three units from the lens holds over three times the one seven away |
| `.athc` output | the same | the same cards as a `.athc` and as a stage draw alike (p99 at most 1) |
| the bake's rays on the device | `athenea_usd_tests "[mesh2splat]"` | every ray starts `1e-4` of the box's diagonal off; the device bake answers what the host's does; passes answer as one |
| the bake in two halves | `athenea_usd_tests "[split]"` | direct and indirect fitted apart and combined answer what the whole bake does, to 1e-4, and every point beside a lit wall has indirect light |
| the adaptive passes | `athenea_usd_tests "[adaptive]"` | on sums whose variance differs a hundredfold, the noisy half gets 8 to 12 times the quiet half's passes, and the two the budget within 5 % |
| the bake filter | `athenea_aofx_tests "[bakefilter]"` | a noisy step of light on a plane comes back with under a quarter of its error, each side of the step within 0.05 of its own light |
| whole or not at all | `athenea_core_tests "[platform]"` | a failing writer leaves no file and no partial one |
| the cut-out map | `athenea_aofx_tests` | an alpha of 0.3 becomes an opacity of 0.3, not a gaussian or nothing |
| the light bake | `athenea_usd_tests` bake cases | a Lambertian plane comes back at the radiance arithmetic says, and a metal is not black |
| the harmonic fit | the same | the fit reproduces a known directional function within tolerance |
| the ids | `athenea_usd_tests "[crypto]"` | the ids a frame's matte names are exactly the prims the conversion read |
| the visibility bake | `athenea_technique_tests` | a baked factor matches a traced one within tolerance |
| the relief | `athenea_aofx_tests "[displacement]"` | under a tent of height every gaussian stands at the height the map reads, faces the slope and is sized for its share of a cell split in two; a constant height moves the surface and splits nothing |
| the height's reading | `athenea_usd_tests "[displacement]"` | UsdUVTexture's scale and bias on the channel connected, MaterialX's node and its scale, a constant, and a mesh scaled by two |
| the relief's bake | the same | points on a flat plane facing 40 degrees over bake what a plane really turned by 40 bakes, within 3 % |
| the blocks | `athenea_aofx_tests "[simplify]"` | a one-colour quad at 64 cells takes 2144 gaussians against 4160, all on it, of that colour and one, two, four or eight cells wide; under a checker of four-cell squares, not one fewer |

Measured, and recorded in `decisions.md` with the hardware in the caption:

| What | Number |
|---|---|
| the chess pawn, converted | 729 073 gaussians, 25 s at 64 paths (debug) |
| its body against the mesh's | 0.099 / 0.097 / 0.085 against 0.085 / 0.099 / 0.098 |
| baked whole, against body-plus-polish, against relit | 0.137, 0.110, 0.044 — the mesh reads 0.085 |
| 64 paths against 256 | indistinguishable |
| the Mustang, per model against per mesh | 375 199 against 934 338 gaussians |

### 6.11 The defects that shaped it

Each of these is one line here and a section there; the record has the
symptom, the cause and the measurement.

- The bake's programs were compiled blind to the bake variant, and one
  gaussian of 729 073 came back lit.
- A bake has no camera, so it cannot have a headlight: what would be baked in
  is a lamp standing wherever the one-pixel camera happened to be.
- Baked along the normal, the marble came back as polished plastic — the
  reason `bakeBody` exists.
- Directions drawn at random gave salt and pepper that four times the paths
  did not touch; stratified, the same count was clean.
- A ray that started on the surface baked black at grazing angles.
- A ray that started a millimetre off the model baked the pawn's gold ring
  grey.
- The conversion read the rest pose where the stage was posed, so a skinned
  cloud was built from a bird that had flown off its bind pose.
- A slot with nothing in it is kept, so the arrays stay index for index alike.
- A USDZ arrives grey, because nobody declared the binding it expects.
- The count and the emit, two kernels, disagreed on a cell centre exactly on
  a quad's diagonal once the emit changed shape: three slots given, two
  written, and the third a gaussian of zero size at the origin.
- A texture's colour space was dropped by the material network and the albedo
  came back linear where it was sRGB.
- Opacity is coverage, not glass: a cut-out map's value is the gaussian's
  opacity.
- The density is a mesh's own, not the stage's — and it took a floor under a
  car to show it.
- The fit averaged its samples in the encoded space, so every contact region
  of every baked cloud was dark by a third — which only an occluder could
  show, and a transfer's corner did.
- `--glass-opacity` was sent to the conversion under the name of an edit, so
  the number reached nothing and every glass came out opaque.

### 6.12 Flattened for a standard viewer (`athenea flatten`)

A TX cloud is a master: it is shaded again under every sky. `athenea flatten`
(`apps/athenea/src/CmdFlatten.cpp`, `render/Flatten.h`) turns it into what a
viewer that knows only degree 3 harmonics can draw, in three steps, every one
on the device:

1. **The fit's matrix, once** (`shaders/athenea/splat/flatten_fit.slang`).
   In a gaussian's own frame (+z its facing) the N Fibonacci directions and
   their weights are the same for every gaussian of a class -- a surface,
   weighed `--back-weight` behind; a thin wall, weighed all round -- so the
   weighted, regularised least squares is one matrix M (16 x N a class),
   solved by a Cholesky on the device. The roughness floor is found there
   too.
2. **The frame** (`splat_project.slang`'s `splatFlatten`). The projection's
   relit shading is one function, `relitToward`, which `projectSplat` calls
   for the camera and `splatFlatten` for an eye along each direction: a
   flattened cloud is what the raster draws, by construction. What each
   direction shows -- sRGB-encoded, as a viewer will show it -- goes into M,
   the higher bands are shrunk until nothing in front goes below black, and
   the fit is turned into the file's frame by Lebedev's 26-point rule (exact
   for degree 3 times degree 3; no Wigner matrices). `TileRasterizer::render`
   does this instead of drawing when `RenderSettings::flatten` is set, a
   slice of 65 536 gaussians a submission; `StageRenderer::flatten` sets it
   for one frame. A shadow catcher is flattened to black at the opacity the
   frame gives it (`catcherOpacity`).
3. **The packing** (`flatten_pack.slang`): PLY floats, SPZ's six streams
   (each byte worked out as Niantic's packer works it, four a thread), glTF
   blocks, all in the unit chosen (positions times it, ln σ plus its log).
   `io/SplatWriters.h` frames and writes them; gzip and ZSTD are the only
   things done to the bytes. The same kernels count what each unit would
   lose and measure the higher bands against Spark's 8-bit clamp (a
   histogram of |c| a band, its 95th percentile found in a one-thread
   kernel).

It is not an AOFX bundle: its shading is the engine's own relit shading under
the frame's prepared sky, which a bundle cannot reach. Adding a format is a
kernel in `flatten_pack.slang`, a method on `FlattenPack`, a writer in
`io/SplatWriters.h`, and a line in `CmdFlatten.cpp`; the round trip through
this engine's reader is what `athenea_render_tests "[flatten]"` checks.

**Provenance.** `cmake/WriteCommit.cmake` writes `athenea/Commit.h`
(`ATHENEA_COMMIT`, `git describe --always --dirty`) at every build of the
`athenea` target, rewriting it only when the commit changed. What a flattened
file says of how it was made is built once in `CmdFlatten.cpp` and written in
each format's place for it; anything added there must not depend on the time
or the run's speed, so a run again writes the same bytes. The sky, its turn
and its lights go through `skyLayer` (`Mesh2SplatValidate.h`), the same for
the stage flattened and for the GT `--validate` traces, and a dome's turn is
`usd::stageDomeTurns` -- the local transform that turns it about the world's
up axis whatever its parents do. Which materials a validation measures, which
it skips and which meshes each frame switches off is `validateFrames`
(`ValidateFrames.h`).

A sequence (`--range`) is cut into SPZ pages a frame; with `--keep-order` each
frame's gaussians go into the pages in the stage's own order, which for a
mesh2splat cloud is the order of its surface: page gaussian i of every frame
is the cloud's gaussian i, whose source coordinates the cloud's file holds
(`athenea_mesh2splat_tests "[source]"`).

### 6.13 A volume into gaussians (`athenea vdb2splat`)

Proposal 103: a fog volume's extinction as μ_t(x) = Σ σ_i G_i(x), G_i of peak
one -- the model whose transmittance along a ray has a closed form (erf) and is
a product that does not care what order its factors come in. The pieces:

- **`io::readVdbGrid` / `readVdbVec3Grid`** read the density, the
  temperature and Cd as NanoVDB; `io::writeNanoGrids` writes float grids
  back as a `.vdb` (NanoVDB to OpenVDB, a re-layout).
  A `VdbSelection` with `clip` reads one brick of a grid (its index box):
  the file is opened with OpenVDB's delayed loading and read clipped to the
  box, so only the leaves inside it are decompressed. `io::readVdbCells`
  reads a grid's structure alone -- each leaf's origin and active count, and
  each active tile cut into the 8³ cells it covers -- for a brick plan.
- **`world::VolumeSplats`** (`shaders/athenea/volume/vdb_splats.slang`) is
  the engine's side: `packLeaves` lays the density grid's leaves out as the
  picture the effect reads (513 entries a leaf, the other grids read at the
  density's voxels through their own trees); `splatToGrid` is the way back,
  the mixture evaluated at a topology's active voxels and written into the
  grid's values in place (one group a leaf, every gaussian whose box meets the
  leaf, submitted in slices); `fixture` and `randomMixture` make the tests'
  and the measurements' volumes on the device; `compare` and `rays` are the
  metrics; `exportRecords` turns the gaussians into a ParticleField's records
  in the world (the covariance M Σ Mᵀ diagonalised by Jacobi rotations). For
  bricks: `boxSums` (a brick's mass in its core and with its margin, and its
  core's energy), `select` (the records whose centre lies in a box, or whose
  box meets it, appended with an atomic counter: their order is not kept)
  and `transform` (records into another grid's index frame: the precision
  K⁻ᵀ P K⁻¹ factored again).
- **Bricks** (`--tile-dir`, CmdVdb2Splat.cpp's `runTiled`): the plan is a
  k-d split of the cells at the median cell along the longest side, on
  cell planes, until a brick with its margin holds `--tile-cells`; then
  three passes over the bricks, each brick's result a file so a run goes on
  where it stopped -- sums, fits (the gaussians centred in the core kept),
  and the seams' pass (each brick again, warm from every gaussian of the
  first fits that reaches it: the effect's `Previous` with `keepSlots`, no
  densify round, no prune). `--measure` gives each core back from the
  gaussians whose box meets it and adds the sums. The host reads files,
  plans boxes and divides the budget by the kernels' sums: bookkeeping.
- **The Vdb2Splat effect** (`plugins/vdb2splat`) is the fit, every pass a
  kernel of `vdb2splat.slang`; its header lays the passes out:
  1. *Moments by block.* One group a leaf reduces its 512 voxels (in Morton
     order, so a 2³, 4³ and 8³ block is a run) into the raw moments of its 73
     blocks -- mass, first and second moments, and the temperature's count,
     sum and sum of squares; blocks of 16³ voxels and over sum their eight
     children's, shifted to their own origin, since raw moments add.
  2. *A block's error*: what its moment gaussian alone leaves of the density,
     Σ (ρ − ρ̂)², plus `emissionWeight` times the temperature's spread in it in
     density units -- decided by error, not by density, so a flame of thin
     smoke gains gaussians.
  3. *The cut*: the blocks whose error is under τ and every ancestor's over
     it (a 2³ block is kept whatever). The host bisects τ on the count until
     the cut holds `initFraction` of the budget; a single-group compaction
     writes the cut in node order.
  4. *Refinement*: EM steps first -- each gaussian moved to the moments of
     the density it is responsible for, ρ w_i / ρ̂, gathered inside its stop
     and divided by the share of mass and variance the stop keeps (0.99343
     and 0.97489 at 3.5 deviations), a fixed point at a mixture that is the
     grid -- then Adam on (μ, log σ, A) with A the precision's lower Cholesky
     factor, its diagonal by its log and held between `minStd` and a third
     of `maxBlock`, each off-diagonal within twice the geometric mean of the
     diagonals beside it. The forward pass is one group a leaf over the
     gaussians whose boxes meet it -- each leaf's list built every iteration
     (counted with atomics on integers, scanned in leaf order, filled, then
     sorted by slot in group memory, so the sums' order is no race's); the
     gradient is gathered by the gaussian, one group each over the voxels of
     its box, reduced in group memory: no atomics on floats anywhere.
  5. *Densify and prune* every `densifyEvery` iterations until 70 % of them:
     a gaussian of a negligible share of the mass is freed; `splitShare` of
     the round's new slots split the gaussians answerable for the most
     residual (Σ over their voxels of their share times the squared
     residual, gathered with the gradient) in two along their longest axis,
     a deviation apart, each with half the mass and the pair keeping the
     one's second moment; and the rest are
     born at the voxels the mixture leaves most under (the host bisects the
     residual threshold on the count) into the free slots, in slot order.
  6. *Attributes* last, the geometry fixed: a voxel's temperature and Cd are
     Σ c_i w_i / Σ w_i with w_i = σ_i G_i(x), linear in c, fitted by
     density-weighted least squares, each step preconditioned by the
     Hessian's row sum (the shares at a voxel add to one, so it bounds the
     coupling between overlapping gaussians; the diagonal alone overshot by
     about the overlap and drove temperatures to zero).
  7. *A sequence* (`Previous`, `Velocity`, `keepSlots`): a frame starts from
     the frame before's gaussians in their own slots (v2sWarm), each carried
     by the flow -- its centre by a midpoint step, its covariance by
     F Σ Fᵀ with F = I + dt ∇u by central differences -- and refined by
     Adam; the output keeps every slot in its place, so a slot is one
     gaussian from frame to frame.

  What crosses to the processor is counts: the leaves' box (to size the
  scratch), how many blocks a τ keeps and how many voxels a threshold leaves
  under (to bisect on), and a compaction's total. The output's order is the
  slots', which no race decides.

The way back and the fit share one evaluation -- G stopped at 3.5 deviations,
the same box -- so the fit's own error is the way back's to the digits
(`athenea_aofx_tests "[vdb2splat]"` holds them within 10⁻³). A grid that comes
back is a grid like any other to `world::VolumeSet` and medium.slang: nothing
in the path tracer knows it was gaussians.

What it does not do yet: births and deaths kept apart in a sequence's slots beyond
what densify and prune do, and the loop of §3.5 of the proposal; a topology of its own for the way back (the
input's is reused, or with bricks another resolution of the same volume read whole); splitting a gaussian over the size cap (the cap is a
clamp on the factor's diagonal); binning for the way back and the rays,
which still visit every gaussian a leaf or a ray; with bricks, the
temperature and Cd, and a way back written brick by brick on a topology too
large to read whole.

### 6.14 A medium of gaussians in the raster

Proposal 105 §3–§4: the gaussians `athenea vdb2splat` writes, drawn by the
raster as the medium they are. The pieces, in the order a frame meets them:

- **Upload.** A ParticleField with `primvars:athenea:splat:volume` reaches
  `scene::CloudLoader` with its `opacities` left out (`usd::splatStreams`:
  validation would drop the faint gaussians a smoke is made of, and a medium
  has no opacity); `CloudLoader::uploadVolume` packs sigma, the temperature
  and the albedo two words a gaussian (`scene/volume_pack.slang`) into
  `GpuSplats::volume`, which is what says a cloud is a medium. The medium's
  constants ride on the instance (`render::SplatVolume`).
- **Projection** (`splat/splat_volume.slang`, `TileRasterizer`'s
  `projectVolume_`). The precision in the view, P = N⁻ᵀ N⁻¹ for N the view's
  linear part times R S, and its upper Cholesky factor U: what the blend needs
  is U (six floats), m = U c and the peak extinction, and they go in the
  record's conic.w, colour.xyz, surfel and the slot's `slopes` entry, the
  record marked `kVolumeMark`. The tiles are the image of the ellipsoid at
  the cut's level -- the conic (cᵀPc − k) P − (Pc)(Pc)ᵀ in the ray's
  coordinates -- a tenth wider than the cut; where the ellipsoid crosses the
  camera's plane the gaussian takes every tile. The depth key is the
  centre's.
- **Blend** (`splat_blend.slang`'s `volumeAlpha`). At a pixel, for its ray
  r = ((x − cx)/fx, (y − cy)/fy, 1): u = U r, t* = u·m / |u|², d² = |t* u − m|²,
  and the integral of G over the chord the 3.5-deviation ellipsoid cuts,
  clipped at t = 0 and at the layer under the splats, in erf. A medium's
  record behind that layer does not stop the walk: its chord may reach in
  front of it.
- **Shading** (`technique::VolumeSplatShading`,
  `technique/volume_splat_shade.slang`), a dispatch a medium a frame, before
  the raster: emission (a constant, and the black body of
  `volume_blackbody.slang`'s table, built on the device once), each light's
  single scattering through the transmittance the cloud shadow map gives at
  the gaussian's centre (for a distant light, three readings along the light
  through the gaussian, Gauss-Hermite), a dome's term from the map's dome
  directions, and Wrenninge's octaves.
- **Shadows** (`technique/splat_shadow_volume.slang`). A medium's gaussian
  adds its own optical depth along the light into the map, the 2D footprint a
  surface's gaussian has there with the line integral's peak, into a total
  and three Fourier pairs of the medium's own after the surfaces' words
  (`splat_shadow_read.slang`'s `shadowStrideOf`, `ShadowMapJob::
  mediumCoefficients`): a receiver's transmittance is the surfaces' read as
  before times the medium's at its depth, so the map shadows the meshes and
  the clouds by the medium and the medium by them and by itself, and a
  surface behind a smoke keeps its lit side. A frame of splats alone builds
  the map where a medium is among them; the medium's reach (its centres' box
  widened by 3.5 deviations, `restBounds`) is what the map is sized from.

What it does not do: the proposal's §2b (the gaussians as the path tracer's
medium), moments for an order-independent blend (§3, b), a textured dome's
image, light bounced off the ground into the medium, edits on a medium, a
medium in a `.athc` or under levels of detail, and `UsdVol` turned into a
medium on load (§5).

## 7. Dependencies and toolchain

**Required.** Slang at `SLANG_ROOT` (a fatal error names the release if it is
missing), OpenUSD with MaterialX and its Slang generator at `ATHENEA_USD_ROOT`,
zlib, and a C++20 compiler with Ninja and CMake.

**Fetched at configure time.** slang-rhi (pinned to a commit and patched),
CLI11, nlohmann_json, tinyexr, Catch2 under `BUILD_TESTING`, and GLFW with
Dear ImGui for the viewer.

**Optional, and what is lost without each**: OpenColorIO (its view
transform), Open Image Denoise (denoising), libwebp (`.sog`), OpenVDB
(`.vdb`), zstd (`.spz`), the OptiX headers (CUDA ray-tracing pipelines). All
are found only in their own prefix, and each prints a status line at configure
time saying whether it was found. That line is the diagnostic.

**Dawn, only when asked.** `ATHENEA_WEBGPU=ON` (the `*-webgpu` presets) turns on
slang-rhi's WebGPU backend over Dawn as `scripts/build-dawn.sh` puts it in
`ATHENEA_DAWN_ROOT`: the binaries slang-rhi is written against, at the version
its own CMake names, and slang-rhi's `FetchPackage(dawn)` is pointed there so
the configure step downloads nothing. A missing Dawn is a fatal error naming
the script. `libdawn` is copied into `bin/`, where slang-rhi opens it by name
at run time. `gpu::Backend::WebGPU` is never a platform's preference; it is
opened only when named.

**The six slang-rhi patches** are in `cmake/patches/`, applied at fetch time
by a script that skips any already applied, because FetchContent re-runs the
command on a tree that may already carry them:

| Patch | What it fixes |
|---|---|
| Metal render-target array length | a render target array whose length Metal reported wrongly |
| Metal texture view format | a view created with the wrong format |
| CUDA driver symbol shadowing | a driver symbol shadowed by the runtime's |
| Metal acceleration structures | acceleration structure handling on Metal |
| Metal command buffer errors | a command buffer that failed on the device (out of memory) asserted and aborted the process; now the next `submit` or `waitOnHost` returns `SLANG_E_OUT_OF_MEMORY`, which `gpu::CommandBatch::submit` turns into `OutOfMemory` |
| WebGPU device limits | a WebGPU device asked for every limit its adapter had, and nothing could hold it lower; a `WGPUDeviceExtendedDesc` in the device's chain now lowers four of them, which is how `ATHENEA_WEBGPU_WEB_LIMITS` holds a native run to a browser's |

**hdAthenea for Blender** (`blender` branch). The target is Blender's
development build (the 5.3 alpha daily), whose libraries move. Blender loads
its own OpenUSD, oneTBB, MaterialX, OpenColorIO and OIDN, so the plugin is
compiled against headers that match them and linked against Blender's
libraries:

1. `scripts/build-usd-blender.sh [tag]` (once per USD Blender moves to; v26.08
   by default, what the daily of 4 Oct 2026 carries -- `nm libusd_ms.dylib`
   names it): OpenUSD configured as Blender builds it -- monolithic,
   namespace `pxrBlender_v<version>`, Python on (3.13's headers, from `uv
   python install 3.13`), Blender's `usd_ctor.diff` as the rename `pxrctor`
   -> `pxbctor`, applied to a copy of the source so a shared tree stays as
   it is -- with oneTBB 2022.3, MaterialX 1.39.4 and OpenSubdiv 3.7.0, into
   `~/tools/usd-<version>-blender`. Only USD's header targets are built.
   The preset and `USD_VERSION` in the add-on's `__init__.py` name the
   version; `register()` refuses another.
2. `cmake --preset macos-arm64-blender && cmake --build --preset
   macos-arm64-blender`: `cmake/BlenderUsd.cmake` stands in for
   `find_package(pxr)`, every USD target a name for Blender's `libusd_ms`,
   and builds `MaterialXGenSlang` from 1.39.5's sources into 1.39.4's
   namespace over the shims in `integrations/blender/materialx`. Only
   `hdAthenea` (with mesh2splat, flatten and compare inside,
   `ATHENEA_HYDRA_COMMANDS`), the shaders and the Mesh2Splat,
   SplatBakeFilter, SplatTransferZonal and Measure bundles are built; no
   ctest.

   On Linux the same script runs with `BLENDER_LIB=<blender>/lib` (Blender
   ships `libusd_ms.so`), and the preset is `linux-x86_64-blender`, which
   reads `BLENDER_LIB` too. That build has no `athenea` and no
   `athenea-mcp`: Blender's `libusd_ms.so` leaves Python's symbols to the
   Blender executable, so no other program loads it, and the two targets
   are outside `all` there (`ATHENEA_BLENDER_NO_PROGRAMS`); the add-on's
   tests take `ATHENEA_CLI` from a `linux-x86_64-release` build. On Windows, `scripts\build-usd-blender.ps1
   -BlenderDir <folder with blender.exe>` builds the headers into
   `D:\tools\usd-<version>-blender`, OpenSubdiv 3.7.0 for USD's configure
   (Blender links it into `usd_ms.dll`), and an import library for each of
   Blender's DLLs (`usd_ms`, `tbb12`, `MaterialX*`, `opencolorio_2_5`, OIDN)
   from its exports, with `python313.lib` beside them; the preset is
   `windows-x64-blender`, with `BLENDER_DIR` set. The plugin carries Slang's
   and zlib's DLLs beside it, and the add-on puts that folder on `PATH`
   before USD opens it, since USD loads plugins with `LoadLibrary`.
3. The add-on is `integrations/blender/athenea_hydra`, a Blender extension
   (operations manual, 4.1.1): `__init__.py` the render engine, its settings
   and panel and the USD export hook; `commands.py` the entry points through
   ctypes and the job that runs them on a thread (its lines, its progress,
   its cancel); `convert.py` the conversion and its panel; `export.py` the
   flatten export; `look.py` the comparison with Cycles. It is bookkeeping:
   it exports, composes stages, hands over arguments and reads back lines
   and the compare's numbers. A choice per asset is the engine's, never a
   new panel option; an option is an override in *Overrides*.
4. Its tests are headless Blender scripts, `tests/blender/run.sh
   [cpu|gpu|scenes|all] [out]`: `test_module.py` (cpu: registration, the render settings, a
   conversion's and an export's stages and arguments; it opens no device);
   `tx_module.py` (gpu: the cube on a ground under forest.exr converted with
   its catcher, rendered against the path traced GT, compared with Cycles,
   exported, brought in as Blender splats, stopped) and
   `viewport_readback.py` (gpu: the colour's map float against half). The
   gpu ones use `athenea compare` from a desktop build (`ATHENEA_CLI`).
   `radiance_scenes.py` (scenes: gaussian scenes written elsewhere, a `.usdc`
   each beside `hdri/`, in the folder `ATHENEA_SCENES_DIR` names -- they are
   not in the repository; each is opened as an Empty with `athenea_cloud`
   under a sky of that folder, rendered, and its coverage held to within
   0.05 of the figure the test keeps for it; `athenea stage` must draw the
   same file from the same camera). `all` is the first three.
5. The package is `scripts/package-blender-addon.sh` (`.ps1` on Windows; operations manual,
   4.1.1). `integrations/blender/THIRD_PARTY_LICENSES.md` is its list of
   third parties: what the package carries and what it leaves to Blender. A
   library added to the package, or a new header dependency, adds its row
   there and its `licence <component> <files>` line to the script in the
   same commit; the script stops on a licence file it cannot find, never
   ships without one. A library carried is renamed `@loader_path` and
   signed ad hoc there.

**gpe's backend.** Metal on a Mac and CUDA where nvcc is found, by default;
`-DGPE_BACKEND_WANTED=Vulkan` builds gpe for Vulkan instead, with its kernels
and every AOFX bundle's compiled to SPIR-V, and the render device then tries
Vulkan first (Metal stays first on a Mac). It needs Vulkan's headers only,
which slang-rhi has fetched; the driver's loader is opened at run time. On a
Mac it runs on MoltenVK (`brew install molten-vk vulkan-loader`), which tests
the backend and nothing about speed.

**Submodules.** `third_party/gpe` tracks branch `lrt-fixes`, `third_party/aopenfx`
`cuda-half`, `third_party/genlock` `main`. A change to gpe or aopenfx is
committed in the submodule and pushed before the pin moves here, so a clone
finds the pinned commit. genlock's repository is private and its entry has
`update = none`: a clone skips it and builds without `athenea live`
(`ATHENEA_WITH_GENLOCK` off); `git submodule update --init --checkout
third_party/genlock` brings it back where it is available.

**Licences.** athenea is Apache-2.0: `LICENSE` and `NOTICE` at the root. Every
third-party component the tree holds, compiles in or links is listed in
`THIRD_PARTY_NOTICES.md` with its licence text verbatim, and a new dependency
or a file derived from someone else's code adds its entry there in the same
commit. A derived file keeps the original's copyright notice and licence in
its header, as `plugins/mesh2splat/mesh2splat.slang` keeps mesh2splat's (BSD
3-Clause with a clause on EA's marks), and its own
`// Copyright (c) 2026 jesus luque.` line for the changes, first. Under it go
the upstream's copyright line and an `SPDX-License-Identifier` line
(`Apache-2.0 AND MIT` for athenea's code on an MIT original, as `Sog.cpp`;
`Apache-2.0` for the ACES port). gpe and genlock, the author's own
submodules, are Apache-2.0 too, each with its `LICENSE` and `NOTICE`. The build copies
the three files beside `bin/`, into every AOFX bundle's `Contents/Resources`
and into `hdAthenea/resources`, and `cmake --install` puts them in
`share/doc/athenea` and inside the installed bundles.

## 8. The design record

`docs/decisions.md` is the record: one section per subsystem or per piece of
work, appended at the bottom, never reordered. A section says what was
decided and against what alternative, what checks it, what was measured (with
the hardware and preset), and what is not done. The milestones M0 to M11 are
sections of it too, and later work is folded into the milestone that owns the
subsystem rather than appended as a new one.

What belongs there and not here: a number, a defeat, a rejected alternative, a
measurement. What belongs here and not there: how the thing works now, and how
to change it.

### 8.1 Versions

One version, in the top-level `project(athenea VERSION X.Y.Z)` line; the CLI
takes it from there (`athenea --version`, `athenea info`). A release is a tag
`vX.Y.Z` on `main`, made only after the whole `ctest` passes with the GPU
present -- a test that skips for want of a device is not a pass, so the count
of skipped tests is read before tagging -- with an entry in `CHANGELOG.md`
naming what it brings and the commits. A minor version is a set of merged
work; a patch version fixes what a minor one shipped. The tag and `main` are
pushed to the private repository together.

## 9. Known debts

- **Windows.** The engine, the tests and the plugins build natively with MSVC
  (`windows-x64-*`, `scripts/*.ps1`), on CUDA, Vulkan and D3D12. What is
  left: a denoiser on D3D12 (OIDN has no D3D12 device), `mesh2splat` on
  D3D12 and Vulkan (gpe, which runs its AOFX kernels, has neither backend),
  the Blender add-on and the OpenFX bundle verified there.
- **The ABI in a comment.** The header comment of the top-level
  `CMakeLists.txt` still says aofx is at ABI 23; the code has been at 25 for
  some time. The rule cannot catch a number written in prose.
- **A module missing from a table.** `image` is a real module in the
  dependency order and is absent from `CLAUDE.md`'s table.
- **The AOV list, three times.** `StageRenderer::displaySource` is the truth;
  the comment above it and the MCP tool's help string repeat it, and both
  already lag behind the Cryptomatte outputs.
- **Cryptomatte's gaps**, written down where they belong: the traced route for
  splats alone writes no matte, points carry no id, and a mesh silhouette has
  no sub-pixel coverage because visibility is one sample.

## 10. Glossary

The same terms as [`operations.md`](operations.md#10-glossary), with the ones
that only matter inside:

| Term | Español | What it means here |
|---|---|---|
| visibility buffer | buffer de visibilidad | `(instance + 1, triangle)` per pixel, what all three mesh routes write |
| lobe stack | pila de lobes | what a material evaluates to at a point: a list of weighted terms |
| check kernel | kernel de comprobación | a GPU oracle in `shaders/athenea/test`, counting what is wrong |
| record | registro | one splat as a file holds it, before decode |
| slot | slot | a projected splat's index within a frame's proj buffer |
| pair | par | a (tile, splat) entry the blend walks |

## Building inside another project

The engine builds as a subdirectory of another CMake project -- the compositor
it was written for builds it inside its own tree -- and the same
`CMakeLists.txt` serves both shapes. What the parent sets, before
`add_subdirectory`:

| variable | meaning | default standalone |
|---|---|---|
| `ATHENEA_EMBEDDED` | the parent provides gpe, genlock, aopenfx and spz; the engine keeps its output directories out of the parent's | `OFF` |
| `ATHENEA_BUILD_APPS` | `athenea` and `athenea-mcp` | `ON` |
| `ATHENEA_BUILD_PLUGINS` | the bundles under `plugins/` | `ON` |
| `ATHENEA_BUILD_OFX` | `Athenea.ofx.bundle`, the OpenFX plugin under `integrations/ofx` (macOS, Linux and Windows; it links only `third_party/openfx`'s support library and drives `athenea-mcp`) | `ON` |
| `ATHENEA_BUILD_VIEW` | `athenea view` (GLFW, Dear ImGui) | `ON` |
| `ATHENEA_WITH_GENLOCK` | the sched module, `athenea live` and their tests, against genlock | `ON` when `third_party/genlock` is checked out, `OFF` otherwise and on iOS |
| `ATHENEA_SHADER_OUTPUT_DIR` | where the shaders are copied for the run-time compiler | `<build>/shaders` |
| `AOFX_BUNDLE_DIR` | where `aofx_add_bundle` puts a bundle | `<build>/aofx` |
| `AOFX_BUNDLE_ID_PREFIX` | the reverse-DNS prefix in a bundle's `Info.plist` | `rt.sparrow.aofxp.` |

Every target a parent may already have -- `gpe`, `genlock::genlock`,
`aofx::aofx`, `aofx::host`, `slang-rhi`, `nlohmann_json::nlohmann_json`,
`OpenColorIO::OpenColorIO`, `Catch2::Catch2WithMain` -- is looked for by name
before it is made, and `ofxp::spz` stands in for the engine's own copy of spz.
Paths of the engine's own go through `ATHENEA_ROOT` and `ATHENEA_BUILD`, never
`CMAKE_SOURCE_DIR` or `CMAKE_BINARY_DIR`, which are the parent's; and the
engine's own CMake modules are included by path, because a parent may well
have a `cmake/Warnings.cmake` of its own earlier in the module path.
`ATHENEA_USD_ROOT` is a cache variable now, so a build outside the presets can be
told where OpenUSD is. One thing to know about a build directory that has
already configured once: `TBB_DIR` is cached by `find_package`, and a prefix
path that changes afterwards is not consulted -- `cmake -UTBB_DIR` when
`athenea info` counts two.

`athenea::engine` is what an embedder links: the renderer whole, without the
viewer, the MCP server, the host's plugins -- or `athenea::usd`, which an
embedder that reads stages links beside it, with a USD built against the
TBB the rest of its process has. `athenea::io` takes a `TBB::tbb` the parent
found before looking for USD's own, for the same reason: one TBB.

An embedder that already drives the GPU hands its device to a stage:
`usd::StageRenderer::open(path, device)` builds the render delegate and the
engine on that `gpu::Device` instead of opening a second one, and every call
on the renderer then comes from the embedder's one GPU thread. Listing a
stage's prims does not need a renderer at all: `usd::outline(path, prim)` and
`usd::stageCameras(path)` read the stage alone -- no Hydra, no device -- for a
tree view on whatever thread draws it. `setPrimVisible(prim, visible)` hides a
prim with a session opinion and, to show it again, clears that opinion rather
than forcing `inherited`. `setPrimTransform(prim, localToParent)` places a prim
by a matrix the same way (the engine's convention: translation in the last
column): the first call leaves one `xformOp:transform` in the session layer and
each call after it sets that op's value alone, so a host moves prims every
frame without reopening the stage; `clearPrimTransform(prim)` gives the
authored transform back. `scripts/build-usd.sh` with `ATHENEA_USD_TBB=<prefix>`
links a TBB the process already has into the USD prefix instead of building
one (the compositor's OpenImageIO brings Homebrew's); OpenVDB 10.1 is then
built with `tbb/version.h` force-included, which oneTBB 2021.12 and later
need. `drawImage(camera, time, width, height, technique)` is `render` without
the readback -- the streams settled, a path traced frame gathered -- for an
embedder that carries the frame on from `displaySource` itself.
`setShaderTexture(shader, input, file)` points a shader's asset input at
another texture as a session opinion (empty gives the authored one back).
A texture named `aofx://<name>` is filled by the embedder from a device
buffer every frame (`updateExternalTexture`), never read from disk.
`usd::registerPlugins(directory)` does what `PXR_PLUGINPATH_NAME` does, for a
program that cannot set it before USD starts (athenea's schemas, from
`<build>/plugin/usd/atheneaSchemas/resources`).
