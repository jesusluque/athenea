# OpenFX (Nuke, Natron)

`Athenea.ofx.bundle` is athenea as a renderer inside a compositor. Its node **Athenea 3DGS** (group *Athenea*) draws a USD stage (its meshes, lights and gaussians) or any other file athenea reads, through the node's camera or one of the stage's, at the project's format and the frame's time, rasterised or path traced. It outputs linear premultiplied RGBA floats and the frame's other layers (depth, world position, Cryptomatte), over a plate when one is wired to its optional input. A relightable cloud (a transfer) is lit by a sky the artist chooses on the node. The node also makes a neural scene from its view, and a second node, **Athenea Effect**, runs an AOFX effect as a filter.

The source is `integrations/ofx`. The operations manual describes it in section 6.1 of [`docs/operations.md`](https://github.com/jesusluque/athenea/blob/main/docs/operations.md), and the design and measurements are in the sections *The OpenFX plugin* and *Inside Nuke, Natron and Blender* of [`docs/decisions.md`](https://github.com/jesusluque/athenea/blob/main/docs/decisions.md).

## The engine out of process

<figure markdown>
  ![Natron with the Athenea 3DGS node: the node graph (Athenea3DGS into the Viewer), its parameters (cloud, camera, sky, output) and the pawn under the Venice sunset.](assets/natron-ui.jpg)
  <figcaption>Natron with the Athenea 3DGS node: the node graph (Athenea3DGS into the Viewer), its parameters (cloud, camera, sky, output) and the pawn under the Venice sunset.</figcaption>
</figure>

The plugin loads none of the engine. A compositor carries its own OpenUSD and TBB, and the engine brings one of each; two of either in one process share symbols. So the plugin links only OpenFX's support library and a JSON parser, and starts `athenea-mcp`, the engine's MCP server, as a child process the first time it renders.

- The server keeps the device and the stage open between frames, so a path traced frame after the first costs its own paths only.
- Each frame comes back as numbers in a file in the temporary directory, never as a picture: RGBA floats, then depth, then the layers asked for, bottom row first and premultiplied, as an OpenFX image lies.
- There is one server for the whole host process, whatever number of instances of the node the host makes (Natron makes one per render thread), so a cloud is loaded once. Renders go to it one at a time.
- A device lost or a kernel fault ends the server, not the host; the next frame starts it again.

## Building

The plugin is built with the engine when `ATHENEA_BUILD_OFX` is on, which is the default. The CMake build compiles it on macOS, Linux and Windows (the bundle folders `MacOS`, `Linux-x86-64` and `Win64`). It has been run in Natron on macOS and on Windows (see *Measured*), and on the three systems through a test host that renders one frame and compares it with `athenea stage`. It needs the `third_party/openfx` submodule, which is Natron's OpenFX: its support library carries the multi-plane extension (Foundry's planes and Natron's custom planes).

```sh
cmake --preset macos-arm64-release          # or linux-x86_64-release, windows-x64-release
cmake --build --preset macos-arm64-release
```

The bundle is written to `<build>/ofx/Athenea.ofx.bundle`, laid out as OpenFX lays one out:

| Path inside the bundle | What it holds |
|---|---|
| `Contents/MacOS/Athenea.ofx` (macOS), `Contents/Linux-x86-64/Athenea.ofx` (Linux), `Contents/Win64/Athenea.ofx` (Windows) | the plugin |
| `Contents/Info.plist` (macOS) | the bundle's description |
| `Contents/Resources/bin/athenea-mcp` | the server the plugin starts |
| `Contents/Resources/shaders` | the shaders the server compiles, so a bundle copied out of the build tree renders |
| `Contents/Resources/aofx` | the AOFX effects the *Athenea Effect* node runs |

## Installing

A release carries the bundle for each system, self-contained ([downloads](install.md#downloads)). Copy or link the bundle, whole, into a directory the host searches for OpenFX plugins, or name its directory in `OFX_PLUGIN_PATH`.

| System | Directory |
|---|---|
| macOS | `/Library/OFX/Plugins` |
| Windows | `C:\Program Files\Common Files\OFX\Plugins` |
| Linux | `/usr/OFX/Plugins` |

A bundle run from a Windows build tree, not from a release, needs the toolchain's DLL folders (OpenUSD, Slang, OIDN, OpenColorIO) on the host's `PATH`, or `ATHENEA_MCP` naming a server that has them beside it; without them the node reports that the render server stopped listening.

| Variable | What it does |
|---|---|
| `ATHENEA_MCP` | the server the plugin starts, in place of the `athenea-mcp` in `Contents/Resources/bin` and of one on the `PATH` |
| `ATHENEA_OFX_DEBUG` | set to anything: the plugin prints each frame's request and the server's answer (its time) on standard error |

## Parameters

!!! tip "The example pawn"
    The pawn of [athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) in the node: `cloud` = `pawn_gs.usda`, translate `0 0.048 0.18`, focal length 50, horizontal aperture 36, near 0.01, and any `sky` (its `hdri/` folder has two). That is the frame in the images on this page.

<figure markdown>
  ![The sky on the node: the same cloud under a sky, the same sky turned 120 degrees, and a workshop interior.](assets/ofx-skies.jpg)
  <figcaption>The sky on the node: the same cloud under a sky, the same sky turned 120 degrees, and a workshop interior.</figcaption>
</figure>

| Parameter | Value | Default | Notes |
|---|---|---|---|
| `cloud` | file or directory | none | what is drawn: a USD stage, a capture (`.ply`, `.splat`, `.spz`, `.sog`), a `.athc` or `.athz`, a `.athv` video, a `.vdb`, or a neural scene (a `.aths` directory). Empty draws nothing |
| `translate` | 3 numbers | `0 0 5` | where the camera stands, in the cloud's units |
| `rotate` | 3 numbers, degrees | `0 0 0` | about x, y and z |
| `rot_order` | `XYZ` … `ZYX` | `ZXY` | the order the rotations apply in, the first letter first; ZXY is Nuke's default |
| `focal` | mm | `50` | |
| `haperture` | mm | `24.576` | |
| `vaperture` | mm | `0` | 0 fits the format's aspect, pixel aspect counted, as Nuke fits a camera to its format |
| `near`, `far` | scene units | `0.1`, `10000` | the clipping planes |
| `time_offset` | frames | `0` | added to the frame to give the cloud's USD time, for an animated (skinned) cloud |
| `sky` | file | none | an HDR image (lat-long `.hdr` or `.exr`) on every dome of the stage; empty keeps the stage's own |
| `sky_rotation` | degrees | `0` | about the stage's up axis |
| `sky_visible` | on/off | on | off leaves the background transparent, to merge over a plate; the sky still lights |
| `output` | `rgba`, `depth`, `P`, `CryptoObject00` … `02` | `rgba` | the layer shown in RGBA by a host that takes no planes; `depth` is the view z in every channel |
| `technique` | `Raster`, `Path traced` | `Raster` | path traced: the stage's meshes, lights and gaussians, each pixel to its paths |
| `viewer_paths` | 1–65536 | `16` | paths a pixel in the viewer's frames (the host's interactive or draft renders) |
| `render_paths` | 1–65536 | `256` | paths a pixel in a render's frames (a Write node, a sequence); also what *Shoot* traces |
| `bounces` | 0–64 | `4` | bounces after the first hit |
| `denoise` | on/off | off | a render's frames denoised (OIDN) once whole; never the viewer's |
| `stage_camera` | prim path | empty | a camera of the stage's in place of the node's; `P` is not made through it |
| `from_stage` | button | | keys `stage_camera` (or the stage's first camera) into the node's camera knobs over the timeline, and empties `stage_camera` |
| `motion_blur` | frames, 0–4 | `0` | the shutter, centred on the frame: an animated cloud's motion integrated over it |
| `eye_separation` | scene units | `0` | stereo: in a project with views, view 0 (left) is the camera moved half this along its own x to the left and view 1 (right) to the right; a stage camera is not moved |
| `reload` | button | | the server started again: every file read anew |
| `groups` | text | empty | a `.aths`'s groups of lights, `NAME=LEVEL` or `NAME=R,G,B`, separated by `;`; `*` names every group not named |
| `glass` | on/off | off | a `.aths`'s solid glass shows what it bends and mirrors from this view |
| `lod` | pixels | `0` | a `.aths` cut for the view; 0 the finest |
| `shoot_to` | directory | empty | the `.aths` *Shoot* makes or adds to |
| `shoot` | button | | the stage in `cloud` path traced from this frame's camera into `shoot_to` (`athenea neural-scene shoot`, with `render_paths`, `bounces`, `denoise` and the project's size). The host waits until it is written |

**The camera.** The matrix is built as Nuke builds a Camera node's: the rotations in the order chosen, then the translation, looking down −z with +y up. A Camera node's knobs (`translate`, `rotate`, `rot_order`, `focal`, `haperture`) are linked to these by expression, so the cloud moves with the plate's camera. The node renders whole frames, not tiles.

**Nuke and Natron cameras.** `integrations/ofx/nuke/menu.py` (in `NUKE_PATH`) adds *Nodes > Athenea > Athenea 3DGS (camera)*, the node beside a Camera with its knobs linked, *Link to selected Camera*, and *Camera from Athenea node*, which makes a Camera keyed as the node's camera page is. In a Natron with the 3D system, `integrations/ofx/natron` (in `NATRON_PLUGIN_PATH`) adds *Athenea > Camera3D from Athenea node* and *Athenea > Link Athenea node to Camera3D*.

**The sky.** The sky is set only when it changes, since each change is a session edit Hydra syncs. The first frame after a change prepares the new sky (its harmonics and prefiltered chain); the frames after it cost what they did before. Setting `cloud`, or *Reload*, shows the stage's own dome in `sky` and its turn in `sky_rotation`, so the field says which sky is drawn; a sky chosen by hand is kept.

**Viewer and render.** A path traced node draws the viewer's frames with `viewer_paths` and undenoised, and a render's with `render_paths`: the host says which (OpenFX's interactive render status and draft quality).

**A plate.** The node's one input is optional; wired, the render is laid over it (premultiplied: `out = render + (1 − alpha) · plate`) in the colour layer, and the format stays the project's.

**Athenea Effect.** The bundle's second node (`uk.co.lucab.athenea.aofx`, group *Athenea*) is an AOFX effect as a filter: `effect` names it (default `rt.sparrow.aofx.measure`), `params` gives its parameters as `athenea aofx run --param` takes them (`name=value;...`), and *List effects* shows what the server found. Its `Source` and optional `Reference` are written as EXRs, the server runs the effect on the device and the node reads the result back.

## Layers

<figure markdown>
  ![What the node outputs, from one render: RGBA (relit, premultiplied), depth, P (world position) and Cryptomatte (one id per object: the body and the glass head).](assets/ofx-outputs.jpg)
  <figcaption>What the node outputs, from one render: RGBA (relit, premultiplied), depth, P (world position) and Cryptomatte (one id per object: the body and the glass head).</figcaption>
</figure>

| Layer | Channels | Content |
|---|---|---|
| colour | `R G B A` | linear, premultiplied |
| `depth` | `Z` | the view z, 0 where nothing was drawn |
| `P` | `X Y Z A` | the world position, made on the device from the depth; `A` 1 where something was drawn |
| `CryptoObject00` … `CryptoObject02` | `R G B A` | the Cryptomatte's layers: id, coverage, id, coverage |

Gaussians write colour, depth and the Cryptomatte; `P` is derived from the depth. Normals and motion vectors are not written for Gaussians. A neural scene (`.aths`) gives colour and depth; its `P` and Cryptomatte layers come back empty.

**Natron**, a host that takes planes, gets every layer as a plane of the node's output, whatever `output` says, drawn in one call; only the planes the host asks for are drawn. Natron's writer defaults to half floats, which would round a Cryptomatte id into another: write the matte with a 32-bit float bit depth.

**Nuke** takes from an OpenFX node only its own planes, so there `output` picks the one layer RGBA shows; one node per layer gives them all.

The Cryptomatte's manifest does not reach the host, since OpenFX carries no metadata: a matte is picked by id rather than by name.

## Measured

From the sections *The OpenFX plugin* and *Inside Nuke, Natron and Blender* of `docs/decisions.md` and from `CHANGELOG.md`. The server's times are those `ATHENEA_OFX_DEBUG` prints.

| Case | Result |
|---|---|
| Unit sphere, 96k Gaussians, 640 × 360, through the OpenFX test host (`tests/ofx`), against `athenea-mcp`'s own render of the same camera | identical (relMSE 0); a warm frame costs the server 16 ms |
| `P` against the depth, sparrow cloud, 480 × 270 | distance along the view axis within 7e-8 relative; every covered pixel reprojects onto its own centre |
| Pawn transfer cloud, 1024 × 1024, sky changed | about 0.4 s for the first frame after the change, 50 ms for the frames after it; the stage's own sky given back draws a frame identical to the stage's (relMSE 0) |
| Pawn in Natron, 1920 × 1080, every plane, 32-bit float | one EXR of 21 channels; colour and `P` identical to the test host's frames of the same camera (relMSE 0; `P` within 1e-6) |
| Corvette transfer cloud (3 M Gaussians, 2.9 GB), 24 frames in Natron, 1920 × 1080, every plane | first frame 7.5 s (the stage opened and uploaded); 120–170 ms a frame with a still sky; 190–220 ms with the sky turning every frame; 14 s from the first render to the last write |
| The node against `athenea stage` through the same stage camera, a lit square at 320 × 180, rasterised and path traced | 8-bit p99 0, max 0 |
| A `.spz` through the server | made into a stage once (19 s with the conversion); 84 ms a frame after |
| A `.aths` frame through the server, which keeps its device and shader library (Apple M5 Pro) | 113 ms, where the program run anew took 3319 ms |

## Not done

- The node has not been run inside Nuke: the order of Nuke's rotations is taken from its documentation, and the Nuke menu is untested. It has not been run in Natron on Linux.
- Nuke's own camera input (its OpenFX camera extension) in place of linked knobs.
- Normals and motion vectors of Gaussians, which the rasteriser does not write.
- The sky as an image input of the node rather than a file.
- A `.athv` frame not yet made is decoded with the 23 after it, so a sequence played forward decodes the video once every 24 frames; a decoder kept between calls is not done.
- A `.aths` frame reads the scene's pieces from disk each call.
- A signed bundle.
