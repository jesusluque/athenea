English · [Español](operations.es.md)

# Running athenea

This document is for the person who runs the engine: what to set in the
environment, what every subcommand takes, how to do the work the engine is
for, what a USD stage can say to it, and what to do when it refuses.

It does not explain how the engine is built inside. Four documents divide
that:

| Document | Answers |
|---|---|
| [`README.md`](../README.md) | why the engine exists, and one invocation of each thing |
| **this one** | how it is run, and how a scene is authored for it |
| [`development.md`](development.md) | how it is made, and how it is changed |
| [`decisions.md`](decisions.md) | why it is so, against what, and what was measured |

This document never links into the source. It links to the README for
building, to the development document for internals, and reaches the decisions
record only through it. Keep it up to date: an option, an `athenea:*` setting, an
environment variable or a printed error that changes, changes this file and
its Spanish translation in the same commit.

**How to read the option tables.** `athenea --help` prints a description for every
option and no default at all, so the tables here carry what it cannot: the
value, the default, the unit, and the constraint that is checked while the
command runs rather than while it parses. A repeatable option is marked
‹repeatable›. A flag has no value; where a flag reads `!--no-x`, the behaviour
is on and the flag turns it off.

## 1. Getting it running

### 1.1 A binary

The README's *Building* section has the prerequisites with their versions and
prefixes, the three dependency scripts, the submodules, and the CMake
presets. It is not repeated here. Two more presets, `macos-arm64-webgpu` and
`linux-x86_64-webgpu`, are the release build with the WebGPU backend beside the
platform's own (`ATHENEA_WEBGPU=ON`, §1.4); they need Dawn in
`~/tools/dawn-138.0.7204.168` (`scripts/build-dawn.sh`, or `ATHENEA_DAWN_ROOT`)
and put `libdawn` beside the binaries in `bin/`. What matters afterwards is the
environment the binary runs in.

A release on GitHub has an archive for each system, and an installer where
one was made for it (0.7.0 has archives only). Each
holds the programs with every library they load (OpenUSD with MaterialX,
OpenVDB, TBB and Boost, OpenColorIO, Slang, OIDN, and on Linux and Windows
CUDA's redistributable runtime: NVRTC, nvJitLink, cudart); the GPU driver is
the machine's own.

| System | Installer | Installs to | Needs |
|---|---|---|---|
| macOS (Apple silicon) | `athenea-<v>-macos-arm64.pkg` | `/usr/local/athenea`, programs linked into `/usr/local/bin` | macOS 15 or later. Not signed with a Developer ID: open it with right click, Open. |
| Linux (x86_64) | `athenea_<v>_amd64.deb` | `/opt/athenea`, programs linked into `/usr/bin` | glibc 2.39 (Ubuntu 24.04 or later) and an NVIDIA driver (570 or later). |
| Windows (x64) | `athenea-<v>-windows-x64-setup.exe` | `Program Files\athenea`, `bin\` added to the machine's `PATH` | an NVIDIA driver (570 or later). Not signed: SmartScreen asks once. |

The archives (`.zip`, `.tar.gz`) hold the same folder, run from wherever it is
unpacked: the programs find the shaders, the AOFX bundles and the Hydra plugin
relative to themselves. A bake needs no OptiX: under WSL2, which does not load
it, a bake traces as on any CUDA device.

On Windows the package also holds the headers NVRTC compiles against
(`include\`), and the engine points `CUDA_PATH` at the package before it opens
a CUDA device, so the machine needs no CUDA toolkit. Where one is installed,
its `CUDA_PATH` is set aside for the process: the package's runtime is the one
it was tested with, and NVRTC from one version with the builtins of another
does not open a device.

A path traced frame or a bake on CUDA also compiles against OptiX's headers,
which NVIDIA's licence does not let the package carry. A machine fetches them
itself (`include\` of github.com/NVIDIA/optix-dev, tag `v9.0.0`) into the
package's `include\`, or names them with `ATHENEA_OPTIX_INCLUDE`. Without them
a ray tracing pipeline fails with `Failed to locate OptiX headers (optix.h)`.

A build runs from its own tree (`build/<preset>/bin/athenea`). To put it
somewhere else, install it:

```sh
cmake --install build/macos-arm64-release --prefix /opt/athenea
/opt/athenea/bin/athenea --version
```

| Path under the prefix | What it holds |
|---|---|
| `bin/` | `athenea`, `athenea-mcp`, `genlock-cli` |
| `share/athenea/shaders/` | the Slang shaders (`athenea/`, `nanovdb/`), without the test kernels |
| `plugin/usd/` | `plugInfo.json`, `hdAthenea/` (the Hydra delegate, its `resources/plugInfo.json` and the licence files) and `atheneaSchemas/` |
| `aofx/` | the AOFX bundles, each with the licence files in `Contents/Resources` |
| `ofx/` | `Athenea.ofx.bundle`: the OpenFX plugin and its licence files. Its server is `bin/athenea-mcp` (`ATHENEA_MCP`, or the `PATH`): the copy of the server and of the shaders the build tree's bundle carries stays there |
| `share/doc/athenea/` | `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `operations.md` and `operations.es.md`; on Windows `third-party/` with the toolchain's licence files |

The prefix keeps the build tree's relations, so an installed `athenea` finds
its shaders, its plugins and its bundles with nothing set. The libraries are
not copied: the installed binaries find Slang, USD, OIDN and OpenColorIO at
the absolute paths they were built against, after `<prefix>/lib`, so the
toolchain prefixes must stay where they are. `--prefix` overrides
`CMAKE_INSTALL_PREFIX` (default `/usr/local`); `ATHENEA_SHADER_INSTALL_DIR`
(default `share/athenea/shaders`), `ATHENEA_PLUGIN_INSTALL_DIR` (default
`plugin/usd`) and `AOFX_BUNDLE_INSTALL_DIR` (default `aofx`) are cache
variables, relative to the prefix. `athenea` registers `<exe>/../plugin/usd`
whatever the second says; moved, the plugins are found only through
`PXR_PLUGINPATH_NAME`.

**The Windows package.** On Windows the install also carries what the
programs load, since Windows looks for a DLL beside the program before the
`PATH`: the toolchain's DLLs (OpenUSD with MaterialX, OpenVDB, TBB and Boost,
OpenColorIO, Slang, OIDN when the build has it, DXC), CUDA's NVRTC and
nvJitLink, and the MSVC runtime in `bin/`; OpenUSD's plugInfo tree in
`bin/usd/`, its own plugins in `plugin/usd/`, MaterialX's data in
`libraries/`. The install then reads the imports of the programs, hdAthenea
and the bundles (`dumpbin`) and fails on a DLL that is neither in `bin/` nor
in the system's folders. The NVIDIA driver is the machine's: version 560.76 or
later for CUDA 12.6's runtime. `cpack` makes the ZIP from it:

```powershell
cmake --build --preset windows-x64-release
cpack --config build\windows-x64-release\CPackConfig.cmake -B <out>
```

This is the per-user package, beside the release's archive and installer
(`scripts\package.ps1`, `scripts\installer-windows.ps1`), which are made from
the build tree and not from the install. It carries CUDA's NVRTC and nvJitLink
but not the headers NVRTC compiles against (`include\`, above), which only
`package.ps1` copies: with the `cpack` package a CUDA device needs the
machine's own CUDA toolkit.

It writes `athenea-<v>-windows-x64.zip`, one folder holding the prefix with,
at its root, `install.ps1`, `uninstall.ps1` and `INSTALL.md` (English and
Spanish), and in `blender/` the add-on's zip when `ATHENEA_PACKAGE_BLENDER_ADDON`
names one (§4.1.1). `install.ps1` installs for the user who runs it, with no
administrator rights and nothing installed first:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 [-Prefix <folder>] [-Blender <blender.exe>]
```

| Option | Default | What it does |
|---|---|---|
| `-Prefix` | `%LOCALAPPDATA%\athenea` | where the package is copied (`robocopy /MIR`: a second run replaces the first) |
| `-Blender` | the first Blender 5.3 on the `PATH` or in `Program Files\Blender Foundation\Blender 5.3*` | the Blender whose `user_default` extension repository receives the add-on, enabled (`blender --command extension install-file`) |
| `-NoBlender` | off | no add-on |
| `-UsdPluginPath` | off | `<prefix>\plugin\usd` on the user's `PXR_PLUGINPATH_NAME` too |
| `-NoCheck` | off | no `athenea --version` and `athenea info` at the end |
| `-Force` | off | install into a folder that is not empty and holds no previous install; its contents are replaced |

It adds `<prefix>\bin` to the user's `PATH` and `<prefix>\ofx` to
`OFX_PLUGIN_PATH`, and sets `ATHENEA_MCP` to `<prefix>\bin\athenea-mcp.exe`.
`PXR_PLUGINPATH_NAME` is not set by default: every USD application reads it,
and one built against another OpenUSD (a DCC's own) would be offered an
`hdAthenea` it cannot load. Blender is not one of them: the add-on registers
its own plugin first, and that is the one it loads. What it changed goes to `<prefix>\install.json`;
`uninstall.ps1` (in the prefix; `-KeepFiles` leaves the files) reads it,
removes the add-on, takes its entries out of the variables, puts back an
`ATHENEA_MCP` set before, and deletes the prefix. A program started before
either sees the change once restarted.

### 1.2 The runtime environment

| Variable | What it does |
|---|---|
| `ATHENEA_SHADER_DIR` | where the Slang shaders are read from. Without it the engine looks for a `shaders` directory holding `athenea/` beside the image its code was loaded from, or up to three directories above it -- `<exe>/../shaders` for a program, `<build>/shaders` for the Hydra plugin loaded by usdview or Blender; at each level `share/athenea/shaders` too, an install's (§1.1) -- then beside the executable, then at the directory it was built with. `athenea info` prints the one in use. |
| `PXR_PLUGINPATH_NAME` | points a USD application at `<build>/plugin/usd` (installed, `<prefix>/plugin/usd`), which holds both the Hydra delegate and the codeless schemas. Needed by any host that is not `athenea` itself. `athenea` registers `<its binary>/../plugin/usd` on its own at start-up, so the schemas a converted cloud applies are written whether this is set or not. |
| `ATHENEA_MATERIALX_ROOT` | a directory holding MaterialX's `libraries/`, read by hdAthenea's material compiler in place of the libraries the host's USD loaded. Unset by default: the host's are used. For a host whose MaterialX predates the Slang generator (Blender 5.3 ships 1.39.4: no `genslang` implementations, older node definitions), pointed at 1.39.5's. Read once, when the first material compiles; the host's own renderers keep theirs. |
| `AOFX_PLUGIN_PATH` | extra directories of AOFX bundles, searched before the system path and before `--path`. After those come `aofx/` beside the executable's folder (a release's layout) and the build tree's bundles. |
| `ATHENEA_MCP` | the server the OpenFX plugin starts (§6.1), in place of the `athenea-mcp` its bundle carries in `Contents/Resources/bin`, and of one on the `PATH`. |
| `ATHENEA_OFX_DEBUG` | set to anything: the OpenFX plugin prints each frame's request and the server's answer (its time) on standard error. |
| `ATHENEA_PROGRESS` | `0`: `athenea stage` prints no progress line as a path traced image gathers (§2.5, `--quiet`). |
| `ATHENEA_SPLAT_QUADS` | set to anything: a frame of plain gaussians is drawn by the device's rasteriser, a quad a visible splat nearest first, in place of the pairs, the tile sort and the blend (`RenderSettings::quads`). Only where the frame is that: no meshes or points under the splats, no Cryptomatte, a mean depth, and no cloud relit, a catcher, a medium or carrying a transfer; anything else is drawn by the tiles as before. Not on CUDA, which has no rasteriser. The image is the tiles' to the blend's rounding (a pixel stops at 0.996 of coverage, not 0.9999). |
| `ATHENEA_STREAM_TRACE` | set to anything: each live pool logs, at every update, the epoch shown, the pages placed, the epochs waiting and being built (pages left), the loads queued and in flight, the free staging and its source's counters. |
| `ATHENEA_LOD_TIMES` | set to anything: a line every 30 cuts with the milliseconds a cut spends choosing, comparing with the last cut and gathering (the gather waited for, which a frame otherwise does not). |
| `ATHENEA_BACKEND` | which device to open, as a comma-separated order: `metal,cuda,vulkan,d3d12,webgpu`. Unknown words warn and are skipped. `webgpu` is opened only when named, and only by a build with `ATHENEA_WEBGPU` (otherwise it is reported as `not built in`). |
| `ATHENEA_WEBGPU_WEB_LIMITS` | holds a WebGPU device to a browser's limits instead of its adapter's. Unset or `0`: the adapter's. `1` or `default`: the WebGPU specification's defaults, which every browser grants -- 8 storage buffers per shader stage, 16384 bytes of workgroup memory, 128 MiB per storage binding, 256 MiB per buffer. `10` or `typical`: what 98-99% of adapters report -- 10 buffers, 32768 bytes, 256 MiB per binding, 256 MiB per buffer (that last one is not surveyed, so it stays at the default). `S,W,B,F`: storage buffers, workgroup bytes, MiB per binding, MiB per buffer. A limit is only ever lowered, never raised past the adapter's. A kernel over a limit fails when its pipeline is made, naming the limit. The device prints the limits it was held to. Read only by the WebGPU backend. |
| `ATHENEA_CUDA_MAX_REGISTERS` | the most registers a thread of a CUDA kernel gets from the driver's compiler; `0`, as many as it wants, except in `athenea mesh2splat`, where it is `128` unless set. The path tracer's kernel takes all 255 when let, which halves the threads in flight; at 128 it spills almost nothing more and bakes 5 to 14 % faster, where a path traced frame is the same or 5 % slower. Kernels that use fewer are unchanged. |
| `ATHENEA_GPU_VALIDATION` | any value: the graphics API's validation and debug layers (D3D12's needs Windows' Graphics Tools), for a failure the driver otherwise gives no reason for, such as a pipeline it cannot make. Slow. |
| `ATHENEA_PATH_PIPELINE` | `1`: on CUDA, the path tracer and the bakes trace through the OptiX pipeline, as before the compute BVH, where the device has one; for measuring one route against the other with the same build. Its first compile is far longer (§1.4). |
| `ATHENEA_SMOOTH_HITS` | `0`: the path tracer draws the lights a mirror's or a smooth glass's direction meets as it did, by the one ray its vertex draws, instead of adding them whole for each of the vertex's delta directions (the same mean, more noise: a comparison's other half). Unset or anything else: added whole. Not in bakes nor through media, where they are always drawn |
| `ATHENEA_SOLID_GLASS_ONCE` | `0`: with `athenea:glassShadows` on, the light through a solid glass is counted by both strategies as before -- the shadow ray straight and the material's rays bent, the second at the weight of a straight way, which for a lens is one: counted twice, the second time as fireflies. Unset or anything else: the shadow ray's alone. Not through media |
| `ATHENEA_METAL_LOCALS` | `zero` or `pattern`, Metal only: every kernel is compiled with its locals initialised (`-ftrivial-auto-var-init`), to tell a kernel that reads an undefined local from one with another cause (`docs/development.md` §2). Not a way to run: slower by several per cent a frame, and a first compile that takes minutes. The shader cache does not know of it: use an empty `ATHENEA_SHADER_CACHE` with it. Any other value is warned about and ignored. |
| `ATHENEA_MTLX_DUMP` | a directory's path, ending in its separator: the MaterialX document made from each material's network is written there, one `.mtlx` a material named by its prim path with `/` as `_`. For a material that arrives grey |
| `ATHENEA_PHASE_TIMES` | set to anything: the parts of a frame that take 1 ms or more are printed to stderr as they end, a line each (`phase <name> <ms>`): Hydra's execute, each material's sync and its document (`material.document`, on a worker), the engine's commit and its wait for those documents, its materials and light images, the acceleration structures and the render; a texture's opening, reading and upload (`texture.*`), `mesh2splat`'s steps (`m2s.*`, `bake.*`) and an export's (`export.*`). For a start that is slow; `mesh2splat` prints its bake's own phases without it |
| `ATHENEA_TEXTURE_THREADS` | how many threads read and decompress texture files ahead of the device, which is given them in the order they were asked for. Default: half the cores, at most 4; `1` reads them one by one on the frame's thread, as they were before. UDIM tiles are always read one by one. |
| `ATHENEA_TEXTURE_AHEAD_MB` | megabytes of texture that may be held read and not yet given to the device; a file waits to be read while more are, unless it is the one the device waits for. Default `1024`. |
| `ATHENEA_SHOOT_TIMES` | set to anything: `neural-scene shoot` prints, after each look's line, the seconds its stages took (`the look's time: known drawn ... its mask ... carried ... marked ... made ... written ...; N rounds, taking ...`), and how many rounds of taking out what is gone and refined it took, with what each took. |
| `ATHENEA_MODULE_CACHE` | `0`: Slang's binary modules are neither kept nor read back; `1`: they are on any backend. By default they are on Metal on a Mac alone (CUDA and Vulkan have not been run with them): every module a process loads is kept under the shader cache's folder (`modules/<digest of every shader file>/<backend>/`, and `generated/` there for the materials' and kernels' generated modules) and loaded from there by the next process while Slang finds it up to date; a changed shader file starts an empty folder, and another set's folder goes after three days unwritten. The pawn's conversion: 18.4 - 18.6 s without, 14.7 - 15.1 s with. If a log ever says a module "is loaded twice in this session", set this to 0 and report it |
| `ATHENEA_SHADOW_DEBUG` | set to anything: a frame that bakes the clouds' shadow map logs its casters, lights, texels and mean transmittance |
| `ATHENEA_VISIBILITY_DEBUG` | set to anything: a frame that measures the clouds' visibility by part logs the clouds, slots and lights and the share of factors under a half |
| `ATHENEA_GPU_BUDGET` | the device memory this run may hold, in MiB. Without it the budget is Metal's recommended working set (`recommendedMaxWorkingSetSize`), or on Vulkan the device-local heaps' budget the driver reports (`VK_EXT_memory_budget`, other processes' use taken off); on CUDA there is none unless this sets one (on Windows CUDA pages past the card to the host). The device prints the one in use (`GPU memory budget: N MiB`). An allocation past it fails as `OutOfMemory` before it is made, streaming budgets and splat shadows are sized against what it leaves (§3.3, §9), and it is how a run is held below what other jobs on the same GPU leave. On Apple silicon an allocation must also fit the physical memory the system has free less 1.5 GiB kept for the rest of the machine -- free counting what it hands back on demand (inactive, purgeable and speculative pages, and the file cache) -- whatever the budget says: past it the machine swaps the GPU's memory and stops drawing its windows. |
| `ATHENEA_VOLUME_PLY` | a path: every frame a medium of gaussians draws (§3.3's media, `primvars:athenea:splat:volume`) also writes that medium as a 3DGS PLY with the light the frame baked for it: each gaussian's radiance (emission, the lights' single scattering through the cloud shadow map, the dome) through Reinhard (x / (1 + x) a channel) and the sRGB curve as its base colour, ln sigma and the temperature in `f_rest_0` and `f_rest_1`, positions in the cloud's own space (the prim's transform not applied), one record a record of the stage, a dead or dropped one a speck at the origin with ln sigma -10 -- the layout of `vdb2splat --cloud`, so `video-encode --volume` takes it. A second medium is written as `<stem>_1.ply`, and so on. Overwritten each frame: meant for one frame a run (`athenea stage`). |
| `ATHENEA_VOLUME_PLY_EXPOSURE` | stops on the radiance before the curve, for `ATHENEA_VOLUME_PLY`; default 0. |
| `ATHENEA_SHADER_CACHE` | where compiled shaders are cached between runs. The default is a directory under the platform's cache directory. Deleting it costs one slow first frame. |

A binary built without `ATHENEA_BUILD_VIEW` has no `athenea view` subcommand; that is
the expected shape on a render node with no window.

### 1.3 What a missing optional dependency costs

Everything here is found at configure time, and the effect is felt at run time.
`athenea info` reports the ones it can see.

| Missing | What is lost |
|---|---|
| OpenColorIO | the OCIO view transform. AgX and ACES 2.0 still work, and `--ocio-*` is refused. |
| Open Image Denoise | `--denoise` and `athenea:denoise` do nothing; a path traced frame stays as it gathered. |
| libwebp | Nothing by default: where the system has none it is fetched and built as a static library (1.5.0, `ATHENEA_FETCH_CODECS`, on by default). With the option off, `.sog` clouds are refused when read. |
| OpenVDB | `.vdb` volume fields are refused when read. The path tracer still needs NanoVDB's `nanovdb/PNanoVDB.h`, header-only: a USD prefix without it names a directory holding it with `-DATHENEA_NANOVDB_INCLUDE=<dir>`, or the configure warns that the path tracer's kernels will not compile. |
| OptiX headers (CUDA) | ray tracing by pipeline on CUDA: mesh visibility by rays (`--visibility rays`, and `automatic` there for a frame that is not path traced and whose materials cut nothing away; without the headers `automatic` is the compute BVH) and the splat ray tracer's hardware route. The path tracer and the bakes trace through the compute BVH there whether or not it is present. |
| zstd | Nothing by default: fetched and built like libwebp (1.5.7). With `ATHENEA_FETCH_CODECS=OFF`, `.spz` clouds are refused, with `this build reads no .spz`. |
| Dawn (`ATHENEA_WEBGPU` off, the default) | the WebGPU backend: `ATHENEA_BACKEND=webgpu` reports `WebGPU (not built in)`. Nothing else. |

### 1.4 Metal and CUDA

The engine opens one device and keeps it. On macOS that is Metal; on Linux it
is CUDA where a CUDA device is present, else Vulkan. On Windows a command that
draws -- `render`, `bench`, `stage`, `view`, `lights`, the Hydra delegate in
Blender and usdview -- opens Vulkan, then CUDA, then D3D12: CUDA has no inline
ray queries, and the path tracer on it takes the slower OptiX pipeline route
(`docs/decisions.md`, "Vulkan first on Windows"). A command whose device gpe or
the NVIDIA codecs share -- `aofx`, `compare`, `mesh2splat`, `vdb2splat`,
`flatten`, `lightmap`, `video-*`, `stream` -- opens CUDA, then Vulkan, then
D3D12, since AOFX effects run only on the device gpe shares and NVENC and NVDEC
take CUDA's. A build whose gpe is Vulkan's (`GPE_BACKEND_WANTED=Vulkan`) tries
Vulkan first for both. `ATHENEA_BACKEND`, or `athenea --backend` before the
subcommand, overrides the order for every device the run opens: on Windows,
`--backend cuda` is the compatibility setting that draws on CUDA as 0.5.0 did.

What differs between them, in practice:

- **Ray tracing.** Metal has inline ray queries and acceleration structures
  but no ray-tracing pipelines, so the hardware route that needs a pipeline is
  unavailable and `athenea info` says so. CUDA has the pipeline (OptiX, given
  its headers and a driver that loads it) and no ray queries. The path tracer
  and every bake trace on CUDA through the scene's compute BVH, in a compute
  kernel: a path traced kernel compiles in minutes the first time (seven to
  fifteen on an RTX 3070 laptop, by what else the machine is doing) and comes
  from the shader cache after that, where its OptiX pipeline took over twenty
  minutes and 25 GB of host memory, and failed without them. CUDA under WSL2,
  which does not load OptiX, bakes the same way.
- **The denoiser.** On Metal, Open Image Denoise runs on the engine's own
  queue. On Vulkan it runs through CUDA with imported memory.
- **Half precision.** Reported by `athenea info`; where it is absent the engine
  keeps float buffers and nothing else changes.
- **WebGPU** (a `*-webgpu` build, `ATHENEA_BACKEND=webgpu`) is Dawn, the
  WebGPU of Chrome, on Metal or Vulkan underneath. It is there to run the
  browser's backend natively: no ray queries, no acceleration structures, no
  denoiser, no wave operations, and shaders compiled to WGSL. Today the splat
  raster's kernels compile to WGSL; with `ATHENEA_WEBGPU_WEB_LIMITS` the
  projection and the decode do not fit a browser's storage-buffer limit yet
  (docs/decisions.md, "WebGPU").

### 1.5 Exit codes, and where an error is printed

Every subcommand prints its errors to standard error and exits with `1`,
except when the GPU ran out of memory, which exits with `3` and says what to
ask for less of: the one failure a script can do something about by trying
again later or smaller. A successful run exits with `0`. There are no other
codes: a pipeline should test the exit status and read stderr, not parse
stdout, which carries the report — timings, counts, the path written.

Out of memory is handled before it is reported. A frame that fails with it
gives back what the engine makes again on demand (the rasteriser's grown
buffers, the ray tracers' structures, the denoiser), gives up one thing more,
and is tried again once: splat shadows first, then a level of detail at a time
(a LOD group's next coarser level, a streamed asset's cut at twice the pixels
and half its streaming budget), up to four. Each step is a warning naming
what it gave up. Only a frame that still fails is the command's error.

`-v` (or `--verbose`) before the subcommand turns on debug logging, which goes
to stderr as well. `--backend <order>` before the subcommand sets
`ATHENEA_BACKEND` for the run (§1.4).

## 2. The command line

An invocation is `athenea [-v] [--backend <order>] <subcommand> [options]`. Every subcommand is listed
below with its full option table.

### 2.1 `athenea info` — the device, and what it can do

Its first line is the version, as `athenea --version` prints it: the project's
own, and the tag `vX.Y.Z` the build came from when it came from a release
(`CHANGELOG.md`).

| Option | Value | Default | Notes |
|---|---|---|---|
| `--backend` | `metal` \| `cuda` \| `vulkan` \| `d3d12` \| `webgpu` | the platform's preference | one backend, not a list; `webgpu` only in a build with `ATHENEA_WEBGPU` |

Prints the backend and adapter, whether it rasterises, traces rays by pipeline
and by ray query, whether it has timestamps, half and unified memory, the
Slang version, the shader directory in use, the MaterialX version, the
denoiser, whether OpenColorIO is compiled in, and how many TBB libraries are
loaded in the process. That last line is a test of its own: two TBBs in one
process is a defect.

```sh
athenea info
```

### 2.2 `athenea render` — splat files to an EXR

| Option | Value | Default | Notes |
|---|---|---|---|
| `--splats` | paths ‹repeatable› | — | `.ply`, `.splat`, `.spz`, `.sog`, `.athc`, `.athz` |
| `--points` | paths ‹repeatable› | — | `.ply`, `.xyz`, `.txt`, `.pts`, `.csv`, COLMAP `points3D.txt`/`.bin` |
| `--technique` | `raster` \| `rt` \| `rt-hw` \| `rt-bvh` \| `reference` \| `reference-rt` | `raster` | `reference*` are the GPU ground truth, slow by design |
| `--point-route` | `raster` \| `discs` | `raster` | |
| `--point-size` | number | `0.01` | world units, or pixels with the next flag |
| `--point-pixels` | flag | off | read `--point-size` as pixels |
| `--edl` | number | `0` | eye-dome lighting strength, raster route |
| `--surface` | number | `0` | surface-splatting depth slack, raster route |
| `--eye` | 3 numbers | the target plus 1.2 of the scene's extent in z | |
| `--target` | 3 numbers | the centre of every cloud's bounds; of their core -- the central 96% of the splats on each axis -- where the whole box is over four times its size (a capture's far outliers) | the far clip reaches past the whole box from the eye either way |
| `--up` | 3 numbers | `0 1 0` | |
| `--rotate-x` | 1 number | none | degrees, applied to every cloud; COLMAP clouds want `180` |
| `--scale` | 3 numbers | none | applied to every cloud |
| `--focal` | number | `35` | mm, with a 24.576 mm aperture |
| `--size` | `WIDTHxHEIGHT` | `1920x1080` | |
| `--near` | number | `0.01` | scene units |
| `--degree` | 0..3 | `3` | cap on the harmonics evaluated |
| `--lod` | number | `0` | pixels a merged cell may span; 0 draws every splat |
| `--lod-dissolve` | 1..16 | `1` | the cut staggered: each merged cell switches at `--lod` × this^(h − ½), h hashed from the cell; 1 is one threshold |
| `--lod-budget` | integer | `0` | the most gaussians a frame's cut draws; over it the cut goes coarser until it fits, and what the view does not show is left out. 0 is no limit |
| `--lod-thin` | 0..64 | `0` | with `--lod-budget`: a finest cell's splats drawn in part while it spans under this many thresholds, down to a thirty-second where it is drawn merged; up to 1 is every splat |
| `--lod-morph` | 0..16 | `0` | the cut morphed: a gaussian is drawn toward its parent from this many of the parent's thresholds, fully at one; up to 1 is no morph |
| `--stream-budget` | integer | `0` | `.athc`: splats kept on the device; 0 reads the file whole |
| `--no-antialias` | flag | off | drop the Mip-Splatting 2D filter compensation for every cloud, over what an `.spz` says |
| `--neural` | path | — | a `.athn` (§2.3.2, §8.2): the cloud's colours from its latents and their network rather than from its harmonics. One `--splats` file, the one the `.athn` was fitted to, and no `--lod`; raster only |
| `-o`, `--output` | path | `out.exr` | half RGBA plus a `Z` channel |

Checked while it runs, not while it parses:

- a `.athc` needs `--lod`; without it the file is refused;
- `--lod` needs `--technique raster` and no points;
- the non-raster techniques refuse points;
- something must be given: `--splats` or `--points`.

```sh
athenea render --splats capture.ply --size 1920x1080 -o shot.exr
```

### 2.3 `athenea bench` — the same frame, timed

Takes every option of `athenea render` except `-o`, and adds:

| Option | Value | Default | Notes |
|---|---|---|---|
| `--repeat` | integer | `20` | frames drawn |
| `--stages` | flag | off | wait after each stage so each is timed separately; slower, and the reason the numbers differ from a real frame |
| `--features` | 8, 16 or 32 | off | with `--neural`: the cloud's features blended and decoded once a pixel rather than its colour decoded once a gaussian, to time it; the pixel's network is untrained, so the frame is not one to look at |
| `--trace` | flag | off | the frame keeps its trace -- the four heaviest gaussians of each pixel, 44 bytes a pixel -- so that what it costs is timed; raster only |

Writes no image. With `--stages` it reports the project, depth sort, counts,
emit, tile sort and blend times separately.

### 2.3.1 `athenea lift` — a mask on some cameras' frames, as the matte another camera sees

A mask made over one or more frames of a cloud is carried to its gaussians, and
the frame of another camera is written keyed by it: what the gaussians inside
the mask cover there, and nothing else. No mesh and no chroma are involved; the
cloud's own blend weights say which gaussians each masked pixel was made of.

| Option | Value | Default | Notes |
|---|---|---|---|
| `--splats` | paths, required | — | `.ply`, `.splat`, `.spz`, `.sog`; several are one scene |
| `--from` | `x y z`, repeatable | — | a camera the mask is made on; at least one |
| `--mask` | paths | — | one EXR a `--from`, of the frame's size: its red channel, 1 inside the mask |
| `--rect` | `left bottom right top` | — | instead of `--mask`: the same rectangle of every `--from` frame, in fractions of the frame from its bottom left corner |
| `--eye` | `x y z`, required | — | the camera the matte is drawn for |
| `--target` | `x y z` | the clouds' centre | what every camera looks at |
| `--up` | `x y z` | `0 1 0` | |
| `--focal` | mm | `35` | every camera's |
| `--size` | `WIDTHxHEIGHT` | `1920x1080` | every frame's |
| `--degree` | 0..3 | `3` | harmonics kept |
| `--hard` | flag | off | a gaussian is in the mask or out of it, rather than in it by the share of its weight the masks covered |
| `--threshold` | 0..1 | `0.5` | `--hard`: that share |
| `--matte-by-trace` | flag | off | read the matte off the `--eye` frame's trace (the four heaviest gaussians of a pixel, and a guess for the rest) rather than have the frame's blend sum it over every gaussian, which is the default and keeps no trace |
| `--by-trace` | flag | off | lift through each frame's trace (the four heaviest gaussians of a pixel) rather than while blending (all of them) |
| `--turn` | integer | `0` | also this many frames of the `--eye` camera going once round the target (about y), each keyed by the same lift: `<output>_NNN.exr` |
| `-o`, `--output` | path | `lift.exr` | the `--eye` frame, premultiplied by the matte, with the matte as its alpha, and its depth |

After the frame is written the command says how much the key shimmers as the
camera goes by: three frames half a degree apart round the target, the middle
against the mean of its neighbours, for the keyed frames and for the whole
frames (relMSE, p99 and the largest difference in 8-bit code values).

A gaussian no `--from` camera saw has no opinion, and is taken to be in the
mask as far as the others of its pixel are: a mask made from one side leaves
the far side to that guess, and more `--from` cameras are what removes it.

### 2.3.2 `athenea neural-fit` — a cloud's harmonics learnt by a latent a gaussian and one network

Fits a neural appearance to a cloud and says how near it came: the cloud drawn
by its harmonics, from cameras over a sphere round it, is what the cloud drawn
from eleven numbers a gaussian and a network of 1008 weights is moved towards.
The geometry is not touched. `--save` writes the fitted appearance; `-o`,
three frames to look at.

| Option | Value | Default | Notes |
|---|---|---|---|
| `--splats` | path | — | one `.ply`, `.splat`, `.spz` or `.sog`; this or `--pictures` |
| `--pictures` | path | — | instead of `--splats`: a manifest of one mesh baked into the same gaussians under several suns, and a lit fit to those (below) |
| `--steps` | integer | `3000` | a camera each; the error and the held-out measure are printed ten times on the way |
| `--size` | `WIDTHxHEIGHT` | `960x540` | of the frames fitted and of those measured |
| `--target` | `x y z` | the cloud's centre | what every camera looks at |
| `--up` | `x y z` | `0 1 0` | y or z up |
| `--distance` | number | 1.4 times the cloud's largest side | every camera's distance from the target, in the cloud's units |
| `--focal` | mm | `35` | |
| `--degree` | 0..3 | `3` | the harmonics being learnt |
| `--held-out` | integer | `8` | cameras the fit never uses, measured before and after |
| `--rate-features` | number | `0.01` | Adam's rate for the features |
| `--rate-base` | number | `0.002` | for the base colours |
| `--rate-weights` | number | `0.004` | for the network |
| `--rate-decay` | number | `1` | what the three rates have fallen to by the last step, as a factor, step by step; `0.1` is what a long fit wants |
| `--view-smooth` | number | `0` | how hard each gaussian's colour seen a degree off is held to its colour, as a multiple of what a pixel's error weighs; `0` does not hold it and saves the second evaluation. `64` took the colour's shimmer down 1.6 times on the pawn at no measured cost in quality |
| `--split` | flag | off | two networks of the same shape rather than one: the first is never told the view, so what it says of a gaussian is the same from every camera, and the second gives what the view adds. 2016 weights where one network is 1008, two evaluations a gaussian, and saved in a `.athn` as such (`--save`); `--load` takes an appearance as it was saved |
| `--reached` | `ray` or `map` | — | `--shadows`: the neural cloud is also given what reaches each gaussian from the light, and its colour is its answer times that. `ray`: the transmittance the engine's shadow ray finds, so every frame by it casts those rays. `map`: read from the cloud's shadow map from the sun, built with no ray; what the cloud should be is still the rays' |
| `--map-side` | integer | `2048` | `--reached map`: the shadow map's texels a side |
| `--map-coefficients` | 1, 3, 5 or 7 | `7` | `--reached map`: the map's total optical depth and its Fourier pairs |
| `--map-bias` | world units | `0` | `--reached map`: how far behind a texel's nearest caster a receiver still stands on it; 0 is 2% of the slab |
| `--map-spread` | number | `0` | `--reached map`: each gaussian reads the map at its centre and at four points this many of its own standard deviations along its two longer axes, each at its own depth, and is told the mean (the centre counts twice); `0` reads the centre alone. `3` is where the pawn's error against the path tracer was least |
| `--load` | path | — | a `.athn` to start from; with `--steps 0` it is only measured |
| `--save` | path | — | writes the fitted appearance as a `.athn` (§8.2), which `athenea render --neural` draws the cloud by |
| `--relight` | flag | off | fits a lit neural cloud instead: what it should be is the engine's own relighting of the cloud (its colours as what it is made of, no shadow) under a sun from a different direction each step, and the held-out cameras are measured under suns the fit never used |
| `--sun` | number | `3` | `--relight`: the sun's intensity |
| `--turn` | integer | `0` | `--relight` with `-o`: this many frames of a sun going once round the cloud, forty degrees up, from the first held-out camera, as `<prefix>_turn_engine_NNN.exr` and `_turn_latents_NNN.exr` |
| `--shadows` | flag | off | `--relight`: in what the cloud should be, the sun casts the cloud's shadow on itself (a ray a gaussian, through the cloud's own gaussians); needs a device that traces rays. The neural cloud is still told only where the light comes from |
| `-o`, `--output` | prefix | — | writes `<prefix>_harmonics.exr`, `_base.exr` and `_latents.exr`: the first held-out camera's frame by each; with `--relight`, `<prefix>_engine_sun0..2.exr` and `_latents_sun0..2.exr`, that camera under three held-out suns |

The measures are those of `athenea compare` against the harmonics' frame, the
mean over the held-out cameras: relMSE, the 99th percentile in 8-bit code
values, and the largest difference of any of them. With `--relight` the same
measures are also taken under three suns of three colours at once, against the
engine's relighting under those three (and `-o` writes `_engine_three.exr` and
`_latents_three.exr`).

**`--pictures`: fitted to what the path tracer baked.** The manifest is a text
file, a line a cloud: `train` or `held` (or `base`, below), the sun's turn about y and then about
x in degrees (a distant light shining down its own -z, as
`xformOp:rotateY`, `xformOp:rotateX` author it), and a USD file beside the
manifest -- the same mesh converted by `athenea mesh2splat` under that sun, so
every file holds the same gaussians with that sun's light, bounces and
shadows, in their harmonics. A lit neural cloud of those gaussians is told each
`train` sun and moved towards its cloud, and is measured against the `held`
clouds, whose suns it was never shown, from the held-out cameras. `--reached
map` gives it the cloud's shadow map from each sun; there is no ray here, so
`--reached ray` and `--shadows` do not apply. A `base` line (its two angles
not read) names the same gaussians converted with `--no-bake`: the neural
cloud's base colours then start as the material's own rather than as the first
cloud's, which is that sun's picture of them -- where the two hold the same
gaussians, which a bake that dropped some does not, and the line is then refused. `-o` writes
`<prefix>_picture_sun0..2.exr` and `_latents_sun0..2.exr`.

### 2.3.3 `athenea wall-fit` — a cloud taught what a wall of light does to it

An LED wall is a light whose picture is known every frame. Each gaussian learns
where on the wall it reads that picture, how wide and how much -- `--lobes`
reads of six numbers each -- and is then lit by whatever the wall shows with
one filtered read a lobe, no light sampled and no ray. What it learns from is
the path tracer: the same mesh baked into the same gaussians with one texel of
the wall lit at a time. The manifest's first line is the wall, in the cloud's
space, and then a line a texel:

```
wall W H  cx cy cz  ux uy uz  vx vy vz  halfU halfV
patch <texel> <file.usda>
```

`W` x `H` texels; the centre; the unit axes along the picture's u and v; half
the wall's size along each. Texel `y * W + x`, the bottom row first, is the
cloud `athenea mesh2splat` baked under a `RectLight` standing where that texel
is. Every texel wants its cloud, and every cloud the same gaussians.

| Option | Value | Default | Notes |
|---|---|---|---|
| `--patches` | path | — | the manifest; required |
| `--steps` | integer | `4000` | a camera each |
| `--size` | `WIDTHxHEIGHT` | `960x540` | of the frames fitted and measured |
| `--target` | `x y z` | the cloud's centre | what every camera looks at |
| `--distance` | number | 1.4 times the cloud's largest side | in the cloud's units |
| `--focal` | mm | `35` | |
| `--up` | `x y z` | `0 1 0` | `0 0 1` for a stage whose z is up |
| `--lowest` | number | `-0.25` | the lowest a camera stands: its height over the target as a share of its distance, negative for below it. A cloud on a floor wants it above zero; the highest is `0.9` |
| `--held-out` | integer | `4` | cameras the fit never uses |
| `--lobes` | integer | `1` | reads a gaussian keeps; six numbers each |
| `--start-level` | number | the widest level but one | how wide a read starts, as a level of the wall's mip chain |
| `--start-gain` | number | `0.05` | how strong a gaussian's reads start, together |
| `--rate-uv` | number | `0.002` | Adam's rate for where a read is, in walls a step |
| `--rate-level` | number | `0.01` | for how wide it is |
| `--rate-gain` | number | `0.01` | for the log of its gain |
| `--rate-decay` | number | `0.1` | what the rates have fallen to by the last step |
| `--whole-every` | integer | `1` | one step in this many is fitted to a whole picture -- a colour a texel, a colour a block, a few texels lit -- whose frame is every texel's cloud drawn and summed, so it costs a frame a texel; the others to one texel alone. `0`: single texels only |
| `--grid` | integer | — | in place of reads, a weight for each texel of this level of the wall and a gain a channel: `0` the wall's own texels, `1` half as many a side. What a matt thing wants; `--lobes` is then not read |
| `--show` | path | — | an EXR the fitted wall then shows, the wall's texels times a power of two a side (a wall of 8 x 4 shows 128 x 64): the reads or the grid stay as fitted and read a finer picture. Measured as the others are, and with `-o` written as `<prefix>_shown0..2_picture.exr` and `_wall.exr` |
| `--frozen` | flag | off | every read is the whole wall's mean and only its gain is learnt: the wall as a light with no picture, to compare against |
| `-o`, `--output` | prefix | — | `<prefix>_<picture>_picture.exr` and `_wall.exr` for ramp, checker, random, window and white, from the first held-out camera |

The measures are `athenea compare`'s, over five whole pictures the fit is never
shown (a ramp, a checker, a colour a texel, a bright window on a dim wall, all
white) from the held-out cameras, against the baked clouds summed times each
picture's texels. The last lines are a frame's time with and without the wall,
and a still frame's: the camera and the cloud as they were and the wall showing
another picture, which keeps the last frame's geometry and redoes colours and
blend alone, held against the same picture's frame drawn whole.

### 2.3.4 `athenea neural-scene` — a scene kept in pieces

A scene too large to convert, fit or hold as one cloud is kept as a directory,
`<name>.aths` (§8.2): a manifest and, a piece, its gaussians and the neural
appearance they are drawn by. A piece is whatever is converted and fitted on
its own -- a floor of a building, a prop -- and each has its own network.

```sh
athenea mesh2splat stage.usda --prim /root/floor1 -o floor1_gs.usda --no-camera
athenea neural-scene add    hall.aths --id floor1 --cloud floor1_gs.usda --prim /root/floor1 --up-axis Z
athenea neural-scene camera hall.aths --name door --eye 8 0 1.7 --target 0 0 2
athenea neural-scene fit    hall.aths --steps 3000
athenea neural-scene render hall.aths --camera door --compare -o door.exr
athenea neural-scene info   hall.aths

# A render whose result is the scene, found as it gathers; the picture is made of it afterwards.
athenea neural-scene shoot  stage.usda hall.aths --views views.txt --focal 20
athenea neural-scene render hall.aths --camera door -o door.png          # or .exr
athenea neural-scene render hall.aths --camera door --at 0 -o then.png   # the scene as it stood
```

| Subcommand | What it does |
|---|---|
| `add` | copies a piece's cloud into the scene (`pieces/<id>.<ext>`), uploads it once to count it and take its bounds, and writes the manifest; a piece of the same `--id` is replaced, its revision goes up and its appearance is dropped, being of other gaussians. The first `add` makes the directory |
| `camera` | a named view in the manifest; one of the same name is replaced |
| `fit` | each piece's harmonics learnt by a latent a gaussian and the piece's own network, a piece at a time; writes `pieces/<id>.athn` and the measures into the manifest after each piece, so a fit that stops keeps the pieces it finished |
| `render` | every piece from one view, each by its appearance where it has one and by its harmonics where it has none. Prints how much of the view the scene holds -- the frame's mean cover -- and the EXR's `A` is that cover a pixel: the mask of what is known from there, for whoever renders or fills the rest |
| `look` | one camera's look at one time: the frame is drawn and every gaussian that gave it something is found, stamped with this look where no look had seen it. Writes `pieces/<id>.seen` and the look into the manifest's `snapshots`, and prints how many gaussians it saw, how many were new and how many the scene already held |
| `discover` | a piece made from a frame: any renderer's frame through a known camera, an EXR with `R`, `G`, `B` and its view depth as `Z`, becomes a gaussian a pixel -- a disc in the pixel's surface, in the world -- for every pixel whose surface the scene, drawn through that camera, does not already hold. Writes `pieces/<id>.ply`, the piece (`origin` discovered) and the look's snapshot; prints how much of the frame the scene already held, and the scene through that camera against the frame. It makes the scene where there is none. Before it adds, it takes out: where the scene has a surface nearer than the frame's, or something where the frame has nothing, what stood there has moved or gone, and the gaussians most of whose weight fell on those pixels are stamped gone (`pieces/<id>.gone`) and drawn by nothing after |
| `shoot` | a USD stage path traced into the scene: the render's result is gaussians and no picture. Each is as wide as its pixel is at its distance (twice as far, twice as wide), a disc in its surface stretched only along the way the surface falls from the eye, and of its surface's material: an opaque thing carries its metal's share and its roughness; a surface that lets the eye through gives two gaussians -- the pane itself, thin of opacity, with its transmission, its index and whether it is a sheet, and where the bent ray ends what is seen through it, with the light it sent before the glass tinted it; a solid of glass, which is a lens, gives one, opaque: the picture the look saw in it and, beside it, what it is made of (its transmission, its index, the tint of a crossing, its normal), laid over by finer ones as looks come nearer like any surface -- what it shows from another eye is `render --glass`'s to work out. They are found while the render gathers: a first look at cells of `--coarsest` pixels a side as soon as each cell has the paths a pixel will end with, then finer looks, each taking out the coarser gaussians it replaces; the last waits for the frame to be whole (and denoised). Every look is a snapshot with its time, its paths and its footprint, and its gaussians a piece `pieces/<view>_t<time>_f<footprint>_s<snapshot>.athg`. What a look sees through -- something that moved -- is stamped gone as `discover` does, and nothing leaves the disk. Each frame is stored as it is made (`frames[]` in the manifest). The device holds what a view sees of the scene and no more: a view drops the pieces its frustum does not meet and reads from the disk the ones it meets that are not there, so a scene is not bounded by the device's memory, which also holds the stage, and a camera a step on reads nothing. A frame's coarse looks end with its last: what is left of their pieces is stamped gone when the look at one pixel is in |
| `bake` | the scene as it stood at a snapshot (`--at`, `--snapshot`; as it stands without either), frozen into a `.athc`: every gaussian standing then, as one cloud, with the engine's levels of detail built over it, for `athenea render --lod`, a stage or a stream. Only a render's pieces (`.athg`). A `.athc` keeps a gaussian's disc, colour and shading normal and has no room for when it came or went nor for its material: it is what a scene is handed on as, not what it is kept as |
| `export` | the scene as standard splat files for a viewer on the web: the gaussians that are the finest standing (at `--at` or `--snapshot`; as it stands without either), as SPZ version 3 with no harmonics above the first, in parts of no more than `--part` gaussians -- `<stem>_NNN.spz` -- and `<stem>.json` naming them with the scene's box, its up axis and its cameras. Positions are the scene's own, in its unit and its axes: a viewer turns and scales them. Some 9 bytes a gaussian |
| `info` | the manifest, read; no device |

| Option | Of | Value | Default | Notes |
|---|---|---|---|---|
| `--id` | `add` | name | — | letters, digits, `_` and `-`: it is a file's name |
| `--cloud` | `add` | path | — | a USD ParticleField (`athenea mesh2splat`) or a `.ply`, `.splat`, `.spz`, `.sog` |
| `--prim` | `add` | path | — | where the piece came from in the source stage; recorded, not read |
| `--name`, `--up-axis`, `--meters-per-unit`, `--source`, `--licence` | `add` | | the directory's stem, `Y`, `1`, —, — | the scene's own; any `add` may set them |
| `--origin` | `add` | `converted`, `discovered` or `generated` | `converted` | where the piece came from: geometry converted whole, what a camera saw, or what another system filled in |
| `--found-by`, `--time` | `add` | name, number | —, — | the camera that found the piece and when; with `--time` the piece joins the scene's snapshot of that time and camera |
| `--name`, `--eye`, `--target`, `--up`, `--focal` | `camera` | | —, —, —, the scene's up, `35` | |
| `--piece` | `fit` | id | every piece | repeatable |
| `--steps` | `fit` | integer | `3000` | a piece |
| `--size` | `fit`, `render` | `WIDTHxHEIGHT` | `960x540` | |
| `--held-out` | `fit` | integer | `8` | cameras a piece is measured from and never fitted from |
| `--rate-decay` | `fit` | number | `0.1` | |
| `--view-smooth`, `--split` | `fit` | | `0`, off | as `athenea neural-fit`'s (§2.3.2) |
| `--camera` | `render` | name | the manifest's first | or `--eye` and `--target` (with `--up`, `--focal`) for a view of its own |
| `--harmonics` | `render` | flag | off | every piece by its harmonics |
| `--views` | `render` | path | — | a walk: a file of views, `NAME EX EY EZ TX TY TZ [UX UY UZ]` a line (`athenea stage --cameras`' own), each written as `<-o>_NAME.exr` from the scene loaded once; `--focal` is every view's. Prints a frame's time, the least and the mean, the clock waiting for the device. Without `-o` nothing is written and the walk is only timed: a frame of 3840 x 2160 is some 60 MB, and a walk of them fills a disk |
| `--discovered` | `render` | flag | off | only the gaussians the looks have found: the scene as it is known. A piece no look has been taken of is not drawn |
| `--up-to` | `render` | integer | `0` | `--discovered`: only the looks up to this one, counted from one in the order of `snapshots`; `0` is all of them |
| `--at`, `--snapshot` | `render` | time, integer | —, — | the scene as it stood: at a time, the last snapshot taken by then; or a snapshot of the manifest's, counted from one. The pieces that had come in by it, less the gaussians that had gone by it. Without either, the scene as it stands now |
| `--frame` | `render` | integer | — | a frame the scene stored (`shoot`), counted from one: drawn again through its camera, at its size, from the scene as it stood when its last look was in. In place of `--camera`, `--size` and `--snapshot` |
| `--lod` | `render` | pixels | `0` | levels of detail: the scene cut for the view. A gaussian narrower than this on the screen is drawn in place of the finer ones later looks laid over it, and those only where what they were laid over is wider; `0` draws the finest everywhere. `1.2` to `1.5` is a gaussian about a pixel wide; `2` and over is a picture drawn with gaussians that wide. The cut is gathered into one cloud, whatever the scene's pieces: what is not drawn is not handed to the rasteriser. With `--views` each view is cut for itself |
| `--budget` | `render` | gaussians | — | levels of detail by a count, in place of `--lod`: the finest threshold that draws no more than this many gaussians from the view, read off a histogram every piece in view adds its gaussians to (256 thresholds, sixteen to the octave from an eighth of a pixel) with no cut made to find it. Prints the threshold and what it draws, which is within a few hundredths under the budget. With `--views`, each view's own |
| `--morph` | `render` | share | `0` | `--lod`, `--budget`: a gaussian is moved towards what it was laid over -- its width, its colour, its opacity given up as it comes to lie over its neighbours -- across this share of the threshold above the point where that is drawn in its place, so that the cut steps between two pictures all but the same as the eye draws off. It softens a still by as much as it moves: `0.25` to `0.5` for a camera that moves, `0` for a still |
| `--glass` | `render` | flag | off | solid glass shows what it bends and mirrors of the scene from each view, in place of the picture the look that found it saw. What a glass gaussian is made of is its own -- its transmission, its index, what a crossing tints, its normal, all in its record -- and its colour is worked out a view: the eye's ray mirrored at it and bent through the glass to its far face and out, each reading the first gaussian of the scene it meets that is not glass. The scene is then drawn as one cloud whatever `--lod` says (with none, the finest there is), with the pieces outside the view too, since the glass may show them; a ray that meets nothing keeps the stored picture. A sheet (a pane) bends nothing and is blended as before. Needs a scene `shoot` made (records of 30 floats) A polished metal (metallic from a half, roughness to 0.12, the bound of an export's mirrors) is shown the same way as a mirror: what stands along the mirror direction, times what the metal reflects -- its base colour head on, white at grazing -- which `shoot` keeps in the record where a glass keeps its tint; a scene shot before it did has none and its metal is a white mirror. The line printed a view counts the glass and the metal: `glass: N gaussians and M of polished metal; …`. |
| `--lamps` | `render` | file | none | lamps added to the scene with no path traced: a line a lamp, in the scene's units and UsdLux's radiometry (intensity times colour is the radiance, not normalised) -- `sphere x y z radius intensity r g b`, `spot x y z tx ty tz half-angle radius intensity r g b` (a sphere within a cone of that half angle, in degrees, about the line to `t`), `distant tx ty tz irradiance r g b` (`t` points towards it). Or a USD file (`.usd`, `.usda`, `.usdc`, `.usdz`): its `SphereLight`s (radius, intensity, exposure, colour, the cone of a `ShapingAPI`, placed by the prim's transform) and its `DistantLight`s (the irradiance its radiance lays over its angle), in the scene's own space; a light of another kind or a normalised one is left out, and the line printed says how many. Each gaussian that is neither glass nor a polished metal gains its surface's base colour times what the lamp sends there, where rays to the lamp meet nothing of the scene, and what that light bounces on to once, gathered off the scene's own gaussians; a highlight towards the view's eye (GGX at the gaussian's roughness: 0.04 head on for what is not metal, the base colour for a rough metal, which has no matt share); glass and mirrors then show the room so lit. Wants a scene that keeps base colours (`baseColour` in its manifest: shot from 15 Nov 2026 on); draws the cut `--glass` draws |
| `--lamps-only` | `render` | flag | off | with `--lamps`: without the light the scene was found under |
| `--group` | `render` | `NAME=LEVEL` or `NAME=R,G,B`, repeatable | every group at 1 | the level of a group of lights the scene keeps a layer of (`shoot --light-group`): the scene drawn is its own light and each group's times its level, a channel at a time with three numbers. `*` names every group not named (`--group "*=0"`: the scene's own light alone). Light is linear, so a level is exact: nothing is traced. `render`, `--frame`, `--frames`, and `export` (its own `--group`); not `bake`, which reads the scene's own light |
| `--matte` | `render` | `NAME=PRIMPATH`, repeatable | none | beside the picture, a matte by object: what the gaussians made from the stage's prims at or under the path cover of each pixel, by the picture's own blend -- soft at an edge, and less by what stands in front. Written as `<picture's stem>_matte_NAME` with the picture's extension (with `--views`, `<prefix>_VIEW_matte_NAME`): an EXR holds the coverage, 0 to 1, in R, G, B and A, with the frame's depth as `Z`; a `.png` is the picture of it, display-encoded. A name said twice is the paths together; `/` is every prim the scene names. Wants `-o` and a scene that keeps its gaussians' prims (`prims` in its manifest: shot from 16 Nov 2026 on) and fails on a path that names none of them. What was seen through a pane of glass is named by no prim, and a pane covers what its own opacity is. With `--glass`, `--lamps`, `--lod`, `--budget`, `--snapshot`, `--at`; not with `--frames` |
| `--lamp-shadow-rays` | `render` | count | `8` | with `--lamps`: rays from a gaussian to each lamp, to points over the disc the lamp shows it; `1` is one ray to its middle, a hard shadow. 1 to 32 |
| `--lamp-bounce` | `render` | count | `16` | with `--lamps`: rays a gaussian gathers the lamps' light off the scene with, by the cosine about its normal, each reading the lamps' direct light on the first gaussian it meets: one bounce. `0`: the direct light alone |
| `--no-antialias` | `render` | flag | off | the scene drawn without the 2D filter's compensation whatever its manifest says. A scene shot with discs a cell wide reads worse so (22.8 dB for 24.3 through its own camera); it is for looking at what the compensation takes |
| `--made-spread` | `render` | float (pixels) | the manifest's `spread` | the standard deviation the scene's discs were made at, in pixels of the eye that found each. A scene drawn without the compensation pays it only where a disc projects narrower than that: opaque from where it was found, averaged with its neighbours from further or at fewer pixels. 0: no disc pays, however small it is drawn |
| `--surface-nearest` | `render`, `shoot` | float, 0..16 | `1` | a surface's gaussians at a pixel share its colour by how near their centres are to the pixel, and not by the order they are blended in: opacity times exp(-this x (d² - the least d²)), d in pixels, over the gaussians that follow one another within 5 % of a depth. `0` is the blend by the order, which leaves a scene a part of a pixel aside of the frames it was made of. Set only for a scene a shoot made |
| `--by-frame` | `export` | flag | off | a part a rendered frame, in the frames' order, each holding what that frame found and still stands: the scene in the order it grew, which a viewer plays back. In place of `--part` |
| `--levels` | `export` | gaussians, comma separated | — | levels of detail beside the scene, for a device that cannot draw the finest: a budget each, coarser one after another. A level is the scene whole, cut at a width in the scene's own units -- a gaussian up to that wide drawn in place of the finer ones later looks laid over it -- and the width is the finest that draws no more than the budget. Written `<stem>_lodK_NNN.spz` in parts of `--part`, with no frames; a budget the scene already meets writes nothing. Where no look left anything coarser, a level holds what there is and may be over its budget: a budget under what the coarsest cut draws (within a quarter of it; further under, the level is not written) is given the finest width that draws within a twentieth of the coarsest cut, not the widest cells |
| `--history` | `export` | flag | off | with `--by-frame`: the scene as it stood at every frame, for a stage that moves. What a frame found is set apart by the frame from which it no longer stands: what stands to the end is the part, as without the option, and what a later frame took out (the thing moved, the light changed) or laid finer gaussians over goes in one file of its own, `<stem>_NNN_history_000.<format>` (and one for its glass, one for its mirrors), named in the part's `history`: its gaussians in the order of the frame from which each no longer stands, and `spans` giving, a span, `[that frame, gaussians, glass, mirrors]` -- what stands at a frame is the file from the count of the spans already past on. `until` is the last of those frames. What went within its own frame is not written. Up to twice the files and several times the gaussians of a scene that stood still |
| `--format` | `export` | `spz`, `ply`, `glb` | `spz` | the parts' format: SPZ version 3, which a viewer on the web reads; INRIA's 3DGS PLY (62 floats a gaussian); or a glTF binary with `KHR_gaussian_splatting`. The same gaussians and the same index; PLY and GLB are whole floats, several times the size |
| `--part` | `export` | gaussians | `1200000` | the most a file holds; a part is a run of the scene's pieces in their order. 1.2 million are some 10 MB |
| `--exposure` | `export` | stops | `0` | on the scene's light before it is encoded: a file says a colour, and a viewer shows what it says |
| `--group`, `--own-light` | `export` | `NAME=LEVEL` or `NAME=R,G,B`, repeatable; a number | every group at 1; `1` | the scene handed on with its groups of lights at these levels, as `render --group` draws it, and its own light times `--own-light` (`0` with one group at 1 and `"*=0"` hands on that group's light alone). The layers of light the scene took again (`shoot --relight`) are in what is handed on, up to `--at` or `--snapshot`. Laid over each piece's records on the device before they are packed; a file handed on has one state of the lamps. For a viewer that changes them: the scene with every group off and each group alone are exports of the same options, so the same gaussians in the same order, and the scene's index names the groups (`"groups": [{"name", "stem"}]`, each stem another export's) -- `scripts/examples/neural-scene-viewer/export_groups.py` writes all of it, and the player there gives each group a level and a tint `export_groups.py --levels BUDGET[,BUDGET]` adds levels of detail to the scene, to each group and to the base colours -- the same gaussians in the same order a level, so a level takes its groups' light and the page's lamp as the whole scene does -- and, as `litLevels` in the index, levels of the scene with every group at 1, which is what the player draws first. The player draws the coarsest level first and reads the detail the device is to draw behind it, which takes its place when it is whole (`?progressive=0`: no coarse level first); `?base=URL` reads the scene's files from another address. `make_standalone.py --page index.html --vendor DIR -o FILE` writes the player as one HTML file with three, Spark and Spark's WebAssembly inside it (3.9 MB): served, it reads `./scenes/` as the page does; opened from a disk it asks for the scene's folder, a browser not letting such a page read the files beside it `export_groups.py --history` hands on the scene's history too (`export --history`), as it was found with its lamps on: what a frame found that a later one took out or refined, drawn only while the timeline is before that frame -- without it an earlier frame shows holes where the scene was later made finer The player keeps its view in its address and reads it back: `scene`, `detail` (`auto`, `full` or a level), `frame`, `ride=1` (the render camera ridden) and `light.<group>=<level>` for a group not at 1; while parts are read its status line carries a bar of the parts and gaussians of the load at hand |
| `--base-colour` | `export` | flag | off | each gaussian handed on with its surface's base colour as its colour, in place of its light (glass black): the same parts as the scene's own export, for a viewer that lights the scene with a lamp of its own (the index's `"base"` names this export's stem; `export_groups.py` writes both). Without `--exposure`: a base colour is a share, not a light. Wants a scene that keeps base colours |
| `--no-prims` | `export` | flag | off | the parts without which prim each gaussian was made from. Without the flag, a scene that names its prims (one shot since its gaussians keep them: `prims` in `scene.json`) is handed on with an `.ids` file beside every file of gaussians -- the part's, its glass's, its mirrors', a level's, a history's -- and `prims` in the index; a scene that names none writes neither, and so does one of more than 65535 prims, which says so. The same parts written again for a group of lights or for the base colours need none: `export_groups.py` asks those with the flag |
| `-o`, `--output` | `export` | path | — | with no extension: `<stem>_NNN.spz` and `<stem>.json` |
| `--frames` | `render` | two integers | — | the stored frames FIRST to LAST as pictures in one run, the scene read once and each piece the first time a frame wants it: `-o` is a prefix, written `<stem>_NNNN.png` or `.exr` |
| `--exposure` | `render` | stops | `0` | `-o` a `.png`: over the scene's light, before the standard view transform |
| `stage`, `scene` | `shoot` | paths | — | the USD stage, and the scene's directory: made, or added to |
| `--views`; `--eye`, `--target`, `--up`, `--camera` | `shoot` | | — | the views, a file of `NAME EX EY EZ TX TY TZ [UX UY UZ]` a line; or one view and the name it is kept under (`camera`) |
| `--focal`, `--size` | `shoot` | mm, `WIDTHxHEIGHT` | `35`, `960x540` | over a 24.576 mm aperture, as `athenea stage`'s |
| `--time`, `--times` | `shoot` | time codes | `0` | the stage's time; several are shot one after another through every view, each look finding what the last left and taking out what moved |
| `--grow`, `--grow-exposure` | `shoot` | path, stops | —, `0` | a file that grows: a path with no extension. When a frame is whole, what it found is written beside the others as `<stem>_NNN.spz` and the index `<stem>.json` is put in place again (written whole and renamed, so it is never read half written) with `growing` true; when the shoot ends, false. A viewer that reads the index again every few seconds shows the scene being made (`scripts/examples/neural-scene-viewer`: served beside a `scenes/` directory the stem points into, `?scene=<name>`). A part is not gone back to: what a later frame takes out of an earlier one stays in the earlier part |
| `--pyramid` | `shoot` | pixels | `32` | the widest cells of the levels a frame leaves above its last look, where it found surface the scene did not hold: cells of 2, 4, 8... pixels of the whole frame, each a gaussian the right width for an eye that far again. They are written refined (the last look's gaussians lie over them), are read by no look, and are what `render --lod` draws from far. A third as many gaussians again where a frame is all new; `1`, none |
| `--skip-held`, `--no-skip-held` | `shoot` | | off | no path is traced where the scene already holds the view's surface: the scene is drawn from the view before its paths, and a pixel whose first hit is at the depth the scene holds it (within `--tolerance`) takes the scene's colour. A pixel with anything of the scene before its surface, one held more than `--refine` times too coarse, one beside a pixel the scene does not cover and one whose first hit is elsewhere -- something moved, came or went -- are traced as ever. Only a view that takes its last look alone (`--covered-enough`), and not with `--relight` or light groups, which read every pixel's colour. A light that changed with nothing moved is seen only with `--repaint`, by `--probe` |
| `--probe` | `shoot` | pixels, 0..16 | `4` | with `--skip-held` and `--repaint`: one held pixel in this many each way is path traced, a different one each frame, and where a tile of them (four each way) reads apart from the scene by more than half the repaint, the tile and the eight around it are path traced whole; the frame is traced twice, its probes and then what they gave back. `0`: with `--repaint`, `--skip-held` does nothing |
| `--covered-enough` | `shoot` | 0..1 | `0.8` | a view the scene already covers this much of -- its frame's mean cover, drawn before a path is traced -- takes only its last look, at one pixel: the coarse looks are for a render with nothing yet to show. Over `1`, every view takes them all |
| `--free-each-frame` | `shoot` | flag | off | the scene leaves the device after every frame and the next reads back from the disk what it sees. Off, a view keeps on the device the pieces the last view held that its own frustum still meets, and reads only the others: a camera a step on reads nothing |
| `--time-step` | `shoot` | time codes | `0` | `--views`: each view of the file is this much later than the last, from `--time`: a sequence, a frame a line, the camera and the stage both moving |
| `--samples`, `--pass-samples`, `--bounces`, `--denoise` / `--no-denoise`, `--ray-margin` | `shoot` | | `16`, `8`, `4`, on, `athenea:rayMargin`'s | the path tracer's: paths a pixel in all and a pass, bounces, whether the whole frame is denoised before its last look, and how far a ray leaves a surface (§3). The paths are what a denoised frame needs; a build without Open Image Denoise, or `--no-denoise`, wants `--samples 64` or more |
| `--light-choice` | `shoot` | `power`, `reach`, `seen` | the engine's (`seen`) | what a path's one light a vertex is chosen by (`athenea:lightChoice`, §4) |
| `--coarsest` | `shoot` | pixels | `8` | the side of the first look's cells, a power of two; the looks go on at half of it down to one pixel. A look at cells of `f` waits for `samples / f²` paths a pixel, so every look's gaussians hold as many paths. `1`: one look, when the frame is whole |
| `--spread`, `--tolerance`, `--refine`, `--repaint` | `shoot` | | `0.5`, `0.06`, `1.5`, `0` | as `discover`'s, a disc's width in cells of the look. Half a cell is what a scene drawn without the 2D filter's compensation closes its surfaces with (below); a scene drawn with it (`--antialias`) wants `1` |
| `--antialias`, `--no-antialias` | `shoot` | flags | off | how the scene is drawn, by the looks and by whoever draws it after; kept in its manifest (`antialiased`). A new scene is drawn without the Mip-Splatting 2D filter's compensation: each gaussian is spread a third of a pixel and keeps its opacity, so a disc narrower than a pixel stays opaque. `--antialias` makes a new scene drawn with it, as a scene shot before 15 Nov 2026 is; `--no-antialias` turns it off for a scene that is there already |
| `--relight` | `shoot` | flag | off | for a stage whose light changes: each frame, before it is asked what the scene holds, every standing gaussian the frame shows at its own depth (within `--tolerance`) takes the frame's colour. Those gaussians keep their place and what they are made of; what is said is kept as a layer of light beside the piece, stamped with the frame's snapshot, and `render --at`, `--snapshot`, `--frame` and `--frames` lay over each piece the layers up to their time. The coarser gaussians a finer look was laid over are said anew too, so a level of detail follows the light. Not said anew: what lets light through and what the frame does not show. `export` hands on the scene with its layers laid over it |
| `--light-group` | `shoot` | name | none | the stage handed is lit by one group of lights alone (every other light off): each view is path traced whole and what every gaussian of the scene sends in it -- the finest and the coarser ones, glass as the rest -- is kept as that group's layer of light, a file a piece (`<cloud>.g.<name>.1`), written when every view is taken; of the views that show a gaussian, the nearest one's word stands. A stage with surfaces that glow has their light in every group's frame as it has it in the scene's own: a group named `dark`, shot with every light off (`--lights-off` the scope of them all), holds that light alone and is taken out once for each group drawn, at its level. The scene is not touched: nothing is made, taken out or said anew, and no frame is stored. The views should be the ones the scene was shot through. Shot again by the same name, the group is replaced. Letters, digits, `_` and `-` |
| `--light-groups` | `shoot` | `NAME=PATH`, repeatable; at most 8 names | none | the stage's lights at or under the prim path are the group `NAME` (a session opinion: `athenea:lightGroup`), and the groups are found with the scene, by the same paths: each frame's light is path traced once, the scene is made from what no group holds of it (the lights in none, what glows) and each group's share is kept as its layer, the files `--light-group` writes. No pass of a group's own, and no `dark` group: a light's share holds that light's alone. Each group's paths are a share of the frame's -- one light is chosen a path -- where a pass of its own gives the group every path. Not with `--light-group`. A path that matches no light is an error |
| `--groups-only` | `shoot` | flag | off | with `--light-groups`, over a scene already found: the stage's lights in no named group are switched off, each view is path traced once and every group's share of it is kept as that group's layer, the files `--light-group` writes; nothing of the scene is made, taken out or said anew and no frame is stored. Several lamps added to a scene, or shot again, for one path tracing of the walk, every path being one of theirs. A light's share holds no light of what glows: no `dark` group is wanted. The views should be the ones the scene was shot through The pass's frames need not be the scene's size: a gaussian reads the frame at its own middle, and frames of half the scene's `--size` a side read the same for a third of the time (decisions.md); smaller ones lose the surfaces' detail in the lamps' light |
| `--light-over-base` | `shoot` | flag | off | in a pass of groups over a scene found (`--groups-only`, `--light-group`): what a pixel sends is carried from that pixel's base colour to the gaussian's own base colour, which the scene keeps at its own detail, before it is kept as the group's layer -- so the pass's `--size` can be a quarter of the scene's a side and the surfaces' texture stays in the lamps' light; a shadow's edge is still as fine as the pass's frames. Not for a gaussian that lets light through, nor where the pixel's base colour is under 0.02; held to twice. The layer written is the same kind of file |
| `--scene-cache` | `shoot` | cells an axis, 0 to 512 | `0` (none) | the found scene is what a path's bounce meets: the light of the gaussians found so far (not glass, not mirrors) is kept as a mean a cell of a cube of this many cells an axis over the stage's bounds, a plane more a group of `--light-groups`; a path that leaves a surface by a broad lobe (not a mirror's or a glass's ray) and lands in a cell that holds light takes that light and ends there, the surface neither shaded, lit nor bounced off again. A cell that holds none: the path goes on as ever. A piece is added once, when a view has found it, so a view reads what the views before it found. It does not shorten a frame by itself -- a path that ends early waits for its neighbours in the kernel -- and is for a shoot of few `--bounces`, where it gives back part of the light the bounces not taken would have brought. The cells take 48 bytes each a plane on the device: 160 an axis is 197 MB a plane |
| `--lights-on`, `--lights-off` | `shoot` | prim paths, comma separated or repeated | none | which of the stage's lights light it: with `--lights-on` only those named (every other light the stage authors is switched off), with `--lights-off` all but those. A path names a light or a scope of them. For groups: the scene is shot with the lamps `--lights-off`, and each group with its lamps `--lights-on`. A stage left with no light on is lit by the engine's default lights, and the line printed says so |
| `--no-headlight` | `shoot` | flag | off | a stage that authors no light is left dark but for what glows (`athenea:headlight` off), where the path tracer lights it from each camera's eye. Implied by `--lights-on`, `--lights-off` and `--light-group` |
| `--turned` | `shoot` | 0..1 | `0.5` | the least a disc's facing is taken as: a disc is stretched along the way its surface falls from the eye by one over its facing, and by no more than one over this |
| `--inside-turned` | `shoot` | 0..1 | `0.25`; `0`: off | the same bound for a look's own gaussian whose four neighbouring pixels show its own surface in its plane: it is as long as its pixel lies on the surface, so the rows of a floor seen from far and aslant meet, and a level of detail that draws them in place of what nearer frames laid between them is not ruled with dark dashes. One at a silhouette keeps `--turned`. `0`, or a value not under `--turned`: every gaussian by `--turned` |
| `--pyramid-turned` | `shoot` | 0..1 | `0.1` | the same bound for a cell of the levels above a frame's last look (`--pyramid`) whose four neighbouring cells show its own surface in its plane: such a cell is as long as it lies on the surface, so a level of detail closes a floor seen aslant; a cell at a silhouette keeps `--turned`. `0`, or a value not under `--turned`: every cell by `--turned`. A scene found before it keeps the cells it has |
| `--laid-over-refined` | `shoot` | flag | off | a gaussian names as its parent -- what a level of detail draws in its place -- only what stands refined where it is made, not a wider gaussian that is still the finest there: such a one may be taken out by a later frame (a colour that changes with the eye, beside glass and lamps), and what named its width is then drawn by no level between the two widths (short dark dashes on a floor walked towards). With it no level has those holes, and more gaussians stand with no parent: the coarsest level the scene can write is larger (a 960x540 Sponza of 20 views: 505 467 where 211 654, so `export --levels 500000` is its coarsest cut). The scene whole is the same gaussians either way. Off until that floor is brought down |
| `--glass-opacity` | `shoot` | 0..1 | `0.05` | the least a pane covers of what is behind it, however clear. A pane covers what its darkest channel takes of the light through it, and is coloured by what the others keep over that, so that blended over the gaussian behind it gives the look's pixel back |
| `--name`, `--up-axis`, `--meters-per-unit`, `--source`, `--licence` | `shoot` | | the directory's stem, the stage's, the stage's, the stage, — | the scene's own |
| `--camera`, `--time` | `look` | name, number | —, — | a view of the manifest's and when; the pair is the look's snapshot, and a look taken again is the same one |
| `--views`, `--frames` | `discover` | path, directory | —, beside the file | several looks in one run, the scene kept on the device from one to the next: a file of views, `NAME EX EY EZ TX TY TZ [UX UY UZ]` a line (`athenea stage --cameras`' own), each with its frame `NAME.exr` and made the piece `look_NAME`, at times one after the last's from `--time` (0 where not given). In place of `--frame`, `--id` and `--camera` |
| `--frame` | `discover` | path | — | the frame: an EXR with `R`, `G`, `B` (linear light) and `Z`, the depth along the view; its size is the look's |
| `--id`, `--camera`, `--time` | `discover` | | —, —, — | the new piece's name, the view the frame was drawn through and when. The view is one of the manifest's, or `--eye`, `--target`, `--up`, `--focal` kept under that name; the focal length is over a 24.576 mm aperture, as `athenea stage`'s |
| `--tolerance` | `discover` | share | `0.06` | a pixel's surface is already held where the scene's depth through that camera is within this share of the frame's |
| `--repaint` | `discover`, `shoot` | share | `0` | a surface the scene holds at the frame's depth whose colour is off the frame's by more than this share of the brighter of the two is taken out and made again from the frame; `0` holds a surface by its depth alone. The colours compared are means over five pixels by five of each, so that the edge of a pattern is not a change. For a stage that moves: it is what takes out the foot of a thing that rolled on, where the floor behind is within `--tolerance` of it. `0.2` is what the time QA shoots with: on its stage, with `--skip-held`, the probes give back 24% of a frame to the paths (15% at `0.3`, 54% at `0.1`, 94% at `0.05`) and the last frame reads 33.2 dB (31.6, 33.8, 34.4). A polished or glass thing is made again all of the time, since what those show is the eye's |
| `--refine` | `discover` | ratio | `1.5` | a surface the scene holds with gaussians more than this many times as wide as the disc this look would make there -- found from far, now seen from near -- is taken out and made again, finer; `0` holds a surface however coarse |
| `--spread` | `discover` | pixels | `1` | a gaussian's standard deviation, in pixels at its own depth; half that at a surface's rim. Wider closes the gaps between gaussians, paints past silhouettes and is softer from a camera that took no look: `1` is where views no look took are closest, `1.3` where a look's own frame comes back closest |
| `--fall` | `discover` | cosine, 0 to 1 | `0` | over 0, a disc is stretched along the way its surface falls from the eye, by one over the cosine between the surface's normal and the eye and at most one over this, and keeps `--spread` across: a surface seen at a grazing angle stays closed from the look's own eye. `0`: a round disc at most 1.41 times `--spread` wide. `0.05` is a disc up to twenty times as long as it is wide |
| `--name`, `--up-axis`, `--meters-per-unit`, `--source`, `--licence` | `discover` | | | the scene's own, as `add`'s |
| `--threshold` | `look` | pixels | `0.05` | how much a gaussian gives the frame to count as seen: its blending weight summed over its pixels |
| `--compare` | `render` | flag | off | both ways: the latents against the harmonics (`athenea compare`'s measures) and a frame's time by each, the least of twelve |
| `-o`, `--output` | `render` | path | — | an EXR (linear, with its depth), or a `.png`: the picture, through the standard view transform, for an sRGB display; with `--compare`, `<stem>_harmonics.exr` and `<stem>_latents.exr`; with `--views`, a prefix, and one ending in `.png` writes `<stem>_NAME.png` |

A piece is fitted from inside the scene: each camera's eye somewhere in the
scene's box, a tenth in from its walls, looking at somewhere in the piece's own
box through a 20 mm lens. That is where a building is seen from; an object on a
table is better fitted by `athenea neural-fit`, whose cameras stand round it.

### 2.3.5 The web player — what its address says

`scripts/examples/neural-scene-viewer/index.html`, served beside a `scenes/`
directory (an export of `neural-scene export`, `export_groups.py`'s for a
scene with groups of lights), is told what to show by its address. What is
being looked at it writes back there, in place and a moment after the last
change, so that an address copied is the view handed on; the rest it only
reads.

The page imports three.js and Spark from beside itself, by the paths of its
import map: `vendor/three/three.module.min.js` (with `three.core.min.js`),
`vendor/three/addons/` and `vendor/spark/150d926a74f3/spark.module.min.js`
with the modules and the `.wasm` it loads beside it, Spark's build at that
commit. Neither is in the repository: both are MIT
licensed and are put there by whoever serves the page.

| Parameter | Value | Default | Kept by the page | Notes |
|---|---|---|---|---|
| `scene` | a name: letters, digits, `_`, `-` | `sponza_growth` | yes | `scenes/<name>.json` |
| `detail` | `auto`, `full`, or a level counted from 1 | `auto` | yes | `auto` draws the finest level within what the device is trusted with -- 1 M gaussians on a phone, 2 M on another touch screen or a machine that reports 4 GB or less, the scene whole otherwise -- and goes a level coarser where frames come under 15 a second. A scene exported with no levels is drawn whole |
| `frame` | integer | the end of the scene as it grew; the first camera of a level's walk | where it is not the default | of the scene whole (`detail=full`), so many of its frames; of a level, a camera of the walk. An earlier frame of the scene whole reads the scene's history (below) |
| `ride` | `1` | off | yes | the render camera ridden |
| `light.<group>` | 0 to 2 | `1` | where not 1 | a group of lights at a level other than the one it was shot at. Said in the address, the groups' files are read with the scene |
| `object` | a prim path | none | yes | the gaussians made from the stage's prims at or under the path; an index with `prims` |
| `object.view` | `highlight`, `isolate`, `matte` | `highlight` | with `object` | the object tinted, alone, or its matte white on black |
| `glass` | `0` | on | in the browser's storage, with the options | glass and chrome drawn as the pictures they were found with, not shaded by the eye |
| `orbit` | `0` | on | no | a drag turns the camera where it stands, not about what is under the pointer; Alt held does the same for one drag |
| `filter` | `fixed` | by the canvas | no | the filter a third of a pixel whatever the canvas. Without it a scene whose index says `frameSize` and `antialiased: false` is filtered `1.2 × spread ×` the canvas's pixels over the frame's, held between 0.3 and 2 pixels |
| `rooms` | `0` | on | set by the page | no room is drawn for glass and chrome, which show as found. The page sets it itself and reads itself again when the browser takes the graphics context back while rooms were drawn; lost again, it reads a level coarser. `Their rooms: Draw them again` in the options takes it out |
| `room` | gaussians, at least 20000 | `400000`; `150000` on a phone | no | how many gaussians the scene the rooms are drawn from keeps, whatever the detail |
| `keep` | `1` | off | no | the page keeps its own copies of the gaussians and of its textures after the device has them (32 bytes a gaussian and 4 a texel); without it they are let go once sent, and Spark's own ray through a mesh finds nothing |
| `ahead` | `0` | on | no | the groups' files are read only when a group is first moved. Without it they are also read once the level stands and nothing has been touched for four seconds -- on a phone, when the options are opened -- so a lamp answers when it is moved. Never ahead where the browser says the connection saves data or is 2g (`navigator.connection`) |
| `progressive` | `0` | on | no | the detail asked for as it comes, with no coarser level drawn first |
| `base` | an `http(s)` address | `./scenes/` | no | where the scene's files are |
| `unit` | metres | the index's `unit`; `0.01` where the box is over 200 across, else `1` | no | the scene's unit |

What the page reads, and when. The coarsest level is drawn first, from its
files with the lamps on (`litLevels`), and the detail behind it. A level that
has such files is drawn from them, and its groups' files -- as large again for
each group -- are read once the level has stood untouched for four seconds, on a phone
when the options are opened, or the first time a group's level or tint is
moved (the row says `reading…` meanwhile); the scene whole has none and reads its groups with its
parts. The base colours the page's own lamp wants are read when the lamp is
first lit. A scene's history -- what a frame found that a later one took out
or refined -- is read the first time the timeline is at an earlier frame, and
that frame shows holes until it is in. Where a group's index names an `rgb`
file beside a part's `file` (`pack_colours.py <scenes> <scene>` writes them
from an export: gzip over three bytes a gaussian, the SPZ's colour stream),
the page reads that in place of the file: a fifth to a tenth of its bytes.

A file that does not come is asked for again: each is tried three times, a
moment apart, and one that began to come and then stops for 30 seconds is
given up and tried again, as is one that was never answered once nothing
has come from any file for 60 seconds (a file waiting its turn behind others
that are coming is not given up). The status line then says `a file did not
come and was asked for again`, and `a file asked for again once` once the scene
is whole; after three failures the load ends with `the scene is
not whole: <file> did not come in three tries (…). Reload the page to try
again`, and what is drawn stays drawn. `window.__player.reading()` lists what
is being read, for whoever asks why a load stands still.

### 2.3.6 `athenea panorama-frames` — a panorama given a depth, as the frames a discovery takes

A panorama taken from one point has no depth. It takes one from two panoramas
drawn from the same point with `athenea stage --equirect`: a proxy's (simple
geometry fitted to what the picture shows) where the proxy explains the pixel,
and the scene's (a capture) elsewhere. The result is written as six square
frames of 90 degrees with their views, which `neural-scene discover --views`
makes a gaussian a pixel of.

```sh
athenea stage proxy.usda --equirect 4096 --equirect-face 2048 --eye 0 0 0 --target 0 0 -1 -o proxy.exr
athenea stage capture.usda --equirect 4096 --equirect-face 2048 --eye 0 0 0 --target 0 0 -1 -o capture.exr
athenea panorama-frames picture.exr --srgb --proxy proxy.exr --scene capture.exr \
    --labels labels.exr --palette palette.txt --prims prims.txt -o frames
athenea neural-scene discover scene --views frames/views.txt --frames frames --focal 12.288 --fall 0.05 --spread 0.7
```

| Option | Value | Default | What it sets |
|---|---|---|---|
| `panorama` | path | required | the picture: an equirectangular EXR with `R`, `G` and `B`, twice as wide as high, laid out as `--equirect` writes one (longitude 0 in the middle column, looking down -z, y up) |
| `-o` | directory | required | where the frames are written |
| `--srgb` | flag | off | the picture's values are display codes, and are made linear |
| `--scene` | path | — | the scene's panorama from the same point: its `Z` |
| `--proxy` | path | — | the proxy's panorama from the same point: its `Z`, its `id` and the ids' names (`athenea/idManifest`). Wants `--prims` |
| `--prims` | path | — | a text file, a prim a line: `PRIMPATH exact|near LABEL...`. The labels are indices into `--palette`, counted from 0, at most 32. A prim not listed explains nothing; one the panorama does not show is reported and skipped |
| `--labels` | path | — | the picture's labels: an EXR of the panorama's size painted with the palette's colours. Without it a prim explains every pixel it covers |
| `--palette` | path | — | the labels' colours, `R G B` a line in the label image's own values; a pixel's label is the nearest |
| `--tolerance` | share | `0.06` | a `near` prim's depth is taken where it is within this share of the scene's |
| `--face` | pixels | the panorama's width / 4 | the frames' side |
| `--eye` | x y z | `0 0 0` | where the panorama was taken from, written into `views.txt`; the orientation is the panorama's own |
| `--also` | `NAME=IMAGE.exr`, repeatable | — | the same six frames with that picture's colours, unchanged, on the same depth, in `NAME/`: a map of the same panorama (base colour, roughness) made gaussians pixel for pixel with the picture's |

A pixel's depth is the proxy's where the prim it shows there is `exact` and
accepts the pixel's label, or is `near`, accepts it and lies within
`--tolerance` of the scene; the scene's otherwise; and the proxy's again where
the scene drew nothing. `exact` is for a prim fitted to the picture's own
silhouette, which a capture may have flattened; `near` for the large surfaces a
capture holds well.

The directory holds `laid.exr` (the panorama: `R`, `G`, `B` linear, `Z` the
distance along the ray, `label`, and `code`: 0 nothing, 1 exact, 2 near, 3 the
depths apart, 4 a label the prim does not accept, 5 no proxy), the frames
`front`, `right`, `back`, `left`, `up`, `down` `.exr` (`R`, `G`, `B`, `Z` the
view depth) and `views.txt`. It prints, a label a row, how many pixels took
each code and the share that took the proxy's depth. A frame's depth is
interpolated between the panorama's four pixels where they are within 2% of
each other, and is the nearest pixel's where they are not.

### 2.4 `athenea convert` — a splat file into USD, or into a `.athc` or `.athz`

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | path, required | — | `.ply`, `.splat`, `.spz`, `.sog`, `meta.json`, `.asg`; or a USD ParticleField (`.usd`, `.usda`, `.usdc`) into a `.athc`; into a `.athz` also `.athc`, `.athz` and a USD ParticleField |
| `--prim` | prim path | the stage's first | a USD input: the ParticleField read |
| `output` | path, required | — | `.usda`, `.usdc`, `.usd`, `.athc` or `.athz`; from a `.athz`, `.athc` or `.spz`; from a `.athc`, `.spz` |
| `--chunk-splats` | integer | `65536` | `.athc`: splats per streamed chunk |
| `--max-group-fraction` | number | `0.5` | `.athc`: groups per splat the finest merged level may hold |
| `--merged-opacity` | 0.01..5 | `5` | `.athc`: the most a merged gaussian's opacity may be; over 1 it draws as the harder kernel |
| `--degree` | 0..3 | `3` | harmonics kept |
| `--rotate-x` | number | `0` | degrees; COLMAP clouds want `180` |
| `--no-camera` | flag | off | do not add `/World/Camera` to the stage written |
| `--athz-run` | integer | `256` | `.athz`: elements a run, 32 to 256 in steps of 32 |
| `--athz-page-runs` | integer | `12` | `.athz`: runs a page; a page holds at most 65535 elements |
| `--athz-table-log` | integer | `11` | `.athz`: rANS tables of 2^n slots, 9 to 12; 12 is past WebGPU's workgroup memory |
| `--athz-raw` | flag | off | `.athz`: every plane raw bit-packed, no rANS |
| `--spz-version` | 3 or 4 | `3` | `.spz` out of a `.athz` or `.athc`: 3 gzip, 4 ZSTD (needs zstd) |
| `--athz-transfer` | `lossless`, `cpca` | `lossless` | `.athz` of a TX cloud: `cpca` codes its transfer (degree 3, 112 values) as a cluster id and 24 four-bit weights, lossy, the basis kept once in the file |
| `--transfer-basis` | path | none | with `cpca`: the clustered PCA basis (f32, 256 clusters, 8 axes a block, as `decimate --transfer-basis` takes) |
| `--athz-skinned` | flag | off | `.athz` of a skinned ParticleField (four joints a gaussian): the rest cloud, its rig and each authored frame's joints in halves, as layer K |

A `.athz` holds what a `.athc` does, bit for bit, coded in pages a GPU
decodes (`lod/Athz.h`, §8.2). An SPZ out of one is the finest band the file
holds whole, at degree 3 streams with 8 bits a harmonic; a cloud in linear
light has its base colour written as sRGB, exact at degree 0 only.

A `.athc` output refuses a non-zero `--rotate-x`: the container holds the
cloud as it is, and the turn belongs on the prim that references it.

A USD ParticleField goes into a `.athc` with everything it carries -- its
material and layers, its transfer and open directions, its curvature (packed,
bit 6), its shading normals, emission and Cryptomatte ids -- in its own space,
at the default time. Nothing is converted again: it is the same cloud with its
levels of detail. One a skeleton carries is refused. What stays on the prim
(`relight`, `ior`) is authored on the prim that names the asset. A merge tree
(`primvars:athenea:splat:lodTree`, `athenea decimate --tree`) gives its leaves
alone -- the gaussians whose `lodSize` is 1, compacted on the device -- the
cloud the tree was built from; its merges would be drawn over them.

An `.asg` (anchored surfel gaussians, 3Dspace's bitstream v1) is decoded on
the device, a thread a gaussian, and written with everything it carries: the
material from its anchor's table (metallic, transmission, thin wall), the
roughness, the shading normal, the Cryptomatte ids, the transfer's direct and
indirect blocks and the open directions; `relight` is set where it carries a
transfer. The gaussians are written in the file's order, grouped by anchor.
What the stage carried beside them comes from the header (revision 2): its
`metersPerUnit`, the `ior`, whether it is linear and relit, and the
Cryptomatte manifest; a file without them is written in metres, linear, relit
where it carries a transfer, with no index and no manifest. The log line `asg: N gaussians from A anchors decoded in X ms` is the
decode alone, timed on its second run.

A stage written here says `metersPerUnit = 1`: none of the input formats
records a unit, and a capture's scale is taken to be metres. A cloud in
another unit is scaled where it is referenced, or the stage's
`metersPerUnit` edited.

```sh
athenea convert capture.ply scene.usda
athenea convert capture.ply capture.athc --chunk-splats 131072
athenea convert car_tx.usdc car_tx.athc
athenea convert pawn.asg pawn.usdc --no-camera
athenea convert cloud.usdc cloud.athz --athz-table-log 11
athenea convert cloud.athz cloud.spz
```

### 2.4.3 `athenea athz-prefix` — the first pages of a `.athz` that fit a size

Writes the most pages, in band order (coarsest merged level first, the splats
last), whose file takes at most `--mb` MB (10^6 bytes; default `60`), and says
how many merged gaussians and splats they hold. A prefix that keeps every
merged level streams as a cloud whose missing splats are drawn as their merged
gaussians; one that stops inside them is drawn as its finest whole band.

### 2.4.4 `athenea athz-compare` — an image against its reference, class by class

`athenea athz-compare image.exr reference.exr classes.exr [--names A B C]`:
the pixels where the class map's red, green or blue is at least three times
both others (and above 0.02) are three classes; for each, the pixels, the mean
luminance of the image over the reference's, and the relMSE of the two after a
gaussian blur of sigma 2 and with the image's mean matched to the reference's.
A class map is drawn with `athenea stage --splat-override PRIM=0,1,0,R,G,B,1`.

### 2.4.5 `athenea athz-skin-check` — a skinned `.athz` frame by frame

`athenea athz-skin-check source.usd cloud.athz [--size 960x540] [--eye X Y Z --target X Y Z --up X Y Z --focal MM] [--dir D --every 10 | --frames T...]`:
both clouds skinned on the device at every authored frame -- the source's rig
and joints as the stage holds them (each matrix transposed, as hdAthenea sends it), the `.athz`'s rest pose, layer K's rig and
its joints in halves -- and drawn from a camera framing the rest pose. Each
frame prints the `.athz` frame against the source's (p99, max) and the flicker
of each (the second difference of three frames); `--dir` keeps every
`--every`-th frame of both as EXR (or the time codes `--frames` names). The
camera options are `athenea stage`'s, so the same frame drawn by the engine
(`athenea stage ... --time T`) is the reference to compare with.

### 2.4.2 `athenea athz-census` — what a cloud's byte planes cost

Writes each input (`.athc`, `.athz`, a USD ParticleField, `.ply`, `.spz`,
`.sog`) as a `.athc`, as byte planes, raw bit-packed, under rANS of order 0,
and with every word's transform chosen before rANS, at every run size and
table size asked; measures order 1 over the transforms' residuals; checks every rANS file decodes to the record
bit for bit (on the device), and decodes its splat pages on the device, timed.
Prints markdown tables to standard output and writes a CSV a plane beside the
files (`<stem>.census.planes.csv`).

| Option | Value | Default | Notes |
|---|---|---|---|
| `inputs` | paths, required | — | one table each |
| `--runs` | integers | `64 256` | elements a run; a page is 3072 elements whatever the run |
| `--table-logs` | integers | `11 12` | rANS tables of 2^n slots |
| `--dir` | path | the system's temporary directory | where the measured files go |
| `--batch-mib` | integer | `8` | coded MiB a timed decode dispatch takes at most |
| `--single-pages` | integer | `32` | pages also timed one a dispatch |
| `--degree` | 0..3 | `3` | harmonics kept |
| `--keep` | flag | off | keep the measured files |
| `--transfer-basis` | path | none | a clustered PCA basis (f32, 256 clusters, 8 axes a block): a TX cloud's transfer also measured as its 4-bit weights, as they are and as a residual from the parent group's |

"gzip" is deflate at level 6 on the CPU, without gzip's 18 bytes of frame.
Decode times are the GPU's own clock on Metal (the command buffer's start and
end), the host's submit-to-done elsewhere, the least of three runs of each
batch; the table says which clock.

### 2.4.1 `athenea decimate` — fewer gaussians, kept where they matter

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | path, required | — | a stage (`.usd`, `.usda`, `.usdc`: its first gaussian ParticleField), or `.ply`, `.splat`, `.spz`, `.sog` |
| `output` | path, required | — | `.usda`, `.usdc`, `.usd` |
| `--prim` | path | the first | the ParticleField to read, where a stage has more than one |
| `--colour-tolerance` | 0..1 | `0.05` | how far a gaussian's colour or opacity may be from the one replacing it before it counts as different. The colour is compared in the cloud's own space: sRGB for a capture, linear light for a cloud that says `primvars:athenea:splat:linear` -- where the same number is a coarser step in the darks and a finer one in the brights |
| `--outliers` | 0..1 | `0.05` | the share of the gaussians a merge stands for that may be different |
| `--flat-tolerance` | 0..1 | `0.08` | where the gaussians are discs, how much thicker than they are a merge may be, against its width |
| `--reach` | 0.1..10 | `1.5` | how many of its standard deviations a gaussian may stand from the merge that replaces it |
| `--degree` | 0..3 | `3` | harmonics kept |
| `--no-camera` | flag | off | do not add `/World/Camera` |
| `--ratio` | 1..10000 | off | merge by pairs instead of cutting the octree, until this many times fewer gaussians; the four tolerances above are not read then |
| `--edge` | 0..2 | `0.15` | `--ratio`: a colour difference, sRGB-encoded, never merged across |
| `--max-angle` | degrees, 0..180 | `60` | `--ratio`: normals further apart are never merged |
| `--merge-growth` | factor | `0`: none | `--ratio`: no merge wider (the square root of its covariance's trace) than this times the wider of the two it merges; the ratio is then the most it goes to |
| `--max-aspect` | 1..1000 | `1000` (off) | `--ratio`: a merge whose plane comes out longer than this against its width (or than 1.25 times its members' already were) is refused -- a chain of discs along a trim would merge into a needle that smears |
| `--merge-glass` | flag | off | `--ratio`: transmitting gaussians (glass) merge among themselves too; off, glass is kept as it is |
| `--no-surfels` | flag | off | `--ratio`: a flat merge stays a thin gaussian rather than a surfel |
| `--surfel-flatness` | 0..1 | `0.12` | `--ratio`: a merge of discs whose thinnest axis is under this fraction of its middle one is written a surfel |
| `--highlight-cone` | 0..1000 | `1` | `--ratio`: on a glossy surface (GGX alpha under 0.1), normals further apart than this times sqrt(alpha) radians never merge -- the merge would move the highlight; large lets the ratio decide alone |
| `--tree` | path | — | `--ratio`: the whole merge tree written here as well: the leaves in depth-first order, then every merge, with `primvars:athenea:splat:lodParent`, `lodCost`, `lodStart` and `lodSize` (its run of leaves) and the constant `lodTree` |
| `--camera` | prim path | `/World/Camera` where there is one | `--ratio`: the camera the cloud is made for; a merge under half a pixel there costs nothing of its shape |
| `--camera-pixels` | 1..65536 | `1920` | `--ratio`: pixels across that camera's image |
| `--max-cost` | > 0 | `0` (off) | `--ratio`: no merge costs more than this; `--ratio` is then the most it goes to, and where every pair left costs more it stops short of it (on the Corvette's pieces 0.25 left a door 6x, a grille 2x) |
| `--max-pixels` | > 0 | `0` (off) | `--ratio`: no merge wider than this many pixels on `--camera`'s screen: one that wide cannot hold an edge, and its tails stand out past the panel as hairs. On the Corvette (baked a gaussian a pixel of its camera) 3 left 2.14M of the 2.90M seen, 46 dB from the full cloud and no hairs; with none, the 1.07M of 5x had them |
| `--merge-opacity` | `mean`, `mass`, `mass-tight`, `falloff` | `mean` | `--ratio`: a merge's opacity: its members', area weighted, the merge widened as far as they overlapped; or its mass over that widened area; or its mass over the area its moments give, not widened; or that mass unheld up to 5 -- Spark's harder kernel, where an opacity D over 1 draws as 1 - (1 - g)^A, A = exp((D² - 1)/e), a flat top as solid as the members were. Measured on the Corvette's pieces: `mass` is `mean` on opaque surfaces, `mass-tight` leaves gaps; on the whole car, see `--hardness` |
| `--prune-share` | 0 to 1 | `0.5` | `mix`: the share of the excess pruned before the merges |
| `--prune-score` | `area` or `edge` | `area` | `prune`, `mix`: what a gaussian is kept for -- opacity x the area of its two widest axes, or opacity x the square root of that area x its widest over its middle axis, so thin gaussians (an edge, a feather's barb) are not the first to go |
| `--merge-aspect` | ratio | `1000`: none | `pairs`, `mix`: no merge longer than this against its width (or 1.25 times its members' own) |
| `--hardness` | flag | off | `--ratio`: a merge written as a surfel is drawn exp(-(\|u\|^p + \|v\|^p)/2) in its own axes, p from its members' kurtosis (an even patch a box, a peaked one the gaussian), written as `primvars:athenea:splat:hardness`; it keeps its moments, unwidened, so a reader that knows no p draws the gaussian they give. With `--merge-opacity falloff --max-pixels 4` the Corvette came out 1.85M of 5.38M with no hairs, 42.8 / 44.7 / 46.7 dB (day front, day rear, night), where gaussian merges needed 3 px and 2.14M; at 5 px (1.24M) the front bumper frays |
| `--max-hardness` | 2 to 32 | `16` | `--hardness`: the largest p |
| `--no-light-bands` | flag | off | `--ratio`: merge across a lamp group's light changing fourfold (`primvars:athenea:splat:lightLayer:<group>`); off, a lit and an unlit gaussian are kept apart, so a merged disc does not spread a headlight at night |
| `--drop-hidden` | flag | off | first leave out what no camera round the cloud sees: the cloud drawn by raster from `--hidden-views` directions, each at 2.5, 1.6 and 1.15 times its bounding sphere's radius, 90 degrees across, and a gaussian that gave all of them together less than `--hidden-pixels` of a pixel dropped. With no `--ratio`, only that |
| `--hidden-views` | 1.. | `256` | `--drop-hidden`: directions, a Fibonacci spiral over the sphere |
| `--hidden-size` | 16.. | `1024` | `--drop-hidden`: pixels across each view, square |
| `--hidden-pixels` | >= 0 | `0.02` | `--drop-hidden`: what a gaussian must give all the views together to stay, in pixels (transmittance times alpha over its pixels) |
| `--hidden-below` | degrees, -90..89 | `-90` (all round) | `--drop-hidden`: the lowest elevation a view is taken from, over the stage's horizon; `-10` for a car on a road, never seen from under it |
| `--prune-error` | > 1 | off | first this many times fewer by removing, in `--prune-rounds` rounds, what leaves the least squared error in an orbit of `--prune-views` directions at `--prune-size` pixels (GaussianPOP's score). Measured on the Corvette's pieces: holes on every opaque surface, worse than merging everywhere but on a badge; kept for clouds that are not surfaces |
| `--prune-rounds`, `--prune-views`, `--prune-size` | 1.., 1.., 16.. | `8`, `64`, `512` | `--prune-error`'s rounds, directions and pixels |
| `--passes` | 1.. | `60` | `--ratio`: at most this many passes by pairs; a tree of many small parts needs more to reach its roots (the whole Corvette: 4000) |
| `--tree-coverage` | flag | off | the input is a merge tree: every merge's opacity becomes what its leaves really cover, composited on its plane (`primvars:athenea:splat:coverage`), and its spill, the share of what it paints that its leaves do not (`primvars:athenea:splat:lodSpill`, 0 at a leaf); the whole tree is written (with `--ratio 1`) |
| `--tree-pages` | gaussians | off | the input is a merge tree: its pages by error of this many gaussians (`lodPage`, `lodPageInfo`, `lodPageBounds`); the whole tree is written |
| `--cut-error` | pixels | off | the input is a merge tree: keep the cut whose error, projected on `--camera`'s screen, is no more than this while its parent's is more |
| `--cut-bounds`, `--cut-guard` | flag, > 0 | off, `4` | `--cut-error`: a node's error also bounds its leaves' colour spread and normal cone; a merge past the guards (a fold, a colour edge) counts this many times its error |
| `--cut-cull-back` | flag | off | `--cut-bounds`: leave out the nodes whose whole cone of normals faces away from `--camera` on a closed part (`primvars:athenea:splat:closed`; never glass) |
| `--cut-spill`, `--cut-spill-floor` | >= 0, 0..1 | `0`, `0` | `--cut-error`: a merge's spill past the floor, times this weight, added to its error. On the Corvette's grille a weight of 2 filled its holes no more than the leaves but held 82-99 % more nodes, and no floor separates the merges that fill holes from a panel's: off |
| `--occlusion-mask` | entries | off | the input is a merge tree with 16 x 16 shadow bits: each node's occlusion mask as an index into a codebook of this many entries; the whole tree is written |
| `--occlusion-group` | paths | -- | `--occlusion-mask`: more trees sharing one codebook with the input, each written beside the output under its own name; a tree whose output is its own path is written beside it and renamed over it |
| `--cut-occlusion` | flag | off | `--cut-error`: leave out the nodes whose occlusion mask is closed toward `--camera` |
| `--mark-closed` | path | -- | the input is a merge tree: a file of prim paths, one a line, whose nodes are closed shells (`primvars:athenea:splat:closed`, by `cryptoObject`) |
| `--mark-material-roughness` | path | -- | the input is a merge tree: a file of `prim-path roughness` lines; each node gets its part's material roughness (`primvars:athenea:splat:materialRoughness`, by `cryptoObject`; -1 for a part not named) |
| `--camera-stage` | path | the input | `--camera` is read from this stage and not from the input: a view the cloud was not baked for |
| `--cut-budget` | gaussians | `0`: off | `--tree`: only the cut a renderer would draw from `--camera` with at most this many gaussians is kept (with `--ratio 1` nothing more merges) |
| `--cut-pixels` | pixels | `0`: off | `--tree`: the cut whose merges are no wider than this on `--camera`'s screen, in place of `--cut-budget` |
| `--cut-coverage` | flag | off | `--cut-error`: a kept merge's opacity is what its leaves really cover, composited on its plane |
| `--cut-pages` | gaussians a page | `0`: off | `--cut-error`: the tree is paged at this size and the count the cut's pages hold is printed |
| `--pages-by-facing` | flag | off | `--cut-pages`, `--tree-pages`: a band's nodes are grouped by the way they face before where they stand |
| `--tree-report` | flag | off | `--tree`: prints the tree's roots a part, which is where it stopped merging |
| `--object-groups`, `--object-group` | a count; 0 .. count - 1 | `0`: off; `0` | only one group of the asset's parts is decimated: those whose `cryptoObject` modulo the count is the group. For an asset too large for one pass |
| `--occlusion-by-part` | flag | off | `--occlusion-group`: the codebook is shared out by part (`cryptoObject`), not by tree |
| `--transfer-basis` | path | — | a clustered PCA basis (f32): the transfer is coded with it and decoded again before anything else, so the output draws what that codec keeps |
| `--transfer-clusters`, `--transfer-components`, `--transfer-bits` | 1..65536; 1..16; `8` \| `4` | `256`; `8`; `8` | `--transfer-basis`: its centroids, its axes a block, and the bits a weight |
| `--shadow-codebook`, `--shadow-rounds` | 0..65536; rounds | `0`: none; `12` | the shadow bits replaced by the nearest of this many centroids (Hamming k-means on the GPU), so the output draws what an index a gaussian and a codebook keep; and the k-means' rounds, at least 1 |
| `--quantize` | gaussians a chunk | `0`: off | the geometry at a phone chunk's bits, in chunks of this many (8192 is the web format's): 16 bit positions in the chunk's box, 8 bit scales, 32 bit rotations, 8 bit opacity and colour, 16 bit normals, 8 bit curvature -- decoded again, so the output draws what that chunk keeps |

**By pairs** (`--ratio`). Each pass, every gaussian -- or merge so far -- weighs
a merge with its 16 neighbours along two Morton orders of the centres, and
pairs that chose each other merge, the cheapest first, at most half of what is
left a pass, until the count is reached or nothing more may merge (the log
says which, and how many passes). The cost: how much wider the merge is than
what it replaces, free of scale and weighed by how wide it is on the camera's
screen (nothing under half a pixel, all of it from two); how much thicker than
its discs; the normals' turn, more for a mirror (it moves the highlight); the
colour, sRGB-encoded; metallic, roughness and transmission. Never merged: a
key (ids, joints, sheets, thin walls, Schlick metals), glass with what is not,
a mirror (roughness under 0.1) with what is not, normals past `--max-angle`, a
colour past `--edge`. A merge of discs flat to within 0.12 of its width is
written a surfel (one scale exactly 0, `primvars:athenea:splat:surfel`); its
opacity is its mass over its area held at 0.99, and the mass over the area
unheld is written as `primvars:athenea:splat:coverage`. With `--hardness`, such
a surfel's p is written as `primvars:athenea:splat:hardness` (2 a gaussian),
and with `--merge-opacity falloff` its opacity may exceed 1 (up to 5): Spark's
own harder kernel, which this raster draws as Spark does and any other reader
clamps to 1. Every array merges
over the records a kept gaussian stands for, as below; `transferZonal` and
`curvature`, which are in each gaussian's own frame, through each one's frame
to the world and into the kept one's.

A stage comes out as it went in, with fewer gaussians: its root layer is
copied -- the rig and its animation, the lights, the camera, the Cryptomatte
manifest, the variants, every constant primvar -- relative asset paths are
anchored to where it came from, and every array a gaussian long is merged
over what each kept gaussian stands for. The log names each one:

```
decimate: carries primvars:athenea:splat:cryptoObject (1 a gaussian)
decimate: carries primvars:skel:jointIndices (4 a gaussian)
```

Where on its source each gaussian stands (`primvars:athenea:splat:source*`,
§4.3) is not merged: a merge takes the coordinates and the id of the member
that weighs most in it, and the result is laid out in the order of the
surface again, as `athenea mesh2splat` lays a cloud out (a merge tree written
with `--tree` keeps the tree's order).

How each merges is what it is: `skel:jointIndices` with `skel:jointWeights`
as a rig (each joint's weight summed, the four heaviest kept); an array whose
name ends in `shadowBits` bit by bit; any other int -- an id, a part, a sheet
-- as what may not be merged across at all; `primvars:athenea:splat:normal`
as a direction (the weighted mean made a unit vector again); any other float
-- metallic, roughness, a transfer, `primvars:athenea:splat:emission` -- as a
mean. Metallic, roughness and transmission are
also compared as colour is. An array sampled in time is merged a sample at a
time. The copy keeps the source's `metersPerUnit` and `upAxis`. A splat
file is written as a new stage, as `athenea convert` writes one, in metres.

```sh
athenea decimate car_gs.usdc car_fewer.usdc
athenea decimate capture.ply capture_fewer.usdc --colour-tolerance 0.1
athenea decimate car_tx.usdc car_tx_10x.usdc --ratio 10
athenea decimate car_tx.usdc car_tx_fewer.usdc --drop-hidden --hidden-below -10 --ratio 2.7
```

### 2.4.2 `athenea solidify` — a cloud's opaque surfaces as a solid layer (SSF)

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | path, required | — | a stage (`.usd`, `.usda`, `.usdc`: its first gaussian ParticleField) |
| `output` | path, required | — | `.usda`, `.usdc`, `.usd` |
| `--prim` | path | the first | the ParticleField to read, where a stage has more than one |
| `--degree` | 0..3 | `3` | harmonics kept |
| `--opacity-min` | 0..1 | `0.5` | a gaussian less opaque than this stays residual |
| `--flat-max` | 0..1 | `0.25` | a gaussian whose thin scale is not under this of its middle one stays residual; `0` absorbs nothing, not even surfels (whose thin scale is zero) |
| `--coherence-min` | 0..1 | `0.9` | a blob whose neighbours' normals agree with its own less than this (the weighted mean of \|n·n'\|), or that has fewer than two neighbours, goes back to the residuals |
| `--radius-scale` | 0.5..8 | `2` | a blob's support over its gaussian's scale |
| `--thickness` | 0.01..4 | `0.5` | the anchor's thickness (the blob's normal half-axis) over the candidates' mean middle radius |
| `--thin-ratio` | 0.001..1 | `0.1` | Mode A: a drawn blob's thin axis over its smaller radius |

The gaussians that describe an opaque surface -- opaque, flat, not glass
(transmission over a half, or a thin sheet), and whose neighbours' normals
agree -- become blobs of a summed field bound to the surface
(`docs/decisions.md`, Solid splats); the rest stay as they are, the residual
layer. The output is Mode A: the blobs drawn as flat gaussians, then the
residuals, written into a copy of the stage as `athenea decimate` writes one;
every other array the field carries (material, transfer, open directions,
shading normal, ids) is each output's source gaussian's. It prints the counts
-- candidates, absorbed, blobs, residuals --, the time of the read, the
solidification and the write, and both files' sizes.

```sh
athenea solidify clouds/M_Pawn_Body_W.usdc ssf/M_Pawn_Body_W.usdc
```

### 2.5 `athenea stage` — a USD stage through the Hydra delegate

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | `.usd`, `.usda`, `.usdc` |
| `--camera` | prim path | the stage's first camera | |
| `--time` | number | `0` | USD time code |
| `--size` | `WIDTHxHEIGHT` | `1920x1080` | |
| `--technique` | `raster` \| `rt` | `raster` | the delegate's `athenea:technique` |
| `--visibility` | `automatic` \| `raster` \| `rays` \| `bvh` | `automatic` | how meshes are seen |
| `--path-samples` | integer | `1` | rt: paths a pixel each pass |
| `--path-bounces` | integer | `1` | rt: bounces after the first hit; going through a glass (into it, out of it, inside it) is not one, up to 8 a path |
| `--roulette-depth` | integer | `0` | rt: bounces before Russian roulette may end a path whose throughput is under one; `0`, the default, never. Not in a frame with media, whose kernel takes neither the roulette nor the limits by kind |
| `--diffuse-bounces` | integer | unset: no limit of its own | rt: diffuse reflections a path may take; within `--path-bounces` |
| `--glossy-bounces` | integer | unset: no limit of its own | rt: glossy and specular reflections (every lobe but the diffuse ones) |
| `--transmission-bounces` | integer | unset: no limit of its own | rt: directions that cross a surface, whatever lobe; caps the 8 free glass crossings too |
| `--volume-bounces` | integer | unset: no limit of its own | rt: scatterings in a medium. Read and not yet in effect: the kernel with media takes no limit by kind |
| `--path-total` | integer | `1` | rt: paths a pixel the image is drawn until it holds |
| `--quiet` | flag | off | rt: no progress line on standard error. Without it an image whose `--path-total` is above one prints `stage: 24 of 64 paths a pixel, pass 6, 3.1 s, about 5.2 s left` after its passes -- redrawn in place twice a second on a terminal, a line every ten seconds in a file or a pipe, and once when the image holds its total; with `--frames` or `--cameras` it says which image. `ATHENEA_PROGRESS=0` does the same |
| `--ray-margin` | float | `athenea:rayMargin`'s | rt: how far a ray leaves a surface, as a share of its distance from the origin (`athenea:rayMargin`) |
| `--denoise` | flag | off | rt: denoise once the total is held |
| `--default-lights` | flag | off | a dome and a sun in the session layer, for a stage with none |
| `--shutter` | `OPEN:CLOSE` | unset | in frames; only for a camera made by `--eye` |
| `--variant` | `/World{set=value}` ‹repeatable› | none | a variant selection before the first frame |
| `--motion-buckets` | 1..8 | `4` | rt: shutter slices |
| `--splat-override` | `PRIM=M,R,T[,R,G,B[,REPLACE]]` ‹repeatable› | none | metallic, roughness, transmission and a tint for the gaussians that came from `PRIM` (a path in the cloud's Cryptomatte manifest, `*` for every one); `-1` keeps the gaussian's own; `REPLACE` 1 makes R,G,B the colour rather than a factor on it. Only a cloud converted with ids has a manifest. Fails on a prim none names |
| `--splat-override-map` | `PRIM:KEY=VALUE[,KEY=VALUE...]` ‹repeatable› | none | images laid on the gaussians that came from `PRIM` (as `--splat-override` names it), projected along the world's three axes. Keys: `albedo`, `roughness`, `normal` (files; a relative path is from the working directory, then beside the stage), `scale` (metres one repeat covers, 1, over 0), `rotate` (degrees within each plane, 0), `sharpness` (the exponent on the normal that mixes the planes, 4), `normal-strength` (1; 0 flattens the normal map), `mode` (`replace` or `multiply`, `replace`). The albedo is read in its file's colour space; the roughness map's green channel, times `--splat-override`'s roughness where that is not -1; the normal map is tangent space. Each image is read at most 1024 texels on its longer side. With `--splat-override` on the same prim both go in one row, and its `REPLACE` holds unless `mode` is given. Fails on a prim none names, a key it does not know, or no image |
| `--light-state` | name | none | the stage's light state whose levels its lamp groups take (`athenea:lightState`, §4.2); none leaves each group at its `initialOn` |
| `--light-level` | `GROUP=LEVEL` ‹repeatable› | none | a lamp group's level over the state's (`athenea:lightLevel:GROUP`): 0 off, 1 its radiance, more for a lamp two functions share (a brake lamp at 4 its tail lamp). Fails on a group the stage does not carry |
| `--refine` | integer | `0` | subdivision levels; 0 draws the control mesh |
| `--light-samples` | integer | `1` | samples per light per pixel |
| `--light-choice` | `power`, `reach`, `seen` | `seen` | rt: what a path's one light a vertex is chosen by (`athenea:lightChoice`) |
| `--lod-budget` | integer | `0` | the most gaussians a frame's levels of detail draw (`athenea:lodBudget`); 0 is no limit |
| `--mesh-light-samples` | 0..64 | `0` | raster: samples a pixel from the mesh lights; 0 lights by them in closed form (`athenea:meshLightSamples`) |
| `--volume-filter` | `trilinear`, `nearest`, `stochastic` | `trilinear` | rt: a volume's density between voxels (`athenea:volumeFilter`) |
| `--no-mesh-lights` | flag | mesh lights on | emitting meshes are not clustered into lights (`athenea:meshLights` off) |
| `--no-transfer-indirect` | flag | the half is added | draw a transferred cloud without its bounced half |
| `--splat-display-blend` | flag | linear blend | raster: splats blended as a standard viewer blends them, sRGB values summed (`athenea:splatDisplayBlend`) |
| `--splat-reflections` | flag | off | rt: a gaussian reflects the cloud it belongs to rather than only the sky |
| `--splat-shadows` | flag | off | rt: a relit cloud shadows itself, one ray a splat |
| `--no-antialias` | flag | antialias on | |
| `--splat-view` | integer 0 to 15 | `0` | a parameter of the gaussians drawn in place of their light (`athenea:splatView`, numbered as in §4.2: 1 albedo, 6 normal, 7 opacity, 9 sky visibility, 10 bounce, …); 0 draws the light |
| `--no-cloud-shadows` | flag | cloud shadows on | |
| `--no-dome-prefilter` | flag | prefiltered | raster: a dome lights a mesh by one sample a pixel and a shadow ray |
| `--sky-occlusion` | flag | off | raster: `athenea:skyOcclusion` |
| `--screen-space-reflections` | flag | off | raster: `athenea:screenSpaceReflections` |
| `--screen-space-refraction` | flag | off | raster: `athenea:screenSpaceRefraction` |
| `--mesh-antialias` | `0`, `4`, `8`, `16` | `4` | raster: `athenea:meshAntialias`, samples a pixel the meshes' edges are resolved from; 0 is one sample a pixel |
| `--cloud-shadow-texels` | integer | `1024` | a side, per light |
| `--cloud-shadow-density` | number | `1.0` | multiplier on the cloud's optical depth |
| `--cloud-shadow-terms` | `0`, `1`, `3`, `5`, `7` | `0` | 1 is the total alone, the rest add Fourier pairs; 0 lets what receives decide |
| `--eye` | 3 numbers | none | a camera of its own, instead of one on the stage |
| `--target` | 3 numbers | none | where that camera looks |
| `--up` | 3 numbers | `0 1 0` | |
| `--equirect` | integer | `0` (off) | a panorama this many pixels wide (even; the height is half), from the camera's position and orientation: longitude across, 0 in the middle column and growing to the camera's right, latitude up the rows. Drawn as six square 90 degree faces gathered on the device, in one EXR: `R`, `G`, `B`, `A` (half), `Z` (float, the distance along the pixel's ray, 0 where nothing was drawn) and `id` (uint, the Cryptomatte id of what the pixel sees most of, 0 for nothing), the ids' names as JSON in the header attribute `athenea/idManifest`. A cloud with no ids of its own is named by its prim (`athenea:cryptoWholeClouds`). A stage camera whose `athenea:projection` is `"equirectangular"` draws the same way without the option, `--size`'s width as the panorama's |
| `--equirect-face` | integer | `0`: the width / 4 | the faces' size, pixels a side; the default is at least one face pixel for every panorama pixel |
| `--frame-all` | flag | off, and implied when the stage has no camera | frame everything: meshes, clouds, points and volumes (a volume's box is its grid's leaves', in either technique); the box and the time it took are logged (`framed (...) - (...) in N ms`) |
| `--focal` | number | `35` | mm, 24.576 mm aperture |
| `--fstop` | number | `0` | 0 is a pinhole |
| `--focus` | number | `0` | the depth in focus, scene units |
| `--near` | number | `0.1` | |
| `--far` | number | `100000` | |
| `-o`, `--output` | path | `out.exr` | half RGBA plus `Z` |
| `--render-settings` | prim path | unset | render that prim's products instead, and stop |
| `--frames` | integer | `1` | repeat, and report first, median and fastest |
| `--no-readback` | flag | off | with `--frames`: every frame but the last is drawn and waited for, not read back -- what a host that keeps the image on the device pays; the last is read for `-o` |
| `--drift` | number | `0` | with `--frames` and a camera of its own (`--eye`, `--frame-all`): scene units it moves along its own x axis every frame, one way and back, to time a moving camera |
| `--cameras` | path | none | a file of views, one a line: `NAME EX EY EZ TX TY TZ [UX UY UZ]` (`#` starts a comment; the up vector is `--up` where a line gives none). The stage is loaded once and each view written to `-o`'s directory as `NAME.exr`, with this command's lens, size and technique; `-o` is a directory, or a file whose directory is taken |
| `--matte` | `NAME=PRIMPATH` ‹repeatable› | none | beside each image written, the matte of the prims at or under the path from the frame's Cryptomatte: what they cover of each pixel (the ranks of the three `CryptoObject` layers whose id is one of theirs, summed on the device), in R, G, B and A, with the frame's depth as `Z` -- `<image's stem>_matte_NAME.exr`. The ids are one sample a pixel, so a mesh's edge is a step. The same form `neural-scene render --matte` gives of a found scene. Wants `-o`; fails on a path that names no prim of the frame |
| `--turntable` | integer | `0` | that many views around `--target`, the first from `--eye`, each turned 360/N degrees about `--up`, written to `-o`'s directory as `f_0000.exr`, `f_0001.exr`, ... from one load of the stage. Prints each view's time and, at the end, the first and the median of the rest |

```sh
athenea stage shot.usda --camera /World/Camera -o shot.exr
athenea stage shot.usda --technique rt --path-total 256 --denoise -o shot.exr
athenea stage shot.usda --render-settings /Render/Settings
```

### 2.6 `athenea view` — a window on a stage

Present only in a build with the viewer. The window's controls are in §5.

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | |
| `--camera` | prim path | a free camera framing the stage | |
| `--technique` | `raster` \| `rt` | `raster` | |
| `--visibility` | `automatic` \| `raster` \| `rays` \| `bvh` | `automatic` | |
| `--size` | `WIDTHxHEIGHT` | `1600x900` | in points, not pixels |
| `--frames` | integer | `0` | close after this many and print their timings; 0 runs until the window closes |
| `--light-samples` | integer | `1` | 1 is interactive |
| `--choose-lights` | flag | off | one light a sample, chosen by power |
| `--light-choice` | `power`, `reach`, `seen` | `seen` | rt: `athenea:lightChoice` (§4) |
| `--mesh-antialias` | `0`, `4`, `8`, `16` | `4` | raster: `athenea:meshAntialias`, samples a pixel the meshes' edges are resolved from; 0 is one sample a pixel |
| `--path-samples` | integer | `1` | rt: paths a pixel each frame |
| `--path-bounces` | integer | `4` | going through a glass is not a bounce, up to 8 a path |
| `--roulette-depth` | integer | `0` | as `athenea stage`'s |
| `--diffuse-bounces`, `--glossy-bounces`, `--transmission-bounces`, `--volume-bounces` | integer | unset: no limit of its own | as `athenea stage`'s |
| `--path-total` | integer | `64` | where the frame counts as converged, and is denoised |
| `--denoise` | flag | off | |
| `--no-default-lights` | flag | default lights on | a stage with no lights stays unlit |
| `--edr` | flag | off | extended range: a float surface and ACES 2.0 to the screen's peak |
| `--ocio-config` | path or URI | none; `ocio://studio-config-latest` when a display or view is given | |
| `--ocio-display` | name | the config's default | |
| `--ocio-view` | name | the display's default | |
| `--snapshot` | path | none | with `--frames`: the last frame as shown, panels included, to this EXR |
| `--capture` | directory | none | every frame as shown, panels included, one PNG a frame (`frame_00000.png` and up): a recording of the viewer playing |
| `--isolate` | prim path | none | show that prim's matte alone; implies the Cryptomatte output |
| `--aov` | `color`, `depth`, `primId`, `instanceId`, `elementId`, `Neye`, `normal`, `cryptomatte`, `CryptoObject00`..`02` | `color` | which output the window starts on |
| `--fstop` | number | `0` | the free camera's diaphragm; a stage camera brings its own |
| `--focus` | number | `0` | |
| `--variant` | `/World{set=value}` ‹repeatable› | none | |
| `--hdri` | directory ‹repeatable› | the folder each dome's own image sits in | skies the **Sky** combo offers for the stage's dome lights (`.hdr`, `.exr`) |
| `--play` | flag | off | start with the timeline playing |
| `--every-frame` | flag | off | play a time code per drawn frame rather than by the clock |
| `--shutter` | number | `0` | frames the shutter is open; 0.5 is a 180 degree shutter |

```sh
athenea view shot.usda
athenea view car_gs.usdc --aov cryptomatte
athenea view car_gs.usdc --isolate /root/Kapoot/Object_57 --frames 10 --snapshot matte.exr
```

### 2.7 `athenea live` — a stage on a clock

Each frame is drawn for its ST 2059-1 instant, free-running on this machine's
clock or following a PTP master. The subcommand exists only in a build with
genlock (`ATHENEA_WITH_GENLOCK`, on when `third_party/genlock` is checked out).

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | |
| `--camera` | prim path | the first | |
| `--size` | `WIDTHxHEIGHT` | `1920x1080` | |
| `--technique` | `raster` \| `rt` | `raster` | |
| `--rate` | `25`, `50`, `29.97`, `59.94`, `23.976` or `N/D` | `25` | frames per second |
| `--ptp` | host | empty, this machine's clock | follow this PTP master |
| `--port` | integer | PTP's default | 319 needs privileges; any port both ends agree on |
| `--domain` | integer | `0` | PTP domain |
| `--lock-timeout` | seconds | `10` | how long to wait for a lock |
| `--frames` | integer | `25` | frames written |
| `--start` | number | the stage's start | the USD time that plays first |
| `--at` | `HH:MM:SS:FF` | unset | the UTC wall-clock instant the first frame is for |
| `--tai-utc` | seconds | the alignment's default | TAI minus UTC, for timecodes |
| `-o`, `--output` | path | `live.####.exr` | `#`s become the frame number |

Every frame written carries its timecode and rate as EXR attributes, along
with the TAI instant, the frame index, the USD time and how late the wake was.

### 2.7.1 `athenea stream` — a sequence of pages into a live stream

Plays the SPZ pages `athenea flatten --range` wrote into the live stream a
stage names (`AtheneaLiveSourceAPI`, §4.3) and draws the stage while it plays,
in the same process: a producer thread pushes each frame's pages as one epoch,
with its PTP time, and the frame draws the last epoch whose every page is on
the device.

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | a stage with a ParticleField under `AtheneaLiveSourceAPI`; its `chunks` at least the sequence's pages a frame, its `chunkSplats` at least `--chunk-splats`, `degree` 3 |
| `pages` | directory or `.athv`, required | — | holds `stream.txt` and the pages; or a video `athenea video-encode` wrote (§2.7.2), each frame decoded by the hardware decoder as it is pushed |
| `--stream` | name | the one the stage names | |
| `--camera` | prim path | the stage's first | |
| `--size` | `WIDTHxHEIGHT` | `960x540` | |
| `--rate` | epochs a second | the sequence's (`stream.txt`, the stage's time codes a second) | |
| `--loops` | integer | `1` | the sequence played again, epochs counting on |
| `--lockstep` | flag | by the clock | each frame pushes its epoch and draws until the stage shows it: every epoch drawn once |
| `--reference` | stage path | none | with `--lockstep`: drawn at each frame's time code and compared with the frame on the device (p99, max, pixels past 2 code values) |
| `--frame-producer` | flag | a producer thread | by the clock: the frame thread pushes the epochs due before each frame -- for a run at background priority, where a sleeping producer thread wakes late and pushes in bursts |
| `--splat-display-blend` | flag | linear blend | the live cloud blended as a standard viewer blends, which is what flatten's colours are fitted for |
| `-o`, `--output` | directory | none | each frame shown as `frame_NNNNN.exr` (and `reference_NNNNN.exr`), carrying `athenea:timecode`, `athenea:ptpTime` (seconds) and `athenea:epoch` |

By the clock it prints the frames drawn, the epochs shown and skipped, how
late an epoch was shown after it was due, and whether the rate held (every
epoch drawn). The producer is in this process: the named queues are the
engine's own (`lod::PageQueue::named`).

A `.athv` plays into the same stage: a video frame is an epoch, its chunks
the pages, and the stage's `chunks` must be at least those of the video's
largest frame (`chunkSplats` 32768, `degree` 3). The decoded picture stays
where the decoder wrote it; the device reads it there and writes the splats
into the store. The run also prints how long the hardware decoder took a
frame (median and p95) and how many pages were placed. macOS only for now.

### 2.7.2 `athenea video-encode` — splat frames as hardware video

Lays each frame's gaussians into planes on the device -- sorted by Morton
code, each attribute a luma tile of one mosaic, quantised over its group of
pictures' range (`shaders/athenea/scene/video_planes_encode.slang`) -- and
has the hardware HEVC encoder encode the mosaic. Positions are twice
`--bits`: the high half goes beside the video, deflated and exact, the low
half through the codec. Chroma is held at mid grey, so the 4:2:0 every
decoder takes loses nothing. The file is a `.athv` (§8.2).

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | directory, or splat files, required | — | a pages directory (`stream.txt`, every frame; a page `f<frame>_c<page>.spz`, or `.ply` where there is no `.spz`), or files read as one frame |
| `-o`, `--output` | path, required | — | the `.athv`; written under a partial name and renamed when complete |
| `--bits` | `8` or `10` | `8` | HEVC Main or Main 10; a position is 16 or 20 bits |
| `--range` | `FIRST:LAST` | every frame | the sequence's frames by index from 0, both included |
| `--quality` | 0 to 1 | `0.5` | the encoder's constant quality: VideoToolbox's own scale; NVENC one QP for every picture, round(51 x (1 - quality)) (0.5 is QP 26) |
| `--megabits` | Mbit/s | by quality | an average bit rate instead (NVENC: variable rate, its peak twice the average) |
| `--keyint` | pictures | the rate (a second) | between key frames: where a player can start |
| `--intra` | flag | off | every picture a key frame |
| `--hi` | `side` or `video` | `side` | the position high parts beside the video (exact) or as planes of their own (through the codec, and not exact: `docs/decisions.md`, "Video planes") |
| `--order` | `frame`, `first` or `stable` | `frame` | each frame sorted by Morton code, or the first frame's order kept while the count is the same; `stable` is `first` for frames that list the same gaussians in the same order (`flatten --keep-order`), every frame the same count, and says so in the file (`stableOrder`): index i is one gaussian throughout |
| `--range-group` | frames | the key interval | frames whose attribute ranges are one union: the whole sequence's keeps a still value's quantised step put |
| `--hold-boxes` | flag | off | with `--order stable`, `--position-block` and group ranges: each block's box the union over its range group, so its position steps do not jump |
| `--position-target` | metres | `0`: off | with `--position-block`: adaptive precision -- each block's own high bits (a byte after the chunk's boxes): none where its box is no wider than this, else enough that a step is no wider than this over 255 |
| `--geometry` | flag | off | position, scale and rotation exact beside the video (16-bit positions, 10-bit log scales over the sequence's ranges, the store's rotation word), the planes only opacity and colour |
| `--geometry-key` | frames | `0`: every frame absolute | with `--geometry`: frames from one geometry key to the next; the frames between send each gaussian's difference from the frame before (needs `--order stable` and `--range-group` of the whole sequence) |
| `--geometry-stagger` | flag | off | with `--geometry-key`: no whole key frames; blocks of 256 gaussians refreshed in turn, each once an interval |
| `--geometry-position-bits` | 10 to 16 | `16` | with `--geometry`: a position axis over the sequence's range (the sparrow's 0.23 m: 12 bits are 56 um) |
| `--geometry-scale-bits` | 6 to 10 | `10` | with `--geometry`: a log scale over its range |
| `--geometry-rotation-bits` | 5 to 10 | `10` | with `--geometry`: each component of the store's smallest-three rotation, rounded (the word keeps 10 bits, the low ones zero) |
| `--geometry-predict` | 1, 2 or 3 | `1` | with `--geometry-key`: the residual from the frame before, from its motion carried on (2 b - c), or 3, motion: each run of 256 gaussians' rigid motion fitted from what the decoder holds (sent, 32 bytes a run), the rotation sent as a turn in the gaussian's own frame in steps widened by its shape (none where its extent cannot show it), and keys that send what the decoder would hold, so a key does not jump. 3 runs the loop twice before writing so its last frame leads into its first |
| `--geometry-hold` | P,S,R, each 0 to 64 | off | with `--geometry-key` and `--geometry-predict` 1 or 3: between keys, a position axis within P of its steps of the value the decoder holds (with 3: of its prediction), a log scale within S, or a rotation whose three components are each within R (its index unchanged) keeps the held value and is sent as no change. The file is unchanged in format: a decoder needs no option. A held value is never more than P, S or R steps from the source |
| `--cells` | number > 0, world units | none | with `--order stable`: frames that share no gaussian identity (independent fits) laid out by space -- the sequence's box (read once over every frame) cut into cubes of this side, each owning as many slots as the most gaussians it holds in any frame, a frame's gaussians in Morton order within their cube and the cube's other slots dead (no extinction, no opacity, at the cube's middle); a side past the box is one cube: every frame in the Morton order of the sequence's box, padded to its largest frame. Lets the geometry layer predict; measured on independent fits it does not pay (decisions.md, the explosions) |
| `--slots` | integer > 0, slots | none | with `--order stable` (not with `--cells` or `--gaussians`): every frame laid out as this many slots, its own gaussians first in their order and the slots past them dead (a speck at the origin, ln sigma -10, as `vdb2splat --cloud` writes a dead slot) -- for a sequence whose slots keep their gaussians but whose frames list fewer, as a warm fit whose pool is still filling; a frame with more is an error |
| `--volume` | number > 0, density to extinction a unit of length | none | the splats are a medium's (`vdb2splat --cloud`, `ATHENEA_VOLUME_PLY`): header flag bit 8 and this density scale at offset 88, so a player draws each splat with the alpha 1 − exp(−τ) of its optical depth, σ = exp(`f_rest_0`) times it. Wants `--sh-degree 1` or more, which carries `f_rest_0` |
| `--geometry-video` | flag | off | position, log scale and rotation as luma planes of the video, nothing beside it but the record's ranges: a coarse plane each (8 bits over the sequence's range), and for a folded group two fine planes (FORMAT.md §8e). The rotation goes as x, y, z of its canonical form (w >= 1/2 rebuilt). 8 bits only; not with `--geometry`, `--position-block` or `--hi video`; meant with `--order stable`, `--range-group` of the whole sequence and a `--keyint` (predicted pictures keep the geometry's codec error still from frame to frame) |
| `--geometry-fold` | P,S,R, each 0 to 255 | `16,16,16` | with `--geometry-video`: the fold K of position, log scale and rotation. A folded attribute is sent at 255 x 255 / K levels (K 16: 4064, 60 um a level over the sparrow's 0.245 m) as two triangle waves a quarter period apart, which the coarse plane places while its codec error is under K / 4 of its codes; 0 sends the coarse plane alone. Each folded group adds six planes |
| `--ranges` | `group` or `frame` | `group` | each attribute's range over a group of pictures (from one key frame to the next), or each frame's own |
| `--sh-degree` | 0 to 3 | `3` | at most the source's |
| `--columns` | tiles a row | the squarest mosaic | |
| `--max-picture` | `WIDTHxHEIGHT` | 16384 a side | the largest picture, for a decoder that takes less (a phone's); a frame that needs more goes as slices |
| `--position-block` | splats | `0`: the frame's range | a power of two from 64 to 32768: each run of that many splats of the Morton order quantised over its own box (six halves at the head of each chunk's side data) |
| `--position-high-bits` | 0 to `--bits` | `--bits` | a position's bits past the sample, sent exact beside the video; 0 sends none (with `--position-block`, the box is what keeps it near) |
| `--chroma` | flag | off | colours as YCoCg: each colour's Y a luma plane, its Co and Cg the Cb and Cr of that tile, one sample a 2 x 2 block of four consecutive Morton splats; 8 bits only |
| `--chroma-weight` | `mean` or `area` | `mean` | a block's chroma: the plain mean of its splats, or weighed by opacity x the area of their two largest axes |
| `--relightable` | flag | off | the pages are `flatten --relightable`'s: the colour is the albedo and one more luma plane follows the colour planes, the occlusion (0 to 1, read from the pages' band 1 x basis's red, no chroma under it); header flag bit 6. Needs `--sh-degree 0` (the albedo has no harmonics; the pages are still loaded at degree 1 for the occlusion) and pages that carry it. A player lights the gaussians with its own sky. Not with `--geometry-video` |
| `--reduce` | `pairs`, `prune`, `mix`, `cut`, `keep` | `pairs` | with `--gaussians`: merged by pairs; the least contributing (opacity x the area of the two widest axes) dropped; half the excess dropped, then merged; or the octree's cut by error, its tolerances scaled to the count. Whatever a capped merge leaves above the count is dropped. `keep`: the first frame's highest scored, the same records every frame (what `--order stable` needs) |
| `--merge-growth` | factor | `0`: none | `pairs`, `mix`: no merge wider (the square root of its covariance's trace) than this times the wider of the two |
| `--merge-opacity` | 0 to 3 | `0` | `pairs`, `mix`: 0 the members' mean, the merge widened, under 0.99; 1 their mass over the widened area; 2 their mass, not widened; 3 their mass, not widened, up to 5 (drawn with Spark's harder kernel) |
| `--gaussians` | count | the frame's | about this many a frame: each frame merged by pairs where merging loses least (the decimation's NanoGS merge, `docs/decisions.md`), never dropped; no surfels |
| `--rendition` | 0..65535 | `0` | the id every record carries, one a rendition of a ladder (`athv_stream.py`) |
| `--rate` | frames a second | the sequence's, or 30 | stored in the file; `athenea stream` plays at it |
| `--hevc` | path | none | the video alone as Annex B, for `ffprobe`; its pictures are planes, not an image |
| `--check` | flag | off | each picture decoded again by the hardware decoder, turned back into splats on the device and measured against its source. Needs a hardware decoder (VideoToolbox, NVDEC): where there is none (no NVIDIA driver on Linux or Windows) it is refused, saying so -- check there with `--units` |
| `--units` | `.athv` | none | the video's units from this file -- another machine's encoder, the same frames and the same options -- instead of this machine's encoder; with `--check`, that encoder's stream through this machine's decoder against the same source. A file whose pictures are laid otherwise (bits, colours, tiles) is refused |
| `--each-a-frame` | flag | off | the splat files given are a sequence, each file one frame in the order given; without it they are the pages of one frame |
| `--layout` | `morton` or `uv` | `morton` | each plane a tile of the frame's order (`--order` says which), or a texture: each gaussian at the pixel its source's `st` points at, a rectangle a mesh, the same pixel every frame (below; implies `--order stable`, refuses `--gaussians`, `--cells` and `--slots`) |
| `--sources` | path | — | with `--layout uv`: the mesh2splat cloud the frames were flattened from (`flatten --range --keep-order`), whose `sourceMesh` and `sourceUv` place frame gaussian i; the frames must list its gaussians in its order (the first of a frame's count) |
| `--uv-fill` | 0.05 to 1 | `0.5` | with `--layout uv`: gaussians a pixel of a mesh's rectangle, at most; lower is a larger, sparser picture where fewer gaussians are moved off their pixel |
| `--uv-reach` | pixels, 0 to 64 | `48` | with `--layout uv`: how far a gaussian may be moved from its pixel where another took it, before it takes any free one |
| `--uv-picture` | path | none | with `--layout uv`: the atlas's base colours as a PNG (512 wide, a pixel no gaussian took black): what a colour plane looks like |

**Sizes.** A picture is at most 8192 x 8192 in area and 16384 a side (the
hardware encoder refused 10240 x 9600). A frame whose planes need more is cut
into slices -- runs of its Morton order, a picture each, every one a key
frame -- and a frame is still one epoch. Every picture is the size of the
first frame's; a frame needs a tile of 512 x 64 rows for every 32768 splats,
and a plane for each attribute: 59 at degree 3 (62 with `--hi video`). With `--max-picture` the picture is held
to that size as well: 1920 x 1080 takes three columns of tiles, so a
300847-splat frame goes as four pictures of 1536 x 960 at degree 0 (14
planes) and five of 1536 x 1024 at degree 1 (23); degree 3 (59 planes) does
not fit 1080 rows. The level the encoder writes in the SPS follows the
picture's size.

**What it prints.** The mosaic and the slices; MB a frame (the video and the
side data apart) and Mbit/s at 24 and 30 a second; a key picture's size
against a predicted one's. With `--check`, for each group of attributes
(position, opacity, log scale, rotation, base colour, rest) the largest and
the mean error in steps of its own quantisation (a position's of the 16 or 20
bit one), whether every position high part came back exact, and the hardware
decode and the planes -> gaussians kernel in ms (medians, the kernel
submitted and waited for).

**Laid out as a texture** (`--layout uv`). The first frame's gaussians are
placed once, on the device (`shaders/athenea/scene/video_uv.slang`), and kept
for every frame: each mesh a rectangle of its gaussian count over `--uv-fill`
pixels shaped as its `st` box, the rectangles packed in shelves 512 wide (one
plane tile); a gaussian takes the pixel its `st` falls on (v up), the lowest
index where several want one, and otherwise the nearest free pixel within
`--uv-reach` (a spiral, a round a step), then any free one in slot order. A mesh without `st` fills its
rectangle row by row in its order. Each pixel is a slot of the tile's usual
order (bands of 64 rows, blocks of 64 columns, Z order inside), so the codec,
the container and every decoder are unchanged: a frame becomes 512 x the
atlas's height splats, a pixel no gaussian took holding a neighbour's copy
with no opacity, which draws nothing. The log says how many gaussians landed
on their own pixel, how many within `--uv-reach` and how many anywhere. The file says
`stableOrder`: index i is one pixel, and the gaussian on it, in every frame.

**Where it encodes.** macOS: VideoToolbox. Linux and Windows: NVENC, through
the NVIDIA driver's own library (`libnvidia-encode.so.1`, `nvEncodeAPI64.dll`)
opened at run time -- NVENC API 12.2, a driver of 550.54.14 (Linux) or 551.76
(Windows) or newer; without one the encoder is refused (`Unsupported`, with
the reason). On a CUDA device (the default backend there) the session opens on
the engine's own context and takes the planes where the kernels laid them, so
they are not read back: the header line says `encoder hardware, from device
memory`. Both write HEVC Main (Main 10 at `--bits 10`), 4:2:0, full range in
the VUI, I and P pictures only.

**Where it decodes** (`--check`, `video-decode`, `stream`). macOS:
VideoToolbox. Linux and Windows: NVDEC, through the driver's own library
(`libnvcuvid.so.1`, `nvcuvid.dll`) opened at run time, the same driver NVENC
wants, on the CUDA device's own context; the picture is copied on the device
into the planes' textures, never to the CPU. Without a CUDA device (another
backend) the decoder opens but its frames cannot be made textures, which is
refused (`Unsupported`). Both refuse a stream whose SPS says video range
(16-235).

### 2.7.3 `athenea video-decode` — a video's frames decoded and timed

Every picture of a `.athv` through the hardware decoder and the planes ->
gaussians kernel (`video_planes_decode.slang`), into a cloud on the device,
nothing drawn. Prints, per picture, the medians of the record's read, the
hardware decode (and its p95) and the kernel, submitted and waited for as
`ATHENEA_STAGES` times a kernel.

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | `.athv`, required | — | |
| `--frames` | pictures | all | |
| `--frame` | source frame, from 0 | `0` | with `--dump-compare`, `--dump-state` or `-o` |
| `-o`, `--output` | `.usda`, `.usdc` | none | `--frame`'s gaussians written as a USD ParticleField: the pictures up to it decoded, then its cloud read back and written, nothing timed. With `--through`, `{frame}` in the path is each frame's number. How the MCP server and the OpenFX node draw a video's frame |
| `--through` | source frame | `--frame` | with `-o`: every frame from `--frame` to this one written in one decode |
| `--dump-compare` | CSV path | none | another decoder's gaussians of `--frame`, a row a splat in the frame's order (`i,x,y,z,opacity,lnsx,lnsy,lnsz,r,g,b,...`, a header line first): each group's largest and mean difference from this decode and the rows past a tolerance (1 mm, 0.02, 0.1, 0.02), and this decode's opacity and widest log scale |
| `--dump-state` | path | none | the geometry layer's state of `--frame` as this decoder holds it (the stream decoded from frame 0): four little-endian u32 a splat in the frame's order (§8c's words), no header. Another decoder's words (a web player's) are compared with these word for word. A file with no geometry layer is refused |
| `--luma-histogram` | flag | off | each picture's plane 0 as the decoder left it: lowest and highest sample, and the share at 128, under 16 and over 235 (a full-range picture spans 0-255) |

### 2.7.4 `athenea video-flicker` — how much a decode's error moves

Two directories of `frame_NNNNN.exr` (`athenea stream -o`): frames drawn from
a video and the same frames drawn from its source. Per pixel, the largest
channel of |(video_k - source_k) - (video_k-1 - source_k-1)| in sRGB code
values -- the error's change from one frame to the next, which is what reads
as flicker; an error that holds still adds nothing. Prints the mean, p99 and
p99.9 over every pixel of every pair (a kernel; the host reads its histogram).

| Option | Value | Default | Notes |
|---|---|---|---|
| `video` | directory, required | — | |
| `source` | directory, required | — | the same frame numbers and size |
| `--first`, `--last` | frame numbers | `1`, `61` | |
| `--rect` | `X0 Y0 X1 Y1` | the whole image | only these pixels, top row 0, the ends past the last (a part of the frame: a tail, a wing) |

### 2.8 `athenea mesh2splat` — a model into gaussians

The conversion itself, and the light bake that follows it. What each stage
does is [development.md §6](development.md#6-baking-a-gaussian-in-full); the
recipe is §3.1 below.

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | a stage holding meshes |
| `-o`, `--output` | path | `splats.usda` | `.usda`, `.usdc`, `.usd`, or `.athc` with levels of detail: the gaussians and their shading normals only (no metallic/roughness/transmission, Cryptomatte ids, glass index, up axis or unit); `--skinned`, `--transfer` and `--lod-levels` are refused with it |
| `--prim` | prim path | every mesh | only meshes at or under this path |
| `--hide` | prim path, repeatable | none | left out with all beneath it, as if invisible (a session opinion; the file is untouched) |
| `--thin-glass` | material path or name, repeatable | none | an override: a transmitting material read as thin-walled though neither it nor its mesh says so. A glass is already read thin-walled where its material says so or where its mesh is a sheet or a slab -- over a two-hundredth of its edges open, or any shared by more than two, or twice its volume over its area under four cells or a fiftieth of its size, which the conversion measures on the device and prints per mesh; this names one the mesh does not show. A solid glass covers `--glass-opacity` of what stands behind it; a thin wall covers what it reflects head on (under a tenth), so the cabin shows through |
| `--solid-glass` | material path or name, repeatable | none | the override the other way: a transmitting material kept solid whatever its mesh measures |
| `--resolution` | integer | `512` | cells across the longest side of the box the density is measured over |
| `--lod-levels` | integer | `1` | levels of detail: the conversion again at half the resolution each time (with `--cell-from-camera`, at a camera pixel twice as wide each time); `-o` becomes the stage that draws them as one cloud, each level a `<name>_lod<n>.usdc` beside it |
| `--density` | `per-model` \| `per-mesh` | `per-model` | which box that is |
| `--cell-min` | number | `0`, derived | world units; per-mesh, the finest a cell may be |
| `--cell-max` | number | `0`, derived | world units; per-mesh, the coarsest |
| `--max-splats` | integer | `2000000` | the budget, over the whole stage, shared between the meshes in proportion to what each wants |
| `--cell-from-camera` | camera prim path | none | each mesh's cell is what one pixel of that camera covers where the mesh's box is nearest to it (held to the near plane), at `--time`; replaces `--density`. `--cell-min`/`--cell-max` bound it, given; nothing is derived |
| `--camera-pixels` | integer, 1 to 65536 | `1920` | with `--cell-from-camera`: pixels across the camera's horizontal aperture |
| `--refine-metal` | `auto` \| `off` \| number, 1 to 16 | `off` | the most a sharp reflector's cell is made finer where its normal turns under it: metallic or specular weight at least 0.5, base roughness under 0.2, no transmission; the cell is made finer until three quarters of the piece's area turns by at most four lobes (roughness², at least 0.02) a cell. A number is the most; `off` keeps every cell; `auto` is 4 |
| `--refine-glass` | `auto` \| `off` \| number, 1 to 16 | `off` | the same as `--refine-metal`, for a clear glass: transmission over 0, base roughness under 0.2 (a headlight's cover, a lens); a frosted glass keeps its cell; `auto` is 4 |
| `--refine-texture` | `auto` \| `off` \| number, 1 to 16 | `off` | the most a piece's cell is made finer where its albedo map moves across a cell (its brightness, the root of its luminance, spreading by over 0.02 on at least a tenth of the area): down to two texels of the map; `auto` is 4 |
| `--sigma` | number | `1.0` | gaussian width in cells; mesh2splat's own is 0.65 |
| `--flatness` | number | `0.1` | the third size as a fraction of the smaller of the other two; `0` makes every gaussian a surfel -- the disc of the other two, one scale exactly 0, drawn by the ray through each pixel (2D gaussian splatting) -- and marks the cloud `primvars:athenea:splat:surfel` |
| `--opacity` | number, 0 to 1 | `1.0` | coverage: how much of what stands behind it the converted surface covers, multiplied into the material's own opacity. Every opacity is coverage -- this, the material's constant, a map's value, what a glass keeps -- and each gaussian takes what one of the several over a point needs for it, so 0.5 covers half at any size |
| `--glass-opacity` | number, 0 to 1 | `1` on a stage lit by domes alone, `0.6` where a lamp or a sun stands | coverage a fully transmitting solid keeps. A TX transfer's frame draws the lens's own image -- the sky bent through both faces, the far one guessed from the curvature, and the field where the way through is closed. Lit by domes alone the near face covers fully: below that, the light let past it met the far face's Gaussians, which face away and send nothing, and a clear ball read 23 % dark. That image comes from the domes alone, so under a lamp what the rest lets through straight is the scene's other light: at 1 a glass ball under a lamp lost the lit ground behind it. A thin-walled glass (and a UsdPreviewSurface opacity under one in its default `transparent` mode) covers what the sheet reflects at its index instead |
| `--opacity-cut` | number, 0 to 1 | `0.5` | where a material's opacity is a map with no threshold of its own (UsdPreviewSurface's `opacity`, standard_surface's `opacity`, OpenPBR's `geometry_opacity`, glTF's `alpha` in BLEND): below this no gaussian is written; above it the surface covers what the map reads. A material's own threshold (`opacityThreshold`, glTF's `alpha_cutoff` in MASK) is used instead, and what it keeps is whole |
| `--max-cells` | integer | `262144` | most cells one triangle may walk |
| `--texture-size` | integer | `1024` | a map is read no larger than this; 0 reads it at its own size |
| `--no-textures` | flag | off | ignore the maps; materials keep their constant values |
| `--normal-map-turns` | flag | off | the normal map turns the gaussian, not only its shading. The shading normal is written either way (`primvars:athenea:splat:normal`) |
| `--edge-reach` | number, 0 to 8 | `1.5` | how far a gaussian may reach across an edge where its surface stops (an open edge) or folds (two triangles turning by more than 40°), in its own sizes: its size square to that edge is held to its distance from it over this. Keeps a flange folded into a panel gap from standing out over the paint as a dark line, and paint from reaching over into the gap. `0` holds nothing |
| `--fibres` | flag | off | read linear `BasisCurves` as strands (proposal 106): each segment of a curve becomes a chain of `--fibre-per-segment` gaussians along it, first axis on the tangent, colour from the material at the curve's `st`/`UVMap` (the root's surface UV, one per point). `widths` per point (or one) are required. The strands have a budget of their own: what they count is theirs, and the surfaces share what `--max-splats` leaves. Other curve bases are left out, said in the log. A strand is not skinned yet |
| `--fibre-per-segment` | integer 1 to 8 | `2` | gaussians a segment, evenly spaced along it |
| `--fibre-axial` | number 0.05 to 4 | `0.5` for one a segment, `0.75` for more | a fibre gaussian's deviation along the strand, over the spacing between them. At 0.75 two neighbours of opacity 1 add up to 0.96 halfway; at 0.5 to 0.85 |
| `--fibre-opacity` | number 0.01 to 1 | `1` | a fibre gaussian's peak opacity `o`. Its deviation across is `width / (o √(2π))`, so the integral of its alpha across the strand is the strand's width whatever `o` is: lower is wider and fainter, the same coverage |
| `--fibre-plain-bake` | flag | off | `--fibres`: bake each fibre as a surface facing its own normal, from the strand's side that normal faces, instead of turning the normal about the tangent among eight strata. For comparison: on Einar the two came out within 0.001 of relMSE |
| `--budget-in-order` | flag | off | where no cell fits the budget (the triangles smaller than a cell alone are over it), a part keeps its first gaussians in mesh order, rather than thinning its sub-cell triangles across the whole part (see the budget below) |
| `--no-displacement` | flag | off | ignore the materials' displacement: every gaussian stands on the flat mesh |
| `--displace-refine` | integer, 1 to 64 | `8` | where the relief stretches a cell, split it into at most this many gaussians along each of its two axes |
| `--simplify` | number, 0 to 1 | `0` (off) | a block of cells whose colour, metallic, roughness, emission, cut-out and normals move by no more than this -- over the block and a block past each side, all inside one triangle -- becomes one gaussian of its size. Colours and cut-out are 0 to 1; emission is compared in its own units, so a bright one merges less; normals are compared as the length of their difference, about the angle in radians |
| `--simplify-levels` | integer, 1 to 5 | `3` | the largest block `--simplify` may merge is 2^this cells a side |
| `--no-camera` | flag | camera added | |
| `--no-bake` | flag | bake on | carry the material to be relit instead of baking the light in |
| `--bake-samples` | integer | `128` | paths every gaussian takes first; a transfer takes this plus `--bake-extra` |
| `--bake-extra` | integer | `128` | paths a gaussian on average added after the first pass, shared out by sqrt(relative variance / cost) of what the first pass saw; 0 traces none |
| `--bake-pass-samples` | integer, 1 to 4096 | `64` | paths each added pass gives the gaussians it is for; a gaussian gets at most 16 such passes |
| `--bake-bounce-cache` | integer, 0 to 256 | `96` | cells a side of the cubes that hold, after the first pass, the light it gave the gaussians: an added pass's bounce off a broad lobe that lands in a cell holding any takes it and ends. Six cubes, one a way a surface faces; 96 a side is 85 MB in the tracer and twice that while it is gathered. `0` traces every bounce of every pass |
| `--bake-trace-first-pass` | flag | off | with `--bake-bounce-cache`: every bounce of the whole first pass is traced. Without it only the first sixteenth of `--bake-samples` (4 paths at least; none below 16 paths) is, the cache is gathered from it, and the rest of the pass ends its bounces there. A cell of the cache is known once its gaussians have taken 64 paths between them |
| `--bake-filter` | integer, 0 to 8 | `3` | a-trous iterations of the splat bake filter (the `SplatBakeFilter` bundle) over the baked light, and over a TX transfer's bounced halves (its indirect half and reflected field); 0 filters nothing. The first reaches a cell of 1.5 gaussians, each doubles it |
| `--bake-filter-luminance` | number | `2` | the filter's edge: a neighbour whose light, smoothed over its own neighbours, differs from this gaussian's by this many standard deviations of the noise about it counts e^-1 as much. Larger smooths more and lets more light into what is shaded; the bake's level does not move with it |
| `--bake-band-shrink` | number, 0 to 16 | `0.15` | each band of harmonics above the first is held against the noise the paths leave in it -- the gaussian's light squared, times the paths' second moment over their mean squared, over their count, times this -- and shrunk towards nothing as far as it does not stand clear (James and Stein's estimator). The constant term is never shrunk. `0` keeps every band as fitted |
| `--bake-filter-indirect-only` | flag | off | filter the indirect light alone and leave the direct as traced |
| `--bake-bounces` | integer | `3` | after the first hit |
| `--bake-degree` | 0..3 | `2` | harmonics fitted; 0 is a colour |
| `--device-mb` | integer, MB | `2048` | the device pool's ceiling on unified memory (a discrete card takes three quarters of what is free when that is more); the maps, decoded as float pictures (16 bytes a texel, held to `--texture-size`), and the conversion's other pictures share half of it. A stage of some 700 maps (a whole character, 0.9 GB at 1024) does not fit the default: the maps past it are left out, said, and the conversion fails |
| `--skip` | prim path ‹repeatable› | none | not converted, with everything beneath it; unlike `--hide` the prim stays in the stage the bake traces, so what it reflects, shadows and bounces is still in the others' light. For a groom held twice: the tubes the bake should see, and the same strands as curves of purpose `guide` (which no renderer draws) that `--fibres` converts |
| `--detail` | `PRIM=FACTOR` ‹repeatable› | none | where the budget is shared, the meshes at or under `PRIM` take FACTOR² times their proportional part, so their cell comes out FACTOR times finer than the rest's; never more than they want, and what they cannot take goes back to the others |
| `--bake-toward` | 3 numbers, world units | none | bake what a camera standing there sees, reflections included, as one colour a gaussian (degree 0): for a camera that only turns about that point. A gaussian facing away bakes its body over its hemisphere |
| `--bake-toward-radius` | world units | `0.15` | `--bake-toward`: the ball about the point the camera may stand in; each path looks from a point of it |
| `--light-groups` | `GROUP[,GROUP...]` ‹repeatable›, at most 8 | none | emission groups (`primvars:athenea:lightGroup`) whose indirect light is baked, all in one pass of `--bake-samples` + `--bake-extra` paths and `--bake-bounces`, as a layer each, `primvars:athenea:splat:lightLayer:emission:<group>`: what the group's emitters put on each gaussian at level 1 after a bounce. The direct half is the frame's own (mesh lights on relit gaussians); a frame adds the layer at the group's level. Not with `--skinned` |
| `--transfer` | flag | off | bake how much of a sky reaches each gaussian instead of the light that did |
| `--indirect` / `--no-indirect` | flag | on | with `--transfer`: keep the bounced half as well; a zonal transfer keeps the direct half alone |
| `--transfer-degree` | 2 or 3 | 3 | with `--transfer`: the harmonics' degree, 16 coefficients direct and 48 indirect at 3, the first transfer's 9 and 27 at 2 |
| `--transfer-cells` | 0, 16 or 32 | 16 | with `--transfer`: cells a side of the grid of open directions over the whole sphere (256 or 1024 bits a gaussian); 0 writes the first transfer's 8 x 8 over the half a gaussian faces |
| `--transfer-slice` | integer | `0` | with `--transfer`: gaussians baked at a time. 0 takes as many as an answer of 1.5 GB holds, and at most a million where the bounced halves are filtered; the bake's own batch (524288) is the least a slice takes unless this asks for fewer. The filter sees the neighbours within a slice |
| `--subsurface-grid` | integer | `64` | with `--transfer`: cells a side of the grid on which a part whose material scatters inside (`subsurface`, OpenPBR `subsurface_weight`, above 0) has its transfer diffused, from `subsurface_color` and `subsurface_radius` times its scale (the stage's units); where a graph or a map gives either, the part's mean, by area, of what the material gives at each gaussian on the device; a weight a graph or a map gives makes the part one, and the solve takes its mean share of the diffuse, read back the same way. 8 to 256; 0 leaves such a part's transfer a diffuse one. Needs the indirect half, where the colour goes |
| `--subsurface-sweeps` | integer | `1500` | with `--transfer`: red-black SOR sweeps of the subsurface solve |
| `--specular-filter` | 0 to 4 | 1 with `--transfer`, else 0 | how much the turn of the surface under a gaussian widens its roughness and its coat's: the corners' normals apart, over the gaussian's width, added to the slopes' variance (Toksvig). 0 keeps the material's roughness; relit and baked conversions keep 0 unless asked |
| `--validate` | directory | — | measure the conversion material by material against the stage path traced, into this directory (below) |
| `--validate-camera` | prim path | `--cell-from-camera`, else the stage's first camera | the frames' camera |
| `--validate-size` | W H | `960 540` | the frames, in pixels |
| `--validate-paths` | integer | `512` | paths a pixel the GT holds |
| `--validate-bounces` | integer | `6` | bounces of the GT's paths |
| `--validate-material` | prim path or name | every material | only this one measured (repeatable); the frames still leave every other material's meshes out of the conversion, and `flatten` still draws its file with every mesh of the stage off |
| `--validate-sky` | `white` or an image file | the stage's lights | every frame under another sky -- a constant of radiance one, or that image on the stage's domes -- with its other lights off; a stage with no dome gets one; the GT is kept as `gt_<sky>.exr` |
| `--shadow-catcher` | flag | off | convert the shadow `--prim` casts on its ground instead of `--prim`: a patch of gaussians on the ground under and around it, baked as a TX transfer (the object and the ground are what its rays meet), written with `primvars:athenea:splat:catcher` and drawn black, covering what the object takes of the light. Implies `--transfer`, one cell everywhere and `--transfer-cells 32` unless that is given (a sun's shadow edge under the object is narrower than 16 x 16 cells) |
| `--catcher-ground` | prim path | found | with `--shadow-catcher` or `--light-catcher`: the ground; found as the largest flat mesh outside `--prim` whose top is at its bottom and which reaches under it |
| `--catcher-margin` | number | `1.5` | with `--shadow-catcher` or `--light-catcher`: how far past the object's footprint the patch reaches, in heights of the object |
| `--catcher-reach` | number | `3` | with `--shadow-catcher`: how far past the object's footprint a ring of cells twice the catcher's reaches, in heights of the object, for the long shadow of a light low over the horizon (past `--catcher-margin`, a quarter of the gaussians the patch's cell would take there). 0, or no more than `--catcher-margin`, is no ring; the catcher is then the patch alone |
| `--catcher-cell` | world units | `0` | with `--shadow-catcher` or `--light-catcher`: the patch's cell; 0 is a hundredth of the object's height, a thirtieth for a light catcher |
| `--light-catcher` | flag | off | convert the light the stage's lamps throw on `--prim`'s ground instead of `--prim`: the shadow catcher's patch (under `/AtheneaLightCatcher`), reaching `--light-reach` ahead and behind, baked as the radiance it sends out under the stage's lights, written with `primvars:athenea:splat:lightCatcher` and drawn added over whatever is behind it, its lamps' layers alone (§3.6). Implies the radiance bake and one cell everywhere; refused with `--transfer` and with `--shadow-catcher` |
| `--light-reach` | number | `3` | with `--light-catcher`: how far past the object's ends, along its longer horizontal axis, the patch reaches, in lengths of the object; never less than `--catcher-margin` heights |
| `--transfer-lobes` | 0 to 2 | `0` | with `--transfer`: keep it as this many zonal lobes in each gaussian's own frame (the `SplatTransferZonal` bundle); 0 is two lobes with `--skinned` and nine harmonics in the world otherwise |
| `--skinned` | flag | off | carry the skeleton; forces `--no-bake`, keeps a `--transfer` as zonal lobes, traced at the bind pose (the stage's skeletons held there in the session layer) whatever `--time` says |
| `--range` | `START:END[:STEP]` | the stage's own range | time codes a skinned cloud keeps |
| `--default-lights` | flag | off | a dome and a sun for the bake, on a stage with none |
| `--time` | number | `0` | the instant the stage is posed and the bake traces at |
| `--path` | directory ‹repeatable› | none | extra AOFX bundle directories |

`--skinned` and a bake are refused together: a cloud that moves cannot carry
light baked in one pose, so the conversion says so and keeps the material.
`--skinned` and `--transfer` go together: the transfer is kept as zonal lobes
in each gaussian's frame, which turn with the gaussian (below).

A mesh whose GeomSubsets (`materialBind` family) bind materials of their own
is converted a subset at a time, each with its material, and the faces no
subset claims with the mesh's; the log names each subset's prim. Their
gaussians keep the mesh's Cryptomatte id.

**The order is the surface's.** Every gaussian carries where on its source it
stands -- its mesh's rank among the stage's meshes by prim path, the mesh's
triangle, the cell of that triangle's walk, the `st` of its point where the
mesh has one, and a 64-bit id (§4.3) -- and the cloud is written in the order
those give: by mesh, then along a Hilbert curve over `st` at 2^16 steps a
unit (a mesh without `st`: by triangle, then the Morton index of the cell),
the slots that hold no gaussian last. Index i is the same point of the surface
in every run, in every frame of a skinned cloud and of `flatten --range
--keep-order`, and a coarser conversion (a lower `--resolution`, a level of
`--lod-levels`) is ordered as the finer one restricted to it. The id is the
same in every run at one resolution; across resolutions the cells differ, and
what relates a coarse gaussian to the fine ones is its `st` (or its triangle).
There is no option: the order is not a choice.

A material input that a constant or a plain map cannot carry -- one a graph
computes (a mix, a noise, a hexagonal tiling), a `tiledimage` tiled or
offset, a surface shader other than `standard_surface`, OpenPBR, glTF's or
UsdPreviewSurface, or a coat colour -- is named in the log, once a material
and input:

```
mesh2splat: '/World/Looks/Materials/M_BrickPattern': 'base_color' is computed by a graph (ND_clamp_color3); a TX bake (--transfer) reads what it can of it back from the material on the device; otherwise the value read here stands
```

With `--transfer` the bake reads those fields back from the material at each
gaussian -- the base colour (times the coat colour over it), the roughness of
the specular and of the coat, the metalness and the emission -- and says into
how many gaussians: `mesh2splat: the material read back on the device into N
gaussians`. Without it they keep the constant the stage gave. A material that
transmits keeps its base colour as read.

The output is written whole or not at all: under `.<name>.partial-<pid>.<ext>`
in the same directory, and renamed to `-o` once it is complete. A conversion
that fails leaves nothing under `-o` -- or the file that was there before, as
it was -- and removes its partial file. With `--lod-levels`, each level and
the stage that draws them are written so.

### 2.8.1 `athenea flatten` — a TX cloud as standard Gaussian Splatting files

A stage's TX clouds (`mesh2splat --transfer`) and shadow catchers, under its
own lights or any HDR image, written as degree 3 harmonics a standard viewer
reads -- no bake again, no mesh: a version frozen to take to other software.
Each gaussian is shaded from `--directions` directions exactly as the
rasteriser shades it, what a viewer would show there is fitted, and the fit
is written in every format asked for. The stage is composed with its meshes
switched off and the sky on its domes (`<output>_flatten_stage.usda`, kept
beside the files: `athenea stage` draws it as the TX raster under that sky).

```sh
athenea flatten scene_tx.usda --hdri goegap.hdr --hdri-rotate 90 --exposure 0.5 -o out/car --format ply,spz3,spz4,glb
```

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | a stage holding TX clouds (the bake's own scene, or one that references the clouds), or a TX cloud's own file with `--hdri` |
| `-o`, `--output` | path | `flat` | without an extension, every format of `--format` beside each other; with `.ply`, `.spz`, `.glb`, `.usdc` or `.usda`, that format alone |
| `--format` | comma list of `ply`, `spz`, `spz3`, `spz4`, `glb`, `usdc`, `usda` | `ply,spz,glb` | `spz` is `<out>.spz` at `--spz-version`; `spz3` and `spz4` are `<out>.v3.spz` and `<out>.v4.spz`, both in one run |
| `--hdri` | image path (`.hdr`, `.exr`) | the stage's own sky | the stage's domes take the image; its other lights stay on; a stage with no dome gets one, its top turned to the stage's up axis |
| `--sky` | image path \| `white` | the stage's own sky | as `--hdri`, but the stage's other lights go off: the sky alone. Not with `--hdri` |
| `--hdri-rotate` | degrees | `0` | the domes turned about the stage's up axis, counter-clockwise seen from above, whatever their own transform and their parents' |
| `--hide` | prim path ‹repeatable› | none | left out, as if inactive |
| `--directions` | integer, at least 16 | `256` | directions a gaussian is looked at from; 1024 for sharper metals |
| `--exposure` | stops | `0` | on the light, before it is encoded |
| `--referred` | `display` \| `scene` | `display` | `display` fits the sRGB colour a viewer shows; `scene` fits linear light, for `ply` and USD only |
| `--units` | `auto` \| `m` \| `cm` \| `mm` | `auto` | the files' unit (below, *Units*); a `--range` sequence is written in metres |
| `--no-roughness-floor` | flag | the floor on | reflections as sharp as the material; ringing where degree 3 cannot hold them |
| `--roughness-floor-share` | 0..1 | `0.05` | the share of a reflection lobe's energy the floor leaves above band 3 |
| `--fit-lambda` | number | `1e-4` | the fit's regularisation, times l²(l+1)² |
| `--back-weight` | number | `0.01` | what a surface's back hemisphere weighs in the fit; a thin wall weighs all round |
| `--baked` | flag | off | every cloud of the stage, its light baked in (`mesh2splat` without `--transfer`), written as the frame shows it -- not only the relit TX clouds |
| `--facing` | 3 numbers, world units | none | a camera that only turns about this point (a PTZ head): every gaussian whose surface faces away from it is written transparent, since that camera never sees it -- unless the cloud drawn from the point shows it (at a body's edge it is the silhouette); a thin wall is kept. The point's view is drawn onto a cube of six 1024-pixel faces first |
| `--view-box` | 6 numbers, world units | none | the camera's zone, `MINX MINY MINZ MAXX MAXY MAXZ`: each gaussian fitted to the directions it is seen from there, the rest of the sphere weighing `--view-box-outside` of them |
| `--view-box-samples` | 16..4096 | `256` | `--view-box`: points of the zone a gaussian is looked at from |
| `--view-box-outside` | 0..1 | `0.05` | `--view-box`: what the sphere's `--directions` weigh against the zone's |
| `--spz-version` | `3` \| `4` | `3` | the version `--format spz` writes: 3 is gzip and what Spark reads; 4 is ZSTD and needs it in the build |
| `--spz-sh1-bits`, `--spz-sh-rest-bits` | 1..8 | `8`, `8` | bits SPZ keeps of band 1, and of bands 2 and 3 |
| `--time` | number | `0` | USD time code |
| `--range` | `START:END[:STEP]` | unset | a sequence: every time code flattened and cut into SPZ pages, one epoch of a live stream a frame (§3.7); forces `--format spz` and makes `-o` a directory |
| `--chunk-splats` | integer | `65536` | with `--range`: the most gaussians a page holds; a frame's gaussians are ordered along a Morton curve of its box and cut into runs of this many, so a page is a part of the model |
| `--keep-order` | flag | off | with `--range`: each frame cut into pages in the order the stage lists its gaussians, not along a Morton curve: a skinned cloud's gaussian keeps its index in every frame (what `video-encode --order stable` needs) |
| `--relightable` | flag | off | no sky is applied and nothing is fitted: each gaussian's constant term is its albedo (sRGB encoded with `--referred display`, linear with `scene`; clamped to 0..1, grade applied) and band 1's x basis (its third) holds its occlusion, grey -- the cosine-weighted share of the hemisphere its TX transfer sees, 1 for a cloud without a transfer; the other bases are zero. Not meant for a viewer: what `video-encode --relightable` reads |
| `--validate` | directory | none | measure written files against the meshes path traced under the same sky, its turn and its lights, material by material and all of them at once (§3.1, *A conversion measured*) |
| `--validate-stage` | path | the input | the stage of meshes the GT is traced from; its domes should be the TX stage's, so the turn is the same |
| `--validate-format` | comma list of `ply`, `spz`, `spz3`, `spz4`, `glb` | `spz` | which written files are read back and measured; each into `<validate>/<format>/`, one GT shared in `<validate>` |
| `--validate-skip-material` | material prim path or name ‹repeatable› | none | not measured, and left a mesh in every frame: a ground the file carries only as a shadow catcher |
| `--validate-camera`, `--validate-size`, `--validate-paths`, `--validate-bounces`, `--validate-material` | | as `mesh2splat --validate` | |
| `--path` | directory ‹repeatable› | none | extra AOFX bundle directories (the Measure effect) |

**The files.** Y up, whatever the stage's axis: x right, y up, z towards the
viewer, the frame glTF and three.js take. The same coordinates in every
format: inside SPZ that is Niantic's right-up-back, as its packer writes it.
Colours are what a viewer shows, sRGB-encoded, `0.5 + 0.2820948 f_dc` at the
constant term, negative values clamped by the viewer; the fit keeps every
direction in front of a surface gaussian (all round for a thin wall) at or
above zero by shrinking its higher bands.

- **PLY**: 3DGS's layout (INRIA's): `x y z nx ny nz f_dc_0..2 f_rest_0..44
  opacity scale_0..2 rot_0..3`, float32, `f_rest` all red, then all green,
  then all blue (15 each), opacity a logit, scales ln σ, rotation w x y z;
  248 bytes a gaussian. How it was made is in `comment athenea key=value`
  header lines.
- **SPZ**: Niantic's, degree 3, harmonics at 8 bits (5 and 4 is the
  packer's default; flattened reflections live in the higher bands), the
  antialiased flag set, the fixed point chosen from the box (at most 20
  bits). Harmonics past SPZ's [-1, 1] are scaled down whole, not clipped.
  SPZ has no place for metadata: the sidecar says it.
- **glTF** (`.glb`): one `POINTS` primitive with `KHR_gaussian_splatting`
  (`kernel` `ellipse`, `colorSpace` `srgb_rec709_display`), float `POSITION`,
  `ROTATION` (x y z w), linear `SCALE`, linear `OPACITY` and
  `SH_DEGREE_l_COEF_n`, in `extensionsUsed` only. A file in another unit than
  the metre is under a node scaled back to metres. How it was made is the
  asset's `extras`. Read back by this engine (its own layout, node transforms
  not applied); not yet opened in another viewer.
- **USD** (`.usdc`, `.usda`): a `ParticleField3DGaussianSplat` as
  `athenea convert` writes one, up axis Y, `metersPerUnit` the file's unit;
  how it was made is the prim's `customData` under `athenea`.
- **The sidecar** `<out>.flatten.json`: how it was made (the tool, its
  version and the build's commit -- `-dirty` when built from uncommitted
  changes -- the source, the HDR and whether the stage's lights stayed on,
  the turn, the exposure, the fit's settings, the roughness floor, the unit
  and `metersPerUnit`, the count), what packing lost (below), each file and
  its size, and with `--validate` each measured format's rows under
  `quality`: `relMSE`, `p99`, `mean` and `meanPT` of the file against the
  path traced meshes, and `txRelMSE`, `txP99`, `txMean` of the engine's own
  TX raster under the same sky, per material and as `(all)`.

Nothing written depends on when or how fast the run went: the same inputs on
the same build write the same bytes. A `--range` sequence writes its pages
and `stream.txt` only: no sidecar, and metres.

**Units.** Spark keeps ln σ in [-12, 9] and SPZ in [-10, 5.94]. A small
object in metres has axes under the floor (a surface gaussian's disc is
micrometres thick); a large one in millimetres has axes over SPZ's ceiling
(0.38 m). `auto` takes the largest of metres, centimetres and millimetres
that leaves no more than 1% of axes under the floor -- SPZ's too where SPZ is
written -- and no more over a ceiling than metres would; failing that, the
one that loses fewest. The unit is in every file's metadata and the sidecar
(`metersPerUnit`: 1, 0.01, 0.001); PLY and SPZ have no unit of their own, so a
reader scales by it.

**What packing loses**, printed and in the sidecar under `lost`: for each unit
the axes under each floor (ln σ = -12 for PLY and glTF, -10 for SPZ) and over
each ceiling, and the gaussians a floor distorts (an axis lifted past a tenth
of the largest; a surface disc's thin axis lifted to the floor changes
nothing face on); the gaussians whose bands were shrunk to stay positive and
those SPZ scaled into [-1, 1]; and for each higher band, Spark's 8-bit clamp
(the 95th percentile of |c| over the band, at least 1), the share of
coefficients past it and the largest over it.

**Which file for which software.** What each target is said to read, and the
conventions of each format. "Checked" is what this engine's own readers and
writers check (`athenea_render_tests "[flatten]"` reads back PLY, SPZ 3 and 4
and glTF and draws them alike); everything else is to be verified.

| Target | Format | Checked |
|---|---|---|
| Spark 2.3.1, the web viewers on it | `ply`, `spz3` (Spark reads SPZ 1 to 3, not 4) | to be verified |
| three.js r186 (WebGPU) | `spz4`, `glb`, `ply` | to be verified |
| Blender's 3DGS add-ons | `ply` | to be verified |
| Unreal and Unity 3DGS plug-ins | `ply` | to be verified |
| USD (`UsdVolParticleField3DGaussianSplat`, OpenUSD 26) | `usdc` | written and read back by this engine |
| this engine (`athenea stage`, `view`) | any of them | yes |

| Format | Frame | Unit | Colour | SH |
|---|---|---|---|---|
| PLY | Y up as written | the file's (`metersPerUnit` in its comments) | sRGB display-referred, `0.5 + C0 f_dc` | degree 3, `f_rest` by colour |
| SPZ | right-up-back (Niantic's) | the file's (the sidecar) | as PLY, 8 bits | degree 3, 8 bits a coefficient |
| glTF | Y up, the unit's scale on the node | metres | `srgb_rec709_display` | degree 3, float |
| USD | Y up | `metersPerUnit` | as PLY | degree 3 |

**Printed.** Each cloud and its count, the roughness floor found, the sky,
its turn and the exposure, the losses above for each unit and which was
written, the box, each file's size and bytes a gaussian, and how long the
shading and fit and the packing and writing took.

### 2.8.2 `athenea lightmap` — a stage's light in textures over its own coordinates

Each mesh that carries the lightmap coordinates (`--uv`) is path traced at
every texel its triangles cover in its atlas -- the light its surface sends
out, emitters and bounces in it -- and the atlases are written beside a stage
that shows them: the source as a sublayer, each baked mesh unlit
(`primvars:athenea:unlit`, §4.3) and bound to a material whose first texture
is its atlas, read at the same coordinates.

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | |
| `-o`, `--output` | directory | `lightmap` | `lightmap_<atlas>.exr` (half, linear) and `lightmapped.usda` |
| `--uv` | primvar name | `st_lightmap` | a mesh without it is left as it is |
| `--size` | texels, 16 to 16384 | `1024` | an atlas's side |
| `--samples` | 1 to 65536 | `64` | paths a texel |
| `--bounces` | 0 to 16 | `3` | after the first hit |
| `--dilate` | rings | `8` | how far an island's light grows into the margin around it, before the denoiser and after it |
| `--extra-samples` | paths | `0` | a texel's average of paths added after the first pass, where the light is noisiest for its cost |
| `--pass-samples` | paths | `32` | `--extra-samples`: paths a texel an extra pass |
| `--max-passes` | integer | `16` | `--extra-samples`: extra passes a texel at most |
| `--no-denoise` | flag | denoised | leave the atlas as traced |
| `--planar` | flag | off | one atlas over the horizontal rectangle the meshes span (with `--prim`, a floor), whatever coordinates they carry, and `<name>.json` beside it; no stage is written |
| `--name` | text | `lightmap_<atlas>` | the files' name, without extension |
| `--bake-toward` | X Y Z, world units | none | each texel baked as a camera at that point sees it: the material whole, its polish and the reflections it shows included |
| `--bake-toward-radius` | world units | `0` | `--bake-toward`: the ball about the point the camera may stand in |
| `--prim` | prim path | every mesh | |
| `--time` | number | `0` | USD time code |
| `--default-lights` | flag | off | a dome and a sun for a stage with none |
| `--light-groups` | `GROUP[,GROUP...]` ‹repeatable›, at most 8 | none | emission groups (`primvars:athenea:lightGroup`) taken out of each atlas (baked at level 0) and baked into one of their own each, all in one pass: `<name>_emission_<group>.exr`, the group's whole light at level 1, direct and indirect, since a lightmapped mesh is unlit. `lightmapped.usda` binds the main atlas only; the sum at the groups' levels is the host's |

**Atlases.** A mesh goes in the atlas its `userProperties:lightmap_atlas`
says (an int or a float) -- on the mesh, or on the nearest prim above it that
has one, where Blender writes an object's properties -- 0 where none says; one file an atlas. A texel
the first triangle to reach it claims; one whose centre is within half a
texel of a triangle's edge is that triangle's. The bake is the path tracer's
own (`mesh2splat`'s), degree 0: what the surface sends out, the same in
every direction -- a lightmap holds no view-dependent light, and its
reflections are another pass's (`athenea:screenSpaceReflections`).

**Seen from one place.** With `--bake-toward` a texel is not the light its
surface sends every way but what a camera at that point -- within
`--bake-toward-radius` of it -- sees there, by the same paths
`mesh2splat --bake-toward` traces: a floor's sheen and what it reflects are
in the texture, right for a camera that turns about that point and only
for it. A texel whose surface faces away from the point bakes as usual.

**Planar.** With `--planar` the texels are laid over the rectangle the
meshes' world boxes span across the stage's two horizontal axes: u along +x,
v along +y under Z up (along -z under Y up), uv (0, 0) at the least corner,
the whole atlas for that rectangle -- for a floor a host draws as a quad.
`<name>.json` says where: the four corners in the stage's frame and in a Y-up
one (x, z, -y), the height (the boxes' top), the axes, and the texels a
metre along u and v.

**Denoised.** Where the build carries OIDN, the atlas is denoised in its own
space, guided by the albedo the bake reads at each texel and the way it
faces, each guide grown into the margins as the light is; the claimed
texels are then grown again, so a margin holds its island's light and not
what the filter spread across the border.

**What it does not do.** An instanced mesh is not baked; a GeomSubset's own
binding is stronger than the one written on its mesh, so a mesh with subsets
shows its materials, not its atlas.

### 2.8.3 `athenea vdb2splat` — a volume into volumetric gaussians, and back

A `.vdb` fog volume fitted by a sum of 3D gaussians, μ_t(x) = Σ σ_i G_i(x)
with each G_i of peak 1 (proposal 103): the density grid's extinction, and
the temperature and Cd grids beside it, if the file holds them, as
density-weighted means. The fit is the Vdb2Splat effect (§7.2) and every step
of it runs on the device; development.md §6.13 says how. The gaussians are
written as a ParticleField (below). `--back` writes the mixture evaluated at
the active voxels of the input's own density grid: a `.vdb` the path tracer
renders as it renders any volume.

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | path, required | — | a `.vdb`; with `--make-fixture`, the file written |
| `-o`, `--output` | path | none | `.usda`, `.usdc`, `.usd`; nothing is written without it |
| `--back` | path | none | a `.vdb` of `density` (and `temperature`, where the input has one) on the input's topology |
| `--density` | grid name | `density` | a float grid; the fit refuses a file without it |
| `--temperature` | grid name | `temperature` | a float grid, read where the file has it; its voxels are read at the density's. A sequence's fitted frames read it too, cold and warm, each frame's own (`flames` for a file whose fire is a flames grid) |
| `--colour` | grid name | `Cd` | a vec3 grid, read where the file has it, clamped to [0, 1] and kept as 8 bits a channel |
| `-n`, `--target` | integer | `20000` | the most gaussians written |
| `--em-iterations` | integer | `40` | EM steps on the geometry, first: each gaussian moved to the moments of the density it is responsible for |
| `--iterations` | integer | `100` | Adam steps on the geometry, after them |
| `--attribute-iterations` | integer | `20` | Jacobi steps on temperature and Cd, the geometry fixed; none without either grid |
| `--max-block` | `8`, `16`, `32`, `64`, `128` | `64` | voxels a side of the largest block one gaussian starts from; a third of it is the largest deviation a gaussian may take |
| `--min-std` | 0.05 to 10 | `0.5` | voxels: the smallest deviation a gaussian may take. Under about one voxel the mixture can match the grid at the voxel centres alone and differ between them, which a warm frame carried by the flow off the lattice shows (see decisions.md, "the smallest deviation") |
| `--emission-weight` | number ≥ 0 | `1` | what the temperature's spread in a block counts beside the density's error, the temperature scaled to the density's range |
| `--init-fraction` | 0.01 to 1 | `0.6` | the share of the budget the first cut holds; the rest is born where the residual is largest |
| `--densify-every` | integer | `20` | iterations between densify-and-prune rounds; none after 70 % of them |
| `--densify-rounds` | 0 to 64 | `0` | densify-and-prune rounds as a count: round k after k / (n + 3) of the iterations (EM and Adam), so the schedule scales with `--iterations` (4 over the default 140: every 20, as `--densify-every 20`; over 560: every 80); 0 uses `--densify-every`. A sequence's warm frames keep `--warm-densify-every` |
| `--learning-rate` | number | `0.1` | Adam's step, in log units for the peak and the factor's diagonal and in deviations for the centre; it decays a hundredfold over the Adam steps |
| `--split-share` | 0 to 1 | `0.5` | the share of a densify round's new slots that split the gaussians answerable for the most residual, each into two along its longest axis; the rest are born at the worst voxels |
| `--no-bins` | flag | off | the forward pass over every gaussian for every leaf, culled by its box, instead of each leaf's list, and the gradient a group a gaussian: the fit as it was before binning, for a timing |
| `--bin-slack` | number ≥ 0, voxels | `0` | how far a gaussian's box is widened in the leaves' lists, which are then kept over the iterations until a box leaves the leaf cells it was binned over; `0` rebuilds them every iteration. The result does not depend on it; on smoke2 a slack made the fit slower |
| `--checkerboard` | flag | off | each Adam step's gradient summed over the voxels of one parity, alternating step to step, counted twice: half the voxels a step (smoke2 at 50k and 300 steps: 3.98 s against 5.21, the density error 0.0395 against 0.0377) |
| `--quantise` | `half` \| `byte` | none | the fit's records quantised into the compact record and everything after (`--back`, `--measure`, `-o`) made from what it decodes to: the centre over the cloud's box and ln σ over its range in 16 bits each, the precision's factor as its diagonals' logs and its off-diagonals over the geometric mean of the diagonals beside them in halves (`half`, 24 bytes a gaussian) or in bytes over their ranges (`byte`, 20 bytes), Cd in rgb8 and the temperature in 8 bits over its range |
| `--compact` | path | none | with `--quantise`: the compact records as a file: a 64-byte header (`ATVG`, version 1, count, mode 0 half or 1 byte, then twelve float ranges: the centres' box low and high in index space plus half a voxel, ln σ's, the log diagonal's, the temperature's), the index-to-world map as 16 doubles (column-major), then 6 or 5 words a gaussian |
| `--from-compact` | path | none | the gaussians of a `--compact` file, its words decoded into records on the device, instead of a fit; `input` is the grid they are given back on and judged against, and `--back`, `--measure` and `-o` follow as after a fit |
| `--against` | `.vdb` | none | measures this grid's density against `input`'s over the active voxels and stops; the two must share a topology (a NanoVDB quantisation of `input` turned back into floats does) |
| `--device-mb` | integer, MB | `2048` | the device pool's ceiling on unified memory (a discrete card takes three quarters of what is free when that is more): the fit's working buffers come out of it, some 60 bytes a voxel of the leaves and the leaves' lists; bunny_cloud (85 525 leaves) needs more than the default |
| `--profile` | flag | off | the processor waits for every kernel and prints each one's time, the largest first: a breakdown, slower than the fit it times |
| `--density-scale` | number | `1` | density to extinction a world unit: for `--measure`'s rays and the opacity written for a standard viewer |
| `--measure` | flag | off | prints the way back's relative L2 error over the active voxels and its largest difference, and the closed-form transmittance against ratio tracking through the input along `--rays` random segments |
| `--rays` | integer | `4096` | `--measure` |
| `--ray-samples` | integer | `64` | ratio-tracking estimates a ray |
| `--make-fixture` | `mixture` \| `blob` \| `blob-sequence` | none | writes `input` and stops: a box of `--fixture-size` voxels a side, every voxel active, filled on the device with a known mixture of `--fixture-gaussians` random gaussians or a smooth noise ball, with a temperature grid |
| `--fixture-size` | integer | `96` | voxels a side |
| `--fixture-gaussians` | integer | `64` | `mixture` |
| `--voxel-size` | number | `0.05` | the fixture's voxel, world units |
| `--seed` | integer | `1` | the fixture's and the rays' |
| `--path` | directory ‹repeatable› | none | bundle directories searched after `$AOFX_PLUGIN_PATH` |
| `--sequence` | flag | off | `input` (and `--back`) name frames by a run of `#`, zero-padded to the run; with `--frames` |
| `--frames` | `FIRST LAST` | `0 0` | a sequence's frames, both included; also `--make-fixture blob-sequence`'s |
| `--independent` | flag | off | every frame a full fit of its own; otherwise each frame after the first starts from the frame before's gaussians in their own slots, carried by its `vel` where the file has one |
| `--warm-em` | integer | `0` | EM steps of a warm frame (EM after Adam's steps moves gaussians far: off by default) |
| `--warm-iterations` | integer | `30` | Adam steps of a warm frame |
| `--warm-learning-rate` | number | `0.03` | Adam's step on a warm frame |
| `--prune-mass` | 0 to 1 | `1e-6` | at a densify round, a gaussian under this share of the total mass goes and its slot is given again |
| `--warm-prune-mass` | 0 to 1 | `1e-6` | `--prune-mass` on a sequence's warm frames, whose rounds have only the slots it frees to give to new density |
| `--warm-densify-every` | integer | `20` | steps between a warm frame's densify-and-prune rounds (none after 70 % of them; 30 steps: one round): a full fit's schedule does not reach a warm frame |
| `--no-advect` | flag | off | a warm frame starts where the frame before left its gaussians |
| `--dt` | number | `1` | frames the flow carries the gaussians over, frame to frame |
| `--cloud` | path with a run of `#` | none | a sequence: each frame's gaussians, every slot (a dead one a speck of ln σ −30 at the origin, so the slots keep their places), as a 3DGS PLY: position, deviations and rotation in the world, the albedo as the base colour, ln σ in `f_rest_0` and the temperature in `f_rest_1` (the first two rest coefficients of red), opacity as `-o` writes it for a viewer. What `video-encode --each-a-frame` takes |
| `--from-athv` | `.athv` | none | a sequence: each frame's gaussians decoded from this video of `--cloud`'s splats (in order, through the hardware decoder) instead of fitted, then given back and judged as a fit is: the density error against `input`'s frame, the flicker, `--back`. `input` may be the grids a fit gave back, to judge the video against the f32 cloud |
| `--velocity` | grid name | `vel` | the flow's grid (vec3), read from each frame; the frame before's flow is laid on the current frame's active voxels. A staggered grid (class `staggered`, a MAC grid such as Mantaflow's `velocity`) is averaged from its voxels' two faces to their centres |
| `--velocity-units` | `world`, `mantaflow` | `world` | `world`: world units a frame (divided by the voxel). `mantaflow`: grid cells a Mantaflow time unit, of which a frame is 0.1 x 25 / `--fps` (0.10417 at 24) |
| `--fps` | number | `24` | with `--velocity-units mantaflow`: the sequence's frames a second |
| `--tile-dir` | directory | none | fits the grid a brick at a time (below) and keeps the plan and every brick's result here; the same command run again goes on from the first brick it had not finished. A directory holds one plan: another input, grid, margin, `--tile-cells`, `-n` or `--tile-weight` is refused |
| `--tile-cells` | integer | `0` | the most leaf-sized cells (8³ voxels: a leaf, or an active tile's share) a brick reads, its margin included; `0` takes `--device-mb` × 1024 / 48, some 48 KB of the pool a cell (the fit's 60 bytes a voxel, the leaves' picture and grid, the leaves the medium's reach adds) |
| `--tile-margin` | 0 to 256, voxels | `32` | how far about a brick's core it is read and fitted; only the gaussians whose centre lies in the core are kept |
| `--tile-weight` | `mass`, `energy` | `mass` | what a brick's share of `-n` is: its core's density summed, or its square summed |
| `--tile-refine` | integer | `30` | Adam steps of a second pass over every brick, warm from the gaussians of the whole mixture that reach it (no densify round, no prune), the ones whose centre lies in its core kept: a brick's margin then holds its neighbours' own gaussians; `0` skips it (on the half cloud the plain stitch left a seam and a density error of 0.199 against 0.152 unbricked; 30 steps, 0.152) |
| `--tile-seconds` | number, s | `0` | no brick is begun after this many seconds (0: no limit); the run says "run the same command again to go on" and exits 0 |
| `--back-grid` | `.vdb` | the input | with `--tile-dir`: the grid whose density topology `--back` is written on, read whole -- the same volume at another resolution (its own transform: the gaussians are mapped through the world) -- and the mixture measured against its density there |

A sequence prints, a frame: the gaussians alive, the density's relative L2 error given back, the fit's time, and from the second frame on the flicker -- sqrt(Σ((b₁ − b₀) − (o₁ − o₀))² / Σ(o₁ − o₀)²) over the active voxels, what the frame-to-frame change of the grid given back gets wrong of the original's -- and how many of the frame before's gaussians are alive in the same slot, and how far they moved over their mean deviation. `--measure` prints the temperature's error too, weighed by the density (the fit's own measure: where there is no density a gaussian's temperature says nothing) and unweighted. `--make-fixture blob-sequence` writes `--frames` of the noise blob carried by a known flow -- a turn about the vertical through it of 2π/120 a frame and a rise of 0.3 voxels a frame -- each with its `density` and `vel` (world units a frame).

**Bricks** (`--tile-dir`): a grid larger than the device, or than the host
memory a whole read takes, is cut into bricks and fitted one at a time. The
plan is made from the tree's structure alone (no value decompressed): its
leaf-sized cells cut by a k-d split at the median cell along the longest side
until a brick, with its margin, holds at most `--tile-cells`. A brick is read
alone -- OpenVDB's delayed loading decompresses only the leaves inside it --
and goes through the device a pass at a time: its sums (its core's mass, what it
reads, its core's energy); its fit, of `-n` × its weight's share × what it
reads over its core's mass, of which the gaussians whose centre lies in the
core are kept; the seams' pass (`--tile-refine`); and with `--measure` its core given back from every gaussian
whose box meets it, the sums of the squares adding up to the whole grid's
relative L2 (printed brick by brick, then in all). The fit's options apply to
every brick; `--temperature`, `--colour`, `--quantise`, `--rays` and the
sequences are not read with bricks (the density alone is fitted). Files in
the directory: `plan.txt`, `sums_NNNN.txt`, `fit_NNNN.rec`, `refine_NNNN.rec`
(a 20-byte header -- `BRCK`, the count kept, the budget or the refine steps,
the count written, the fit's seconds as a float -- then 16 floats a gaussian,
the effect's records in the input's index frame) and `measure*_NNNN.txt`.

What the stage holds, on its `UsdVolParticleField3DGaussianSplat`, besides
the schema's positions, orientations, scales and `radiance:base`:

| Primvar | Type | Meaning |
|---|---|---|
| `primvars:athenea:splat:volume` | bool | `true`: the gaussians are a medium, not a surface |
| `primvars:athenea:volume:sigma` | half[] ‹1 a gaussian› | the extinction's peak, in the grid's density units (the Volume's `densityScale` multiplies it) |
| `primvars:athenea:volume:albedo` | color3h[] | Cd, 1 where the file has none |
| `primvars:athenea:volume:temperature` | half[] | the temperature, where the file has one |

The positions and scales are in the grid's world (its index-to-world map).
`radiance:base` holds Cd and, as opacity, 1 − exp(−τ) through the gaussian's
middle along its mean deviation, τ = σ · `--density-scale` · √(2π) · s, never
under 1/254 (a loader drops what is fainter than 1/255): what a standard
viewer draws. This engine's raster draws the medium itself (§4.3, a medium
of gaussians) and reads no opacity. The budget counts the gaussians that are written;
fewer are written where the coarsest blocks the volume holds are already
more than `--init-fraction` of it.

```sh
athenea vdb2splat smoke.vdb -n 50000 -o smoke_gs.usdc --back smoke_back.vdb --measure
athenea vdb2splat blob.vdb --make-fixture blob --fixture-size 128
athenea vdb2splat cloud.vdb -n 200000 --tile-dir cloud_bricks --device-mb 14336 --tile-refine 30 --tile-seconds 250 --measure -o cloud_gs.usdc --back cloud_half_back.vdb --back-grid cloud_half.vdb
```

### 2.9 `athenea visibility` — what a skinned cloud casts, baked by part

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | the cloud's stage |
| `--prim` | prim path | `/World/Splats` | the ParticleField |
| `--skeleton-stage` | path, required | — | the source stage, for the joint hierarchy |
| `--skeleton-prim` | prim path, required | — | the Skeleton on it |
| `-o`, `--output` | path | none, edits in place | write a copy instead |
| `--parts` | integer | `12` | how many parts the rig is split into |
| `--min-joints` | integer | `6` | a subtree smaller than this stays with its parent's part |
| `--grid` | integer | `24` | probes along each axis of a part's box |
| `--octave` | integer | `16` | directions along each side of the octahedral map |
| `--cut` | number | `0.001` | transmittance under which a bake ray stops |
| `--time` | number | `0` | the instant the stage is committed at |

### 2.9.2 `athenea splat-transfer` — a TX transfer baked on a cloud that has no mesh

`mesh2splat --transfer` bakes a transfer by path tracing a mesh. A cloud made
without one -- surfels on the level set of a capture's opacity, a cloud made
from renders -- is baked here against itself and the stage's other clouds,
with the splat ray tracer's structures (the hardware route: a device with ray
queries). Written as mesh2splat writes a TX transfer (16 direct values, 48
indirect, 48 of the reflected field, the open directions), so the cloud
relights the same way.

| Option | Value | Default | Notes |
|---|---|---|---|
| `stage` | path, required | — | `.usd`, `.usda`, `.usdc`; every `ParticleField3DGaussianSplat` on it is traced, in its own space |
| `--prim` | prim path, required | — | the ParticleField baked |
| `-o`, `--output` | path, required | — | the stage written, flattened, the transfer on `--prim` |
| `--cells` | 16 or 32 | `16` | cells a side of the open directions over the whole sphere (8 or 32 ints a gaussian) |
| `--grid` | integer, a multiple of `--cells`, at most 128 | `32` | rays a side of the octahedral grid the halves are summed over: `grid²` rays a gaussian a pass |
| `--offset` | number | `1` | a ray starts this many of its gaussian's widest sigma off the surface, on its own side: less lets the rays graze the gaussians beside it on the same surface |
| `--cut` | number | `0.001` | transmittance under which a ray stops |

- **Normals.** `primvars:athenea:splat:normal` where the cloud keeps it,
  else each gaussian's thinnest axis. They must face out of the surface: the
  bake prints what share of the open directions is on the side they face, and
  says so when it is under a third.
- **A solid glass** (`primvars:athenea:splat:ior` over 1, constant): as the
  path tracer bakes one -- its open directions behind it closed by its own
  far face, and its field over the whole sphere, a direction behind its
  surface bent in by the index and sent on past its own gaussians, carrying
  the glass's throughput (Fresnel at both faces, its colour as the tint
  twice) times what it meets and the white sky past it: what the raster's
  lens reads through it. The bent ray leaves at the glass's own far face --
  its nearest gaussian there -- bent out again by the index through that
  gaussian's normal, or reflected once where total internal reflection holds
  it.
- **A solid glass's lens.** The raster's lens takes a glass's far face from a
  sphere of each gaussian's mean curvature, and turns the room over as a
  whole ball does for any curvature over zero; at none it leaves the room
  straight, as a slab. The bake writes `primvars:athenea:splat:curvature`
  over the glass's own with the one of the two its far faces agree with --
  each far face's normal against the ball's and the slab's, summed over the
  ways through: the prim's own shape operator where the ball wins and it is
  convex, else a sphere whose diameter is the glass's thickness head on
  (`2 / thickness`, in uu and vv); zeros where the slab wins. It prints how
  many gaussians took each.
- **One prim a run.** A second prim is baked from the first run's output:
  `athenea splat-transfer a.usdc --prim /A -o b.usdc`, then
  `athenea splat-transfer b.usdc --prim /B -o c.usdc`.
- **Gaussians dropped on loading** (a degenerate record) keep zeros in the
  arrays, which have the file's length.
- **What it computes:** the direct half and the open directions by quadrature
  over the octahedral cells, as the path tracer's transfer computes them with
  cells; the indirect half and the reflected field from what each ray meets,
  one bounce off the clouds, each met gaussian its albedo (its base colour in
  linear light) times its own direct half. Specular bounces are not there:
  a met coat or metal sends its diffuse share alone.

```sh
athenea splat-transfer dragon.usdc --prim /Splat/Ior_1_55 -o dragon_glass.usdc
athenea splat-transfer dragon_glass.usdc --prim /Splat/Opaque -o dragon_tx.usdc
```

### 2.9.1 `athenea lights merge` — a cloud with its lamps

The base cloud (every lamp off) and one cloud a group of lamps into the base
with a light layer a group, which a frame adds times each group's weight
(§3.6). Each layer cloud must be the same conversion of the same geometry as
the base, with that group alone lit at radiance one.

| Option | Value | Default | Notes |
|---|---|---|---|
| `base` | path, required | — | `.usd`, `.usda`, `.usdc`: the cloud with every lamp off |
| `--layer` | `GROUP=CLOUD` ‹repeatable›, required | — | a group's cloud; `GROUP` becomes `primvars:athenea:splat:lightLayer:GROUP` and must be a valid identifier. Its constant term is taken (`0.5 + SH0 dc`, linear where the cloud says `primvars:athenea:splat:linear`, else through the sRGB curve); its other harmonics are not |
| `--lights` | path | none | a `.lights.usda` sidecar whose `LightGroups`, `LightStates` and `LightRules` Scopes are copied under the cloud's prim, wherever in the sidecar they stand |
| `--prim` | prim path | the first ParticleField | the base's field; a layer's is its first |
| `--tolerance` | number | `1e-4` | how far a layer's gaussian may stand from the base's, per coordinate, relative to the coordinate (absolute below 1) |
| `--drop-below` | number | `0` | a layer none of whose gaussians sends out more than this per unit of radiance (in any channel) is dropped and said so |
| `-o`, `--output` | path, required | — | the base's root layer, its layers authored on its field |

It prints a line a group (`lights merge: cruce: 412093 of 3061200 gaussians
lit`, `, dropped` for one dropped), a line a Scope copied, and `lights merge:
wrote PATH`. It refuses, and writes nothing, when a layer holds another
number of gaussians:

```
lights merge: 'layer_drl.usdc' (drl): 3061199 gaussians where the base 'base_tx.usdc' has 3061200; a layer must be the same conversion of the same geometry
```

or when any of its gaussians stands elsewhere:

```
lights merge: 'layer_drl.usdc' (drl): 12 of its 3061200 gaussians are not where the base's are (tolerance 0.0001); a layer must be the same conversion of the same geometry
```

A layer that does not say its colours are linear is read as sRGB and warned
about. The comparison and the conversion are a kernel each layer; two
counters and the layer's floats cross back.

### 2.10 `athenea aofx` — the effect plugins

Two sub-subcommands.

`athenea aofx list` prints every bundle found, loaded or refused, and what each
declares: its effects, their inputs and their parameters with defaults.

| Option | Value | Default | Notes |
|---|---|---|---|
| `--path` | directory ‹repeatable› | none | searched after `$AOFX_PLUGIN_PATH` |

After these, the engine's own bundles: `<exe>/../aofx` when it exists (an
install, and a build tree), else the build's `aofx/` recorded at build time.

`athenea aofx run` runs one effect over EXR files.

| Option | Value | Default | Notes |
|---|---|---|---|
| `effect` | identifier, required | — | for example `tv.mediapro.aofx.invert` |
| `inputs` | paths, required ‹repeatable› | — | in the effect's input order, or `Clip=path` |
| `-o`, `--output` | path | `out.exr` | |
| `--param` | `name=value` or `name=v1,v2,...` ‹repeatable› | the effect's defaults | |
| `--time` | number | `0` | frame time |
| `--path` | directory ‹repeatable› | none | |

```sh
athenea aofx list
athenea aofx run tv.mediapro.aofx.invert shot.exr -o inverted.exr
```

### 2.11 `athenea compare` — what an image holds, measured on the GPU

One image prints the mean and the largest value of each channel. Two print that
for both, then how far the first is from the second, the second taken as the
reference: the relative HDR error (`relMSE`, p99 and largest relative
difference), the 8-bit sRGB code-value distribution (p99, largest, pixels
over 2), and as it is seen: PSNR of the sRGB-encoded colour and the mean SSIM
of its luminance over a 7 x 7 box (`display`). The CPU only reads the files; every number is a kernel's. The kernels
are the Measure effect's (§7.1), run through the AOFX host as a compositor runs
them, so the bundle must be on the search path: one built in this tree always
is.

| Option | Value | Default | Notes |
|---|---|---|---|
| `image` | path, required | — | an EXR |
| `reference` | path | none | an EXR of the same size |
| `--window` | `X0 Y0 X1 Y1` | the whole image | pixels in [X0, X1) × [Y0, Y1), rows counted from the bottom; the means only, the differences are over the whole image. An X1 or Y1 of 0, or past the edge, is the edge |
| `--heatmap` | path | none | also writes the effect's picture, an EXR the size of `image` |
| `--show` | `source`, `difference`, `relative`, `codes` | `codes` | what `--heatmap` draws: the Measure effect's `mode` (§7.1) |
| `--gain` | number ≥ 0 | `1` | what `--heatmap` is multiplied by; the numbers do not depend on it |
| `--min-alpha` | 0 to 1 | `0`, every pixel | the differences (relMSE, the distributions, PSNR, SSIM) only where the reference's alpha reaches this; a path traced volume's alpha is 1 − its transmittance, so 0.01 is where it lets through less than 99 %. The means are not masked |
| `--mask` | path | none | an EXR of the same size deciding the pixels compared instead of the reference's alpha (`--mask-mode`) |
| `--mask-mode` | `alpha` \| `darker` | `alpha` | `alpha`: where the mask's alpha reaches `--min-alpha`; `darker`: where the reference's luminance is under `--mask-ratio` of the mask's -- a shadow on a ground, the mask the ground rendered without what casts it |
| `--mask-ratio` | number ≥ 0 | `0.9` | `darker`'s share |
| `--exclude` | path | none | an EXR of the same size whose pixels of alpha ≥ `--min-alpha` are left out (the caster itself, rendered alone) |
| `--path` | directory ‹repeatable› | none | bundle directories searched after `$AOFX_PLUGIN_PATH` |

A mean keeps its sign, which a difference does not: a white furnace that must
return at most 1, or a converted plane that must cover all of its pixels, is a
mean.

```sh
athenea compare cloud.exr mesh.exr
athenea compare furnace.exr --window 192 192 320 320
athenea compare render.exr golden.exr --heatmap where.exr --show relative --gain 4
```

### 2.12 `athenea migrate` — lucabRTrender's files under athenea's names

athenea is lucabRTrender renamed, and a file written before the rename names
nothing this engine reads: its schemas, its primvars, its settings and its
`.lrtc` clouds are ignored. `migrate` writes a copy under the new names; the
input is never written to.

| Option | Value | Default | Notes |
|---|---|---|---|
| `input` | path, required | — | `.usda`, `.usdc`, `.usd`, `.usdz` or `.lrtc` |
| `-o`, `--output` | path, required | — | the same kind of file: a layer as `.usda`, `.usdc` or `.usd` (a `.usd` keeps the input's encoding), a package as `.usdz`, a `.lrtc` as `.athc`; never the input |
| `-r`, `--recursive` | flag | off | also migrates every layer, package and `.lrtc` the file names -- sublayers, references, payloads, value clips, asset-valued attributes -- that lies under `--root`, each to the same place under the output's directory |
| `--root` | directory | the input's directory | what `--recursive` may copy; it must hold the input, and may not be the output's directory |
| `-q`, `--quiet` | flag | off | prints the warnings and the totals only |

What is renamed, layer by layer, without composing the stage (each layer
keeps its own opinions, variants included):

| Before | After |
|---|---|
| `LrtSplatEditAPI`, `LrtSplatLightingAPI`, `LrtSplatSkinningAPI`, `LrtPointStyleAPI`, `LrtStreamedAssetAPI`, `LrtSplatVisibilityAPI`, `LrtSplatCryptomatteAPI`, `LrtVolumeAPI` in `apiSchemas` | `Athenea…API` |
| any property whose name has an `lrt` component: `primvars:lrt:splat:*`, `lrt:*` render settings, `outputs:lrt:*` | the same with `athenea`; value, metadata, time samples and connections kept |
| a connection or relationship target naming such a property | the renamed property |
| `hydra:rendererName` `lrt`, `HdLrtRendererPlugin` | `athenea`, `HdAtheneaRendererPlugin` |
| `customData` and `customLayerData` keys with an `lrt` component | the same with `athenea` |
| an asset path ending `.lrtc` | `.athc` |
| a `.lrtc` (`LRTC`, version 1) | a `.athc` (`ATHC`, version 1, no normals); the payload is copied as it is |

Asset paths. A relative path to a file that is not copied (a texture, a layer
without `--recursive`, one outside `--root`) is made absolute when the output
is in another directory, so it still resolves (`anchored` in the report).
With `--recursive`, a path to a migrated copy names the copy: relative as it
was, or absolute to where the copy is. Inside a `.usdz` every path stays
relative and a `.lrtc` is converted and renamed in the package; the files keep
their order, so the first is still the root layer.

Every rename is printed, one a line (`schema`, `property`, `target`, `value`,
`metadata`, `asset`, `anchored`, `file`, `warning`), and a total. A file
already migrated is written unchanged and reports no rename. A `warning` is
something left as it was: a property whose new name is already authored
beside it (the new one wins), a `.lrtc` the copy names that does not exist
yet (run `migrate` on it), a `.lrtc` in an expression or a clip template.
USD does not keep a `.usda`'s `#` comments.

```sh
athenea migrate old/shot.usda -o new/shot.usda
athenea migrate ~/assets/Sparrow/FilmGs.usda -o ~/migrated/FilmGs.usda --recursive
athenea migrate cloud.lrtc -o cloud.athc
```

## 3. Tasks

### 3.1 A model into a cloud

`athenea mesh2splat` turns the meshes of a stage into one cloud of gaussians and
writes it as a `UsdVolParticleField3DGaussianSplat`. The defaults convert and
bake the light in; the decisions below are the ones worth making by hand.
What is converted is what the renderer draws: an invisible mesh, or one
under an invisible prim, makes no gaussians, and a PointInstancer's
prototype is converted once per instance, where each instance stands. So is
a mesh under an `instanceable` prim: once an instance, at the instance's path.

**How many gaussians, and where.** `--resolution` is cells across the longest
side of a box, and `--density` says which box: `per-model` measures everything
being converted at once, `per-mesh` measures each mesh on its own. Per-model
is what the original algorithm does, and it means a large object in the scene
dilutes a small one — a sixteen-unit ground plane under a two-unit car gives
the car an eighth of the cells it gets when converted alone. Per-mesh gives
every mesh the same number of cells across its own longest side, with the cell
held in world units between `--cell-min` and `--cell-max` so a badge does not
become finer than the eye can use and a floor does not become coarser than the
frame can show. Left at zero, those bounds derive from the model: the
coarsest is the model's own cell, and the finest an eighth of it.

**What a cell buys, besides detail.** It is also the sharpness of every
reflection the cloud carries: a ray crosses gaussians spread over a couple of
cells of surface, their normals differ by that arc, and the blend averages
their mirror directions over it. Measured on a unit sphere of gold asking for
`specular_roughness` 0.08, against the same sphere path traced as a mesh: a
cell of 0.0281 reads as roughness **0.34**, 0.0141 as **0.20**, 0.0070 as
**0.14**. A cloud reads as the mesh at **`r + 9c/R`**, `c` the cell and `R`
the radius of curvature, so a mirror at roughness `r` wants a cell under
`r/9` of that radius. Fifteen times the gaussians cost 36 % more time a frame
— 13.4 ms to 18.2 ms at 900 x 340 and 64 paths — and sixteen times the disk,
10 MB to 157 MB. What binds is `--max-splats` and the file, not the tracer.

The Mustang hero stage at `--resolution 512`, with a sixteen-unit ground plane
in it:

| Density | Total | Bumper | Bonnet | Ground | Meshes run twice |
|---|---|---|---|---|---|
| `per-model` | 375 199 | 762 | 2 326 | 262 144 | 1 |
| `per-mesh` | 934 338 | 3 082 | 20 279 | 262 144 | 5 |

The ground is at its budget in both: it is two triangles and the cell ceiling
decides it, not the density.

**The budget.** `--max-splats` is a ceiling over the whole stage. Every mesh
(every GeomSubset of one) is counted first -- a run of the effect with room
for one gaussian, which counts everything and writes nothing -- and when they
want more than the budget it is shared in proportion: each gets
`budget × wanted / total` (and one at least), and walks a cell
`sqrt(wanted / share)` times coarser so that it wants about that. That is one
density floor for the whole stage: every mesh loses density alike and none is
dropped. The coarsening is not exact -- the cells along a triangle's edges, and
a thin triangle's whole walk, shrink with the cell and not with its square --
so every mesh is then counted again at its coarser cell, and that count is its
share. The shares are scaled alike, by the largest factor whose counts together
still fit the budget (a step by `budget / sum`, then halving; at most twelve
rounds, stopping within 1% under the budget). No mesh loses triangles, and the
cloud comes out at or just under `--max-splats`: on a large stage within 1%, on
a few thin triangles, whose counts move in whole rows of cells, several percent
under. The warning says how many were wanted, a line `at their coarser cells
the pieces want N splats, P% of --max-splats` what the shares came to, and each
mesh's log line how much coarser it walked. The counts cost one short run a
mesh a round.
Where no factor fits -- a triangle smaller than a cell is still one
gaussian at its middle, so a stage made of them (a hair tube is three faces
0.16 mm across) counts nearly as much at any cell, and those alone can be over
the budget -- each mesh over its proportional share is counted once more
without its sub-cell triangles, and the share of those it keeps is what its
share leaves, chosen by a hash of the triangle: the thinning is spread over
the whole part (the log says `N of them are sub-cell triangles, P% of those
kept`), and the search runs again over the thinned counts. `--budget-in-order`
leaves such a stage its first gaussians in mesh order instead. With `--fibres`
the strands are counted apart and keep what they count; the surfaces share the
rest.

**From a camera.** `--cell-from-camera` sizes each mesh's cell by the camera
that will look at it (Mesh2GS's rule): `z × (aperture / pixels) / focal`,
`z` the distance from the camera to the nearest point of the mesh's box (its
near clip at least, and zero inside the box), so one cell covers about one
pixel where the mesh is nearest. Every triangle of the mesh walks exactly
that cell. A free camera that is not in the stage is not known to the
conversion, so this is an option and not the default. With `--lod-levels`,
level *n* walks a pixel 2^*n* wide.

**Finer where the surface asks.** Three rules make a piece's cell finer, each
at most four times (`--refine-metal`, `--refine-glass`, `--refine-texture`),
with or without a camera. Each is off unless asked for (`auto` is four
times). A sharp reflector -- metallic or specular,
base roughness under 0.2, not glass, the coat not asked -- whose normal turns
under a cell gets a cell over which three quarters of its area turns by at
most four lobes, a lobe being roughness² (0.02 at least): chrome trim, a
badge, a lamp's reflector. A clear glass -- transmitting, base roughness
under 0.2 -- is specular too and gets the same cell for the same turn: a
headlight's cover, a lens; a frosted glass does not. An albedo map that moves across a cell -- its
brightness spreading by more than 0.02 on a tenth of the piece at least --
gets a cell of two texels: a decal's letters, not a brushed metal's grain.
A paint, a rough metal, a plain map keep their cell exactly. The finer cell
still respects `--cell-min`, and the budget coarsens it like any other. Each
piece's log line says what it got and why (`refined x4.00 for its curvature:
...`); with none of the three given, or `off` for all three, the conversion
is as it was.

**Textures.** Each map travels to the device as float4, sixteen bytes a texel,
so a 4k map is 268 MB and a car with fifteen of them does not fit. The
conversion samples a map once per cell, and at `--resolution 512` the model is
512 cells across, so most of a 4k map is thrown away before it is read.
`--texture-size 1024` is the default ceiling; `0` reads maps at their own size
and is for a close-up of one object.

**Displacement.** A material's height moves its gaussians, which is where a
cloud is cheaper than a mesh: a gaussian is a point, so raising it costs
nothing, where a mesh has to be cut finer than the relief before it can move
at all. The height is read from UsdPreviewSurface's `displacement` (through
UsdUVTexture's `scale` and `bias`, on the channel connected), or from a
MaterialX `displacement` node (`ND_displacement_float`, times its `scale`)
that the material's displacement terminal names; a constant with no map moves
the whole surface. It is in the mesh's own units, so a mesh scaled by two
displaces twice as far. A vector displacement is not read, and the log says
so.

Each gaussian stands on the relief and is turned to it. Where the relief is
steep a cell of the flat surface becomes a longer patch of the relief, and
the cell is split into as many gaussians along each axis as that stretch asks
for, up to `--displace-refine`; a cell that wanted more is left thinner, and
the log counts them:

```
mesh2splat: 312 cells of relief wanted more than 8 gaussians along an axis and were left thinner (--displace-refine)
```

The count is the cost. A cobbled floor and a cobbled ball at `--resolution
768`: 533 029 gaussians flat, 1 505 305 displaced, most of them on the ball,
whose relief is as tall as its cobbles are wide.

The light bake starts from the point of the flat surface under each gaussian
-- the tracer holds the flat mesh -- and shades it as the relief faces, so
the relief is lit as it is turned. What it does not carry is the relief's
shadow on itself: nothing in the tracer stands where the relief does.
`--no-displacement` converts the flat surface. Hydra's own mesh route ignores
displacement.

**What it gives off.** A material's emission is carried, a gaussian at a time,
as the linear radiance its mesh is rendered with: standard_surface's
`emission` times `emission_color`, OpenPBR's `emission_luminance` times
`emission_color` (nits, multiplied in as they stand, which is what its graph
does), glTF's `emissive` times `emissive_strength`, and UsdPreviewSurface's
`emissiveColor`. A map on the colour is the colour and the weight multiplies
it; a map on the weight is read on one channel and the colour multiplies it.
The log line of a mesh that gives off light says so:

```
mesh2splat: /World/Quad uses /World/Looks/Screen (colour 0.50 0.50 0.50, ..., emission 2.000000 2.000000 2.000000 x '.../emission_gradient.png')
```

It is written as `primvars:athenea:splat:emission` (§4.3) only where some
material of the stage emits. Relit (`--no-bake`) and transferred clouds add it
when they are drawn; a baked one holds it in its colours already. What it
does not do is light anything: the mesh's emissive triangles are a light for
the path tracer, the cloud's gaussians are not. An OpenPBR coat over the
emission, which tints and dims it on the mesh, is not carried.

**A mesh with no material** is converted as the renderer draws it: its
`displayColor` where it has one colour, else Hydra's grey (0.18), with the
plain dielectric's defaults (roughness 0.5, no metal). A colour a vertex is
not read; the grey stands.

**What it layers over its base.** What a material puts over its colour,
metalness and roughness is carried as constants of the material: the
dielectric reflection's weight and tint (OpenPBR `specular_weight` and
`specular_color`, standard_surface `specular` and `specular_color`, glTF
`specular` and `specular_color`; the tint is also a metal's edge colour) at
the specular's index (`specular_ior`, `specular_IOR`, `ior`); a clear coat
(`coat_weight`, `coat`, UsdPreviewSurface `clearcoat`, glTF `clearcoat`, with
its roughness and index; UsdPreviewSurface's coat is at its own `ior`), with
OpenPBR's `coat_darkening` (1 by default there, none in the other
vocabularies); and a sheen, its colour times its weight (OpenPBR's fuzz,
`fuzz_weight` x `fuzz_color`; standard_surface `sheen` x `sheen_color`; glTF
`sheen_color`) with its roughness. A UsdPreviewSurface in
its specular workflow (`useSpecularWorkflow` 1) is carried as the index whose
reflectivity head on is its `specularColor`'s brightest channel, tinted by the
colour over it, and no metal. A map on the specular's weight or colour, the
coat's weight or roughness, or the sheen's colour, weight or roughness is
sampled at every gaussian, as the base's maps are, in place of the input's
constant -- the first three maps a material has; past those, and on an index
or `coat_darkening`, the constant stands and the log says so. Each surface's own defaults are what is
assumed where nothing is authored (an OpenPBR coat at 1.6, a standard_surface
one 0.1 rough at 1.5). The log line of a mesh whose material layers anything
says what:

```
mesh2splat: /World/Ball layers specular 1.00 x (1.00 1.00 1.00) at 1.500, coat 1.00 rough 0.00 at 1.450, sheen (0.00 0.00 0.00) rough 0.30
```

They are written (the nine primvars of §4.3 from `specularWeight` on) only
where some material of the stage differs from the plain specular -- weight
one, white, an index of 1.5, no coat, no sheen -- and then for every
gaussian. Relit, transferred and baked clouds alike reflect with them when
they are drawn: a bake keeps the body and leaves the reflections to the frame.
The bake tells a metal from a polish by the material's metalness, so a dark
metal under a lacquer (a car's paint, a 0.05 base) bakes as the metal it is
rather than as nothing.

**Fewer gaussians where the surface is the same.** A gaussian a cell is what
the surface costs wherever it is, and most of a surface -- a painted panel, a
wall, a floor -- is the same from one cell to the next. `--simplify` walks each
triangle as a tree of blocks of 8, 4 and 2 cells a side and makes a block one
gaussian of its size where what the maps say is the same across it, within the
tolerance. A block's gaussian is as wide as the block and its tail reaches a
block past each side, so that reach must agree too and must lie inside the
same triangle: an edge in the texture keeps its cells, and a mesh's border does
not grow a fringe. So it pays on large triangles -- floors, walls, panels --
and not on a mesh finer than its blocks.

A floor of cobbles at `--resolution 768`, flat: 262 145 gaussians, 99 413 at
`--simplify 0.02`. The ball beside it, 2304 triangles, is finer than its
blocks and keeps 270 884. The relief is curved everywhere and merges little:
349 701 to 309 972 at 0.02, 272 664 at 0.1. The walk costs conversion time --
1.3 s to 6.2 s without a bake on that stage -- and the bake then has fewer
gaussians to trace. When simplifying, each gaussian's bake is spread over its
footprint rather than taken at its centre; raise `--bake-samples` with it, or
a glint caught by a few paths is spread over a whole block.

**Fewer gaussians afterwards, on any cloud, with all it carries.** `--simplify` only merges within
large triangles. `athenea decimate` works on the cloud itself, whatever made it
-- a conversion, a capture: it builds the levels of detail and keeps, for
good, the coarsest merge that stands for what is under it, and every splat
where none does. A merge stands for its splats when they lie within
`--reach` of it, when they are discs it is no thicker than their surface
allows, and when few of them (`--outliers`) differ from it in colour by more
than `--colour-tolerance`; and a merge's tail, which reaches past its splats,
may not land on anything of another colour at all. A merge is written wider
than its moments make it, so that it overlaps its neighbours as its splats
overlapped theirs.

Measured on the cobbles converted at `--resolution 768` and baked at 64
paths, drawn by raster at 1200 x 800 against the undecimated cloud:

| | Kept | Image RMS |
|---|---|---|
| defaults | 82.9 % | 0.0020 |
| `--colour-tolerance 0.1` | 37.9 % | 0.011 |
| baked at 256 paths, defaults | 53.9 % | |
| the same conversion unbaked, defaults | 57.8 % | |

A baked cloud carries its bake's noise, one gaussian differing from the next
by a few per cent, and the tolerance has to clear it: at 256 paths the
defaults keep 53.9 % where at 64 they keep 82.9 %. It takes seconds:
533 007 gaussians in 5 s.

**The light bake.** By default the conversion path traces the scene's light
into every gaussian and fits it to harmonics, so the cloud stands under the
light it was converted in and needs no lights to be drawn. `--bake-samples`
and `--bake-bounces` are the quality; `--bake-degree` is how much of the
direction the result keeps — 0 is one colour, 2 is where a highlight starts to
look like one. `--no-bake` keeps the material instead, and the cloud is relit
by whatever scene it is put in.

The bake is taken in two halves, the direct light and the indirect, as sums:
`--bake-samples` paths at every gaussian, then `--bake-extra` more on
average where the first pass was noisiest for what its paths cost, then the
light filtered between neighbouring gaussians of one prim by the
`SplatBakeFilter` bundle, which must be on the AOFX search path while
`--bake-filter` is above 0. On the pawn under an HDRI the defaults take 10 %
longer than 256 paths a gaussian and carry half their error against a
4096-path bake (docs/decisions.md, "The bake's grain").

**A cloud that carries the sky instead of the light.** `--transfer` bakes a
transfer vector: for every gaussian, how much of an environment arrives from
each direction, which is geometry and has no colour and no sky in it. A frame
then combines it with the sky the cloud is actually under, so the same file is
right under any environment, where a baked cloud is right under one. The cost
is the file: nine floats a gaussian for the direct half, and twenty-seven more
for the half that arrived after bouncing off the scene, which `--no-indirect`
leaves out. The rays are the same rays, so the second half is free to bake and
`athenea:splatTransferIndirect` turns it off at render time without re-baking.
A transfer and a light bake are exclusive: one is what the light did, the
other is what any light would do.

**A transfer that turns with the gaussian.** Nine harmonics are in the world
and stay there when a skeleton turns the gaussian. `--transfer-lobes 1` or `2`
-- and `--skinned`, where two is the default -- keeps the direct half instead
as one or two zonal lobes a gaussian, each an axis written in the gaussian's
own frame and three coefficients: ten floats a gaussian against nine, with no
indirect half, and the shadow bits laid out over the gaussian's frame. Every
frame turns the axes with whatever frame the gaussian has, so the transfer
follows the wing. A skinned cloud is posed at `--time` before the bake traces
it, since the stage it traces is posed there; what the lobes hold is what that
pose let through around each gaussian, so occlusion by another limb in another
pose is not in them. The fit is the `SplatTransferZonal` bundle, which must be
on the AOFX search path, and the log says its relative error against the nine
harmonics it replaces, `|f - g| / |f|` over the sphere, as a median, a 90th and
a 99th percentile (each the upper edge of a quarter octave):

```
mesh2splat: transfer kept as 2 zonal lobes in each gaussian's frame for <n> gaussians in <t> ms; relative error against the nine harmonics: median <a>, p90 <b>, p99 <c>
```

**A cloud that moves.** `--skinned` builds the gaussians in the bind pose and
gives each one the joints that carry it, so the cloud is deformed at render
time by the Skeleton it is bound to. A bake is refused with it, because light
baked in one pose is wrong in every other. Each gaussian also keeps how its
weights change across it (`jointWeightGradients`, twelve bytes a gaussian),
which is what makes it stretch across a bend as its triangle does; a cloud
converted before those were written still moves, by the blend of its joints
alone, and gains them by being converted again.

```sh
athenea mesh2splat car.usda --density per-mesh --resolution 512 \
    --max-splats 20000000 -o car_gs.usdc
athenea mesh2splat bird.usda --skinned --resolution 1100 -o bird_gs.usdc
athenea visibility bird_gs.usdc --skeleton-stage bird.usda --skeleton-prim /World/Skel
```

The last line is the third bake: what the cloud casts on itself, by part, so a
wing shadows the body at every pose without a ray. It edits the cloud's file
in place unless `-o` names another.

**A conversion measured by the engine.** `--validate DIR` converts the stage
once a material, with every other mesh left a mesh, and measures each against
the stage path traced, over that material's own pixels -- the mask is the
mesh frame's Cryptomatte, so a mesh of two materials (GeomSubsets) counts in
both. The GT is traced once into `DIR/gt.exr` and read back by the next run of
the same size; delete it to trace it again. Every other option is the
conversion's, so `--transfer`, `--no-bake` and the rest are what is measured.
`--hide` leaves its prims out of everything -- the GT, every frame and the
bake -- through `DIR/hidden.usda`, a layer that switches them off; a GT
traced before with other prims hidden is read back all the same, so give
each `--hide` its own directory. What it writes:

| file | what |
|---|---|
| `validate.json` | per material: meshes, gaussians, the share of the frame, relMSE, p99, mean and GT mean over its pixels, and the mesh rasterised's relMSE and mean (`middle` names what stands there: the mesh raster, or for `flatten` the TX raster) |
| `<material>.png`, `.exr` | GT, the mesh rasterised and the cloud, side by side, over the material's box |
| `<material>_gs.exr` | the cloud's whole frame |
| `gt.exr`, `mesh.exr` | the stage path traced, and rasterised as meshes |
| `clouds/<material>.usdc`, `.usda` | the cloud, and the stage it was drawn in |

```sh
athenea mesh2splat car.usda --transfer --cell-from-camera /World/Camera \
    --validate car_validate --validate-size 1920 1080 --validate-paths 512
```

### 3.2 Rendering a stage

`athenea stage` draws through the same Hydra delegate a DCC loads, so what it
draws is what a host sees.

**Two routes.** `--technique raster` rasterises the meshes' visibility and the
cloud's splats and composites them by depth; it is the interactive route and
the one a viewer uses. `--technique rt` path traces the surfaces and
composites the cloud over them. A frame of nothing but splats is traced whole
by the gaussian ray tracer.

**Convergence.** `--path-samples` is what each pass gathers and `--path-total`
is where the image is finished; `athenea stage` draws until the total is held.
`--denoise` runs Open Image Denoise once it is.

**A dome lights a cloud with its image.** A cloud that asked to be relit
(`primvars:athenea:splat:relight`) takes the sky's own direction from a dome that
carries one: its body from the sky's irradiance and its reflection from the
sky convolved to its roughness. Nothing is authored for it; the frame prepares
it when the dome changes. Four domes are prepared, and a fifth is drawn as its
colour.

**Lights.** `--light-samples` is samples per light per pixel, and one is an
interactive frame. `--default-lights` puts a dome and a sun in the session
layer for a stage that authors none, which is what makes an unlit asset
visible without editing it.

**A `DistantLight` is in UsdLux's units.** `intensity` (times `2^exposure`
and `color`) is the radiance of the sun's disc, in nits; with
`normalize = 1` it is divided by the disc's projected solid angle,
`pi sin^2(angle / 2)`, and becomes the illuminance on a surface facing the
light, in lux. An `angle` of 0 is a parallel light whose irradiance is the
intensity either way. So a sun authored without `normalize` lays
`intensity * pi sin^2(angle / 2)`: UsdLux's default sun (50000 at 0.53
degrees) lays about 3.4, and one of intensity 3 at the default angle is all
but black -- author `normalize = 1` for a sun whose intensity is what it
lights with. The default sun is normalized. A `DomeLight` ignores
`normalize`, as the schema says.

**Shadows.** Meshes shadow by ray on the traced route. A cloud casts through a
transmittance map at each light, with no ray at all:
`--cloud-shadow-texels`, `--cloud-shadow-density` and `--cloud-shadow-terms`
control it, and `--no-cloud-shadows` turns it off. A `DomeLight` casts too:
in the map's slots the lights leave (eight in all), six maps along its zenith
and a ring forty degrees up, and a mesh's sample of the dome reads the one
nearest its direction. On the raster route a dome lights a mesh
**prefiltered** by default: no sample and no ray, so no grain -- the
diffuse lobes take the irradiance of the sky's harmonics plus the sun taken
out of them, the glossy ones the dome's image blurred to their roughness,
and the cloud's shadow is those six maps softened by the width of sky each
stands for. What it cannot see is a mesh shadowing a mesh from the dome, and
a surface that transmits (glass) keeps the dome sampled. Where the frame's
lights are all such domes, no shadow ray is traced at all: glass samples its
domes shadowed by the clouds alone. `--no-dome-prefilter` samples the domes
everywhere, as it used to. `--splat-shadows` is the
other direction on the traced route: a relit cloud shadowing itself, one ray a
splat.

**A camera, or one made here.** `--camera` takes a camera on the stage, with
its shutter, f-stop and lens distortion. `--eye`/`--target`/`--up` make one
instead, and then `--focal`, `--fstop`, `--focus`, `--near`, `--far` and
`--shutter` describe it.

**Outputs.** `-o` writes one EXR of the colour and a `Z` channel.
`--render-settings` renders a `UsdRenderSettings` prim's products instead:
each product becomes one EXR whose channels are its render vars. A var's
`sourceName` decides what it reads — `Ci` is the colour, `z` the depth, a
`primvar` source reads a primvar, and a light-path expression of the form
`C.*<L.'NAME'>` reads that light group. `CryptoObject00`, `01` and `02` are
the Cryptomatte layers, and a product that holds them also carries the four
standard attributes that name them, including the manifest that turns an id
back into a prim path.

```sh
athenea stage shot.usda --technique rt --path-samples 8 --path-total 512 \
    --denoise --light-samples 4 -o shot.exr
```

### 3.3 A large cloud: levels of detail and streaming

A `.athc` holds a cloud sorted by Morton code, cut into chunks, with merged
levels above them: a group of splats too small to tell apart at this distance
is drawn as the one gaussian that stands for it. `athenea convert` writes the
container; `--chunk-splats` sets how much travels at once and
`--max-group-fraction` how aggressive the finest merged level is.

At render time, `--lod` is the cut: how many pixels a merged cell may span
before the renderer takes the finer level instead. Smaller is finer and
costlier. `--stream-budget` caps how many splats stay on the device, and the
rest are read as the view asks for them; `0` reads the file whole.

On a stage, the same two are `primvars:athenea:lod:threshold` and
`primvars:athenea:stream:budget` on the prim that names the asset with
`primvars:athenea:asset`.

**The cut staggered.** With one threshold, every cell at the same distance
switches level at once, and the edge between two levels slides over the scene
as a ring as the eye moves; where a coarse level is darker than its splats (a
merge averages a canopy's shaded inside with its lit top), the ring shows.
`--lod-dissolve` (`primvars:athenea:lod:dissolve` on a stage) gives each cell
a threshold of its own, the threshold times the dissolve to the power h − ½,
h hashed from the cell's code and level: a group asks its parent with the
parent's own, so the cut is still a cut (nothing drawn twice, nothing
missing) and the mean detail is the threshold's, but the edge is spread over
the band of distances the dissolve spans. 2 spreads it over an octave. The
paged tree of a version 3 file is cut with one threshold.

**The cut's budget.** `--lod-budget N` (`athenea:lodBudget`) holds a frame's
cuts to N gaussians between them. A cut that would draw more is made again
with every threshold raised, by the root of the excess over 85 % of the
budget (a cut's gaussians go as the inverse square of its threshold), until
it fits; short of that the factor moves 1 % a frame, up over nine tenths of
the budget and down under three quarters. Far detail
goes coarser and nothing is dropped. A budgeted cut also leaves out the cells
the view does not show (its four side planes, a tenth wider than the image),
so the budget is spent on the picture; and where the cloud carries nothing
beside its gaussians its splats are appended in one pass, which is what a cut
made every frame of a moving eye costs least by. Use it with a staggered cut:
with one threshold a whole level switches at once, and the count falls by a
level's worth. A cloud read whole and cut without a budget can ask for more
gaussians than a device holds.

**The splats thinned.** The cut's last step is its largest: one merged
gaussian for the tens of splats of a finest cell, a line across the ground
where it happens and a pop at each cell's turn. `--lod-thin`
(`primvars:athenea:lod:thin`) thins a cell's splats before it: while the cell
spans under that many thresholds a fraction of them is drawn, halving with
each equal step of the logarithm down to a thirty-second. Which ones is a
splat's place in its cell's run of the cloud's order, the same every frame: a
splat once dropped stays dropped farther away, and a cell's first splat is
never dropped. Those drawn carry the mass of
those dropped (a little wider, more opaque up to 1 and never past it), and over the band's last
half they are drawn toward the cell's merged gaussian, which they are when it
takes their place. A splat does not go out at once: it fades over the last
30 % of the fraction before its turn. It is a budgeted cut's (`--lod-budget`), whose splats are
appended; glass and sheets are drawn whole.

**The cut morphed.** The cut swaps a parent for its children at one
threshold, one gaussian for many. `--lod-morph` (`primvars:athenea:lod:morph`
on a stage) draws each gaussian a fraction t of the way to its parent
instead, t = (morph − r) / (morph − 1) with r the pixels the parent's cell
spans over the parent's own threshold: 0 where the parent is `morph`
thresholds or more from being drawn, 1 where the cut switches to it. Position,
log-scales, rotation, colour and harmonics, normal and emission go toward the
parent's; the opacity keeps the gaussian's mass (opacity × the area of its two
longest axes), which is what its parent was merged with. The cut itself is
the same: the same gaussians are drawn. A gaussian part of the way to its
parent is wider and fainter than it was, so a wide band softens the image:
1.15 morphs only what is within 15 % of its switch. A morphed cut is gathered
every frame the eye moves. The levels of a version 1 or 2 file are morphed; a
version 3 file's paged tree is not.

A merged gaussian keeps its members' mass: where they covered their cell more
than once, its opacity passes 1 and it draws as the harder kernel, as solid as
they were to the cell's edge. A region whose chunks are not on the device yet
draws its finest merged level, and those merges side by side cover it as its
splats did. `--merged-opacity 0.99` writes the levels held under one opacity,
as files written before it were; such levels show what is behind them between
merges.

The streamed prims of a stage share one store: its size is the sum of their
budgets, and each frame its slots go to the chunks the view wants most,
whichever prim they belong to -- a panel near the camera takes slots a far one
does not need. A `.athc` laid out unlike the others (another chunk size, or
other payloads) keeps a store of its own, sized by its own budget.

A TX cloud's levels keep apart what a merge would spoil: a merged group holds
splats whose shading normals lean the same way along the same axis -- a
panel's two faces are never one group -- and glass and sheets (a material that
transmits more than it reflects, or a thin wall that transmits) are never
drawn merged, their splats are. Both are read from the cloud; nothing is set
per asset. Such a file holds more groups, and its chunks are runs of one kind
of splat at a time. Read whole, a `.athc`'s material, layers, ids, transfer,
open directions and curvature stay where its levels keep them, and a cut reads
them there rather than copying them each frame.

A `.athc` merges cells, which a cloud a skeleton carries cannot: a cell that
took wing and body would not know which to move with. Such a cloud has
levels of detail by being converted again, coarser (`athenea mesh2splat
--lod-levels`): each level is a ParticleField of its own, with its own rig,
and prims of one `primvars:athenea:lod:group` are one cloud. A view draws the
coarsest level whose `primvars:athenea:lod:cell` (in its own units) spans no more
than `primvars:athenea:lod:threshold` pixels where the cloud is nearest -- the
finest where none does -- and only that level is posed.

A cloud that keeps shading normals (a conversion's, `primvars:athenea:splat:normal`)
keeps them in its `.athc`: four bytes more a gaussian, the merged levels'
the weighted mean of what they stand for made unit again. That is version 2
of the format; a version 1 file, which has none, is still read. The same
version keeps whether the colours are linear light (`primvars:athenea:splat:linear`)
in its header's flags (bit 1, beside bit 0 for the normals); a file written
before has it clear and is read as a capture, sRGB. A cloud that
gives off light (`primvars:athenea:splat:emission`) keeps that too, four bytes
more a gaussian (one RGB9E5 word, after the normals where both are there),
the merged levels' the weighted mean of what they stand for; it is bit 2 of
the header's `flags` (bit 0 is the normals), so a file without it reads as
before. A cloud without normals, without emission and in sRGB is still written as
version 1, so a reader of version 1 alone opens it: version 2 is written only
where the `flags` are not zero. A cloud with a material (`pbr`, and its
layers where it has them) keeps it under bit 4, a word an element and three
more for the layers; one with a transfer keeps it under bit 5, its values as
f16 pairs and its open directions after them -- the counts in a header of
thirty-two bytes after the first, and the merged levels' a group's transfer
averaged by opacity (a zonal one, whose axes do not average, a gaussian's),
its bits set where half the weight has them, its material a gaussian's. One
with a curvature (`primvars:athenea:splat:curvature`, what turns a TX
transfer's sharp lobes) keeps it under bit 6, one word an element after the
open directions: bytes 0 to 2 the shape operator's uu, uv and vv, each bit 7
its sign and bits 0 to 6 a step q of 16/127 of an octave over the 16 octaves
under byte 3, which holds the largest's log2 rounded up as a signed byte
(the size 2^(top - 16 + q 16/127); q 0 is flat); the extra header's fifth
word is 1, and a merged group of more than one is flat (zero). A cloud with
a solid layer (SSF: blobs bound to the zero set of a summed field, its
gaussians then the residuals) keeps it under bit 7: a solid header of forty
bytes at byte 136, after the extra header's place whether or not one is
there -- its version (2), its blobs and anchors, 36 and 16 bytes each, and
where they are -- and its section after the chunks, page-aligned: every
blob's position and weight (float4), then every blob's four words of shape
(f16 log of the two tangent radii, f16 base colour, theta over pi as unorm16,
the anchor's index), then every blob's normal (one `packNormal` word), then the anchors (float32 thickness and smooth-min k,
the appearance's codebook entry or `0xFFFFFFFF`, flags). The layer is the
cloud's as a whole, with no levels or chunks of its own; a stream reads it
when it opens. A solid header of another version, or whose blobs or anchors
would run past the end or lie under a block, is refused, file named, saying which. Bit 3 is kept for
proposal 009. A `flags` bit this build does not know (bit 3, or past bit 7)
is refused, file named: a later bit may add a block, and a reader that
skipped it would read every block after it from the wrong place.

What a budget too small looks like: groups whose chunks have not arrived draw
their merged gaussian, so the cloud is there but blunt, and it sharpens as the
chunks land.

The budget is held to the device's (`ATHENEA_GPU_BUDGET`, §1.2): a stream is
opened with at most half of what the device's budget has left, at 132 bytes
a splat, and an asset asked to be read whole whose file would take more than
that half is streamed instead. Either is printed when it happens
(`streaming budget N splats (~M MiB; asked ...)`). `athenea stage` waits for the streams to settle before a still, so a
rendered frame is never half-arrived.

### 3.4 Colour

Everything inside the engine is linear. An EXR written by `athenea render`, `athenea
stage` or `athenea live` is linear premultiplied RGBA, half by default, with `Z`
in view units; `athenea:exrHalf` on a render settings prim chooses half or float
for its products, and a Cryptomatte layer stays float whatever it says,
because an id rounded to half is another id's name.

A display transform is applied only where an image is shown: the viewer, and
the MCP preview. It offers AgX, ACES 2.0, and OpenColorIO where the build has
it — `--ocio-config`, `--ocio-display` and `--ocio-view` compile that config's
display and view into the kernel. `--edr` asks for a float surface and takes
ACES 2.0 up to the screen's own peak, which on a standard display is the same
image as without it.

A texture is read in the colour space its material or light names --
MaterialX's `colorspace`, a UsdUVTexture's `sourceColorSpace`, USD's
`colorSpace` on the file input, a dome's `colorSpace` on
`inputs:texture:file` -- and brought into the working space (linear
Rec.709) on the device. Names are those of OpenColorIO's studio config
(`srgb_texture`, `lin_rec709`, `acescg`, `g22_rec709`, ...), its aliases and
roles, USD's (`lin_ap1_scene`, `srgb_rec709_scene`, ...) and UsdUVTexture's
(`sRGB`, `raw`, `auto`). `raw`, `data`, `Non-Color`, `none`, `identity` and
`Utility - Raw` read the file as data. No name, or `auto`: an 8-bit image is
sRGB unless the file says otherwise, anything else linear. A name nothing
knows is warned of once and the file is read as it says. Without OpenColorIO
in the build only sRGB, linear Rec.709 and data are known.

`athenea view --snapshot` writes the frame **as shown**, display-encoded and with
the panels in it. It is a screenshot, not a render output.

### 3.5 A sequence on a clock

`athenea live` draws each frame for the instant it belongs to, rather than as fast
as it can. `--rate` is the frame rate, including the drop-frame ones. Without
`--ptp` the clock is this machine's; with it, the engine follows a PTP master
(`genlock-cli master` at the other end) on `--port` and `--domain`, and waits
up to `--lock-timeout` for a lock. `--at` names the UTC wall-clock instant the
first frame is for, `--start` the USD time that plays first.

Each EXR carries its timecode, its rate as a rational, the TAI instant, the
frame index, the USD time and how late the wake was, so a frame can be placed
on a timeline by what is inside it.

### 3.6 A car's lamps

A car whose lamps switch at run time is the base cloud and a light layer a
group of lamps (docs/decisions.md, light groups). Each comes out of the same
conversion of the same geometry: the base with every lamp off, and one a group
with that group alone lit at radiance one and the dome black. Then the layers
are merged onto the base, with the groups and states of the `.lights.usda`:

```sh
athenea mesh2splat base.usda --prim /World/Corvette --transfer ... -o base_tx.usdc
athenea mesh2splat group_cruce.usda --prim /World/Corvette ... -o layer_cruce.usdc   # and each group
athenea lights merge base_tx.usdc --layer cruce=layer_cruce.usdc --layer drl=layer_drl.usdc \
    --lights corvette.lights.usda -o corvette_lights.usdc
athenea stage night.usda --light-state noche_ciudad -o night.exr
athenea stage night.usda --light-state aparcado --light-level drl=0.5 -o drl.exr
```

The light the lamps throw on the ground is a light catcher (`mesh2splat
--light-catcher`), converted the same way -- a base and one a group, on the
same stages -- and merged the same way; the same weights light the car and its
pool. A frame draws, for each group, its level times its
`emissionLuminance` times its `emissionColor` times its layer, added to what
the cloud shows; a group's level is `athenea:lightLevel:<group>` where set,
else the state's target (`athenea:lightState:target:<group>`, 0 where the
state does not name it), else 1 for `initialOn` and 0 otherwise. A layer is
light per unit of the group's radiance: the group's material at
`emission_luminance` 1 when it was baked. Switching a lamp uploads nothing.
Rules and time curves are not evaluated (a state and levels are what a frame
takes), and only the rasteriser adds the layers.

### 3.7 An animation over a live stream

A skinned cloud played as a live stream of pages: each frame posed, flattened
under the stage's light and cut into pages that lie together, then pushed an
epoch a frame onto the stream a stage names. What a viewer is sent is
standard SPZ, a frame at a time; the stage shows only whole frames.

```sh
athenea mesh2splat SparrowBird.usda --skinned --transfer --resolution 256 -o sparrow_tx.usdc
# sparrow.usda: the cloud, a camera and a dome (the light flatten bakes in)
athenea flatten sparrow.usda --range 1:61 --chunk-splats 32768 --spz-version 4 -o pages
# live.usda: a ParticleField under AtheneaLiveSourceAPI, stream "sparrow",
# chunks = the manifest's, chunkSplats 32768, degree 3, turned 270 degrees
# about x on a Z-up stage (the pages are Y up, and SPZ's axes are turned)
athenea stream live.usda pages --lockstep --reference sparrow.usda --splat-display-blend -o frames
athenea stream live.usda pages --rate 30 --loops 3 --splat-display-blend
# the same frames as hardware video: a fifth of the pages' bytes at quality 0.5
athenea video-encode pages -o sparrow.athv --check
athenea stream live.usda sparrow.athv --rate 30 --loops 3 --splat-display-blend --frame-producer
```

`pages/stream.txt` lists the rate, the most pages a frame (`chunks`),
`chunkSplats` and a line a frame: index, time code, pages, gaussians, bytes;
the pages are `f<index>_c<page>.spz`. A frame of fewer pages than the most
removes the rest. `--reference` measures the whole path -- the fit to degree
3, SPZ's quantisation, the stream and Hydra -- against the skinned cloud as it
moves.

### 3.8 The web viewer

athenea's own viewer on a web page's WebGPU, by modules (docs/decisions.md,
"The web viewer"): its splat raster, its levels of detail, the harmonics, and
next the relit features, as one directory a site serves as it is. Built on
the CPU, no GPU involved:

```sh
scripts/web-kernels.py --out build/web/athenea          # needs slangc; Naga and Dawn for their checks
node build/web/athenea/check.mjs build/web/athenea [x.spz]   # the engine against its kernels, on the CPU
```

The build fails if a kernel does not compile, if Naga or Tint refuses it, or if
it asks for more than the specification's defaults: 8 storage buffers a
stage, 16384 bytes of workgroup memory.

| Path | What it is |
|---|---|
| `index.html`, `viewer.js`, `viewer.css` | the viewer page |
| `build.json` | the commit the directory was built from (`commit`, `short`, `branch`, `dirty`), shown in the page's header |
| `athenea-webgpu.js` | the same engine as a renderer of the athenea-web site: `createRenderer`, `RENDERER_INFO` |
| `lib/engine.js` | W-host: `Engine`, the page's API below |
| `lib/gpu.js`, `lib/probe.js`, `lib/orbit.js`, `lib/math.js` | the kernel runner, the tier probe, the orbit, the camera's matrices |
| `lib/loaders/` | `ply.js`, `spz.js`, and `cloud.js` which they share |
| `lib/modules/` | `core-raster.js`, `sh.js`, `lod.js`: a manifest and the hooks each |
| `manifest.json` | per kernel: its WGSL file, workgroup size, every parameter by name with its `@binding` and kind, a uniform's field offsets, its override constants by `@id`, and what it uses of the limits. `format` `athenea-webgpu-kernels`, `version` 1 |
| `kernels/<entry>.wgsl` | one WGSL module a kernel, compiled from `shaders/`; never edited |
| `check.mjs` | the CPU check above |

Every path is relative and every import resolved from `import.meta.url`, with
no bare import: the directory is served as it is, anywhere, and loaded with
`import(url)`. No threads, so no COOP/COEP headers.

**The viewer** (`index.html`): the directory is served as it is, at any path
(the site's `/viewer/`). A file is dropped on the page, opened with the
button, or given in the address:

| Parameter | Takes | Default |
|---|---|---|
| `s` | a scene of the site's catalogue: `<assets>/<s>/scene.json` gives the file, its transform (the file's, or the scene's), the first camera and the background | none |
| `f` | with `s`: the format to open, `spz` or `ply` | the first of `spz`, `ply` the scene has |
| `assets` | where scenes are | `https://athenea-assets.lucab.co.uk/scenes/` |
| `url` | a `.ply` or `.spz`, relative to the page or absolute (with CORS) | none: the page waits for a file |
| `tier` | `T1`, `T2`, `T3` | probed (below) |
| `transform` | JSON, as a scene.json gives it, over the scene's: `{"position": [x,y,z], "rotation": [x,y,z] (degrees, XYZ), "scale": s}` | none |
| `eye`, `target`, `fov` | `x,y,z`, `x,y,z`, vertical degrees | the cloud framed, 50 |
| `modules` | ids, comma-separated | `core-raster,sh,lod` |
| `features` | JSON, the options below: `{"linear": true, "lodThreshold": 2}` | each option's default |
| `shot` | a name: `<name>.webp` is downloaded 4 s after the cloud is drawn, and the stats are logged to the console | none |

The orbit: left drag turns about the target, right drag or shift-drag pans,
the wheel dollies. The panel lists every module's options; one the tier
cannot have is greyed with why. The stats line: tier, pixels, fps, ms a
frame; splats, drawn, visible, pairs; the LOD's threshold, levels and slots.

**Tiers**, probed from the adapter, or `tier=`:

| Tier | When | Drawn at most | Cell floor | Resolution | Frame target |
|---|---|---|---|---|---|
| T1 | WebGPU at the default limits, or any phone, tablet or headset | 1.25 M | 1.5 px | 1.5 x CSS | 33.3 ms |
| T2 | 32 KiB of workgroup memory and 644 MB a binding | 2.5 M | 1 px | 2 x | 16.7 ms |
| T3 | T2 and 1.25 GB a binding and BC textures | 4.5 M | 1 px | the display's | 16.7 ms |

Without WebGPU (T0) the page says so.

**The modules and their options** (`engine.setFeatures({id: value})`):

| Module | Option `id` | Takes | Default |
|---|---|---|---|
| core-raster | `antialias` | the Mip-Splatting filter's energy compensation | true |
| | `linear` | blend in linear light and encode at the end, as `athenea render`; false blends in display sRGB, as standard 3DGS viewers do | false |
| | `exposure` | a multiplier, 0.25-4 | 1 |
| sh | `shDegree` | 0-3; a pipeline a degree, no data moved | 3 |
| lod | `lod` | levels of detail on or off | true |
| | `lodAuto` | the controller holds the frame time and the tier's drawn budget | true |
| | `lodThreshold` | pixels a merged cell may span, 0.5-8; setting it turns `lodAuto` off | the tier's start (2 px T1, 1 px T2-T3) |

**Levels of detail.** Built on the GPU once a cloud has loaded (4096 splats or
more): the native `LodBuilder`'s method -- Morton order, octree levels, a
merged Gaussian a cell, down to cells of two splats. Each frame the cut draws
a cell merged when it spans at most the threshold, into a list the projection
walks over a fixed number of slots -- the tier's drawn budget -- so what the
cut leaves out costs nothing after the cut. The controller raises the
threshold by 1.25 when the cut wants more than the slots, or when a tenth of
the last half second's frames took over 1.5 x the target; it lowers it after
three seconds under 0.7 x, not within ten seconds of raising it; from the
tier's floor to 8 px. A pool of the splats and every level takes about 1.6 x
the cloud's memory.

**The engine** (`lib/engine.js`), what a page drives directly:

| Call | Takes, returns |
|---|---|
| `Engine.create({canvas, base, tier, modules, device})` | `base`: the directory of `manifest.json` (default: the one above `lib/`). `device`: one the page has, or one is requested with the adapter's `maxStorageBufferBindingSize` and `maxBufferSize` and every other limit at its default. Configures the canvas `rgba8unorm` with `STORAGE_BINDING` |
| `load({url or blob, format, onProgress, transform})` | `format` `ply` or `spz`, by the name when left out. Resolves to `{count, restPerColour, bounds}` once the cloud is on the device and the modules have built what they keep |
| `setCamera({position, target, up, fov})`, `getCamera()` | world space, Y up; `fov` vertical, degrees; `up` default `[0, 1, 0]` |
| `setSky({color, hdriUrl, exposure})` | `color` sRGB `#rrggbb` or `[r, g, b]`, default `#0b0b0f`; no sky shown yet: returns `{hdri: false}` |
| `setLightState({[group]: {on, intensity}})` | kept for the light groups' module; returns `{applied: false}` |
| `setFeatures({id: value})` | the options above; returns, per id, whether a module took it |
| `options()` | every module's options: `{id, label, kind, range, step, effect, default, module, value, available, why}` |
| `frame()` | draws into the canvas at its pixel size; resolves to `{total, drawn, visible, pairs, pairsDropped, ms, counters, modules}` |
| `bounds()`, `dispose()` | the box in the world; frees every buffer, and the device if it made it |

**The site's renderer** (`athenea-webgpu.js`) follows athenea-web's
`renderers/index.js`: `createRenderer({canvas, scene, file, url,
onProgress})` (`file.format`; `file.transform` or `scene.transform`; the tier
probed); `bounds()`; `setCamera`/`getCamera`; `setBackground({color, hdriUrl,
showHdri, exposure, blur})` to `setSky` (`blur` ignored); `setDetail(scale)`:
the LOD threshold is the tier's start over `scale`, and `scale` 1 gives the
controller back; `hasLod` true; `hasRoi`, `roi` false; `setLightState`,
`setFeatures`; `stats()` `{total, rendered (drawn), fps, extra, debug}` where
`extra` is one line (`<tier> · <visible> visible · <pairs> pairs · <ms> ms`,
or `error: <message>`) and `debug` the frame's numbers; `snapshot()` a webp
after the next frame; `dispose()`. `RENDERER_INFO` is `{label: "athenea ·
WebGPU", formats: ["ply", "spz"], needsWebGPU: true}`.

**What `url` points to.**
- A 3DGS PLY: `binary_little_endian`, one `vertex` element and nothing before
  it, every property `float`, with `x y z opacity scale_0-2 rot_0-3 f_dc_0-2`
  and `f_rest_*` for 0, 9, 24 or 45 harmonics. Streamed and decoded a slice
  of at most 64 MiB at a time as it arrives; `content-length` makes the
  progress a fraction.
- An SPZ, v2 or v3 (gzip): read whole, decompressed by the browser, its
  streams decoded on the GPU. v1 (float16 positions) and v4 (zstd) are
  refused. Its coordinates are right-up-back and turned as the native reader
  turns them.

**Limits.** Every stream is one binding. The largest a splat has is its
projected record, 48 bytes, so a cloud is at most `maxStorageBufferBindingSize
/ 48` splats (2.8 M at the default 128 MiB); harmonics are dropped a degree at
a time until 1.6 x the cloud fits a binding. Pairs are at most
`min(binding / 4, 65535 × 256)`; past that a frame drops the rest and says how
many in `pairsDropped`.

**Colour.** By default the blend is in display sRGB, as standard 3DGS viewers
(Spark, three.js) blend, and the result is written as it is; `linear` blends in
linear light and encodes at the end, as the native raster does. The background
colour is sRGB either way.

**Errors**, thrown by `Engine.create`, `load` and `createRenderer`: `this
browser has no WebGPU`; `WebGPU: no adapter`; `<url>: HTTP <status>`; `format
'<f>': this page reads ply, spz`; `not a PLY file`; `PLY format '<f>'; splat
clouds are binary_little_endian`; `PLY: a property that is not float32 (this
module reads float32 records only)`; `PLY: no '<name>' -- this does not look
like a trained splat cloud`; `PLY: <n> harmonic coefficients is not a whole
degree`; `not an SPZ file (no NGSP header)`; `SPZ v1: float16 positions (a
format never released)`; `SPZ v<n>: this page reads v2 and v3`; `<name>: not a
gzipped SPZ (v4's zstd is not read here)`; `<n> splats: past this device's <b>
bytes a binding`; `<label>: <n> bytes is past the device's binding size <b>`;
`<name>: <k> of <n> records arrived`. A frame that fails stops the viewer's
loop and shows its message.

## 4. Authoring for this engine in USD

### 4.1 Pointing an application at the plugin

```sh
export PXR_PLUGINPATH_NAME=<build>/plugin/usd   # or <prefix>/plugin/usd, installed
```

That directory holds the Hydra delegate `hdAthenea` and the codeless schemas
together, so one variable finds both. A host then offers the renderer under
its own name, and the settings below appear in its renderer-settings panel.

### 4.1.1 Inside Blender

The target is Blender's development build (5.3 alpha daily; the one of
4 Oct 2026 carries OpenUSD 26.08 in its `libusd_ms`, namespace
`pxrBlender_v26_08`). Blender draws through its own USD, so hdAthenea for
Blender is a separate build against it (`macos-arm64-blender`, see the
development manual). The add-on in `integrations/blender/athenea_hydra` is a
Blender extension: it registers the render engine **Athenea**
(`bl_delegate_id = HdAtheneaRendererPlugin`), hands the plugin to USD with
`pxr.Plug` when it is enabled, and refuses to when `pxr.Usd.GetVersion()` is
not the USD the plugin was built against (the render panel and the terminal
say which, and what to rebuild).

| Variable | What it does |
|---|---|
| `ATHENEA_HYDRA_PLUGIN_DIR` | the `plugin/usd` directory of a `macos-arm64-blender` build. Without it the add-on looks in its own `plugin/usd`, then at its preference. |
| `ATHENEA_MATERIALX_ROOT` | set by the add-on to the build's `plugin/materialx` (MaterialX 1.39.5's libraries) when it is not already set. |

```sh
ATHENEA_HYDRA_PLUGIN_DIR=<build>/plugin/usd \
  /Applications/Blender.app/Contents/MacOS/Blender -b scene.blend \
  --python-expr "import sys; sys.path.insert(0, '<repo>/integrations/blender'); import athenea_hydra; athenea_hydra.register()" \
  -E ATHENEA_HYDRA -f 1
```

**The package.** `scripts/package-blender-addon.sh [build] [out]` on macOS
and Linux, `scripts\package-blender-addon.ps1 [build] [out]` on Windows
(defaults `build/<os>-blender` and `build/blender-addon`), makes the extension
directory and `athenea_hydra-<version>-<platform>.zip`, one a system
(`macos-arm64`, `linux-x64`, `windows-x64`: the manifest's `platforms` names
only that one), which *Edit > Preferences > Get
Extensions > Install from Disk* (or `blender --command extension
install-file -r user_default -e <zip>`) installs. It holds the Python,
`blender_manifest.toml`, `plugin/usd` (hdAthenea with libslang, libzstd,
libwebp and libsharpyuv beside it, named `@loader_path` and signed ad hoc),
`plugin/materialx`, `plugin/aofx` (Mesh2Splat, SplatBakeFilter,
SplatTransferZonal, Measure) and `shaders`, found from its own directory
with nothing set. Beside athenea's `LICENSE`, `NOTICE` and
`THIRD_PARTY_NOTICES.md` it carries `THIRD_PARTY_LICENSES.md` and
`licenses/<component>/`: the licence files of what it carries (Slang,
MaterialX 1.39.5, zstd, libwebp, OpenVDB when the shaders hold `PNanoVDB.h`)
and of what it is compiled against but leaves to Blender (OpenUSD, oneTBB,
OpenColorIO, OIDN). The script stops if one is missing.
On Linux the libraries beside hdAthenea (Slang, zstd, libwebp) are found
through an `$ORIGIN` runpath, and Blender's own are already in the process;
`plugin/usd/lib` and `plugin/usd/include` hold CUDA's NVRTC (as
`libnvrtc.so`, the name slang-rhi asks for), its builtins, nvJitLink and the
headers NVRTC compiles against, from `ATHENEA_CUDA_RUNTIME` (a folder with
`lib/` and `include/`). Every file is a copy, none a symbolic link: Blender
unpacks an extension with Python's `zipfile`, which keeps none. On Windows the folder beside `hdAthenea.dll`
holds every DLL it loads that is neither Blender's nor Windows' (found with
`dumpbin`), Slang's GLSL modules and DXC (`ATHENEA_DXC`), and
`plugin\usd\bin` and `plugin\usd\include` hold CUDA's runtime and headers
(`ATHENEA_CUDA_RUNTIME`, as `package.ps1`), which the engine points
`CUDA_PATH` at, so CUDA opens with the driver alone. The Windows script needs
`dumpbin` (`scripts\msvc-env.ps1`) and `BLENDER_DIR` as the build had it.
`blender --command extension validate <zip>` checks the manifest.

The per-user Windows package (§1.1) carries this zip in `blender/` when
`ATHENEA_PACKAGE_BLENDER_ADDON` names it.

**The render engine.** Blender's **Hydra** export method hands no point
cloud to a delegate and runs no export hook; with **USD**, a converted
cloud's Empty and a Gaussian-splat point cloud reach hdAthenea (see
*Blender's Gaussian splats as `UsdGeomPoints`* in 4.3). Converting sets the
scene's method to USD; the render panel says so when it is not. The world
reaches the delegate as a `DomeLight` (Blender's own conversion: an
*Environment Texture* world is its image; a procedural world is not
translated), the lights as UsdLux lights. The settings the engine hands the
delegate:

| Panel | Property | Setting | Default | Applies to |
|---|---|---|---|---|
| Athenea | *Final render* | `athenea:technique` | Raster | F12 (the viewport is always the raster) |
| Athenea | *Mesh antialias* | `athenea:meshAntialias` | 4 | viewport, raster F12 |
| Raster | *Light samples*, *One light a sample* | `athenea:lightSamples`, `athenea:chooseLights` | 1, off | every frame |
| Raster | *Screen-space reflections* | `athenea:screenSpaceReflections` | off | viewport, raster F12 |
| Raster | *Prefiltered world* | `athenea:domePrefiltered` | on | viewport, raster F12 |
| Raster | *Mesh lights*, *Mesh light samples* | `athenea:meshLights`, `athenea:meshLightSamples` | on, 0 | every frame; the samples raster only |
| Path Tracing | *Paths*, *Paths a pass*, *Bounces* | `athenea:pathTotal`, `athenea:pathSamples`, `athenea:pathBounces` | 256, 16, 6 | path traced F12 |
| Path Tracing | *Denoise*, *Adaptive*, *Error* | `athenea:denoise`, `athenea:pathAdaptive`, `athenea:pathError` | on, off, 0.02 | path traced F12 |
| Path Tracing | *Multiple importance*, *Antialias*, *Shadows through glass* | `athenea:pathMis`, `athenea:antialias`, `athenea:glassShadows` | on, on, on | path traced F12 |
| Path Tracing | *Motion slices* | `athenea:motionBuckets` | 4 | path traced F12 |
| Path Tracing | *Clouds shadow themselves*, *Clouds reflect themselves* | `athenea:splatShadows`, `athenea:splatReflections` | off, off | path traced F12 |
| Gaussians | *Bounced light* | `athenea:splatTransferIndirect` | on | every frame |
| Gaussians | *Viewer blending* | `athenea:splatDisplayBlend` | off | raster |
| Gaussians | *Show* | `athenea:splatView` (Light, Albedo, ... Material roughness) | Light | raster |
| Gaussians | *Wait for streamed data* | `athenea:settleStreams` | off (F12 always waits) | viewport |
| Cloud Shadows | (header), *Resolution*, *Terms*, *Density* | `athenea:cloudShadows`, `athenea:cloudShadowResolution`, `athenea:cloudShadowTerms`, `athenea:cloudShadowDensity` | on, 1024, by receiver, 1 | every frame |
| Volumes | *Lookup*, *Grid cache (MB)* | `athenea:volumeFilter`, `athenea:volumeCacheMB` | trilinear, 2048 | path traced F12 |
| Advanced | *Mesh visibility* | `athenea:visibility` | Automatic | every frame |
| -- | *Film > Transparent* | `athenea:domeVisible` off | -- | every frame (the world lights the frame and is not drawn behind it) |
| -- | -- | `athenea:colourHalf` | -- | viewport (Blender copies the frame through host memory to show it; halves are half the bytes) |

F12's passes: Combined (`color`), Depth (`depth`), Normal (`normal`) and
DiffCol (`albedo`), each where the view layer asks for it. Volumes (`.vdb`)
are off in this build. The render panel (*Render Properties > Athenea*)
holds those settings, in the subpanels the table names, and **Compare with Cycles**: the camera's frame
rendered with Cycles -- the meshes a cloud was made from shown again, the
ground a catcher stands for made Cycles' shadow catcher, a transparent film
-- and with Athenea as the scene is, measured by `athenea compare` inside
Blender (`athenea_compare`, the Measure effect): relMSE and the 8-bit p99 in
the panel, and the images `Athenea Cycles`, `Athenea Render` and `Athenea
Difference` (the heatmap) in Blender, written to `//splats/compare/`. The
scene is put back. It needs a saved .blend and a camera.

**Meshes into gaussians.** *View3D > Sidebar > Athenea > Gaussian Splats*
converts the selected mesh objects with `athenea mesh2splat --transfer` (the
TX transfer, 2.8), run inside Blender through hdAthenea
(`athenea_mesh2splat`, on the GPU; a plugin built without
`ATHENEA_HYDRA_COMMANDS` is refused, said in the panel). The .blend must be
saved: everything is written beside it. What is per asset -- glass sheet,
slab or solid, metals, the ground -- the conversion finds itself.

| Option | Default | What it is |
|---|---|---|
| Quality | Final | Preview: `--resolution 256 --max-splats 1000000 --bake-samples 64 --bake-extra 0`. Final: `--density per-mesh --resolution 512 --max-splats 8000000 --bake-samples 256` |
| Shadow catcher | on | a second conversion with `--shadow-catcher`: the shadow on the ground the conversion finds (the largest flat mesh at the selection's bottom) as gaussians drawn black. No ground found is reported and the object's cloud stays |
| Result | Relit cloud | an Empty per cloud in a collection `<mesh>_splats`, whose `athenea_cloud` names the file; the export hook references it under the Empty and hdAthenea relights it every frame. Or Blender splats: the clouds flattened under the scene's world (`athenea flatten --format usdc`, below) and imported as Blender's own Gaussian-splat point cloud, lit once, which every engine draws |
| Directory | `//splats/` | where the files are written (below) |
| Hide the meshes | on | the converted meshes, and the ground a catcher replaces, hidden in the viewport and in renders |

The *Overrides* subpanel (closed) holds what the engine otherwise decides:
*Gaussians* (`--max-splats`, 0 the quality's), *Surroundings* (on: the
scene's other visible meshes are exported as what the bake's rays meet; off,
the selection alone and no catcher), *Thin glass* and *Solid glass* (comma
lists, `--thin-glass` / `--solid-glass` one material each) and *Skinned*
(`--skinned`, the armatures exported with their animation; the transfer kept
in each gaussian's frame; not with Blender splats).

The files, for a selection named `<mesh>` in `<blend>.blend`:
`<blend>_<mesh>_object.usdc` (the selection, under `/object`),
`_surroundings.usdc` (the other meshes, under `/surroundings`), `_mesh.usda`
(the stage sublayering both, with the first one's up axis and unit), `.usdc`
(the cloud), `_catcher.usdc` and `_catcher_stage.usda` (the catcher), and
with Blender splats `_flatten_stage.usdc` and `_flat.usdc`. Where a drawn
cloud's file is still open in Blender's USD, the next conversion is named
`<mesh>_2` and so on.

The conversion runs on a thread; the panel, the status bar and the progress
cursor follow it -- the share in brackets of mesh2splat's `transfer N of M
gaussians (P%)` lines while the transfer is baked, its phases otherwise --
and the window stays live. **Esc** stops it: mesh2splat looks between the
transfer's slices and between levels of detail, and returns 4. Its warnings
are reported, its lines printed to the terminal; an error is reported with
the command's last line (exit 3, the GPU out of memory, says so). In the
background (`blender -b`, a script) `bpy.ops.athenea.mesh_to_splats()` runs
to its end before it returns.

**Gaussians out.** *File > Export > Gaussian Splats (Athenea)* and the
sidebar's *Export Gaussian Splats* write the scene's visible clouds (their
Empties; *Selected only* for the selected ones) under its world and lights
with `athenea flatten` (2.8.1) inside Blender (`athenea_flatten`): SPZ
(version 3), PLY or glTF (`.glb`), *Exposure* as `--exposure`. The stage it
reads is Blender's USD export of the Empties, the visible lights and the
world, `<file>_flatten_stage.usdc` beside the file.

**Gaussians in.** *File > Import > Gaussian Splats (Athenea)* takes any cloud
athenea reads and puts an Empty in the scene that stands for it, which the
USD export hook references and hdAthenea draws: a USD cloud or a `.athc` as
it is (and a `.athz`); a capture (`.ply`, `.splat`, `.spz`, `.sog`) converted first by
`athenea convert` inside Blender (`athenea_convert`) into a `.usdc` beside it
(again only when the capture is newer); a neural scene picked by its
`scene.json`, frozen first into a `.athc` beside the `.aths`
(`neural-scene bake`). A cloud under an Empty reaches the delegate only
through the USD export method, so bringing one in sets *Render Properties >
Hydra > Export Method* to USD and says so.

**Neural scenes.** The sidebar's *Neural Scene* panel (tab *Athenea*) works
on a `.aths` (2.3.4) through `athenea_neural_scene`:

| Control | What it does |
|---|---|
| *Neural Scene* | the `.aths` directory (default `//splats/scene.aths`) |
| *Shoot to Neural Scene* | the scene exported whole (`<name>_stage.usdc` beside the `.aths`) and path traced from the scene camera into the `.aths`: `neural-scene shoot` with *Samples*, *Bounces*, *Denoise*, the render's size, the camera's lens over 24.576 mm, and the current frame (`--time`) or, with *Frame Range*, every frame of the range (`--times`, the camera and the scene both moving). A second shoot adds to the scene. Esc stops it |
| *Render Neural Scene* | the `.aths` from the scene camera into the image *Athenea Neural Scene* (`neural-scene render`, `<name>_render.exr`), with *Light Groups* (`NAME=LEVEL;...`), *Glass* and *Level of Detail* |
| *Bring In Neural Scene* | the `.aths` frozen into `<name>.athc` (`neural-scene bake`) under an Empty the engine streams, so it renders with the rest of the scene |

**AOFX effects.** The *AOFX Effects* panel lists the effects found into the
text *Athenea AOFX* (`aofx list`) and runs one (*Effect*, its *Parameters* as
`name=value;...`) over the last render into the image *Athenea Effect*
(`aofx run` through `athenea_aofx`, the render saved as
`//splats/effects/source.exr`).

### 4.2 Render settings

These are authored in the `athenea:` namespace on a `UsdRenderSettings` prim, or
set by a host through the delegate. The first group is declared by the
delegate and appears in a settings panel; the second is read where it is
found and does not.

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `athenea:technique` | token | `raster` | `raster` or `rt` |
| `athenea:visibility` | token | `automatic` | how meshes are seen: `automatic`, `raster`, `rays`, `bvh` |
| `athenea:settleStreams` | bool | `false` | wait for streamed assets before drawing; a still sets it |
| `athenea:lightSamples` | int | `1` | samples per light |
| `athenea:lodBudget` | int | `0` | the most gaussians a frame's levels of detail draw; 0 is no limit |
| `athenea:chooseLights` | bool | `false` | one light a sample, chosen by power |
| `athenea:lightChoice` | string | `seen` | rt: what a path's one light a vertex is chosen by. `power`: the frame's power, whatever the point. `reach`: what each light lays at the point with nothing between. `seen`: that, by how much of each light the image's own paths have seen get through there -- counted a cell of a sixty-fourth of the scene's reach, the image's first paths drawn in parts of 1, 1, 2, 4 so the rest are chosen by them (a pass still adds `athenea:pathSamples`). The same light on average by all three, and by `seen` the same image twice. `reach` and `seen` are for 2 to 16 lights and a frame without a volume; otherwise, and where `athenea:chooseLights` has a light tree, the choice is as it was |
| `athenea:pathSamples` | int | `1` | rt: paths a pixel each pass |
| `athenea:pathBounces` | int | `1` | rt: bounces after the first hit; up to 8 crossings of a glass a path are not counted |
| `athenea:rouletteDepth` | int | `0` | rt: bounces before Russian roulette; `0`, the default, none. Unbiased: the mean stays, the dim paths stop. Not in a frame with media, whose kernel takes neither the roulette nor the limits by kind |
| `athenea:diffuseBounces` | int | `-1` | rt: diffuse reflections a path may take; negative: no limit of its own, `athenea:pathBounces` decides |
| `athenea:glossyBounces` | int | `-1` | rt: glossy and specular reflections, the same way |
| `athenea:transmissionBounces` | int | `-1` | rt: transmissions, the same way; it caps the free glass crossings too |
| `athenea:volumeBounces` | int | `-1` | rt: scatterings in a medium, the same way. Read and not yet in effect: the kernel with media takes no limit by kind |
| `athenea:pathTotal` | int | `1` | rt: paths a pixel to converge to |
| `athenea:pathAdaptive` | bool | `false` | stop a pixel once its error is low enough |
| `athenea:pathError` | float | `0.02` | the relative standard error it stops at |
| `athenea:pathMis` | bool | `true` | multiple importance sampling |
| `athenea:meshLights` | bool | `true` | emitting meshes and `MeshLightAPI` prims are lights the frame samples through a tree of clusters (§4.3, *Mesh lights*); off, the path tracer takes them from a flat table and the raster shows their glow |
| `athenea:meshLightSamples` | int | `0` | raster: 0 lights meshes by the mesh lights in closed form; 1 to 64, by that many samples a pixel through their tree, each with a shadow ray (§4.3, *Mesh lights*) |
| `athenea:domeVisible` | bool | `true` | every technique: a dome is drawn behind the frame; off, the pixels nothing covers stay transparent (alpha 0), as a host's transparent film asks, and the dome still lights the frame |
| `athenea:screenSpaceReflections` | bool | `false` | raster: the meshes that reflect show what the frame's meshes hold along their reflection (§4.3, *Screen-space reflections*) |
| `athenea:screenSpaceRefraction` | bool | `false` | raster: a mesh that transmits shows the frame drawn without it, bent at its faces (§4.3, *Screen-space refraction*) |
| `athenea:meshAntialias` | int | `0` | raster: the meshes' edges resolved from 4, 8 or 16 samples a pixel, a count in between rounded up; 0 and 1 draw one sample a pixel (§4.3, *Mesh edges antialiased*) |
| `athenea:splatView` | int | `0` | the raster: a parameter of the gaussians drawn in place of their light, blended by their opacity -- 1 albedo, 2 roughness (as the specular reads it), 3 metallic, 4 transmission, 5 ior (`ior - 1`, a grey), 6 normal (world, `n / 2 + 1/2`), 7 opacity, 8 size (the largest axis, a ramp from blue at 10 µm to red at 10 cm, a decade a quarter), 9 sky visibility (the transfer's cosine-weighted sky seen, 1 unoccluded), 10 bounce (the indirect half under a white sky), 11 open cells (the share of a TX transfer's directions that leave the scene), 12 emission, 13 reflected field (its mean under a white sky), 14 the light the cloud carries, 15 the material's own roughness (0 where not carried); a cloud that is not relit shows its light, opacity and size and nothing else. 0 draws the light |
| `athenea:glassShadows` | bool | `true` | rt and its bakes: a light's shadow ray goes on through up to 4 faces of glass whose transmission is a delta (a thin wall; a solid of constant specular roughness under 0.03), tinted by each; the light it reaches through a solid is counted by it alone, at a weight of one, and the material's rays that cross the solid to a light add nothing (`ATHENEA_SOLID_GLASS_ONCE`); off, glass stops it |
| `athenea:rayMargin` | float | `1e-3` | rt and its bakes: how far a ray that crosses nothing leaves its surface, as a share of the position's distance from the origin (along the normal and along the ray, with a TMin as long), 1e-6 to 0.1. A scene in centimetres or far from its origin wants less: at the default, 2000 units out, light passes every concave join nearer than 2 units (Sponza: `2e-5`) |
| `athenea:headlight` | bool | `true` | rt: a stage with no light on is lit from the eye, as the raster lights it (the first hit only, nothing to bounce). `false` leaves such a stage dark but for what glows: what a frame of a scene's lamps switched off wants, since a light at the eye is another light for every camera |
| `athenea:denoise` | bool | `false` | denoise once gathered |
| `athenea:motionBuckets` | int | `4` | rt: shutter slices, 1 to 8 |
| `athenea:antialias` | bool | `true` | a sub-pixel offset per pass |
| `athenea:splatTransferIndirect` | bool | `true` | a transferred cloud adds its bounced half |
| `athenea:splatDisplayBlend` | bool | `false` | raster: each splat sRGB-encoded before the blend and the pixel decoded after, as Spark, SuperSplat and the 3DGS rasteriser draw |
| `athenea:splatReflections` | bool | `false` | rt: a gaussian reflects the cloud it belongs to, one ray each |
| `athenea:frameInFlight` | bool | `false` | raster: a frame of splats reads no count back in its middle -- its sorts are sized on the device -- so it adds no host wait; the image is the same, the visible and pair counts it reports are a frame or more late, and a frame that makes more tile pairs than the last grew the buffers to is drawn short of them once (warned once) |
| `athenea:splatShadows` | bool | `false` | rt: a relit cloud shadows itself |
| `athenea:cloudShadows` | bool | `true` | a cloud's transmittance map at each light |
| `athenea:cryptoWholeClouds` | bool | `false` | a cloud with no `athenea:splat:cryptoObject` is named in the Cryptomatte by its prim, one id for all its gaussians; read when the cloud is uploaded. `athenea stage --equirect` sets it |
| `athenea:domePrefiltered` | bool | `true` | raster: a dome lights a mesh prefiltered, no sample and no ray |
| `athenea:skyOcclusion` | bool | `false` | raster: a prefiltered dome's diffuse light is occluded by four rays a half-resolution texel, and a ray that hits brings the light of what it met; a glossy lobe of GGX alpha under 0.7 sends one ray a pixel in a direction drawn from the lobe; a ray passes clear glass, tinted; needs hardware ray tracing and `athenea:domePrefiltered` |
| `athenea:cloudShadowResolution` | int | `1024` | texels a side, per light |
| `athenea:cloudShadowTerms` | int | `0` | 1 is the total; 3, 5, 7 add Fourier pairs; 0 lets what receives decide |
| `athenea:cloudShadowDensity` | float | `1.0` | multiplier on the cloud's optical depth |
| `athenea:volumeCacheMB` | int or float, MB | `2048` | rt: the volume grids kept read on the host, least recently drawn out first; the grids the frame draws are kept whatever it says, and 0 keeps those alone (§4.3, *Volumes*) |
| `athenea:volumeFilter` | token | `trilinear` | rt: how the medium looks its density up between voxels: `trilinear`, `nearest` or `stochastic` (one voxel drawn with the trilinear weights); another name is said once and `trilinear` used (§4.3, *Volumes*) |

Read but not declared:

| Setting | Type | Where | Meaning |
|---|---|---|---|
| `athenea:shutter` | double2 | settings prim | open and close, in frames |
| `athenea:lens` | double2 | camera | aperture radius and focus distance |
| `athenea:exrHalf` | bool | settings prim | write products as half rather than float |
| `athenea:colourHalf` | bool (or an int, non-zero) | the host, through the delegate | the `color` AOV is half float (`Float16Vec4`) rather than float; for a host that copies the colour through host memory to show it (Blender's viewport). Read when the host asks for the AOV's format, so it is set before the first frame. Light groups and other outputs stay float |
| `athenea:disableMotionBlur` | bool | settings or product | for this product |
| `athenea:disableDepthOfField` | bool | settings or product | for this product |
| `athenea:lightGroup` | string | a light prim; or a mesh, as `primvars:athenea:lightGroup` (constant) | the group a light's contribution is gathered under; on a mesh, its emission group: what it gives off, seen and lighting (§4.3, *Mesh lights*), 31 such groups a frame On a denoised path traced frame (`athenea:denoise`) each group's plane is denoised as the colour is, with the frame's albedo and normal, and the planes are then scaled, a channel, so that with what no group holds they add up to the denoised colour (held to four times) |
| `athenea:lightState` | string | settings prim, or a host | the light state whose targets a stage's lamp groups take; empty: each at its `initialOn` (§3.6). Read by `StageRenderer`, not by hdAthenea under another host |
| `athenea:lightLevel:<group>` | float | settings prim, or a host | that lamp group's level over the state's: 0 off, 1 its radiance; for an emission group, what its emitters give off is multiplied by it, both seen and lighting |

### 4.3 The API schemas

Eight codeless API schemas, applied to a prim like any other. Every attribute
is a primvar, so it inherits down the hierarchy.

**`AtheneaSplatLightingAPI`** — whether a cloud is relit by the scene rather than
showing the radiance it carries.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:splat:relight` | bool | `false` |
| `primvars:athenea:splat:litBody` | bool | `false` |
| `primvars:athenea:splat:catcher` | bool | `false` |
| `primvars:athenea:splat:linear` | bool | `false` |
| `primvars:athenea:splat:surfel` | bool | `false` |
| `primvars:athenea:splat:coverage` | float[] ‹1 a gaussian› | — |
| `primvars:athenea:splat:hardness` | float[] ‹1 a gaussian›, 2 to 32 | — (2) |
| `primvars:athenea:splat:metallic` | float[] | — |
| `primvars:athenea:splat:roughness` | float[] | — |
| `primvars:athenea:splat:transmission` | float[] | — |
| `primvars:athenea:splat:ior` | float | `0` |
| `primvars:athenea:splat:transferDirect` | float[] ‹9 or 16 a gaussian› | — |
| `primvars:athenea:splat:transferIndirect` | float[] ‹27 or 48 a gaussian› | — |
| `primvars:athenea:splat:transferReflected` | float[] ‹48 a gaussian› | — |
| `primvars:athenea:splat:transferZonal` | float[] ‹10 a gaussian› | — |
| `primvars:athenea:splat:shadowBits` | int[] ‹2, 8 or 32 a gaussian› | — |
| `primvars:athenea:splat:thinWalled` | int[] ‹1 a gaussian› | — |
| `primvars:athenea:splat:curvature` | float[] ‹3 a gaussian› | — |
| `primvars:athenea:splat:schlickMetal` | int[] ‹1 a gaussian› | — |
| `primvars:athenea:splat:materialRoughness` | float[] ‹1 a gaussian, 0 to 1, or -1› | — |
| `primvars:athenea:splat:normal` | normal3f[] ‹1 a gaussian› | — |
| `primvars:athenea:splat:emission` | color3f[] ‹1 a gaussian› | — |
| `primvars:athenea:splat:specularWeight` | float[] ‹1 a gaussian, 0 to 1› | `1` |
| `primvars:athenea:splat:specularColor` | color3f[] ‹1 a gaussian, 0 to 1› | `(1, 1, 1)` |
| `primvars:athenea:splat:specularIor` | float[] ‹1 a gaussian, 1 to 2.99› | `1.5` |
| `primvars:athenea:splat:coatWeight` | float[] ‹1 a gaussian, 0 to 1› | `0` |
| `primvars:athenea:splat:coatRoughness` | float[] ‹1 a gaussian, 0 to 1› | `0` |
| `primvars:athenea:splat:coatIor` | float[] ‹1 a gaussian, 1 to 2.98› | `1.5` |
| `primvars:athenea:splat:sheenColor` | color3f[] ‹1 a gaussian, 0 to 1› | `(0, 0, 0)` |
| `primvars:athenea:splat:sheenRoughness` | float[] ‹1 a gaussian, 0 to 1› | `0` |
| `primvars:athenea:splat:coatDarkening` | float[] ‹1 a gaussian, 0 to 1, on at 0.5› | `0` |

`relight` says the colours are an albedo the scene's lights must light.
`litBody` says they are already the light on the material's body, so what a
frame adds is the reflection — which is what a baked conversion writes.
`ior` is what its transmitting gaussians bend the sky by. At 0 the
transmitted half is the average of what stands behind, which is translucency;
above one it is the sky along the direction Snell gives at each gaussian's own
normal, which is what makes a glass ball show the room turned. The ray traced
route bends twice: it walks the cloud's own tree to the far face of the object
and bends again coming out, which is what makes a ball a lens rather than a
tinted window, and where the ray then meets the cloud's own particles it shows
those. The rasteriser bends once, at the face the ray enters, and shows the
sky. Neither shows a **mesh** through the glass.
The two transfer arrays are what `--transfer` writes instead: how much of any
sky reaches the gaussian, direct and after a bounce, which the frame combines
with the sky that is there. A cloud that has them needs no `litBody`, and
there is no attribute saying so — carrying them is what says it. Sixteen and
forty-eight a gaussian are degree 3 (`--transfer-degree 3`, the default),
dotted with sixteen harmonics of the sky; nine and twenty-seven are the first
transfer's, read as they always were.
`transferZonal` is the direct half as two zonal lobes in each gaussian's own
frame, written in place of `transferDirect` (`--transfer-lobes`, `--skinned`):
for each lobe the octahedral square's (u, v) of its axis in the frame the
gaussian's orientation gives, then its zonal coefficients for bands 0, 1 and 2
(a one-lobe fit writes the second as zeros). Where both are there it is the one
read. A reader that does not know it draws the cloud relit with no transfer,
which is the whole of its versioning: it is a new primvar, not a new meaning of
an old one; a `.athc` carries either kind under its bit 5.
`shadowBits` is written beside them: sixty-four bits a gaussian, one a cell of
an 8 x 8 octahedral grid over the sphere in the cloud's own space -- over the
gaussian's own frame beside `transferZonal` -- set where the bake's ray in that
direction left the scene. It is what shadows the sun a frame takes out of the
sky; it is read only on a cloud that also carries `transferDirect` or
`transferZonal`, and without it the sun is shadowed softly by the transfer.
Eight or thirty-two ints a gaussian are the TX transfer's (`--transfer-cells`
16 or 32): a 16 x 16 or 32 x 32 grid over the whole sphere, the half behind
the surface traced as well. The count is what says which; nothing else does.
With them a frame shadows the sun and any light that is a direction, and
narrows every reflection -- the base's and the coat's -- by the share of its
own lobe that the bits leave open, rather than by one number for the whole
hemisphere.
`transferReflected` is what the closed directions show: the light arriving at
the gaussian by direction after it met the scene, under a white sky of
radiance one, as sixteen rgb harmonics (degree 3). A frame scales it to the
sky it has -- by how much more the indirect half gathers under that sky than
under the white one, the sun's bounce included -- and a reflection shows it
where the bits say the sky does not reach: the body in the chrome, the
ground in the paint. It is written with the cells and the indirect half, and
read only beside them; `athenea:splatTransferIndirect` turns it off with the
indirect half. A conversion fills it over the closed directions: along each
it holds the mean of what the closed directions about it show, and along an
open one the closed directions' mean, so a closed direction beside an open
one is not read diluted. A cloud converted before that holds the projection
as the bake made it, and is read the same way.
A light that is not the sky -- distant, sphere, disk, rect -- lights a cloud
with the cells through the same lobes, shadowed by the bits over the cone
the light subtends from each gaussian (its penumbra), and its bounce reaches
the body and the reflections as the sun's does. Where a frame also measured
a shadow for it (`--splat-shadows`, or the cloud's shadow map), the darker of
the two stands. The bits
say which ways leave the scene, not which reach a lamp: an object beyond a
lamp that stands among things still shadows it.
A transmitting gaussian of a TX transfer keeps the far half too: its field is
baked over the whole sphere, so the rasteriser shows, through a windscreen,
the sky where the bits behind are open and what the field holds -- the
cabin -- where they are not, along the way straight through, as a slab sends
it. Where a cloud carries the layers, a transmitting gaussian bends by its
own index (`specularIor`) wherever the cloud's `ior` says it bends at all;
the cloud's single `ior` is whichever glass the conversion met first.
`curvature` is how the surface turns under the gaussian: its shape operator
in the gaussian's own first two axes (uu, uv, vv), from the mesh's corner
normals. `athenea mesh2splat --transfer` writes it (not with levels of detail
or `--skinned`), and a frame then turns the reflection across each
gaussian's footprint -- the highlight a car's lacquer shows moves across a
gaussian rather than standing flat on it.
`schlickMetal` is nonzero where the gaussian's metal is a Schlick -- OpenPBR's
and glTF's, from its colour head on to its specular colour at grazing --
rather than the conductor of an artistic index that standard_surface's and
UsdPreviewSurface's are; `athenea mesh2splat` writes it from the material's
vocabulary. For a dark metal the two part by twice at sixty degrees.
`materialRoughness` is the roughness of the gaussian's material itself, before
`--specular-filter` widened the stored `roughness` by the spread of normals
under the gaussian; -1 where the material reads it from a map. `athenea
mesh2splat` writes it. Where it is at least 0.3 a TX transfer's reflected
field answers what the polish's own lobe finds closed -- a ball shows its
ground -- and below that, or in a cloud without it, that part stays dark.
`thinWalled` is nonzero where the gaussian came from a thin-walled glass
(OpenPBR `geometry_thin_walled`): the conversion made it as transparent as
the sheet (a card of them stops `2R/(1+R)`, 0.077 at index 1.5) and the frame
shades its reflection alone.
`normal` is the shading normal, apart from the gaussian's frame: which way the
surface faced once the mesh's normal map turned it, in the field's own space,
as positions are. A relit gaussian is lit with it -- put on the side of its
disc the eye is on, since a disc is seen from both -- instead of with its
shortest axis, which is the face's own normal and knows nothing of the map;
the frame keeps answering everything geometric (the footprint, where a ray
meets the disc). `athenea mesh2splat` always writes it (twelve bytes a
gaussian in the file, four on the device); a skeleton that carries the cloud
turns it as it turns the frame; a capture has none.
`linear` says the colours (the harmonics, every degree) are linear light,
linear Rec.709 -- the working space every gaussian is blended in -- and are
drawn as they are. Without it they are taken for a capture's: the sRGB every
trainer fits, made linear a gaussian at a time when the harmonics are
evaluated, before the blend. sRGB appears nowhere else until an image is
shown (the view transform, OpenColorIO). `athenea mesh2splat` writes it on
every cloud it makes -- an albedo, a transfer's albedo, a bake -- and a cloud
written again (`athenea decimate`, an export) keeps it. A capture's look
moves a little: where splats overlap, the mean of their light is brighter
than the light of their mean (decisions.md has the measurement).

`emission` is the light each gaussian gives off by itself, linear radiance in
the scene's units, unbounded: what its material's emission was where it stood
(below). A relit gaussian adds it to what it reflects, transferred or not,
unshadowed and the same from both sides of its disc; one whose colours are
`litBody` does not, because the bake that wrote them met the emission and
holds it already. It lights nothing else -- an emissive gaussian is not a
light, and a mesh beside it is not lit by it. `athenea mesh2splat` writes it
only where some material of the stage gives off light (twelve bytes a
gaussian in the file, four on the device as RGB9E5: three 9-bit mantissas
under a shared exponent, up to 65408, each channel to 1/512 of the
brightest); a capture has none.

The nine from `specularWeight` to `coatDarkening` are what the material
layered over its base, in OpenPBR's units: the dielectric reflection's weight,
tint and index (the tint is also a metal's edge colour), a clear coat over
everything -- a GGX dielectric of its own roughness and index -- and a sheen
(its colour times its weight, Imageworks' lobe). Each layer takes from what
lies under it the share it reflects at the eye, as MaterialX's `layer` does, so
a coat makes the body under it darker at grazing and gives that light back as
its own reflection; with `coatDarkening` the base under the coat is darker
still, by what the coat's inside reflects back into it (OpenPBR's
`(1 - K) / (1 - E K)`). A cloud carries them where any is authored and reads a
missing one at the default in the table; one with none of them reflects with
the plain specular, exactly as before they existed. They are clamped into
their ranges, and on the device they are three words a gaussian, a byte a
value (an index in steps of 1/128, the coat's in steps of 1/64 beside its
darkening's bit). `athenea mesh2splat` writes all nine where some material of
the stage layers anything (52 bytes a gaussian in the file, twelve on the
device). The levels of detail and a `.athc` carry them with the material
(bit 4), a merged group taking one gaussian's.

**The ParticleField itself** — what `UsdVolParticleField3DGaussianSplat`
holds, read as OpenUSD 26.08 defines it (its `schema.usda`, and the PLY and SPZ
converters and the reference renderer `hdParticleField` in its
`extras/imaging/examples`):

| What | As the file holds it | Where it says nothing |
|---|---|---|
| `opacities` | linear, 0 to 1 (no sigmoid) | opaque |
| `scales` | linear standard deviations (no `exp`) | unit |
| `orientations` | quaternion, real first | identity |
| `radiance:sphericalHarmonicsCoefficients` | the coefficients as 3DGS fits them, DC first, `(degree + 1)^2` a particle: the colour of the DC is `0.5 + 0.2820948 * dc` | DC 0, a grey of 0.5 |
| `radiance:sphericalHarmonicsDegree` | 0 to 3 | 3, the schema's; read as the highest whole degree the array holds for every particle |
| the colour space | `UsdColorSpaceAPI`: `colorSpace:name` on the prim or an ancestor, or the harmonics' own `colorSpace` | a capture's, sRGB (below) |

An orientation, scale or opacity array shorter than the positions is
ignored, with a warning, and its default stands in, as the schema says; a
harmonics array shorter than its degree asks is ignored too. A longer one is
read up to the particles.

The space the colours are in is said two ways, and athenea's wins where both
are: `primvars:athenea:splat:linear`, then the colour space USD resolves for the
harmonics. `lin_rec709_scene` is linear light, `srgb_rec709_scene` is sRGB;
any other name is warned of and the colours are taken for sRGB. A field that
says neither is taken for a capture's sRGB, which is what a trainer fits,
although USD takes a prim that says nothing for linear Rec.709. Hydra carries
no colour space for the harmonics (they are `float3[]`, not a colour), so the
USD declaration is read by `athenea stage`, `view`, `render` and the MCP
server, which open the stage themselves; an application that loads only the
plugin (usdview, Blender) sees `primvars:athenea:splat:linear` alone. A cloud
athenea writes says both: the primvar where it is light, and `colorSpace:name`
always, `lin_rec709_scene` or `srgb_rec709_scene`; its `emission` says
`lin_rec709_scene` on the attribute.

**A material bound to a ParticleField** — the standard place to say what a
gaussian is made of. OpenUSD: "if a material is bound to a ParticleField
location, a renderer may opt to use the material description instead of the
locally defined radiance". The engine reads the bound material's surface --
`UsdPreviewSurface`, OpenPBR Surface or Standard Surface, in the `surface`
terminal -- input by input. An input connected to a primvar reader
(`UsdPrimvarReader_*`'s `varname`, MaterialX `geompropvalue`'s `geomprop`)
reads that primvar of the field, one value a particle; an input that is a
value stands for every particle; an input connected to anything else (a
texture, a graph) is not read, with a message, since a gaussian has no
coordinates to look a texture up with.

| Channel | UsdPreviewSurface | OpenPBR Surface | Standard Surface | What it replaces |
|---|---|---|---|---|
| base colour | `diffuseColor` | `base_color` | `base_color` | the DC: the colour, back into the coefficient on the device |
| metallic | `metallic` | `base_metalness` | `metalness` | `primvars:athenea:splat:metallic` |
| roughness | `roughness` | `specular_roughness` | `specular_roughness` | `primvars:athenea:splat:roughness` |
| transmission | — | `transmission_weight` | `transmission` | `primvars:athenea:splat:transmission` |
| normal | `normal` (primvar only) | `geometry_normal` (primvar only) | `normal` (primvar only) | `primvars:athenea:splat:normal` |
| emission | `emissiveColor` | — | — | `primvars:athenea:splat:emission` |

Precedence, channel by channel: what the bound material says -- a primvar
long enough for every particle, or a value -- then the AtheneaSplat primvar,
then the default (metallic 0, roughness 1, transmission 0, the frame's normal,
no emission, the harmonics' DC). A primvar the material names that is shorter
than the particles is warned of and the AtheneaSplat one stands. A field with
a material that says anything is relit unless it authors
`primvars:athenea:splat:relight` itself; a material that says nothing a
gaussian uses (a surface of another kind, every input a texture) changes
nothing. What became of a bound material is logged once a field:
`hdAthenea: <prim>: its bound material <material> (<surface>) says what its
gaussians are made of`, `... says nothing a gaussian is made of`, or `the
surface of its bound material <material> is not one a gaussian is read from;
not read`. The base colour is in the space USD resolves for its primvar (a
colour primvar carries one; none is linear Rec.709); where that is not the
harmonics' space the cloud takes the colour's and the rest of the harmonics
are dropped. A normal is read as a direction in the field's own space, not
in a tangent frame; a value for every particle is ignored. The emission
weights of OpenPBR and Standard Surface are not folded into a radiance, so
their emission is not read. Editing the bound material's network is seen
the next time the field's own primvars or binding change.

athenea's own writer binds no material: a cloud it writes says what it is made
of with the AtheneaSplat primvars alone.

**`AtheneaSplatSkinningAPI`** — the joints that carry a cloud.

| Attribute | Type | Note |
|---|---|---|
| `primvars:athenea:splat:jointIndices` | int[] | four a gaussian |
| `primvars:athenea:splat:jointWeights` | float[] | four a gaussian |
| `primvars:athenea:splat:geomBindTransform` | matrix4d | |
| `primvars:athenea:splat:skinningXforms` | matrix4d[] | one a joint, the only thing that changes over time |
| `primvars:athenea:splat:jointWeightGradients` | half[] | six a gaussian: the first three joints' weight gradients along its two rest axes, per unit of the cloud's space; the fourth's is minus their sum. Optional |
| `primvars:athenea:splat:skeleton` | string | where it came from |

On the device the joints and weights take 4 bytes an influence (16 a
gaussian of four) where the skeleton has at most 65536 joints, and 8 past
that. A weight is held to 1/65535 and in [0, 1]; a gaussian's weights keep
their sum to half that step. An index of -1 is joint 0. An index the skeleton
does not have holds nothing, and each cloud that has any logs

```
'<prim>': <n> influences name a joint the skeleton's <joints> have not; they hold nothing
```

and a weight outside [0, 1] logs `'<prim>': <n> joint weights outside [0, 1]`.

**`AtheneaSplatVisibilityAPI`** — what a skinned cloud casts, baked by part.

| Attribute | Type | Note |
|---|---|---|
| `primvars:athenea:splat:visibilityParts` | float[] | twelve floats a part |
| `primvars:athenea:splat:visibilityTexels` | int[] | two halves a word |
| `primvars:athenea:splat:visibilityAmbient` | int[] | a probe's mean, for domes |
| `primvars:athenea:splat:visibilityPartOf` | int[] | the part each gaussian belongs to |

**`AtheneaSplatCryptomatteAPI`** — which prim each gaussian came from.

| Attribute | Type | Note |
|---|---|---|
| `primvars:athenea:splat:cryptoObject` | int[] | one id a gaussian |
| `primvars:athenea:splat:cryptoManifest` | string | `{"<path>":"<eight hex digits>", ...}` |
| `primvars:athenea:splat:subsurfaceIds` | int[], constant | the ids of the prims whose material scatters inside; written by `mesh2splat --transfer` when `--subsurface-grid` is above 0 |
| `primvars:athenea:splat:subsurfaceWeights` | float[], constant | each one's subsurface weight, 0 to 1 (the mean the solve took where a graph gives it): the share of a sun's and a lamp's direct diffuse the frame leaves out, since the transfer already holds it |

**Source coordinates** — where on its source each gaussian stands, written by
`athenea mesh2splat` (no schema: primvars of the field, vertex but the last two).

| Attribute | Type | Note |
|---|---|---|
| `primvars:athenea:splat:sourceMesh` | int[] | its mesh's index in `sourceMeshes` |
| `primvars:athenea:splat:sourceTriangle` | int[] | the mesh's own triangle (`HdMeshUtil`'s triangulation; a GeomSubset's in the mesh's numbering) |
| `primvars:athenea:splat:sourceCell` | int2[] | the cell (i, j) its point falls in, counted from the first cell of the triangle's walk in the triangle's projection plane |
| `primvars:athenea:splat:sourceUv` | texCoord2f[] | the mesh's `st` (or `st0`, `uv`, `UVMap`) at its point; NaN for a mesh without; absent where no mesh has one |
| `primvars:athenea:splat:sourceId` | int2[] | 64 bits, low word first: the mesh's path hashed with the triangle, the cell and its rank among the triangle's gaussians; the same in every run at one resolution |
| `primvars:athenea:splat:sourceMeshes` | string[] | the meshes' prim paths, sorted |
| `primvars:athenea:splat:sourceOrder` | token | `meshRank-stHilbert`: the cloud's order is the source key's (`shaders/athenea/common/source_order.slang`) |

**`AtheneaSplatEditAPI`** — a non-destructive edit over the clouds at and below a
prim: keep what is inside a volume, remove it, or grade it.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:edit:active` | bool | `false` |
| `primvars:athenea:edit:shape` | token | `box`, or `sphere` |
| `primvars:athenea:edit:mode` | token | `grade`, or `keep`, or `remove` |
| `primvars:athenea:edit:centre` | float3 | `(0, 0, 0)`, in the cloud's own space |
| `primvars:athenea:edit:size` | float3 | `(1, 1, 1)`: half extents of the box, or the sphere's radius in x |
| `primvars:athenea:edit:tint` | color3f | `(1, 1, 1)` |
| `primvars:athenea:edit:saturation` | float | `1` |
| `primvars:athenea:edit:brightness` | float | `1` |
| `primvars:athenea:edit:opacity` | float | `1` |
| `primvars:athenea:edit:minOpacity` | float | `0` |
| `primvars:athenea:edit:maxScale` | float | `0` |
| `primvars:athenea:edit:invert` | bool | `false` |

A grade (`tint`, `saturation`, `brightness`) works on each splat's colour in
linear light, as the blend does: a brightness of 2 doubles the light, and a
capture graded here does not match the same numbers applied to its sRGB.

**`AtheneaStreamedAssetAPI`** — a cloud drawn from a `.athc` or a `.athz` (its pages decoded on the device as they come). A relit cloud also says `bool primvars:athenea:splat:relight = true`.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:asset` | asset | — |
| `primvars:athenea:lod:threshold` | float | `1` |
| `primvars:athenea:lod:dissolve` | float | `1`, one threshold |
| `primvars:athenea:lod:morph` | float | `0`, no morph |
| `primvars:athenea:lod:thin` | float | `0`, every splat |
| `primvars:athenea:stream:budget` | int64 | `0`, read whole |

**`AtheneaLiveSourceAPI`** — a cloud drawn from a live stream of SPZ pages that
producers in the same process push, an epoch at a time, onto the stream of
this name (`lod::PageQueue::named`). A frame draws the last epoch whose every
page is on the device, never half of one; an epoch without room beside the
one shown, or with a page that does not decompress, is dropped with a warning.
Drawn by the rasteriser only, without levels of detail. Prims that name one
stream share it and show the same epoch. By the latest, epochs waiting are
collapsed into the newest (each chunk's last page) and the next loads while
one is placed. A stream nobody reads keeps only its newest complete epoch: a
stage that names it later starts from there. An epoch is whole when it has a
page for as many distinct chunks as it says; each page is drawn with the
antialiasing its own SPZ says.

With `sync = clock` a frame shows the newest complete epoch whose `ptpTime`
(nanoseconds) has come by the frame's instant -- the host's genlocked clock
(`StageRenderer::setLiveClock`), or the system clock without one -- and later
complete epochs wait, eight at most: past that the oldest is dropped with a
warning. Every epoch due is applied in order, so a clock that jumps forward
shows the newest due. One that jumps back leaves the shown epoch as it is: an
epoch is a change on the one before and is not undone; the next waits for the
clock to reach it again. Epochs are placed on the device ahead of their instant
as the store has room (`primvars:athenea:stream:budget`: the default, two
epochs, holds one ahead), so each shows in the very frame its instant comes;
one that could not be placed in time shows as soon as it is, and is counted
late.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:live:stream` | string | —, nothing drawn |
| `primvars:athenea:live:chunks` | int | `64`; page chunk ids are 0 to this less one |
| `primvars:athenea:live:chunkSplats` | int | `65536`; the most gaussians a page holds |
| `primvars:athenea:live:degree` | int 0..3 | `3`; harmonics kept |
| `primvars:athenea:live:sync` | token `latest` \| `clock` | unauthored: what `stream_open` asked, else `latest` |
| `primvars:athenea:live:loaders` | int 1..64 | `4`; threads that read and decompress pages |
| `primvars:athenea:stream:budget` | int64 ‹gaussians› | `0`: the store grows with what is sent (room for the shown epoch and two more), up to three times `chunks` × `chunkSplats` |
| `extent` | float3[2] | —; the stream's bounds until an epoch is shown, whose pages' bounds then are |

**Levels of detail of a ParticleField** — the same cloud converted at several
cells (`athenea mesh2splat --lod-levels`).

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:lod:group` | string | —, drawn as it is |
| `primvars:athenea:lod:cell` | float ‹its own units› | — |
| `primvars:athenea:lod:threshold` | float ‹pixels› | `1` |

**`AtheneaPointStyleAPI`** — how a `UsdGeomPoints` is drawn.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:sizeInPixels` | float | `0` |
| `primvars:athenea:edl` | float | `0` |
| `primvars:athenea:surfaceOffset` | float | `0` |

**Blender's Gaussian splats as `UsdGeomPoints`** — not a schema: the
attributes of a Blender PointCloud of type Gaussian splat, as Blender's USD
export writes them. A `Points` prim carrying a quaternion `rotation` and a
`scale`, and `radiance:base` or `radiance:sh_0`, is drawn as a splat cloud,
not as points; `widths` and the point styles are then ignored. The values are
what a ParticleField holds (Blender's importer of one copies them across
unchanged): the colours are a capture's, sRGB, unless the prim says
otherwise with `primvars:athenea:splat:linear` (bool, constant), as a
ParticleField does -- which the add-on writes on a cloud a conversion brought
in.

| Primvar | Type | Meaning |
|---|---|---|
| `primvars:rotation` | quatf[] or quath[] | the gaussian's orientation |
| `primvars:scale` | float3[] or half3[] | its three standard deviations, linear, in the prim's units |
| `primvars:radiance:base` | float4[] or half4[] | the DC coefficient (rgb) and the opacity (linear, 0 to 1). Blender's own export drops it; the `athenea_hydra` add-on writes it. Without it the cloud is opaque and its DC is 0 (grey), with a warning |
| `primvars:radiance:sh_N` | float3[] or half3[] | coefficient N + 1 (rgb), N from 0; 3, 8 or 15 of them make degree 1, 2 or 3, and a degree's incomplete remainder is not read |

**`AtheneaVolumeAPI`** — how a `UsdVol` Volume scatters, where no Material is
bound to say it.

| Attribute | Type | Default |
|---|---|---|
| `primvars:athenea:densityScale` | float | `1` |
| `primvars:athenea:albedo` | color3f | `(0.8, 0.8, 0.8)` |
| `primvars:athenea:anisotropy` | float | `0` |

A Material with a `volume` terminal is the standard way to say the same
thing, and where one is bound it wins.

**Volumes** are path traced (`rt`); the raster draws no Volume prim, but
draws a medium of gaussians (below). Each grid a
field names is read once per file and grid name and kept read on the host,
in a cache of `athenea:volumeCacheMB` (default 2048 MB): past it, the grids
the frame does not draw leave, least recently drawn first, and one drawn
again is read again. A `filePath` sampled in time, a file a frame, holds
what the budget allows rather than every frame shown. The device holds the
frame's grids alone. A Volume under a `PointInstancer` or a native instance
is drawn at every instance, each reading the same grid, laid out once.
Light linking holds in a medium as on a surface: a light whose
`collection:lightLink` leaves a Volume out lights none of its medium; its
shadow is not linked (a volume dims every light that casts shadows). A
level set (an OpenVDB grid of class `level set`, such as a surface converted
to a volume) is read as a fog: density 0 outside, 1 from half the band's
width inside on, a linear ramp between -- `clamp(-distance / halfWidth, 0,
1)`, the half width being the grid's background value -- with its interior
filled. A grid is read in its own value type: float (also one the file
stores as half floats), double, int32, vec3f, vec3d and mask. Read as a
density, a vector grid is its length, an int grid its value and a mask 1
where active. Bool, int64 and integer vector grids are refused with an error
naming the type, and a level set must be of floats.
An `OpenVDBAsset`'s `fieldName` names the grids it reads from, in the
file's order; `fieldIndex` counts among the grids of that name, from 0;
`fieldDataType` (half, float, double, int, half3, float3, double3, mask)
must agree with the grid the index picks, or, without an index, picks the
first of the name that holds it; `vectorDataRoleHint` (None, Point, Normal,
Vector, Color) says what a vector field's values are, over the file's own
vector type. A field that names no grid of the file, or one of another
type, is refused with the reason, said once, and its Volume is not drawn
if it is the density. A `Field3DAsset` is taken, and refused when read --
said once -- since no build of this engine reads Field3D yet. A Volume
keeps every field it names, up to eight (the density first, then in
Hydra's order; one past the eighth is said and not read), each by its
name on the device; the medium is shaded by its density alone, and the
other fields wait for the shading that reads them.
The density is looked up between voxels as `athenea:volumeFilter` says,
voxel values standing at integer index coordinates as in OpenVDB:
`trilinear`, the default; `nearest`; or `stochastic`, one of the eight
voxels about the point drawn with the trilinear weights -- noisier at a
given path count, the trilinear value in expectation, one lookup each.

**A medium of gaussians** is a ParticleField with
`primvars:athenea:splat:volume = true` and a `primvars:athenea:volume:sigma`
a gaussian (what `athenea vdb2splat` writes, §2.8.3). The raster draws it as
a participating medium: each gaussian's alpha at a pixel is 1 − exp(−τ), τ
the exact optical depth of the pixel's ray through it (the chord its 3.5
deviations cut, clipped at the camera and at the opaque layer under the
splats), and its colour the radiance a frame bakes for it. Its gaussians are
sorted and blended with every other splat. The file's `opacities` are not
read. The medium's constants are primvars on the field, the Volume's names
where a Volume has the same thing:

| Attribute | Type | Default | Meaning |
|---|---|---|---|
| `primvars:athenea:densityScale` | float | `1` | density to extinction a world unit: what each gaussian's sigma is multiplied by |
| `primvars:athenea:albedo` | color3f | `(0.8, 0.8, 0.8)` | the scattering albedo, times each gaussian's (`primvars:athenea:volume:albedo`, 1 where the file has none) |
| `primvars:athenea:anisotropy` | float | `0` | Henyey-Greenstein g |
| `primvars:athenea:volume:emission` | color3f | `(0, 0, 0)` | radiance of the absorbing part: the medium gives off (1 − albedo) times it, as a Volume's `uniform_edf` |
| `primvars:athenea:volume:emissionScale` | float | `0` (no fire) | a gaussian glows as a black body at its temperature times this |
| `primvars:athenea:volume:temperatureScale` | float | `1` | kelvin a unit of the file's temperature |
| `primvars:athenea:volume:temperatureOffset` | float | `0` | kelvin added to it |
| `primvars:athenea:volume:octaves` | int, 1 to 16 | `4` | multiple scattering's octaves, the first being single scattering; 1 is single scattering alone |

The black body is the CIE colour of Planck's law at luminance one times
σ_SB T⁴ / π · 10⁻⁶ (Cycles' Principled Volume convention): about 0.09 at
1500 K and 0.7 at 2500 K. A frame bakes each gaussian's radiance: the
emission; each light's single scattering, with the transmittance towards the
light read from the cloud shadow map at the gaussian's centre (the medium
casts into the map and reads it, with three Fourier pairs; the map is the
one meshes and TX clouds read, so the medium shadows them and they shadow
it); a dome's colour times the mean transmittance of the map's dome
directions; and `octaves` of multiple scattering (Wrenninge: the extinction
towards the light, the energy and the anisotropy halved at each). A distant
light's transmittance is the mean of three readings along it through the
gaussian.
A textured dome lights a medium by its colour, not its image. The medium is
drawn through a pinhole camera only (an orthographic one leaves it out, said
once), and a traced frame of splats alone (`rt` with no mesh and no Volume)
leaves it out, said once; with meshes, `rt` composites it as it composites
every cloud.

**Light groups**, which no schema declares yet. A cloud's lamps are a primvar
a group on its field, and its groups and states are attributes on Scope prims
-- children of a `LightGroups` and of a `LightStates` Scope anywhere on the
stage, the first of a name winning (§3.6):

| Attribute | On | Type | Default |
|---|---|---|---|
| `primvars:athenea:splat:lightLayer:<group>` | the field | color3f[] ‹1 a gaussian, linear, per unit of radiance› | — |
| `primvars:athenea:splat:lightLayer:emission:<group>` | the field | color3f[] ‹1 a gaussian, linear, at the group's level 1› | — |
| `primvars:athenea:splat:lightCatcher` | the field | bool | `false` |
| `athenea:lightGroup:emissionLuminance` | a group | float | `1` (`:radiance` where this is missing) |
| `athenea:lightGroup:emissionColor` | a group | color3f | `(1, 1, 1)` (`:color` where this is missing) |
| `athenea:lightGroup:initialOn` | a group | bool | `false` |
| `athenea:lightState:target:<group>` | a state | double | a group not named is at `0` |

A cloud carries at most 16 layers; a layer not three floats a gaussian is
left out with a warning. A light catcher draws its layers alone, added over
whatever is behind it, and casts nothing.

**Instances of a cloud**, which no schema declares yet. A ParticleField under a
PointInstancer, or under native instancing, is drawn once an instance by the
rasteriser, in one projection over pairs of an instance and one of its
gaussians. An instance in view draws as many of the cloud's gaussians as its
size on the screen asks for: `splatsPerPixel` times the area in pixels of the
circle its bounds cover, at least `minSplats`, at most the whole cloud; all of
them together at most `budget` pairs, past which every instance draws fewer in
proportion. Which ones: a golden step through the cloud from an offset of the
instance's own, so a few are spread over the whole cloud and more always
include fewer. Each is drawn wider by (gaussians / drawn)^`widenPower`, at most
`maxWiden`, and where that falls short of the area left out its opacity a
becomes 1 - (1 - a)^n for the n it stands for (at most 64). The defaults are
the Unreal plugin's (`r.Gaussians.Instancing.*`), so a stage draws alike in
both. On the field, inherited from its prototype's ancestors as any primvar:

| Attribute | On | Type | Default |
|---|---|---|---|
| `primvars:athenea:instancing:splatsPerPixel` | the field | float, 0 or more | `4`; 0 draws every instance in view whole |
| `primvars:athenea:instancing:minSplats` | the field | int | `64` |
| `primvars:athenea:instancing:budget` | the field | int, pairs | `5242880` (5 Mi); the projection reserves min(budget, gaussians x instances) slots |
| `primvars:athenea:instancing:maxWiden` | the field | float, 1 or more | `6` |
| `primvars:athenea:instancing:widenPower` | the field | float, 0 to 1 | `0.35` |
| `primvars:athenea:instancing:time` | the field | float, seconds | `0`; the time an instance's own spin is drawn at |
| `primvars:athenea:instancing:mask` | the field | int, 0 to 3 | `0`: an instance's material is for every gaussian; 1 the cloud's glass (its transmission); 2 what is not glass; 3 the gaussians of `maskColor` |
| `primvars:athenea:instancing:maskColor` | the field | color3f | `(1, 1, 1)`; its chroma, rgb / (r + g + b) |
| `primvars:athenea:instancing:maskTolerance` | the field | float | `0.25`; the chroma's distance where the choice fades out (from half of it) |
| `primvars:athenea:instanceData` | the instancer | float[] ‹up to 16 an instance› | — |

`athenea:instanceData` is each instance's own material, as many floats an
instance as the array holds over the instancer's elements (a count that does
not divide is left out with a warning), in the Unreal plugin's order; a float
an instance does not carry keeps its default:

| Floats | What | Default |
|---|---|---|
| 0..2 | tint: the colour times it (a relit cloud's albedo) | `1 1 1` |
| 3 | opacity: the gaussians' times it; 0 leaves the instance out | `1` |
| 4, 5 | saturation (about the luma), brightness | `1 1` |
| 6 | hue turn about the grey axis, in turns | `0` |
| 7 | emission's gain (a relit cloud's) | `1` |
| 8, 9 | roughness times x plus y (a relit cloud's) | `1 0` |
| 10, 11 | metallic times x plus y (a relit cloud's) | `1 0` |
| 12 | a transfer's body gain | `1` |
| 13, 14 | the instance's own spin about its prototype's z: turns a second, and the turn it starts at | `0 0` |
| 15 | a skinned cloud's own time | `0` |

The grade's order: saturation, the hue's turn, then brightness times the tint.
The path tracer does not draw a cloud's instances yet: it leaves them out and
says so once. Not drawn as instances either, and drawn once where the prim
stands: a medium, a shadow or light catcher, a cloud drawn by its latents.
An instanced cloud casts no shadow ray of its own and keeps no
view-independent transfer terms; a transfer's sky is turned by the prototype's
rotation alone, not by each instance's; floats 12 and 15 are read but not yet
drawn.

**Plates**, which no schema declares either: a mesh with
`primvars:athenea:plate` is an image laid over the finished frame, not a
surface. Its pixels are where its triangles are; it shows its material's
first texture there, at its `st`, its colour over what the frame holds by the
texture's alpha -- a mix, not a cut -- wherever no surface of the mesh layer
stands nearer. A keyed camera image so shows the set through its alpha and
stays behind what stands in front of it.

| Attribute | On | Type | Default |
|---|---|---|---|
| `primvars:athenea:plate` | a mesh | int, constant ‹1 straight alpha, 2 colour premultiplied by it› | `0`, an ordinary mesh |

The material is only where the image is found: its first texture (an
`aofx://` slot included, which a host updates every frame), read in the
colour space and with the wrap it gives. Nothing of it is shaded, the
exposure does not touch the plate, and it costs a texture read a pixel it
covers (0.28 ms over a whole 1920 x 1080 frame on an RTX 3070). It is
drawn by the raster route only, after everything else, plate over plate in
the order of their paths; it knows nothing of splats, which keep no depth, so it
covers a cloud wherever it stands in front of the meshes; it writes no AOV
and no depth; an instanced plate is not drawn, with a warning, nor is one whose
material reads no texture.

**Unlit surfaces**: a mesh with `primvars:athenea:unlit` is drawn and hidden
behind as any mesh -- it occludes, it writes depth -- but its shading is one
texture read: its material's first texture, at its `st_lightmap` primvar where
it has one and at `st` otherwise, with no light, no lobe and no dome. A
surface whose light was baked into a texture (a lightmap) is shown as it was
baked. A material that reads no texture shows the mesh's `displayColor`.

| Attribute | On | Type | Default |
|---|---|---|---|
| `primvars:athenea:unlit` | a mesh | int (or bool), constant ‹nonzero: unlit› | `0`, shaded |
| `primvars:st_lightmap` | a mesh | texCoord2f[] | none: `st` |

The texture is read at the level the pixel's footprint over those
coordinates asks for, from the mip chain every texture file is given, and
otherwise as it is: the material's scale, bias and other nodes are not
applied. The pixels are the shading kernels' no more: the dome's prefiltered
read and the light groups leave them alone. A frame whose every mesh is unlit
runs none of the lit kernels -- no lobe, no shadow ray, no shading kernel, no
dome -- whatever lights the stage has; `ATHENEA_STAGES` shows them at 0. The
raster route only.

**Screen-space reflections** (`athenea:screenSpaceReflections`, a render
setting, off by default; `StageRenderer::setScreenSpaceReflections`;
`athenea stage --screen-space-reflections`): after the shading and the domes,
a surface that reflects marches its mirror direction through the mesh layer's
depth and adds what the layer holds where the march goes behind a surface --
weighed by how much it reflects, faded by its roughness (nothing past 0.6),
by the screen's edge and by the distance (12 scene units at most). What
reflects: an unlit surface by its constant primvars, a shaded one by the
glossy albedo and roughness the prefiltered domes measure for it (a frame lit
by domes alone).

| Attribute | On | Type | Default |
|---|---|---|---|
| `primvars:athenea:reflectance` | an unlit mesh | float, constant ‹0..1, F0 (Schlick's)› | `0`, no reflection |
| `primvars:athenea:roughness` | an unlit mesh | float, constant ‹0..1› | `0.3` |

What the screen does not hold is not reflected: what is behind the camera or
past the frame's edge fades out, and splats are not reflected. The raster
route only.

**Screen-space refraction** (`athenea:screenSpaceRefraction`, a render
setting, off by default; `StageRenderer::setScreenSpaceRefraction`;
`athenea stage --screen-space-refraction`): a mesh whose material transmits
shows what stands behind it, bent, instead of the domes alone. The frame's
meshes are drawn a second time without anything that transmits, and shaded;
a solid glass's back faces are drawn a third time, alone. A glass pixel bends
the eye's ray in at its surface by the material's index, finds where the bent
ray meets the glass's far side, bends it out there (or turns it back inside
past the critical angle), and marches it through the second drawing's depth,
up to six times the glass's own distance from the eye; where it meets
nothing, the domes along it. A thin-walled glass sends the ray on straight.
What passes is weighed by what each face does not reflect (Fresnel) and the
transmission's colour once a face. Both drawings are made each frame, so what
moves or deforms behind the glass, or the glass itself, shows in that frame;
nothing is baked.

What it does not do: the far side is the nearest back face, so a ray that
crosses more than two faces (glass inside glass) is bent twice; what the
screen does not hold behind the glass shows the domes; splats behind a glass
are not seen through it; a rough glass is drawn sharp. The cost is a second
shading of the frame's meshes and two visibility passes. The raster route
only.

**Mesh edges antialiased** (`athenea:meshAntialias`, a render setting, 0 --
off -- unless a host sets it; `athenea stage`, `athenea view` and the Blender
add-on set 4, since the AOVs and light groups stay one sample a pixel and only
then sum to the beauty at an edge; `StageRenderer::setMeshAntialias`;
`athenea stage --mesh-antialias`): the mesh layer is still seen and shaded at
one sample a pixel, and then a pixel beside which another triangle was seen
is resolved from 4, 8 or 16 sub-samples (the standard multisample
positions): each takes the nearest of the triangles its 3x3 neighbourhood saw
that its ray
meets and the colour already shaded at the pixel that saw it, the background
where it meets none. Every visibility route resolves alike, lit or unlit, and
the ids, the depth and the other outputs (AOVs, Cryptomatte) stay one sample a
pixel. What it cannot resolve: a triangle that no pixel centre around it saw
(a wire thinner than a pixel), the edge of a cutout's hole, and the splats
composited over the layer, whose depth is the pixel centre's. The raster
technique only; the path tracer antialiases by its own passes
(`athenea:antialias`).

**Mesh lights** (`athenea:meshLights`, a render setting, on by default;
`StageRenderer::setMeshLights`): a mesh whose material gives off light, or a
mesh with UsdLux's `MeshLightAPI`, lights the scene as a light does, path
traced and in the raster. Its
emitting triangles are gathered into clusters (by emission group, by which
faces emit, by the octant their normal points into and by a cube of a 16^3
grid over the emitters' bounds) and the path tracer chooses a triangle
through a tree over the clusters, by how much each can matter at the point.
A triangle is a light where its emission's luminance at its centre, read
over its whole texture footprint, is above 1e-4; one under it is still met
by the material's rays. The clusters are made again when the meshes, their
materials or which of them emit change -- a stage loading, a material
edited -- and only moved and reweighed while a frame plays. Off, the path
tracer draws its emitting triangles from a flat table by power, as before,
and the raster shows their glow alone. Either way, in a path traced frame
with volumes a collision in a medium samples them as a surface does, and
their light reaches it through the media in between.

The raster lights meshes by them in closed form (`athenea:meshLightSamples`
0, the default): each 16 x 16 tile of the frame takes a cut of up to 16
entries of the tree; a cluster is integrated over the rectangle that stands
in for it -- its form factor for a diffuse lobe, the linearly transformed
cosine fitted to GGX for a reflection, Zeltner's for a sheen -- and an entry
that stands for many clusters lights the diffuse lobes as a point of their
power. The shadow is two rays a pixel toward the clusters, their ratio of
light that arrived over light there filtered over 9 x 9 pixels of the same
depth and facing. Where the device has no inline rays (CUDA) there is no
mesh light shadow. With 1 to 64 samples a pixel instead, each is a shadowed
sample of a triangle, as the path tracer's next event estimation draws it:
noisier, and what the closed form converges to. Transmission is lit by
neither: it is the path tracer's.

A relit cloud (`AtheneaSplatLightingAPI`) is lit by them too, in the raster:
each cell of a 32^3 grid over the relit clouds takes a cut of up to 4
clusters, and each gaussian integrates those clusters' rectangles in closed
form -- its body by the form factor, its reflection and its coat by the LTC,
its sheen as a body -- shadowed by its TX transfer's own bits and adding the
transfer's bounce. A cloud whose colours are light already
(`primvars:athenea:splat:litBody`) is left as it is. A cloud casts no shadow of
a mesh light onto a mesh.

A mesh in an emission group (`primvars:athenea:lightGroup`) gives off its
light, seen and lighting, times its group's level (`athenea:lightLevel:<group>`;
where none is set, the lamp rig's weight of a group of that name, §3.6), and
its light goes into the group's output (`lightGroup:<group>`), what is seen of
the emitter itself included. A level changed redraws the frame with the same
clusters: no rebuild, a few numbers uploaded.

The indirect light of an emission group -- what its emitters put on a gaussian
after a bounce, the colour a red floor sends up included -- is not computed by
a frame; `athenea mesh2splat --light-groups` bakes it, every group named in
one pass, as a layer each (`primvars:athenea:splat:lightLayer:emission:<group>`,
at level 1), and a frame adds each layer times its group's level -- the same
weight the group's direct light takes, so a dimmed group dims both.

A `MeshLightAPI` prim emits its LightAPI radiance -- `inputs:color` times
`inputs:intensity`, `inputs:exposure`, and the blackbody of
`inputs:colorTemperature` where `inputs:enableColorTemperature` -- from its
front faces, or from both where the gprim is double sided, seen and casting
alike:

| `light:materialSyncMode` | What it emits |
|---|---|
| `materialGlowTintsLight` (default) | the LightAPI radiance times the bound material's emission where the material emits; the radiance alone where it does not |
| `independent` | the LightAPI radiance plus the material's emission |
| `noMaterialResponse` | the LightAPI radiance alone |

`inputs:normalize` is not applied yet: the radiance is not divided by the
mesh's area. A stage holds at most 127 different sets of these controls; the
prims past them take the last set, which is said once.

### 4.4 What the engine ignores, and what it refuses

It **ignores** what it has no meaning for: a primvar it does not read, a
render setting outside the `athenea:` namespace, a schema it does not know.
Nothing is reported, because a stage carries what other renderers need.

It **refuses**, with a message, what it is asked for and cannot do: a `.spz`
in a build without zstd, a `.sog` without libwebp, a `.vdb` without OpenVDB,
mesh visibility by rays on a device with no ray tracing, a `.athc` drawn
without `--lod`, a render product with no resolution or no vars.

## 5. The viewer

`athenea view` opens a window on a stage and keeps every frame on the device: the
display transform writes the window's surface and Dear ImGui draws over it.
Nothing but a picked pixel and a snapshot comes back.

### 5.1 Mouse and keyboard

| Input | What it does |
|---|---|
| left drag | orbit |
| shift + left drag, or middle drag | pan |
| right drag, or the wheel | dolly in and out |
| left click without dragging | pick what is under the cursor |
| `F` | frame the whole stage, and go back to the free camera |
| `Escape` | close the window |

### 5.2 The panels

The panels, by role rather than by widget, since they move as the engine
grows.

**View** holds the frame: which camera (the free one, or any on the stage) and
its focal length, f-stop and focus; the technique and, under `rt`, the paths a
frame, the bounces, the denoiser and how many paths a pixel has gathered so
far; cloud shadows and their density; default lights, offered only where the
stage has none; mesh visibility; the **Output** combo; the view transform and
display encoding; exposure; the shutter; the render scale, which draws at a
fraction of the window and costs proportionally; the timeline with play,
pause, step and *every frame*; the variant sets the stage carries, with a
filter when one has more than a dozen variants; the **Lights** block; the
**Lamps** block, where the stage carries light groups; the **Sky** block;
and, at the
bottom, the device, the frame's timings, what the last frame held, and what
was picked.

**The sun, taken out of the sky.** When a dome is prepared, its brightest
source is looked for: an octahedral search of 4096 directions, then the source's
own radial profile, and a disc is taken only when its peak clears eight times
the sky's mean and its brightness falls back to the sky within ten degrees.
What is found leaves the nine harmonics -- which cannot hold a half-degree disc
at all -- and is lit as a directional light instead, with an exact cosine.
Energy is conserved to half a per cent: both sides sum the same texels.

Every prepared dome says what was found, which is the one thing about a sky
you cannot see by looking:

```
athenea [info] sky 0: a sun at (-0.539, 0.183, 0.822), 0.0247 sr, irradiance
           0.093 0.080 0.061; it is 4 degrees wide
athenea [info] sky 0: no sun (20 degrees of bright sky, which nine coefficients
           hold well enough)
```

An overcast and a wide bright horizon are left alone on purpose: pulling a
core out of a broad source leaves a ring in the harmonics and puts a hard
terminator where a soft one belongs. The sun reaches a cloud's body only --
the prefiltered map keeps its own disc for reflections, so it is counted once.

**Sky** is one combo a dome light, and a *Turn* slider beside it. The combo
lists every `.hdr` and `.exr` found in the folder that dome's own image sits
in, plus whatever `--hdri` added, so a stage whose sky came out of a library
offers the whole library without being told where it is. Choosing one relights
the frame with nothing else on the stage touched; *(the stage's own)* puts
back what the file asked for. Both are written to the session layer, so the
stage on disk is never edited.

Changing either changes the dome's record, which is what the prepared sky is
keyed on: the next frame rebuilds the sky's nine harmonics and its prefiltered
chain, about 180 ms under a 4k image, and the frames after it cost nothing
extra. Dragging *Turn* therefore pays that rebuild per frame.

**Lights** is one checkbox for every light the stage authored, its schema
beside it, the ones the file left inactive included. Unticking one
deactivates the prim in the session layer, so Hydra removes the light as if
it had never been written; ticking it clears that opinion, and asserts
`active = true` only for a light the file itself left off. The stage on disk
is never edited. It is how a sky is judged alone: a stage's own
`DistantLight` stays on whichever image the **Sky** combo puts on the dome,
and leaves a highlight no sky explains. A dome switched off takes its sky,
background included, and leaves the **Sky** block until it is switched back
on; switching a dome back costs the rebuild a new sky costs.

**Lamps** is the stage's light groups (§3.6): a *State* combo -- *(as each
starts)* and every state the stage carries; choosing one clears the levels set
over the last -- and for each group a switch and a *Level* slider, 0 to 4.
Each is a render setting (`athenea:lightState`, `athenea:lightLevel:<group>`),
which the next frame turns into the groups' weights: nothing is reloaded or
baked again. Hovering a group says its prim, its `emissionLuminance` and its
`emissionColor`.

**Stage** is the prim tree, and what is picked is selected in it.

**Picked** is what a pixel turned out to be, and it opens with the window
rather than waiting to be found: the prim and instance Hydra names, the matte
that names a cloud, and what that prim's gaussians are made of.

**Gaussians** is what the splats on screen are and what the frame did with
them, collapsible section by section, numbers with thousands separators. Over
a stage with no clouds it says *no gaussians in this stage* and nothing else.
It is described once in `modules/ui` (`ui::gaussianPanel`) and drawn after the
frame, so its first row is the frame on screen.

Two kinds of number sit in it, and the panel says which frame each belongs
to. What the frame was handed -- the stage's clouds, what the level of detail
kept, what each carries and holds -- is exact for the frame on screen. What
the device counted is read back without waiting, so it belongs to the frame
named on the **Counted** row, which may be a frame or two behind (under the
raster route today it is the same frame, because the rasteriser already
waits for itself at the end).

| Row | What it is | Unit, and when it is shown |
|---|---|---|
| Frame | the engine's count of frames drawn, and the route: *rasterised*, *splats traced*, or *meshes traced, splats rasterised* | always, over a stage with clouds |
| Counted | the frame the device's counts below belong to, and how far behind it is | raster routes |
| In the stage | every cloud's gaussians, drawn or not | gaussians |
| Submitted | handed to the renderer: after the level of detail, the hidden prims and the variant levels not chosen; the share of *In the stage* | gaussians |
| Visible | kept by the projection, the depth sort's size; the share of the counted frame's submitted | gaussians, raster routes |
| Culled, and a row a reason | *Removed by an edit*, *Outside near/far*, *No area*, *Too faint* (under 1/255 once spread over its footprint: what a too-small gaussian becomes), *Off screen* (outside the frustum's sides), *Touch no tile*; a reason is a row only where it culled something | gaussians, raster routes |
| Tile pairs | (tile, gaussian) pairs, the tile sort's size, and the mean a visible gaussian | pairs |
| Most tiles | the most tiles one gaussian touched | tiles |
| Sort sizes | the depth sort's and the tile sort's keys | keys |
| Traced | what the ray tracer drew: it culls nothing to count | gaussians, `rt` alone |
| Time each stage | a switch: each rasteriser stage then waits for the device, and the frame is slower by those waits | off by default |
| Project ... Total | the rasteriser's stages | ms, while *Time each stage* is on |
| Structures, Build, Trace, Total | the ray tracer: whether its structures were rebuilt or kept, its route, and its times | ms, `rt` alone |
| Clouds (memory) | every cloud's arrays on the device, a posed copy and its skeleton included | bytes |
| Levels of detail | the assets cuts are taken from, and the streaming stores | bytes, where there are any |
| one row a cloud | the prim; its gaussians, how many were submitted, and the device's visible and pairs for it; its level (*level 1 of 3 in 'bird'*, or *cut* with its own and merged gaussians); for a streamed `.athc`, chunks on the device, wanted, missing and loading; what it carries (SH degree, linear or capture sRGB, relit, lit body, transfer, skinned, normals, emission, PBR, ids, baked visibility, ior); what it holds | up to 24 clouds; the rest are in the totals |

The counts cost four small dispatches and a copy a frame, and are taken only
while the panel is open: collapsing its window stops them.

**GPU memory** appears at the bottom of the window when the device ran short:
what the engine gave up (splat shadows, a level of detail) and how many levels
coarser than asked it now draws, or, where nothing was left to give, that the
frame was skipped and the next one tries again. The window stays; closing the
panel dismisses the message until the next time.

### 5.2.1 Changing what a picked prim is made of

The rasteriser keeps a Cryptomatte in every frame it draws, whether or not
the matte is what the window is showing, because a gaussian writes no `primId`
and the matte is the only name a pixel of splats has. It costs the colour
nothing and the frame about a tenth: 13.7 ms to 15.5 ms on a 730 000-gaussian
cloud at 1600 x 900. The traced route writes no matte, so under `rt` a cloud
cannot be picked by id at all and the panel says so with a button back to
Raster.

A picked cloud pixel answers with a Cryptomatte id, and every gaussian
carrying that id came from one prim. The panel therefore counts them and says
what they are made of -- `12 400 gaussians carry it`, then the metallic,
roughness and transmission, with the range beside the mean where a map gave
each gaussian its own.

Under **Say otherwise** are the same three as sliders plus a tint. Moving one
puts a row in the frame's table, keyed on that id: every gaussian of that prim
takes it, at once, on both routes. What you did not move is left as the file
wrote it, so a tint does not flatten a roughness map. **Put the file back**
drops that prim's row and **Put every prim back** drops them all.

It is the frame's opinion and nothing else: the cloud on disk is not touched
and there is nothing to save. A cloud with no Cryptomatte -- a capture, which
came from no prim -- has nothing to address and the panel says so.

### 5.3 Outputs, and isolating a matte

The Output combo chooses what the window shows: the colour, the depth, the
prim, instance and element ids, the eye and world normals, the Cryptomatte
previewed with an id a colour, or any of its three layers raw. `--aov` starts
on one of them.

Picking a pixel names it twice over. Hydra's own pick gives the prim behind
the surface; the matte gives what covers the pixel most, which for a cloud is
the only name it has, since a gaussian writes no prim id. Where a cloud stands
over a mesh the two differ on purpose, and the panel shows both.

With a matte picked, **Isolate this matte** shows that id alone, white on
black — the check that the bonnet's id is the bonnet's. `--isolate <prim>`
does the same from the command line, and turns the Cryptomatte output on by
itself.

### 5.4 Snapshots

`--frames N --snapshot out.exr` closes the window after N frames and writes
the last one **as shown**: display-encoded, with the panels in it. It is how
the images in this repository's documentation are made, and it is not a render
output — for that, use `athenea stage`.

## 6. The MCP server

`athenea-mcp` is the engine as a Model Context Protocol server: newline-delimited
JSON-RPC 2.0 over stdin and stdout. It keeps the device and the stage open
between calls, so the second render of a stage costs what a second render
should.

```sh
claude mcp add athenea -- <build>/bin/athenea-mcp
```

Standard output carries protocol only; logging goes to standard error.

| Tool | What it does |
|---|---|
| `open_stage` | open a stage and keep it; answers with its cameras, up axis, time range and domes (prim, image, degrees), and the same as `structuredContent` (`domes`, `cameras`, `range`). A file that is not a stage is opened as one (below) |
| `stage_camera` | a stage camera (`camera`, default the first) from `from` to `to` every `step` time codes (defaults 0, `from`, 1): per frame, in `structuredContent.frames`, camera to world row by row (scale removed), `focal`, `haperture`, `vaperture` as authored (mm), `near`, `far`, `fStop`, `focus` |
| `stage_tree` | what is under a prim path: name, type, whether it has children |
| `variants` | the variant sets the stage carries, and makes a selection |
| `device_info` | the GPU opened and what it can do |
| `render` | render the open stage; answers with a preview image and timings. Settings are sticky between calls. The raster mesh layer's own, as `athenea stage` takes them: `meshAntialias` (0, 4, 8 or 16), `meshLightSamples`, `screenSpaceReflections`, `screenSpaceRefraction`. `skyIntensity` multiplies every dome's intensity and `lightScale` every other light's, from what the stage gave them (1 gives it back; remembered). `exposure` is the answered image's alone: `raw` holds the frame's own numbers, which the lights' scale changes and it does not |
| `render_products` | render a `UsdRenderSettings` prim's products to EXR |
| `pick` | what the last frame drew at a pixel |
| `bounds` | where what the last frame drew is, in world space |
| `convert` | a splat capture into a USD stage |
| `timings` | several frames of the open stage, and their median |
| `settings` | what the session holds: the stage, the last frame, what a render can be asked for |
| `stream_open` | a live stream another process feeds; answers `{"ring", "bytes"}`, the shared memory to write pages into |
| `stream_commit` | one epoch's pages, each named by where it lies in the ring |
| `stream_close` | closes the stream and removes its ring |
| `camera_set` | a camera with the PTP instant it was true at, queued for a subscription's frames |
| `render_subscribe` | frames drawn at a rate and their AOVs handed to another process as they lie on the device; answers what to open |
| `render_unsubscribe` | stops the frames and removes their ring; answers what the frames did |
| `subscription_status` | what the frames did: drawn, late, skipped, the host's waits a frame, the cameras queued and refused |
| `athenea` | `{args}`: an athenea command run in the server's process, as `athenea <args...>` -- `neural-scene` (`shoot`, `render`, `info`, `export`), `aofx` (`list`, `run`), `convert`, `flatten`, `mesh2splat`, `vdb2splat`, `compare`; answers its lines and exit code. One at a time |

**What a stage may be.** `open_stage`, `render` and every tool that takes
`stage` open a USD stage as it is, and make a stage of any other file athenea
reads, once (kept in the temporary directory's `athenea-mcp-stages`, named by
the file's path, size and time, so a file changed on disk is made again):

| File | Drawn as |
|---|---|
| `.usd`, `.usda`, `.usdc`, `.usdz` | itself |
| `.ply`, `.splat`, `.spz`, `.sog`, `meta.json` | a `.usdc` ParticleField written by `athenea convert` in the server's process |
| `.athc`, `.athz` | a ParticleField streaming it (`AtheneaStreamedAssetAPI`): its levels of detail and budget are the delegate's (a `.athz`'s pages decoded on the device) |
| `.athv` | the frame the request's `time` rounds to (from 0): each frame a `.usdc` written by `athenea video-decode` (a frame not yet made decoded with the 23 after it, `--through`, so a sequence played forward decodes the video once every 24 frames), and the video one stage holding a variant a decoded frame, selected a frame on the stage kept open (written and opened again only when a decode adds frames) |
| `.vdb` | a `Volume` whose `density` field is the file's `density` grid, scattering (`athenea:albedo` 0.8, `athenea:densityScale` 1) under the default sky and sun |
| `.aths` (a directory) | not a stage: each `render` is `athenea neural-scene render` through the camera asked for (`xform` and the lens, `eye`/`target`/`up`, or one of the scene's `camera`s), with the scene's `groups` (`NAME=LEVEL`), `glass`, `lod`, `budget`, `at` and `snapshot`. A `raw` frame carries its colour and depth (the scene has no P and no Cryptomatte: those layers come back empty). The other stage tools refuse a scene |

**A live stream from another process.** A stage names the stream in an
`AtheneaLiveSourceAPI` prim (§4.3); a producer that is not in the server's
process -- a Python script, a host application -- feeds it through three tools:
- `stream_open` `{name, chunks, ringBytes, sync}` makes a ring of shared memory
  (POSIX shared memory on macOS and Linux, a named file mapping on Windows;
  64 MiB by default) and answers its name, which Python's
  `multiprocessing.shared_memory.SharedMemory(name=...)` opens as it is.
  `sync` (`latest`, `clock`) is what a stage that does not say shows.
- The producer writes SPZ files into the ring, then `stream_commit`
  `{name, epoch, epochPages, pages: [{chunk, op: add|replace|remove, offset, bytes, bounds, ptpTime}]}`:
  `offset` and `bytes` say where each page lies; `epochPages` is the epoch's
  pages in all (this call's by default), so an epoch may come over several
  calls. The pages are copied out of the ring before the answer: the ring may
  be written over as soon as it comes. A call is refused whole for a page past
  `chunks` or outside the ring, an `epoch` that is not an integer from 1 (at
  most 2^62), an op other than add, replace or remove, one chunk twice, or an
  `epochPages` below the pages sent.
- One session at a time feeds a stream: a second `stream_open` of a name open
  elsewhere in the server's process is refused. A ring is named
  `al-<hash>-<pid>-<random>`, so a crashed server's ring never blocks a new
  one; on Linux the rings of processes that are gone are removed when a stream
  opens.
- `bounds` (min xyz, max xyz) is what the page covers; the stream's bounds are
  the union of its shown pages' -- and, before any epoch is shown, the prim's
  `extent`.
- A frame draws the last epoch whose pages are all on the device: the render
  that follows a commit may still show the epoch before.

- **Pages a producer's device wrote.** `stream_open`'s `devicePages`
  `{records, degree}` (1 to 2^26 records, degree 0 to 3, 3 by default; Metal
  only, and a stage must be open) adds shared memory both devices see and a
  fence, answered as `devicePages {memory, bytes, records, floatsPerRecord,
  degree, recordsAt, server, token}`. The memory is one page of header
  (`ATCP`, then `consumed`, below) and the records from byte `recordsAt` (a
  page): float32, a 3DGS PLY vertex's 14 -- x y z, opacity as a logit, three
  log scales, the rotation w x y z, the DC colour -- then the rest
  coefficients, all red, then green, then blue. The producer writes them with
  its own device (a buffer over the same pages), raises the `written` fence
  (fetched from `server` by `token`) to a value of its choosing, and commits
  pages as `{chunk, op, device: {first, count}}` with the commit's `fence`
  set to that value: the engine's device waits for the fence before it reads
  them -- never its host -- and decodes them as any cloud. `fence` 0 (the
  default) is for records already written. The header's `consumed` word (byte
  24, u64) is the newest epoch every pool is done with: records an epoch named
  may be written over once it reaches it.

`scripts/examples/live_producer.py` does all of it with the standard library:
`live_producer.py --mcp <build>/bin/athenea-mcp --epochs 6 --out <dir> a.spz b.spz`
writes a stage naming the stream (or takes `--stage`), commits the files as
chunks epoch after epoch, and renders a PNG after each.

**Frames to another process.** `render_subscribe` draws the open stage at a
frame rate and hands every frame's AOVs over where they lie, without a copy:
- `aovs` names them, each a name or `{name, format}`: `color` (`rgba32f` by
  default, `rgba16f`, or `rgba8`: as shown -- the AgX view, sRGB, top row
  first), `alpha` and `depth` (view z, 0 where nothing drew; `r32f`, `r16f`),
  `normal` and `Neye` (`rgba32f`, `rgba16f`), `primId`, `instanceId` and
  `elementId` (`r32u`), `CryptoObject00` to `02` (`rgba32f`, (id, coverage,
  id, coverage)). At most eight. Rows are bottom first but for `rgba8`.
- `width` and `height` (1 to 16384) are required. `slots` (2 to 8, 3 by
  default) is how many frames the ring holds; `rate` is frames a second (30
  by default; an integer or `"30000/1001"`), at the frame starts of SMPTE ST
  2059-1 (`sched::FrameClock` where the build has genlock, the same alignment
  on the system clock otherwise); `maxInFlight` (1 to 8, 2) is how many frames
  the device may hold before a frame is skipped (`late`). `camera` is a stage
  camera to draw from until a `camera_set` comes (a stage without one is
  framed). Raster only.
- The answer: `ring` and `ringBytes` (shared memory: the header, the AOVs'
  layout, a record a frame), `data` and `dataBytes` (shared memory: the
  slots; each AOV of each slot on whole pages, at `slotBytes` a slot and its
  `offset`), `stateOffset` (where in a slot the device says whether the frame
  was drawn whole), `server` and `token` (the fences), `slots`, `width`,
  `height`, `sync`, `aovs [{name, format, offset, bytes}]`, `rate`,
  `timebase`, `clock`. §8.2 has the layout.
- **`sync` `fence`** (the default): the engine raises the `frames` fence to
  frame F once F's AOVs are in its slot; the subscriber raises `release` to
  F once it is done with every frame up to F; the engine's device waits for
  `release` before it writes a slot again. Both are Metal shared events
  (fetched from `server` by `token`, as Mach ports). A subscriber that stops
  releasing holds the engine's device: after 2 s without a frame drawn the
  engine raises `release` itself (`unblocked`). **`poll`**: for a reader with
  no device (the Python example): the frame's number is in the header's
  `completed` word once the engine has seen it written (a frame late at most),
  the reader writes the newest frame it is done with into `released`, and a
  frame whose slot is not released is not published (`skipped`): nothing waits.
- **Instants.** Each frame stands for the instant its frame start on the clock
  is: in `timebase` `utc` (the default: the system clock in nanoseconds, what
  `stream_commit`'s `ptpTime` is counted in) or `tai`. That one instant
  chooses the live epoch it shows (`athenea:live:sync = clock`) and the camera
  it is drawn from. A frame's record says which slot holds it, the instant,
  the epoch and that epoch's time, when it was recorded, and the camera it
  was drawn from (camera to world, focal, apertures, aperture offsets, clipping).
- **`camera_set`** `{ptpTime, pose | position + rotation, focal, haperture,
  vaperture, apertureOffset | fx, fy, cx, cy, resolution, near, far}` queues a
  camera at an instant (nanoseconds, the same timebase). `pose` is camera to
  world, sixteen numbers row by row, looking down -z; `rotation` a unit
  quaternion x y z w. Intrinsics in pixels (`cx`, `cy` from the top left of a
  `resolution` [w, h] picture) become a lens over the default 24.576 mm
  aperture: square pixels only. A frame is drawn from the pose between the two
  queued cameras that bracket its instant -- the position along the line, the
  turn along the arc, the lens in proportion -- or the first or last held;
  never extrapolated. A camera is refused and counted (never queued) for a
  missing or negative instant, numbers that are not finite, a matrix that is
  not a rotation and a translation (to 1e-3) or that mirrors, a quaternion
  not of length 1 (to 1e-3), a focal length or aperture of 0 or less,
  clipping planes not 0 < near < far, or fx and fy that differ by more than
  1e-3. 1024 are kept; a camera at an instant already queued replaces it.
- **The threads.** Every tool that touches the stage or the device runs on
  the session's frame thread, between frames; `stream_commit` and
  `camera_set` only queue and are answered at once, even while a frame is
  drawn. A steady subscription frame waits for the device 0 times
  (`subscription_status`'s `hostWaitsSteadyMax`).
- **`subscription_status`** answers `frame` (the last published), `ticks`,
  `drawn`, `late`, `skipped`, `failed`, `completed`, `unblocked`,
  `hostWaitsLastFrame`, `hostWaitsSteadyMax`, `hostWaitsSteadyTotal`,
  `steadyFrames` (after the first eight), `camerasQueued`, `camerasAccepted`,
  `camerasRefused`, `lastError`; `render_unsubscribe` answers the same.
- `live_producer.py --subscribe` subscribes in `poll` mode, reads each
  epoch's frame from the slot as a `memoryview` (colour as `rgba8`) and
  writes it as a PNG.
- Metal on this machine; Vulkan exports its slots and fences (descriptors)
  untested; CUDA is refused. Over a network: not done (a transport that
  carries the slots' bytes is where that goes).

**`render`'s `output` writes two different files.** A name ending in `.exr`
gets the beauty's own numbers, linear. Any other name gets the frame **as it
is shown**: the AOV that `aov` asked for, through the view transform, as a
PNG. That is the only way to keep a Cryptomatte's colours, a normal's or a
depth's, since none of them is a colour and the beauty's numbers are not
theirs — and it is what a sequence of an AOV is shot with, one call a frame
over a stage that stays open.

**`render` for a program that composites the frame.** `xform` is a camera of
the caller's own as a compositor holds one: camera to world, sixteen numbers
row by row, looking down −z with +y up, with `focal`, `haperture` and
`vaperture` in millimetres (the vertical aperture defaults to the horizontal
one at the image's aspect) and `near` and `far` in scene units. `raw` names a
file the frame's own numbers go to instead of a picture: the colour as four
32-bit floats a pixel, then the depth (view z, 0 where nothing was drawn) as
one, both bottom row first, linear and premultiplied. The answer is then text
alone. It is what the OpenFX plugin asks for. `layers` adds, after the depth
and in the order given, four floats a pixel each of: `P`, where each pixel
lies in the world (x, y, z, 1 where something was drawn, zeros elsewhere; it
needs a camera of the tool's own, `xform` or `eye`), and `CryptoObject00` to
`CryptoObject02`, the Cryptomatte's layers as (id, coverage, id, coverage). A
frame with a matte answers a line `manifest {...}`: the names its ids stand
for, as an EXR's Cryptomatte metadata holds them.

**The sky.** `sky` puts an image (a lat-long `.hdr` or `.exr`) on every dome
light of the stage, and a stage with none gets the default dome and sun first;
empty gives back the stage's own. `skyRotation` turns every dome by that many
degrees about the stage's up axis, and `skyVisible` false leaves the
background transparent while the sky still lights. A relightable cloud (a
transfer) is lit by it. The first frame after a change prepares the new sky
(about half a second for a 4K image); the frames after it cost what they did.
A cloud turned by its prim reads its transfer in its own frame, the sky turned
into it once a frame, so it relights as it would unturned.

**A parameter in place of the light.** `splatView` draws one of the
gaussians' parameters instead of their light (`athenea:splatView`, by its name:
`albedo`, `roughness`, `metallic`, `transmission`, `ior`, `normal`,
`opacity`, `size`, `skyVisibility`, `bounce`, `openCells`, `emission`,
`field`, `baked`, `materialRoughness`; `light` puts it back), each a frame of
that channel seen through the camera, in an EXR as numbers or a PNG as shown.

Each tool's arguments are declared in the protocol and shown by the client, so
they are not repeated here. The shape of a session is: `open_stage`, then
`stage_tree` to find a camera or a prim, then `render`, then `pick` on
something in the picture. `settings` says what the session currently holds.

### 6.1 The OpenFX plugin — Athenea 3DGS in Nuke and Natron

`Athenea.ofx.bundle` is athenea as a renderer inside a compositor: a node
**Athenea 3DGS** (group *Athenea*) that draws a stage -- its meshes, lights and
gaussians -- or any file athenea reads (§6, *What a stage may be*: captures,
`.athc`, `.vdb`, a neural scene `.aths`) through its camera at the project's
format and the frame's time, rasterised or path traced, as linear
premultiplied RGBA floats, and its layers; over a plate when one is wired to
its optional input. It also makes a neural scene from its view (*Shoot to
.aths*). It is built on Natron's OpenFX (`third_party/openfx`), whose support
library carries the multi-plane extension. It is built
with `ATHENEA_BUILD_OFX` (on by default; macOS, Linux and Windows) into
`<build>/ofx/Athenea.ofx.bundle`.

The plugin loads none of the engine. It starts `athenea-mcp` (§6) as a child
process the first time it renders and keeps it, with the cloud open, for the
frames after; each frame comes back through a file in the temporary
directory, never as a picture. A server that dies is started again for the
next frame. The bundle carries the server in `Contents/Resources/bin` and the
shaders it compiles in `Contents/Resources/shaders`, so a bundle copied out of
the build tree runs as it is; `ATHENEA_MCP` names another server. There is one server for the whole host process,
whatever number of instances of the node the host makes (Natron makes one per
render thread), so a cloud is loaded once.

To install it, copy or link the bundle into a directory the host searches: on
macOS `/Library/OFX/Plugins`, or a directory in `OFX_PLUGIN_PATH`. On Windows
the server needs athenea's DLLs (OpenUSD and its `plugInfo`, Slang, OIDN,
OpenColorIO) beside it or on the `PATH`: point `ATHENEA_MCP` at a release's
`bin\athenea-mcp.exe` (`scripts\package.ps1`), where they are; the bundle's
own server, run from a build tree, wants those folders on the host's `PATH`
(a missing one is the server failing at once: "the render server stopped
listening").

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
| `technique` | `Raster`, `Path traced` | `Raster` | page *Render*. Path traced: the stage's meshes, lights and gaussians, each pixel to its paths |
| `viewer_paths` | 1–65536 | `16` | paths a pixel in the viewer's frames (the host's interactive or draft renders) |
| `render_paths` | 1–65536 | `256` | paths a pixel in a render's frames (a Write node, a sequence); also what *Shoot* traces |
| `bounces` | 0–64 | `4` | bounces after the first hit |
| `denoise` | on/off | off | a render's frames denoised (OIDN) once whole; never the viewer's |
| `stage_camera` | prim path | empty | a camera of the stage's in place of the node's; P is not made through it |
| `motion_blur` | frames, 0–4 | `0` | the shutter, centred on the frame: an animated cloud's motion integrated over it |
| `eye_separation` | scene units | `0` | stereo: in a project with views, view 0 (left) is the camera moved half this along its own x to the left and view 1 (right) to the right; a stage camera is not moved |
| `reload` | button | | the server started again: every file read anew |
| `groups` | text | empty | page *Neural scene*. A `.aths`'s groups of lights, `NAME=LEVEL` or `NAME=R,G,B`, separated by `;`; `*` names every group not named |
| `glass` | on/off | off | a `.aths`'s solid glass shows what it bends and mirrors from this view |
| `lod` | pixels | `0` | a `.aths` cut for the view; 0 the finest |
| `shoot_to` | directory | empty | the `.aths` *Shoot* makes or adds to |
| `shoot` | button | | the stage in `cloud` path traced from this frame's camera into `shoot_to` (`athenea neural-scene shoot`, `render_paths`, `bounces`, `denoise`, the project's size): the render's result is gaussians. The host waits until it is written |

**Edges.** A stage the server opens resolves meshes' edges from four samples a
pixel, as `athenea stage` does; `render`'s `meshAntialias` (0, 4, 8, 16) asks
for another count. A `raw` frame (the node's) asks for no id output it was not
asked for, since ids are drawn at one sample a pixel.

**Pages.** *Athenea*: `cloud`, `time_offset`, `output`. *Camera*: `translate`,
`rotate`, `rot_order`, `focal`, `haperture`, `vaperture`, `near`, `far`,
`stage_camera`, `from_stage`, `eye_separation`. *HDR*: `sky`, `sky_rotation`, `sky_visible`.
*Render*: `technique`, the paths, `bounces`, `denoise`, `motion_blur`,
`reload`. *Neural scene*: `groups`, `glass`, `lod`, `shoot_to`, `shoot`.

**The stage's sky.** Setting `cloud`, or *Reload*, shows the stage's own
dome in `sky` and its turn in `sky_rotation` (the first dome with an image),
so the field says which sky is drawn. A hidden `stage_sky` remembers that
the field was filled from the stage: the next stage's sky replaces it, and
one chosen by hand is kept. An emptied field draws the stage's dome as it is.

**Camera from stage.** `from_stage` keys `stage_camera` (or the stage's first
camera) into the *Camera* page a frame over the timeline -- `translate`,
`rotate` in order XYZ, `focal`, `haperture`, `near`, `far` -- and empties
`stage_camera`, so the node draws through its own knobs. A camera that does
not move is set, not keyed. A host's 3D camera is then made from those knobs
(below).

**Viewer and render.** A path traced node draws the viewer's frames with
`viewer_paths` and undenoised, and a render's with `render_paths`: the host
says which (OpenFX's interactive render status and draft quality). The
server keeps the stage open between frames, so a frame after the first costs
its own paths only.

**A plate.** The node's one input is optional; wired, the render is laid over
it (premultiplied: `out = render + (1 − alpha) · plate`) in the colour layer,
and the format stays the project's.

**Athenea Effect.** The bundle's second node (`uk.co.lucab.athenea.aofx`,
group *Athenea*) is an AOFX effect (§7) as a filter: `effect` names it
(default `rt.sparrow.aofx.measure`), `params` gives its parameters as `aofx
run --param` takes them (`name=value;...`), *List effects* shows what the
server found. Its `Source` and optional `Reference` are written as EXRs, the
server runs `athenea aofx run` on the device and the node reads the result
back. The bundle carries the effects in `Contents/Resources/aofx`.

**Nuke's camera.** `integrations/ofx/nuke/menu.py` (in `NUKE_PATH`) adds
*Nodes > Athenea > Athenea 3DGS (camera)*: the node beside the selected Camera
(or a new one) with its `translate`, `rotate`, `rot_order`, `focal`,
`haperture`, `near` and `far` linked to the Camera's by expression; *Link to
selected Camera* links nodes already made; *Camera from Athenea node* makes a
Camera keyed as the selected node's *Camera* page is (after `from_stage`, the
stage's camera) and links the node to it, so the 3D viewer shows it.

**Natron's Camera3D.** In a Natron with the 3D system (RB-2.6),
`integrations/ofx/natron` (in `NATRON_PLUGIN_PATH`; its `initGui.py` loads
`athenea_natron.py`) adds *Athenea > Camera3D from Athenea node* and *Athenea
> Link Athenea node to Camera3D*, the same two with a `Camera3D`: `translateX/Y/Z`,
`rotateX/Y/Z`, `focalLength`, `hAperture`, `nearClip`, `farClip`, with
`rot_order` set to XYZ (Camera3D's Rz·Ry·Rx). The Camera3D's *Motion* page
(handheld, push-in, look-at, path) changes what its getters give, not its
knobs, so the node does not follow it. Natron's message dialogs end the
process on macOS 27 (Qt's GL compositor fails to build its pipeline), so
*Camera from stage* says what it keyed in the log, not in a dialog.

The camera is built as Nuke builds a Camera node's: the rotations in the
order chosen, then the translation, looking down −z with +y up. A Camera
node's knobs are linked to these by expression (`translate`, `rotate`,
`rot_order`, `focal`, `haperture`), so the cloud moves with the plate's
camera. The node draws whole frames: it does not render tiles, and a render
of one instance at a time goes to its server.

**Layers.** A host that takes planes (Natron) gets every layer as a plane of
the node's output, whatever `output` says: the colour, `depth` (one channel,
`Z`: the view z, 0 where nothing was drawn), `P` (`X Y Z A`: world position,
`A` 1 where something was drawn) and `CryptoObject00` to `CryptoObject02`
(`R G B A`: id, coverage, id, coverage). Only the planes the host asks for are
drawn. Nuke takes no planes of its own making from an OpenFX node, so there
`output` picks the one layer RGBA shows; one node per layer gives them all.
The Cryptomatte's manifest does not reach the host (OpenFX carries no
metadata), so a matte is picked by id rather than by name.

## 7. AOFX effects

The engine hosts AOFX plugins, and `athenea mesh2splat` is itself one running
through that host. Bundles are searched in this order, and a duplicate found
twice is loaded once:

1. the directories in `$AOFX_PLUGIN_PATH`;
2. the system path — `/Library/AOFX/Plugins` on macOS, `C:/Program
   Files/Common Files/AOFX/Plugins` on Windows, `/usr/AOFX/Plugins`
   elsewhere;
3. the directories given with `--path`;
4. the bundle directory this build compiled in.

`athenea aofx list` prints what was found, what was refused and why, and what each
bundle declares. `athenea aofx run` runs one effect over EXR files, with
`--param name=value` for anything it declares.

### 7.1 Measure — `rt.sparrow.aofx.measure`

A QC node: `Source` against `Reference` (optional), measured on the device
they are on, the numbers attached to the output. It is `athenea compare`'s
implementation, and the same bundle loads in openFXplayer.

| Parameter | Value | Default | Notes |
|---|---|---|---|
| `mode` | choice: `source`, `difference`, `relative`, `codes` | `codes` | the picture out. `source` passes Source through; `difference` is \|S − R\| × gain, alpha 1; `relative` is a ramp (black, blue, cyan, green, yellow, red) of the largest channel's \|S − R\| / max(\|R\|, 0.001), red at 1 / gain; `codes` colours the pixels whose 8-bit difference is over `threshold`, red at 32 / gain, and leaves the rest black. Without a Reference the picture is Source |
| `gain` | number ≥ 0 | `1` | the heatmap only |
| `threshold` | integer 0–255 | `2` | 8-bit code values a pixel may differ by and not be counted as over |
| `window` | four numbers, pixels | `0 0 0 0` | X0 Y0 X1 Y1 in Source's pixels, rows from the bottom; an X1 or Y1 of 0 is the edge. The means and the largest values only |
| `minAlpha` | number 0–1 | `0` | the differences only over the pixels whose Reference alpha reaches this; 0 is every pixel. Added in the uniform block's padding word, so a host that does not send it compares as before |
| `maskMode` | integer 1–2 | `1` | with a `Mask` clip wired (optional, as `Exclude`): 1 the pixels whose Mask alpha reaches `minAlpha`, 2 those where Reference's luminance is under `maskRatio` of Mask's. Pixels whose `Exclude` alpha reaches `minAlpha` are never compared |
| `maskRatio` | number ≥ 0 | `0.9` | `maskMode` 2's share |

What it attaches, floats all. A count is two floats, `high × 2^24 + low`, each
exact (high is 0 below 16 777 216):

| Id | Values |
|---|---|
| `source` | mean R G B A, largest R G B A, sum R G B A, the window's pixels (high, low) |
| `reference` | the same for Reference; only when it is wired |
| `hdr` | relMSE, p99 relative difference, largest relative difference, the relative squared error's sum, pixels (high, low) |
| `codes` | 8-bit p99, 8-bit largest, pixels over `threshold` (high, low), `threshold`, pixels (high, low) |
| `display` | PSNR of the sRGB-encoded colour (dB, 999 when equal), mean SSIM of the encoded luminance over a 7 × 7 box, the encoded colour's mean squared error |

The relative difference is binned in eighths of an octave from 2^-16, so its
p99 and largest are a bin's upper bound (about 9 %). The sums are there for a
host that divides in double, as `athenea compare` does. Two pictures of
different sizes are refused (`measure compares pictures of one size`), and so
is a window with nothing in it (`measure: an empty window`).

### 7.2 Vdb2Splat — `rt.sparrow.aofx.vdb2splat`

A sparse volume's extinction fitted by gaussians: what `athenea vdb2splat`
runs (§2.8.3). Its one clip, `Grid`, is not a picture of colour but the
grid's leaves laid out by the host, 513 entries a leaf: the leaf's origin in
index space, then its 512 voxels in NanoVDB's order (x slowest, z fastest),
each (density, temperature, Cd as rgba8 in a float's bits, active 0 or 1).
Its rows must not be padded, and neither must the output's. The output holds
four entries a gaussian in the grid's index space shifted by half a voxel
(a voxel's value at ijk + 0.5; OpenVDB's and the path tracer's stand at ijk)
-- (centre, σ), (A00, A10,
A11, A20), (A21, A22, temperature, Cd rgba8), (the half extents of its box at
3.5 deviations, 1) -- where A is the lower Cholesky factor of the precision,
G(x) = exp(−|Aᵀ(x − μ)|² / 2); its size is the budget's room, a quarter of its
entries.

| Parameter | Value | Default | Notes |
|---|---|---|---|
| `leaves` | integer | `0` | how many leaves `Grid` holds; the host sets it, and 0 is refused |
| `target` | integer | `20000` | the budget, bounded by the output's room |
| `emIterations`, `iterations`, `attributeIterations`, `maxBlock`, `emissionWeight`, `initFraction`, `densifyEvery`, `densifyRounds`, `learningRate` | | as §2.8.3 | the options of the same names |
| `minStd` | number, voxels | `0.5` | the smallest deviation a gaussian may take; below about half a voxel a gaussian sampled at the voxel centres no longer holds the mass its integral says, which the EM steps assume |
| `pruneMass` | number | `1e-6` | a gaussian whose mass is under this share of the total goes |
| `hasTemperature`, `hasColour` | boolean | `0` | whether `Grid` carries them (the host sets them) |
| `binned` | boolean | `1` | `--no-bins`'s opposite |
| `binSlack` | number ≥ 0, voxels | `0` | `--bin-slack` |
| `checkerboard` | boolean | `0` | `--checkerboard` |
| `profile` | boolean | `0` | `--profile`: each kernel waited for, its time attached as `profile:<kernel>` (ms) |
| `splitShare` | 0 to 1 | `0.5` | `--split-share` |
| `keepSlots` | boolean | `0` | every slot written in its place, the dead ones zero, so that a sequence's next frame starts from them; `gaussians` then says the capacity as written and the living ninth |
| `dt` | number | `1` | with the `Previous` and `Velocity` clips (optional): frames the flow carries the gaussians over. `Previous` is the frame before's output (`keepSlots`); `Velocity` the flow at the leaves' voxels laid out as `Grid` is, (u, active) in voxels a frame |

It attaches `gaussians`: written, the budget, leaves, the fit's relative L2
error over the active voxels, the gaussians the first cut held, the
iterations, the coarsest block's level (2^level voxels a side), and the
fewest gaussians the coarsest blocks allow. And `syncs`: the readbacks the
processor waited on, the kernels' loading in ms, and how many times the
leaves' lists were built.

## 8. Reference

### 8.1 Environment variables

Those that change how a run behaves are in §1.2. The rest are for looking
inside a run, and belong to whoever is working on the engine rather than
running it; they are listed in [development.md §3](development.md#3-working-in-the-tree).

### 8.2 Formats

[`docs/formats.md`](formats.md) specifies athenea's own formats byte by byte,
for an independent reader: `.athc`, `.athz`, `.athv` and `.aths`.

**Clouds read.** `.ply` (3DGS), `.splat`, `.spz` (Niantic, needs zstd), `.sog`
or a bare `meta.json` (PlayCanvas, needs libwebp), `.asg` (anchored surfel
gaussians, 3Dspace's bitstream v1, §2.4), `.athc` (this engine's chunked
container), `.athz` (the same, coded in pages a GPU decodes), and USD's `ParticleField3DGaussianSplat` with the `athenea:splat:*`
primvars (§4.3). §8.2.1 says what kinds of gaussian they hold.


**`.athz`.** `ATHZ`, version 4 (versions 1 to 3 are read). Layer G carries the curvature where the cloud does; layer T is lossless or CPCA (`--athz-transfer`); layer K the rig of a skinned cloud and its joints a frame. A 64-byte header with its own CRC-32, skippable
extensions, the asset table at 4096 (each byte plane's coding and the rANS
tables' frequencies), a 64-byte entry a page (elements, band, level, parent
page, f16 box, error, each layer's offset and bytes, CRC-32), then sections
G, A and T in band order, coarsest first: the first bands of every section are
a fixed cut by themselves. Each word is coded after a transform the writer
chose for it (a difference from the previous element or from the parent group,
by words or by halves, an exclusive or, or against the coefficient before it;
`docs/decisions.md`); bit 4 says some word is coded against its parent. Every
page's CRC is checked before it reaches the device; a flag bit this reader does
not know is refused.

An `.spz` (versions 2 to 4) is the engine's input contract for splats:
- **Axes.** The file's coordinate-system extension says what its data is
  stored in; without one it is right-up-back, the format's default. Right-up-back
  and right-down-front are read; any other system is refused.
- **Antialiasing.** The header's `antialiased` flag decides whether the cloud
  is drawn with the Mip-Splatting filter's compensation, whatever the frame's
  default; formats that do not say take the default (on). `--no-antialias`
  turns it off for every cloud.
- **Memory.** The six quantised streams stay packed until the device turns
  them into records (65 bytes a splat at degree 3, against 236 as
  floats).

**Points read.** `.ply`, `.xyz`, `.txt`, `.pts`, `.csv`, and COLMAP's
`points3D.txt` and `points3D.bin`.

**Other inputs.** `.vdb` volume fields through OpenVDB; IESNA LM-63
photometric profiles; and material textures through OpenUSD's image plugins,
so whatever that build reads.

**Clouds written.** `athenea flatten` writes 3DGS `.ply`, `.spz` (versions 3
and 4; 4 needs zstd; each carries the coordinate-system extension saying
right-up-back), glTF `.glb` with `KHR_gaussian_splatting`, and USD
(§2.8.1). It reads back what it wrote, `.glb` included, to measure it. `athenea vdb2splat` writes USD (§2.8.3). `athenea vdb2splat` writes USD (§2.8.3).

**Volumes written.** `athenea vdb2splat --back` and `--make-fixture` write
`.vdb` float grids, fog volumes, through OpenVDB.

**Pages written.** `athenea flatten --range` writes a directory of SPZ pages
and its `stream.txt` (§3.7), which `athenea stream` reads.

**Video written.** `athenea video-encode` writes a `.athv`, version 2: a
128-byte header (codec, bits, rest coefficients, chunk size, mosaic columns,
the most splats a picture holds, whether the position high parts are planes,
the source's antialiasing, whether colour is in chroma, whether it is
relightable (flag bit 6: the colour is the albedo and an occlusion plane
follows it), the rendition id, the
rate and the rate as a fraction, the source frames, the quality, the position
block and high bits; flag bit 8 a medium, its density scale an f32 at offset
88, `--volume`) and a record a picture, each whole
in itself. A record starts with a fixed prefix -- magic `ATVF`, record type
(u16, 0), rendition (u16), presentation frame (u32), PTP time (u64 ns at
offset 12), the record's bytes, version and flags (bit 0 a key picture) -- so
a relay routes on its first 28 bytes; then its index, the source frame and
which of its slices it is, where its splats start in the frame, its splats,
time code and timecode label, the ranges (two floats an attribute), the
side data deflated (zlib: each chunk's blocks' boxes, then its position high
parts), the HEVC parameter sets on a key picture
and the access unit as length-prefixed NAL units. Little endian; version 1
files are still read. `docs/formats.md` §5 is its specification.

**Video sent as a stream.** `scripts/examples/athv_stream.py` (Python
standard library) reads one `.athv` per rendition -- the same frames at
other sizes and qualities, each encoded with its own `--rendition` -- and
writes their records to standard output at the files' rate, looping, for a
transport to carry (a WebSocket server that forwards stdout, or
`srt-live-transmit file://con "srt://HOST:9000?mode=caller&latency=120"`).
Each message is a u32 little-endian length and that many bytes: a manifest
(magic `ATVM`, record type 1, rendition 0xFFFF, the same fixed prefix, then a
u32 length and JSON: the rate as a fraction, the loop's frames and, per
rendition, its id, gaussians, SH degree, quality, pictures a frame and their
size, mean Mbit/s, codec string and hvcC), first and then once a second; and
every record, byte for byte as the file holds it but for the presentation
frame (offset 8: counts on across loops, the same for the same instant in
every rendition) and the PTP time (offset 12: `CLOCK_REALTIME` in ns when
sent); and, with `--anc` or `--env`, ancillary data (magic `ATVA`, record
type 2, rendition 0xFFFF, the manifest's layout: JSON such as the
environment the frames were drawn under) right after each manifest. Frame k
of every rendition goes before frame k + 1, at start + k / rate
on the monotonic clock, so the rate does not drift.

| Option | Value | Default | Notes |
|---|---|---|---|
| `athv` | paths, required | — | one a rendition; the same frames at the same rate, distinct rendition ids |
| `--rate` | frames a second | the files' | |
| `--loops` | count | `0`: forever | |
| `--manifest-every` | frames | the rate (a second) | |
| `--anc` | JSON path | none | ancillary data (record type 2, magic `ATVA`, the manifest's layout): sent right after every manifest and again when the file changes |
| `--env` | URL | none | an environment block naming that URL: the sparrow's dome, its latlong turned into the cloud's space (`toWorld`) |
| `--spin-ms` | ms | `12` | how long before a frame's time it stops sleeping and spins: a sleeping process wakes up to ~10 ms late (3 ms left 7 ms of jitter, 12 ms 0.5 ms) |
| `--stats` | flag | off | a line a second on stderr: frames a second, Mbit/s, how late the latest frame went out |

`scripts/examples/athv_read.py` is the other end: it reads the messages from
standard input for `--seconds` (default 10) and prints frames a second,
Mbit/s in all and per rendition, the gaps between frames as they arrive and as
the sender stamped them (median and the largest departure from the rate) and
the frames missing; a message with another magic is counted and the stream
resynchronised on the next `ATVF`. With `--info FILE` it describes a `.athv`
(version 2) instead: the header and the mosaic it implies, the records'
sizes, the first record, the SPS's profile, tier and level, and the WebCodecs
codec string and `hvcC` record built from that record's VPS, SPS and PPS
(`--hvcc OUT` writes it).

**A neural appearance, `.athn`.** What `athenea neural-fit --save` writes and
`athenea render --neural` reads: a cloud's colours as a latent a gaussian and
one network, beside the cloud's own file and of it gaussian for gaussian, in
its order (it names no cloud; the count is checked). Little endian: `ATHN`, six
uint32 -- version (1), gaussians, numbers a gaussian (11), words a gaussian (6),
weights (1008, or 2016 for two networks), flags (bit 0: lit; bit 1: split, two
networks' weights, the first never told the view) -- then the latents as
halves, two a uint32 and so 24 bytes a gaussian, then the weights as float32.

**A neural scene, `.aths`.** A directory: what `athenea neural-scene` writes
and reads (§2.3.4); `docs/formats.md` §6 specifies it byte by byte. It is a scene of gaussians kept in pieces, with the time
each gaussian came, went and was refined, so that one directory answers three
questions: what the scene is now, what it was at any earlier time, and what
of it to draw from a given eye. Every path in it is relative to the
directory, so a scene moves as a directory does. Nothing in it is replaced: a
look adds files and stamps, and nothing is taken off the disk.

```
<name>.aths/
  scene.json               the manifest: pieces, cameras, snapshots, frames
  pieces/<id>.athg         a piece's gaussians, as a render left them (neural-scene shoot)
  pieces/<id>.gone         a stamp a gaussian: the look that found it gone
  pieces/<id>.refined      a stamp a gaussian: the look that laid finer gaussians over it
  pieces/<id>.prims        an id a gaussian: the prim it was made from (neural-scene shoot)
  pieces/<id>.usda|.ply|…  a piece's gaussians converted or brought in (add, discover)
  pieces/<id>.seen         a stamp a gaussian: the look that first saw it (look)
  pieces/<id>.athn         a piece's neural appearance, once fitted (fit)
```

*A piece* is the gaussians one look left: one camera, one time, one size of
cell. A frame of `shoot` leaves the piece of its last look (cells of one
pixel) and, where it found new surface, one piece a level above it (cells of
2, 4, ... pixels: its pyramid). A piece's gaussians are never reordered, so a
stamp file and a piece's file go index by index.

*A gaussian of a render* (`.athg`) is a record of float32. The file is sixteen
bytes -- `ATHG`, a version (1), how many gaussians and how many floats each,
uint32 little endian -- and then the records:

| Floats | What |
|---|---|
| 0–2 | position, in the scene's space and unit |
| 3 | opacity, as a logit |
| 4–6 | the three scales, as logarithms: a disc in the surface, as wide as its pixel was at its distance, a tenth as thick |
| 7–10 | rotation, a quaternion w x y z |
| 11–13 | colour: the first harmonic as a capture keeps it (display-encoded, about a half, over Y00); there are no higher harmonics |
| 14–16 | the surface's shading normal, in the world |
| 17, 18, 19 | the metal's share, the roughness, how much goes through |
| 20 | the material's row in the frame that made it, plus one; 0 for what was seen through glass |
| 21 | the index of refraction |
| 22 | 1 for a sheet with no inside (or nothing that bends), 0 for a solid |
| 23–25 | what the surface lets through one crossing, r g b |
| 26 | the width of the coarser gaussians it was laid over, 0 where over nothing: its parent's |
| 27–29 | their colour, as a base colour is kept |

A record is 30 floats; scenes shot before the last fields were added have 26
or 27, and are read as they are.

*A stamp file* (`.gone`, `.refined`, `.seen`) is a uint32 a gaussian, little
endian and nothing else: a snapshot's place in `snapshots`, counted from one,
or 0. Three things are stamped, and they are different things:

| Stamp | Where | What it says |
|---|---|---|
| found | the piece's `origin.snapshot` | the look that made the piece: all its gaussians came then |
| gone | `.gone`, a gaussian | the world changed: a later look saw through where it stood, or found nothing, or another colour |
| refined | `.refined`, a gaussian | a nearer look or a longer lens laid narrower gaussians over it. It is not gone: it is their parent, and from far it is still the one to draw |

*An id file* (`.prims`) is laid out as a stamp file is, a uint32 a gaussian,
and holds something else: the Cryptomatte id of the prim the gaussian was made
from -- the hash of the prim's path, the id `athenea stage` writes in its
`CryptoObject` layers -- or 0 where the frame named none (what was seen through
a pane of glass). `prims` in the manifest says which path each id is. A
gaussian takes the id of the pixel at the middle of its cell.

*How it is read.* With S a snapshot (the last one, for the scene as it is now;
`--at` a time or `--snapshot` for as it stood):

| Asked | The gaussians drawn |
|---|---|
| the scene at S (`render`, and what a new look of `shoot` holds) | of the pieces found by S, those neither gone nor refined by S: the finest there was |
| the scene at S for an eye, by a threshold in pixels (`render --lod`, `--budget`) | of the pieces found by S, those not gone by S whose parent's width (float 26) is over the threshold on the screen, or that have none, and whose own width is under it, or that nothing had refined by S |
| a frame as it was rendered (`render --frame N`) | the scene at the frame's last snapshot, through the frame's camera at its size |

A gaussian's width is its level of detail: no tree is stored and none is
walked, and each gaussian is chosen from its own record and its two stamps.

| Key of `scene.json` | Value |
|---|---|
| `format`, `version` | `"athenea-neural-scene"`, `2`; version 1 is read as it is (2 added `origin.snapshot`, `origin.footprint`, a snapshot's `samples`, `footprint`, `taken`, and `frames`), and a reader refuses any other |
| `name`, `upAxis`, `metersPerUnit` | the scene's name; `"Y"` or `"Z"`; metres a unit |
| `antialiased` | `false`: the scene is drawn without the Mip-Splatting 2D filter's compensation (absent: with it) |
| `spread` | the standard deviation its discs were made with, in pixels of the eye that found each (`shoot --spread` when the scene was begun). Drawn without the compensation, a disc pays it only where it projects narrower (absent: it never pays) |
| `baseColour` | `true`: every gaussian of what is opaque keeps its surface's base colour apart from the light it was found under, in the record's tint (which for glass is what one crossing lets through, and for a metal what it reflects head on). What `render --lamps` multiplies a lamp's light by (absent: the scene was shot before it did, and has none) |
| `lightGroups` | the names of the groups of lights the scene keeps a layer of (`shoot --light-group`). A group's layer is a file beside each piece, `<cloud>.g.<name>.1`, laid out as an `.athg` of four floats a record: which gaussian of the piece, and the light it sends under that group alone (linear rgb). Absent: none |
| `prims` | what the ids its gaussians keep are called, as a Cryptomatte manifest is written: the path of each prim a frame of `shoot` drew, to the eight hex digits of its id. What `render --matte` reads a path by (absent: the scene was shot before it kept any, and has no matte to give) |
| `source` | `stage`: what the pieces were made from; `licence`: what it asks of whoever uses it |
| `bounds` | `min`, `max`: the box round every piece's, written and not read |
| `pieces[]` | `id`; `prim` (where it came from); `cloud` (its file); `gaussians`; `bounds` (what a view is culled by); `transform` (object to world, sixteen numbers row major); `revision`, `movedAt`, `paintedAt`; `static`; `origin`; and, once fitted, `appearance` |
| `pieces[].origin` | `kind`: `"converted"` (from geometry, whole), `"discovered"` (what a camera saw) or `"generated"` (filled in by another system); `camera` and `time`: what found it and when; `snapshot`: the snapshot it came in at, counted from one (absent: it was there before any look); `footprint`: the side in pixels of the cell each of its gaussians was made of (a render's) |
| `pieces[].gone`, `removed` | its `.gone` and how many gaussians it stamps; absent until one is. Taking gaussians out raises the piece's `revision` and `movedAt` |
| `pieces[].refined`, `refinedCount` | its `.refined` and how many gaussians it stamps; absent until one is |
| `pieces[].prims` | its `.prims`; absent where the piece keeps no ids |
| `pieces[].lights` | the snapshots at which a frame said the light of the piece's gaussians anew (`shoot --relight`), in order. Each is a file beside the piece, `<cloud>.l<snapshot>`, laid out as an `.athg` of four floats a record: which gaussian of the piece, and its colour as a record keeps one. Absent until a frame does |
| `pieces[].seen`, `discovered` | its `.seen` and how many gaussians the looks have found; absent until a look is taken |
| `pieces[].appearance` | `file` (its `.athn`); `lit`; `split`; `fit`: `steps`, `against` (`"harmonics"`), `relMSE`, `p99`, `max` as the device measured them from the held-out cameras |
| `lights[]` | `name`, `kind` (`"distant"` or `"dome"`), `towards`, `radiance`: what the pieces were made under; recorded, and read by nothing yet |
| `cameras[]` | `name`, `eye`, `target`, `up`, `focal` (mm, over a 24.576 mm aperture) |
| `snapshots[]` | one look: `time` (the stage's), `camera`, `pieces` (those it added); and, of a render's, `samples` (the paths a pixel it had), `footprint` (the side of its cells) and `taken` (when, by the clock, ISO 8601). A stamp is a snapshot's place here, counted from one |
| `frames[]` | one rendered frame: `time`, `camera`, `width`, `height`, `samples`, `firstSnapshot` and `lastSnapshot` (its looks), `seconds`, `taken` |

`revision` goes up each time a piece's gaussians, stamps or appearance are
written, and `static` says its gaussians do not move from frame to frame: what
a renderer keeps of a piece it keeps while the revision stands. `movedAt` and
`paintedAt` are the revisions at which it last moved and at which what it is
made of last changed: a fit raises `paintedAt` alone, new gaussians or stamps
raise both. A manifest without these keys reads as converted, moved and
painted at its revision, and with no snapshots.

*What it is handed on as.* The directory is how a scene is kept; two commands
write what other programs read, and both lose the stamps and the material:

| Command | Files | What they hold |
|---|---|---|
| `neural-scene bake` | a `.athc` | the finest gaussians standing at a snapshot, as one cloud, with the engine's merged levels of detail built over it: for `athenea render --lod`, a stage, a stream |
| `neural-scene export` | `<stem>_NNN.spz` and `<stem>.json` | the same gaussians as SPZ (version 3, no harmonics above the first) in parts under a size, for a viewer on the web. The JSON is the index: `name`, `upAxis`, `metersPerUnit`, `spread` and, where the scene has frames, `frameSize` (the pixels of the frames it was found from: a viewer drawing on more pixels widens its filter by as much), `growing` (more parts may come), `gaussians`, `min`, `max`, `parts[]` (`file`, `gaussians`, and of a frame's part `frame`, `time`, `camera`, `seconds`; and where the part holds solid glass, `glass`: `file`, `gaussians`, `ior`, `tint`; and where it holds polished metal, `mirror`: `file`, `gaussians`; and with `--history`, `history[]`: the same of what stood only for a while, each with `until`), `levels[]` (with `--levels`: `budget`, `width` in the scene's units, `gaussians`, and `parts[]` as above) and `cameras[]`. Positions are the scene's own: a viewer turns and scales them. A part's solid glass is in a file of its own, `<stem>_NNN_glass.spz`, and its polished metal (metallic from 0.5, roughness to 0.12) in `<stem>_NNN_mirror.spz`: the same gaussians with the picture a look saw in them. A viewer that knows how shades them by the eye (the example page does: glass from `ior` and `tint`, a mirror as a mirror), and one that does not draws them as they are. `shoot --grow` writes the same, without the ids below. Where the scene names its prims (and not with `--no-prims`), the index carries `prims[]` -- `path` and `id`, the prim's Cryptomatte id in eight hex digits, in ascending order of id -- and every entry that names a file names its ids beside it (`ids` in a part, in its `glass`, in its `mirror`, and the same in a level's parts and in a `history[]` entry): `<the file's stem>.ids`, gzip around sixteen bits a gaussian, little endian, in the file's own order -- a history's in its spans' -- each the prim's place in `prims[]` counted from one, 0 for a gaussian no prim names (what a pane shows behind it). A viewer shows an object by them (the example page: `?object=<prim path>&object.view=matte|isolate|highlight`, the prims at or under the path as `render --matte` reads one); one that does not know them plays the scene as before, and the page plays an index without them and shows no objects. The index also says how the scene is drawn (`antialiased` and `spread`, as the manifest's): a viewer that draws with the Mip-Splatting compensation by default -- Spark's `blurAmount` -- draws a scene that says `false` spread and not thinned (`preBlurAmount`), or its surfaces show through. |

**The frame ring** (`render_subscribe`'s `ring`; `modules/bridge/include/athenea/bridge/Frames.h`
is its specification), little endian, 8-byte words read and written whole:

| Bytes | What |
|---|---|
| 0 | `ATFR` magic, u32 version (1), backend, slots, width, height, AOVs, fence sync (u32 each) |
| 32 | slot bytes, data bytes (u64) |
| 48 | `published`: the newest frame recorded (u64, the engine) |
| 56 | `completed`: the newest frame seen written (u64, the engine) |
| 64 | `released`: the newest frame the reader is done with (u64, the reader; poll mode) |
| 72 | where a frame's state lies in its slot (u64): four u32 the device writes with the AOVs -- visible, pairs, the pairs the rasteriser's buffers held, 1 written; a frame with more pairs than were held was drawn short |
| 80 | 8 AOVs of 56 bytes: name (32), format, bytes a pixel (u32), offset in a slot, bytes (u64) |
| 528 | 64 records of 256 bytes, frame F at F mod 64: frame, slot, instant, epoch, epoch's time, recorded at, camera samples (0 none, 1 held, 2 interpolated), pad (u64); camera to world (16 doubles); focal, horizontal and vertical aperture, aperture offsets, near, far, time code (doubles) |

A record's frame word is written last and is read before and after the rest:
a record whose two reads disagree is being replaced.

**Device pages** (`stream_open`'s `devicePages`): a 64-byte header page --
`ATCP`, version, floats a record, degree (u32), records, `consumed`, pages
placed (u64) -- then the records from the next page.

**Images written.** OpenEXR, linear premultiplied, bottom row first inside the
engine and written top row first as the format wants. A frame is half by
default with a `Z` channel; a render product's channels follow its vars, and a
Cryptomatte layer is always float. PNG is written as the MCP preview and by
`athenea neural-scene render -o x.png`.

### 8.2.1 Kinds of gaussians

Every cloud is the same record on the device -- a position, three sizes, a
rotation, an opacity and its harmonics (`GpuSplats`) -- and every renderer
takes it. What makes one kind differ from another is a flag or a primvar on
the prim (§4.3), and each is independent of the others: a skinned TX cloud of
surfels in levels of detail is one cloud.

**By shape: what a gaussian covers.**

| Kind | What it is | Made by | Marked by | Drawn |
|---|---|---|---|---|
| 3D gaussian (3DGS) | an ellipsoid: three sizes and a rotation | a capture; `athenea mesh2splat` (`--flatness` above 0) | the default | projected and blended by tiles (raster), or met by a ray (path tracer, transfer bake) |
| Surfel (2DGS) | a flat disc: one size exactly 0 | `mesh2splat --flatness 0`, `decimate`'s flat merges, `splat-transfer` on a capture's level set, an `.asg` | `primvars:athenea:splat:surfel` | the ray through each pixel meets its plane (2D gaussian splatting), so it does not swell edge on |
| Hard surfel | a surfel whose falloff is exp(-(\|u\|^p + \|v\|^p)/2), p from 2 (a gaussian) to 32 (nearly a box) | `decimate --hardness` | `primvars:athenea:splat:hardness` | as a surfel; a reader that knows no p draws the gaussian its moments give |
| Volumetric gaussian | a lump of density in a medium, not a surface | `athenea vdb2splat` (§2.8.3), the Vdb2Splat effect | `primvars:athenea:splat:volume` | as a participating medium: absorbed and scattered along a ray, shadowed through the cloud shadow map |

**By light: what its colour means.**

| Kind | What it holds | Marked by | Under a new light |
|---|---|---|---|
| Radiance | the light it was captured or baked in, as spherical harmonics (degree 0 to 3); sRGB unless `primvars:athenea:splat:linear` | the default (a capture, a 3DGS file, `flatten`'s output) | shows what it holds; the stage's lights do not change it |
| Relit (PBR) | a material a gaussian: base colour, metallic, roughness, transmission and IOR, a normal, coat, sheen and specular (§4.3) | `primvars:athenea:splat:relight` | shaded each frame by the stage's lights and dome, as a mesh with that material |
| TX (transfer) | how the asset answers light, path traced once: `transferDirect`, `transferIndirect`, `transferReflected`, `transferZonal`, with `shadowBits` for which ways out are open, `curvature` and `thinWalled` for glass | `mesh2splat --transfer`, `splat-transfer` | relit in real time by any sky, with the shadows and interreflections the bake traced; the product's mode |
| Emissive | light it gives off, a colour a gaussian; lamp groups as layers (`lightLayer:<group>`) | `primvars:athenea:splat:emission`; `athenea lights merge` | adds its own light, scaled by its group |
| Shadow catcher | a patch on the ground holding the shadow (or the lamps' light) an object throws | `mesh2splat --shadow-catcher` / `--light-catcher`; `primvars:athenea:splat:catcher`, `lightCatcher` | darkens (or lights) what is under it, with no ground mesh |

**By motion.**

| Kind | What moves | Marked by |
|---|---|---|
| Still | nothing | -- |
| Skinned | the gaussians ride a skeleton; what each part occludes is baked by part | `skel:skeleton`, `primvars:athenea:splat:jointIndices` / `jointWeights`; `athenea visibility` (§2.9) |
| Time-sampled | the prim's points and attributes, frame by frame, as USD authors them | time samples on the prim |
| Sequence | a frame a page: SPZ pages streamed (`athenea stream`), or frames as HEVC video (`.athv`, §2.7.2) | a `stream.txt`, an `.athv` |

**By size: how much of it is on the device.**

| Kind | What it is | Marked by |
|---|---|---|
| Whole | every gaussian uploaded | -- |
| Levels of detail | merged levels over a Morton order, cut each frame by the pixels a cell spans; chunks stream in and out (§3.3) | a `.athc`; `primvars:athenea:splat:lodTree`, `lodParent` from `decimate` |

### 8.3 What each command writes

| Command | Writes |
|---|---|
| `athenea info` | a report on standard output |
| `athenea render` | one EXR: half RGBA and `Z` |
| `athenea bench` | nothing; timings on standard output |
| `athenea lift` | the EXR of `-o`: the `--eye` frame keyed by the matte, and its depth |
| `athenea neural-fit` | measures on standard output; with `--save`, a `.athn`; with `-o`, EXR frames |
| `athenea neural-scene` | a `.aths` directory: `scene.json`, the pieces' clouds copied in, a `.athn` a fitted piece, a `.athg` a look of `shoot`'s; `render -o`, EXR frames or PNG pictures |
| `athenea convert` | a USD stage, a `.athc`, a `.athz` or an `.spz` |
| `athenea athz-census` | tables on standard output; the measured files and a CSV a plane in `--dir` |
| `athenea athz-prefix` | a `.athz` |
| `athenea athz-compare` | a table on standard output |
| `athenea athz-skin-check` | a line a frame on standard output; with `--dir`, EXRs |
| `athenea stage` | one EXR; or, with `--render-settings`, one per product |
| `athenea view` | nothing, or one EXR with `--snapshot` |
| `athenea live` | one EXR a frame, numbered, each with its timecode |
| `athenea stream` | nothing, or with `-o` one EXR a frame shown |
| `athenea video-encode` | a `.athv`, and with `--hevc` the video alone as Annex B |
| `athenea video-decode` | nothing; timings on standard output; with `-o`, a USD stage |
| `athenea mesh2splat` | a USD stage holding the cloud |
| `athenea vdb2splat` | a USD stage holding the gaussians; with `--back`, a `.vdb`; with `--make-fixture`, a `.vdb` and nothing else |
| `athenea flatten` | `.ply`, `.spz`, `.glb` and USD files of the flattened clouds, `<out>.flatten.json`, the composed stage beside them, and with `--validate` what `mesh2splat --validate` writes, a directory a format |
| `athenea lightmap` | `lightmap_<atlas>.exr` (half, linear, bottom row first) and `lightmapped.usda`, which sublayers the source; its materials are under the one root prim every baked mesh shares (`/<root>/AtheneaLightmaps`), so referencing that prim keeps them |
| `athenea visibility` | the cloud's file, edited in place or copied |
| `athenea splat-transfer` | the stage flattened into `--output`, the transfer on `--prim` |
| `athenea aofx run` | one EXR |
| `athenea migrate` | a copy of the stage, package or cloud; with `--recursive`, of what it names too |

### 8.4 The scripts

`scripts/` holds what builds the dependencies and what reproduces the assets
the README shows.

| Script | What it does |
|---|---|
| `build-usd.sh [version\|dev]` | builds OpenUSD with MaterialX and OpenVDB into its prefix, without Python |
| `build-oidn.sh [version]` | builds Open Image Denoise, GPU devices only |
| `build-ocio.sh [version]` | builds OpenColorIO with its dependencies linked statically |
| `build-dawn.sh` | puts Dawn 138.0.7204.168, prebuilt, in `~/tools/dawn-<version>` (`ATHENEA_DAWN_ROOT` overrides), checked against its SHA-256 |
| `wgsl-report.py [--markdown] [--only E,...] [--out DIR]` | compiles the splat raster's kernels and the Measure effect to WGSL with `slangc`, and prints per kernel its storage buffers, workgroup bytes and what fails; with Naga (`cargo install naga-cli`) and Dawn present, their verdicts too. CPU only. The WGSL goes to `--out` (default `$TMPDIR/wgsl`) |
| `wgsl-tint.cpp` | Tint, through Dawn's null backend, on a WGSL file: the module, then its pipeline under the web's default limits. Built by `wgsl-report.py` |
| `web-kernels.py --out DIR [--no-tint]` | the web viewer (3.6): its modules' kernels as WGSL, `manifest.json`, and `web/` beside them; fails on a kernel that does not compile, that Naga or Tint refuses, or that is over 8 storage buffers or 16384 workgroup bytes. CPU only |
| `fetch-fox.sh [dir]` | the Khronos Fox, through Blender, for a skinned conversion |
| `sketchfab-to-usd.sh <zip> [name]` | a Sketchfab archive into a USD asset |
| `readme-images.sh [outdir]` | the images in the README, from the sparrow asset |
| `remote-test.sh user@host [preset]` | builds and runs the suite on another machine and brings the log back |
| `package-blender-addon.sh [build] [out]` | the Blender extension for macOS or Linux as a directory and a zip, with zstd and libwebp carried (and CUDA's runtime on Linux) and every third party's licence files (4.1.1) |
| `package-blender-addon.ps1 [build] [out]` | the same for Windows, with the DLLs hdAthenea loads, DXC and CUDA's runtime (4.1.1) |
| `scripts/film/` | the sparrow film: its frames, its camera and its shadow (`SPARROW` the stages' folder, `ATHENEA` the binary) |
| `bmw-to-usd.py`, `sparrow-*.py` | authoring helpers for those assets |

A script's own header says what it needs and where it puts things.

## 9. When something fails

| What is printed | What it means | What to do |
|---|---|---|
| `no GPU device` (tests skip) | no device could be opened | check `athenea info`; on Linux set `ATHENEA_BACKEND` |
| `<prim> carries lucabRTrender's names (lrt:…), which athenea does not read` | a cloud written before the rename: its rig, relight and visibility field are under `primvars:lrt:*`, so it draws still and unlit | `athenea migrate <file> -o <copy>` (`--recursive` for the layers it names), §2.12 |
| `colour: no colour space '<name>' in <config>; read as the file says` | a texture names a colour space neither the config nor the studio config knows | correct the name (`athenea info` says whether OpenColorIO is built in); the texture is read as if no colour space were given |
| `no Measure bundle on the AOFX search path` | `athenea compare` found no `rt.sparrow.aofx.measure` | build the `athenea_aofx_measure` target, or give its directory with `--path` |
| `measure: an empty window` | `athenea compare --window` (or the effect's `window`) holds no pixel | give X0 < X1 and Y0 < Y1 inside the image |
| `--fibres needs widths per point or one` | a linear BasisCurves read by `mesh2splat --fibres` has no `widths`, or a number of them that is neither one nor one a point | author `widths` per point (vertex interpolation) or one constant |
| a shader compile error naming a path | the shaders on disk do not match the binary | rebuild, or point `ATHENEA_SHADER_DIR` at this build's `shaders` |
| `this build reads no .spz` | zstd was missing when this binary was built | rebuild with zstd, or convert the capture elsewhere |
| `video: the stream's SPS says video range (16-235); video planes are full range` | an HEVC stream whose VUI does not set full range was given to the planes decoder | encode with `athenea video-encode` (full range, '420f'), or re-encode the stream full range |
| `SPZ data stored in coordinate system N; this reader reads right-up-back (4) and right-down-front (6)` | the file's coordinate-system extension names another system | re-export it right-up-back or right-down-front |
| `.sog` refused | libwebp was missing | install it and rebuild |
| `a .athc is drawn through its levels of detail: give --lod` | a container was given to a plain render | add `--lod`, and use `--technique raster` |
| `mesh visibility by rays: the device has no ray tracing` | `--visibility rays` on a device without it | use `automatic`, which picks what the device has |
| a host does not offer the renderer | the plugin was not found | set `PXR_PLUGINPATH_NAME` to `<build>/plugin/usd` |
| `render product '<path>' has no resolution` / `no vars` | the settings prim is incomplete | give the product a resolution and ordered vars |
| a converted cloud is coarser than asked, and `warning: the meshes want N splats` | `--max-splats` was below what the meshes wanted, and every mesh was coarsened alike to share it | raise `--max-splats`, or lower `--resolution` to choose the coarseness yourself |
| `warning: the budget is exhausted` or `the budget ran out before N mesh(es)` | `--max-splats` was smaller than what the meshes wanted | raise `--max-splats`, lower `--resolution`, or with `--density per-mesh` raise `--cell-min` |
| `warning: N cells lay past --max-cells` | a triangle wanted more cells than one triangle may walk; the rest of it is bare | raise `--max-cells`, or lower `--resolution` |
| a converted cloud is black | the bake found no light | give the stage lights, or `--default-lights`, or `--no-bake` |
| a cloud's reflections look flatter than the mesh's | it carries no shading normal (`primvars:athenea:splat:normal`): converted before conversions wrote one | convert it again; `--normal-map-turns` also turns the discs themselves |
| `cells of relief wanted more than N gaussians`, and the relief shows gaps on its steepest slopes | the relief stretched those cells past the split allowed | raise `--displace-refine`; a pole of the texture coordinates stretches without bound and keeps a few whatever the value |
| a cloud's reflections look softer than the mesh's | the conversion's cell is the blur kernel: a cloud reads as the mesh at `r + 9c/R`, where `c` is the cell and `R` the radius of curvature | convert at a finer `--resolution`: a mirror at roughness `r` wants a cell under `r/9` of that radius. It costs the file, not the frame -- fifteen times the gaussians was 36 % more time a frame and sixteen times the disk |
| a glass ball shows the room but does not bend it | the cloud has no index | `athenea mesh2splat` writes the glass material's IOR; for a cloud from elsewhere author `primvars:athenea:splat:ior` (1.5 is glass). A cloud keeps one index: with two glasses of different IOR the first is kept and the conversion says so; a cloud that carries the layers bends each gaussian by its own specular index instead |
| `<file>: not a readable .athc (unknown flag bits N; this reads bits 0 (normals), 1 (linear), 2 (emission), 4 (material) and 5 (transfer))` | the `.athc` was written by a newer engine, with something in its blocks this build does not know where to find | read it with that engine, or update this one |
| `<file>: page N is corrupt (its CRC-32 does not match)` | the `.athz` page's bytes are not what was written | fetch the file again; a cut file reads as far as its pages are whole only through a prefix written by the engine |
| `<file>: not a readable .athz (section N past the end: a file cut short)` | the file was truncated | fetch it again |
| `a prefix of bands that stops inside the merged levels ... is a fixed cut` | a `.athz` prefix holding only some merged levels was given where a cloud with levels is needed | convert it to `.spz` (the finest whole band) or use a longer prefix |
| a cloud renders blunt and then sharpens | chunks are still arriving | raise `--stream-budget`, or wait; a still settles first |
| `OutOfMemory: ... does not fit in the GPU's memory budget`, exit code 3 | the frame needed more than the device's budget, even after the engine gave back what it could and stepped down | close what else holds the GPU, render smaller, give a streamed asset a smaller budget; `ATHENEA_GPU_BUDGET` raises or lowers the budget |
| `OutOfMemory: ... does not fit in the memory the system has free` | on Apple silicon, the machine's free memory less its 1.5 GiB reserve would not hold the allocation: other processes hold the rest | close what else runs, or run smaller; the reserve is not configurable |
| `the GPU ran out of memory running ...` | a command buffer failed on the device itself (Metal's `Insufficient Memory`), with the budget not yet reached -- other jobs hold the rest | the same; lowering `ATHENEA_GPU_BUDGET` keeps this run below what they leave |
| `the GPU could not record <kernel> (...)` | a dispatch was left out of its command buffer: slang-rhi could not make its binding data, which on CUDA is the card's memory or the pinned host memory run out (the `rhi:` lines before it name the allocation that failed) | the same; the frame is not written rather than written without that kernel's work |
| `trying again with ...; levels of detail N coarser than asked` | the device ran short and the engine stepped down; the frames go on | nothing, or the same as above to get the detail back (a new run starts as asked) |
| `splat shadows skipped: the proxies of N gaussians need ~M MiB` | splat shadows were asked for a cloud whose proxies would take more than half of what the budget has left (about 1.7 KB a gaussian) | a smaller cloud or its levels of detail; asking again (switching `athenea:splatShadows` off and on) tries again |
| the Storm oracle tests fail | `HDX_MSAA_SAMPLE_COUNT` is not 1 | ctest sets it; set it by hand if running the binary directly |

## 10. Glossary

| Term | Español | What it means here |
|---|---|---|
| splat, gaussian | gaussiana | one anisotropic gaussian: a position, three sizes, a rotation, an opacity and its harmonics |
| cloud | nube | a set of gaussians drawn as one prim |
| capture | captura | a cloud trained from photographs; it has no ancestry in a model |
| conversion | conversión | a cloud made from meshes by `athenea mesh2splat` |
| bake | horneado | writing into the cloud what would otherwise be computed each frame: the light, or what a part occludes |
| cut | corte | which level of detail a frame takes, decided by how many pixels a merged cell spans |
| chunk | chunk | the unit a `.athc` streams: a run of gaussians in Morton order |
| group | grupo | the gaussians a merged level replaces with one |
| part | parte | what one joint carries, and the unit a visibility bake is made in |
| matte | matte | a Cryptomatte layer: which prims covered a pixel, and by how much |
| manifest | manifest | the map from an id to the prim path it stands for |
| product, var | producto, var | a `UsdRenderProduct` and its `UsdRenderVar`: a file, and a layer in it |
| instance record | registro de instancia | what the device holds for one drawn instance of a prim |
| lobe | lobe | one term of a material: a diffuse, a specular, a conductor |
