# Desktop installation

The reference platform is **macOS on Apple Silicon** (Metal), where every measurement in the repository is taken. **Linux on x86_64 with CUDA** is the second platform; without a CUDA device, Linux opens Vulkan. **Windows x64** has its own presets and toolchain scripts: there a command that draws opens Vulkan first, and a bake opens CUDA first. This page summarises the README's *Building* section and the first section of [`docs/operations.md`](https://github.com/jesusluque/athenea/blob/main/docs/operations.md#1-getting-it-running).

## Downloads

[Release 0.7.0](https://github.com/jesusluque/athenea/releases/tag/v0.7.0) on GitHub carries archives for each system and no installer: an archive is unpacked and used from where it lies. Each holds its programs with the libraries they load; the GPU driver is the machine's own. `SHA256SUMS` checks every archive (`shasum -a 256 -c SHA256SUMS`).

| File | For | What it is |
|---|---|---|
| [`athenea-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-macos-arm64.zip) | macOS, Apple silicon (Metal) | the programs `athenea` and `athenea-mcp`, the Hydra plugin, the AOFX bundles, the shaders and the libraries they load |
| [`athenea-0.7.0-windows-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-windows-x64.zip) | Windows x64, NVIDIA GPU (Vulkan) | the same |
| [`athenea-0.7.0-linux-x86_64.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-linux-x86_64.tar.gz) | Linux x86_64, NVIDIA GPU (CUDA) | the same |
| [`athenea-ofx-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-macos-arm64.zip) | Natron, Nuke and other OpenFX hosts on macOS | `Athenea.ofx.bundle`, self-contained |
| [`athenea-ofx-0.7.0-windows-x86_64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-windows-x86_64.zip) | the same on Windows | the same |
| [`athenea-ofx-0.7.0-linux-x86_64.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-linux-x86_64.tar.gz) | the same on Linux | the same |
| [`athenea_hydra-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-macos-arm64.zip) | Blender 5.3 on macOS | the add-on `athenea_hydra` |
| [`athenea_hydra-0.7.0-windows-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-windows-x64.zip) | Blender 5.3 on Windows | the same |
| [`athenea_hydra-0.7.0-linux-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-linux-x64.zip) | Blender 5.3 on Linux | the same |
| [`athenea-0.7.0-src.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-src.tar.gz) | | the tagged source, without its submodules |
| [`SHA256SUMS`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/SHA256SUMS) | | the checksum of every archive |

**The programs.** Unpack the archive anywhere and run `bin/athenea --version`, which prints `athenea 0.7.0`. Nothing else is installed: the programs find the shaders, the AOFX bundles and the Hydra plugin relative to themselves. `bin/athenea-mcp` is the MCP server over standard input and output; an MCP client is given its path as the command. The licences are under `share/doc/athenea`.

**The OpenFX bundle.** Copy `Athenea.ofx.bundle`, whole, into a directory the host searches for OpenFX plugins, or name its directory in `OFX_PLUGIN_PATH`. The bundle starts the render server it carries; its own `README.txt` says where the Nuke menu and the Natron scripts are. See [OpenFX (Nuke, Natron)](ofx.md).

| System | Directory |
|---|---|
| macOS | `/Library/OFX/Plugins` |
| Windows | `C:\Program Files\Common Files\OFX\Plugins` |
| Linux | `/usr/OFX/Plugins` |

**The Blender add-on** is a zip a system, for Blender 5.3. *Edit > Preferences > Get Extensions > Install from Disk* installs it (or `blender --command extension install-file -r user_default -e <zip>`); then *Render Engine* offers **Athenea**. It carries hdAthenea, its shaders and the mesh2splat effects, and on Linux and Windows CUDA's runtime, so it needs only the GPU driver.

The rest of this page builds from source.

## Prerequisites

CMake ≥ 3.24, Ninja and a C++20 compiler, plus:

| Dependency | Version | Prefix | How it is built |
|---|---|---|---|
| Slang | 2026.14.1 | `~/tools/slang` | one Slang for gpe's blobs and for slang-rhi |
| OpenUSD with MaterialX 1.39.5 and OpenVDB | 26.08 | `~/tools/usd-26.08-mx` | `scripts/build-usd.sh`, once per machine |
| Open Image Denoise (GPU devices only) | 2.5.1 | `~/tools/oidn-2.5.1` | `scripts/build-oidn.sh`; without it the engine has no denoiser |
| OpenColorIO | 2.5.2 | `~/tools/ocio-2.5.2` | `scripts/build-ocio.sh` |
| libwebp, zstd | the system's, or 1.5.0 and 1.5.7 | | for `.sog` and `.spz`; where the system has neither, CMake fetches them and builds them as static libraries (`ATHENEA_FETCH_CODECS`, on by default) |

On Windows the prefixes are the ones the `windows-base` preset names, or `$env:ATHENEA_USD_ROOT`, `$env:ATHENEA_OIDN_ROOT` and `$env:ATHENEA_OCIO_ROOT`, and the scripts are their PowerShell counterparts, `scripts\build-*.ps1`.

slang-rhi, tinyexr, CLI11, nlohmann_json, Catch2 and SPZ arrive through FetchContent or `third_party/`.

## The source and its submodules

```sh
git clone --recursive https://github.com/jesusluque/athenea.git && cd athenea
```

A clone made without `--recursive` takes the submodules with `git submodule update --init --recursive`.

| Submodule | What it is |
|---|---|
| `third_party/gpe` | the GPU engine that runs the AOFX effects on the engine's own device |
| `third_party/aopenfx` | the AOFX SDK and host |
| `third_party/openfx` | Natron's OpenFX, for the OpenFX plugin |
| `third_party/genlock` | PTP and ST 2059-1 timing; a private repository |

genlock's entry in `.gitmodules` has `update = none`, so a clone skips it. `ATHENEA_WITH_GENLOCK` is on only when `third_party/genlock` is checked out; without it everything builds except the `sched` module and `athenea live` (see the development manual, *Dependencies and toolchain*). Where the repository is available, `git submodule update --init --checkout third_party/genlock` brings it back.

## Building

### macOS

```sh
scripts/build-usd.sh && scripts/build-oidn.sh && scripts/build-ocio.sh
cmake --preset macos-arm64-release          # or macos-arm64-debug
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-debug            # GPU tests skip on a machine without a device
```

The binary is `build/macos-arm64-release/bin/athenea`. The Hydra plugin and the codeless schemas are in `build/macos-arm64-release/plugin/usd`.

The device is Metal; `scripts/build-oidn.sh` builds OIDN's Metal device.

### Linux

```sh
scripts/build-usd.sh && scripts/build-oidn.sh && scripts/build-ocio.sh
cmake --preset linux-x86_64-release         # or linux-x86_64-debug
cmake --build --preset linux-x86_64-release
ctest --preset linux-x86_64-debug
```

The device is CUDA, or Vulkan without a CUDA device. One CUDA toolkit serves gpe's kernels, slang-rhi's CUDA device and OIDN, whose CUDA device wants 12.8 or later: `ATHENEA_CUDA_ROOT` names it, and without it the configure takes the newest `/usr/local/cuda-*` that has `nvcc`. The OptiX headers that ray tracing by pipeline on CUDA needs are fetched by slang-rhi.

### Windows

From PowerShell:

```powershell
scripts\build-usd.ps1
scripts\build-oidn.ps1
scripts\build-ocio.ps1
cmake --preset windows-x64-release          # or windows-x64-debug
cmake --build --preset windows-x64-release
```

The scripts enter the MSVC x64 environment of the newest Visual Studio with the C++ tools (`scripts\msvc-env.ps1`, found by vswhere), unless `cl` is already on the path. Their prefixes are `$env:ATHENEA_USD_ROOT`, `$env:ATHENEA_OIDN_ROOT` and `$env:ATHENEA_OCIO_ROOT`, or the preset's defaults. The presets compile with `cl`. A command that draws (`render`, `bench`, `stage`, `view`, `lights`, the Hydra delegate) opens Vulkan, then CUDA, then D3D12 (`ATHENEA_DXC` names DXC for the archive); a command whose device gpe or the NVIDIA codecs share (`aofx`, `compare`, `mesh2splat`, `vdb2splat`, `flatten`, `lightmap`, `video-*`, `stream`) opens CUDA first. `athenea --backend <order>` before the subcommand, or `ATHENEA_BACKEND`, sets another order. OIDN is built for CUDA, as on Linux. The OpenFX plugin is built into the bundle's `Win64` folder.

### The presets

| Configure preset | Platform |
|---|---|
| `macos-arm64-debug`, `macos-arm64-release` | macOS arm64 (Metal) |
| `linux-x86_64-debug`, `linux-x86_64-release` | Linux x86_64 (CUDA/Vulkan) |
| `windows-x64-debug`, `windows-x64-release` | Windows x64 (Vulkan, CUDA, D3D12) |
| `macos-arm64-webgpu`, `linux-x86_64-webgpu` | the release build with the WebGPU backend (Dawn) beside the platform's own; opened only with `ATHENEA_BACKEND=webgpu` |
| `ios-arm64-debug`, `ios-arm64-release` | iOS arm64 (Metal): the engine and its Hydra delegate as static libraries, without the CLI, the AOFX host, the MCP server or the tests |
| `macos-arm64-blender` | macOS arm64: hdAthenea for Blender (Metal) |
| `linux-x86_64-blender` | Linux x86_64: hdAthenea for Blender (CUDA/Vulkan) |
| `windows-x64-blender` | Windows x64: hdAthenea for Blender (CUDA/Vulkan) |

Debug presets build `Debug`; release presets build `RelWithDebInfo`. Each desktop preset has a build preset and a test preset of the same name; the tests run one at a time, since they share the GPU.

### The Blender add-on

<figure markdown>
  ![The add-on's settings in Blender: Render Engine Athenea, final render by raster or path trace, and the comparison with Cycles.](assets/blender/4_render_settings.png)
  <figcaption>The add-on's settings in Blender: Render Engine Athenea, final render by raster or path trace, and the comparison with Cycles.</figcaption>
</figure>

The Blender add-on is built against headers that match Blender's own OpenUSD: `scripts/build-usd-blender.sh` on macOS and Linux (`BLENDER_LIB` names Blender's `lib` folder on Linux), `scripts\build-usd-blender.ps1 -BlenderDir <folder>` on Windows, then the `macos-arm64-blender`, `linux-x86_64-blender` or `windows-x64-blender` preset. Against Blender's OpenUSD on Linux only the plugin is built, no program. The steps are in [Gaussian splats in Blender](tutorials/blender.md) and in the development manual's *Dependencies and toolchain*.

## The runtime environment

| Variable | What it does |
|---|---|
| `ATHENEA_SHADER_DIR` | where the Slang shaders are read from; `athenea info` prints the directory in use |
| `PXR_PLUGINPATH_NAME` | points a USD application other than `athenea` (usdview, Blender) at `<build>/plugin/usd` |
| `ATHENEA_MATERIALX_ROOT` | a MaterialX `libraries/` directory read instead of the host's, for a host whose MaterialX predates the Slang generator |
| `AOFX_PLUGIN_PATH` | extra directories of AOFX bundles |
| `ATHENEA_BACKEND` | device order, e.g. `metal,cuda,vulkan,d3d12`; `athenea --backend <order>` before the subcommand sets it for one run |
| `ATHENEA_PROGRESS` | `0`: `athenea stage` prints no progress line as a path traced image gathers |
| `ATHENEA_GPU_BUDGET` | device memory this run may hold, in MiB |
| `ATHENEA_SHADER_CACHE` | where compiled shaders are cached between runs |

## Checking the device

!!! tip "The example pawn"
    To check an installation end to end, render the pawn of [athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) and compare it with its path trace:

    ```sh
    athenea stage pawn_gs.usda --camera /World/Cam -o gs.exr
    athenea stage pawn_mesh.usda --camera /World/Cam --technique rt --path-total 64 -o pt.exr
    athenea compare gs.exr pt.exr
    ```

`athenea info` prints the device, what it can do (ray tracing by pipeline or inline queries, half precision), the shader directory and the optional dependencies the build found. On Metal there are inline ray queries and acceleration structures but no ray-tracing pipelines. CUDA has the pipeline (OptiX, given its headers and a driver that loads it) and no ray queries: the path tracer and every bake trace there through the scene's compute BVH, so they also run under WSL2, which does not load OptiX. Vulkan has inline ray queries.

```sh
build/macos-arm64-release/bin/athenea info
```

A command prints its errors to standard error and exits with `1`; a GPU out of memory exits with `3`; success exits with `0`.

## What a missing optional dependency costs

| Missing | What is lost |
|---|---|
| OpenColorIO | the OCIO view transform; AgX and ACES 2.0 still work |
| Open Image Denoise | `--denoise` does nothing |
| libwebp | nothing by default: it is fetched and built; with `ATHENEA_FETCH_CODECS=OFF`, `.sog` clouds are refused |
| OpenVDB | `.vdb` volume fields are refused |
| OptiX headers (CUDA) | ray tracing by pipeline on CUDA (`--visibility rays`, the splat ray tracer's hardware route); the path tracer and the bakes trace through the compute BVH with or without them |
| zstd | nothing by default: it is fetched and built; with `ATHENEA_FETCH_CODECS=OFF`, `.spz` clouds are refused |
| genlock | `athenea live` |
