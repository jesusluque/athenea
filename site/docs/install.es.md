# Instalación de escritorio

La plataforma de referencia es **macOS en Apple Silicon** (Metal), donde se toma cada medida del repositorio. **Linux en x86_64 con CUDA** es la segunda plataforma; sin un dispositivo CUDA, Linux abre Vulkan. **Windows x64** tiene sus propios presets y scripts de toolchain: allí un comando que dibuja abre primero Vulkan, y un bake abre primero CUDA. Esta página resume la sección *Building* del README y la primera sección de [`docs/operations.es.md`](https://github.com/jesusluque/athenea/blob/main/docs/operations.es.md#1-ponerlo-en-marcha).

## Descargas

La [release 0.7.0](https://github.com/jesusluque/athenea/releases/tag/v0.7.0) de GitHub lleva archivos comprimidos para cada sistema y ningún instalador: un archivo se descomprime y se usa desde donde queda. Cada uno contiene sus programas con las librerías que cargan; el driver de la GPU es el de la máquina. `SHA256SUMS` comprueba cada archivo (`shasum -a 256 -c SHA256SUMS`).

| Fichero | Para | Qué es |
|---|---|---|
| [`athenea-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-macos-arm64.zip) | macOS, Apple silicon (Metal) | los programas `athenea` y `athenea-mcp`, el plugin de Hydra, los bundles AOFX, los shaders y las librerías que cargan |
| [`athenea-0.7.0-windows-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-windows-x64.zip) | Windows x64, GPU NVIDIA (Vulkan) | lo mismo |
| [`athenea-0.7.0-linux-x86_64.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-linux-x86_64.tar.gz) | Linux x86_64, GPU NVIDIA (CUDA) | lo mismo |
| [`athenea-ofx-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-macos-arm64.zip) | Natron, Nuke y otros hosts OpenFX en macOS | `Athenea.ofx.bundle`, autocontenido |
| [`athenea-ofx-0.7.0-windows-x86_64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-windows-x86_64.zip) | lo mismo en Windows | lo mismo |
| [`athenea-ofx-0.7.0-linux-x86_64.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-ofx-0.7.0-linux-x86_64.tar.gz) | lo mismo en Linux | lo mismo |
| [`athenea_hydra-0.7.0-macos-arm64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-macos-arm64.zip) | Blender 5.3 en macOS | el add-on `athenea_hydra` |
| [`athenea_hydra-0.7.0-windows-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-windows-x64.zip) | Blender 5.3 en Windows | lo mismo |
| [`athenea_hydra-0.7.0-linux-x64.zip`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea_hydra-0.7.0-linux-x64.zip) | Blender 5.3 en Linux | lo mismo |
| [`athenea-0.7.0-src.tar.gz`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/athenea-0.7.0-src.tar.gz) | | el código fuente del tag, sin sus submódulos |
| [`SHA256SUMS`](https://github.com/jesusluque/athenea/releases/download/v0.7.0/SHA256SUMS) | | el checksum de cada archivo |

**Los programas.** Descomprime el archivo en cualquier sitio y ejecuta `bin/athenea --version`, que imprime `athenea 0.7.0`. No se instala nada más: los programas encuentran los shaders, los bundles AOFX y el plugin de Hydra de forma relativa a sí mismos. `bin/athenea-mcp` es el servidor MCP por la entrada y la salida estándar; a un cliente MCP se le da su ruta como comando. Las licencias están en `share/doc/athenea`.

**El bundle OpenFX.** Copia `Athenea.ofx.bundle`, entero, a un directorio en el que el host busque plugins OpenFX, o nombra su directorio en `OFX_PLUGIN_PATH`. El bundle arranca el servidor de render que lleva dentro; su propio `README.txt` dice dónde están el menú de Nuke y los scripts de Natron. Ver [OpenFX (Nuke, Natron)](ofx.md).

| Sistema | Directorio |
|---|---|
| macOS | `/Library/OFX/Plugins` |
| Windows | `C:\Program Files\Common Files\OFX\Plugins` |
| Linux | `/usr/OFX/Plugins` |

**El add-on de Blender** es un zip por sistema, para Blender 5.3. Lo instala *Edit > Preferences > Get Extensions > Install from Disk* (o `blender --command extension install-file -r user_default -e <zip>`); después *Render Engine* ofrece **Athenea**. Lleva hdAthenea, sus shaders y los efectos de mesh2splat, y en Linux y Windows el runtime de CUDA, así que solo necesita el driver de la GPU.

El resto de esta página compila desde el código fuente.

## Requisitos

CMake ≥ 3.24, Ninja y un compilador de C++20, además de:

| Dependencia | Versión | Prefijo | Cómo se compila |
|---|---|---|---|
| Slang | 2026.14.1 | `~/tools/slang` | un único Slang para los blobs de gpe y para slang-rhi |
| OpenUSD con MaterialX 1.39.5 y OpenVDB | 26.08 | `~/tools/usd-26.08-mx` | `scripts/build-usd.sh`, una vez por máquina |
| Open Image Denoise (solo dispositivos GPU) | 2.5.1 | `~/tools/oidn-2.5.1` | `scripts/build-oidn.sh`; sin él el motor no tiene denoiser |
| OpenColorIO | 2.5.2 | `~/tools/ocio-2.5.2` | `scripts/build-ocio.sh` |
| libwebp, zstd | las del sistema, o 1.5.0 y 1.5.7 | | para `.sog` y `.spz`; donde el sistema no tiene ninguna, CMake las descarga y las compila como librerías estáticas (`ATHENEA_FETCH_CODECS`, activado por defecto) |

En Windows los prefijos son los que nombra el preset `windows-base`, o `$env:ATHENEA_USD_ROOT`, `$env:ATHENEA_OIDN_ROOT` y `$env:ATHENEA_OCIO_ROOT`, y los scripts son sus equivalentes de PowerShell, `scripts\build-*.ps1`.

slang-rhi, tinyexr, CLI11, nlohmann_json, Catch2 y SPZ llegan por FetchContent o `third_party/`.

## El código fuente y sus submódulos

```sh
git clone --recursive https://github.com/jesusluque/athenea.git && cd athenea
```

Un clon hecho sin `--recursive` trae los submódulos con `git submodule update --init --recursive`.

| Submódulo | Qué es |
|---|---|
| `third_party/gpe` | el motor de GPU que ejecuta los efectos AOFX en el dispositivo del propio motor |
| `third_party/aopenfx` | el SDK y el host de AOFX |
| `third_party/openfx` | el OpenFX de Natron, para el plugin OpenFX |
| `third_party/genlock` | sincronización PTP y ST 2059-1; un repositorio privado |

La entrada de genlock en `.gitmodules` tiene `update = none`, así que un clon se la salta. `ATHENEA_WITH_GENLOCK` solo está activado cuando `third_party/genlock` está descargado; sin él se compila todo salvo el módulo `sched` y `athenea live` (ver el manual de desarrollo, *Dependencias y toolchain*). Donde el repositorio está disponible, `git submodule update --init --checkout third_party/genlock` lo trae de vuelta.

## Compilación

### macOS

```sh
scripts/build-usd.sh && scripts/build-oidn.sh && scripts/build-ocio.sh
cmake --preset macos-arm64-release          # o macos-arm64-debug
cmake --build --preset macos-arm64-release
ctest --preset macos-arm64-debug            # las pruebas de GPU se saltan en una máquina sin dispositivo
```

El binario es `build/macos-arm64-release/bin/athenea`. El plugin de Hydra y los schemas codeless están en `build/macos-arm64-release/plugin/usd`.

El dispositivo es Metal; `scripts/build-oidn.sh` compila el dispositivo Metal de OIDN.

### Linux

```sh
scripts/build-usd.sh && scripts/build-oidn.sh && scripts/build-ocio.sh
cmake --preset linux-x86_64-release         # o linux-x86_64-debug
cmake --build --preset linux-x86_64-release
ctest --preset linux-x86_64-debug
```

El dispositivo es CUDA, o Vulkan sin un dispositivo CUDA. Un único toolkit de CUDA sirve para los kernels de gpe, el dispositivo CUDA de slang-rhi y OIDN, cuyo dispositivo CUDA pide la 12.8 o posterior: `ATHENEA_CUDA_ROOT` lo nombra, y sin él el configure toma el `/usr/local/cuda-*` más reciente que tenga `nvcc`. Las cabeceras de OptiX que necesita el ray tracing por pipeline en CUDA las descarga slang-rhi.

### Windows

Desde PowerShell:

```powershell
scripts\build-usd.ps1
scripts\build-oidn.ps1
scripts\build-ocio.ps1
cmake --preset windows-x64-release          # o windows-x64-debug
cmake --build --preset windows-x64-release
```

Los scripts entran en el entorno MSVC x64 del Visual Studio más reciente con las herramientas de C++ (`scripts\msvc-env.ps1`, que lo encuentra con vswhere), salvo que `cl` ya esté en el path. Sus prefijos son `$env:ATHENEA_USD_ROOT`, `$env:ATHENEA_OIDN_ROOT` y `$env:ATHENEA_OCIO_ROOT`, o los predeterminados del preset. Los presets compilan con `cl`. Un comando que dibuja (`render`, `bench`, `stage`, `view`, `lights`, el delegate de Hydra) abre Vulkan, después CUDA, después D3D12 (`ATHENEA_DXC` nombra DXC para el archivo); un comando cuyo dispositivo comparten gpe o los codecs de NVIDIA (`aofx`, `compare`, `mesh2splat`, `vdb2splat`, `flatten`, `lightmap`, `video-*`, `stream`) abre primero CUDA. `athenea --backend <orden>` antes del subcomando, o `ATHENEA_BACKEND`, fija otro orden. OIDN se compila para CUDA, como en Linux. El plugin OpenFX se compila en la carpeta `Win64` del bundle.

### Los presets

| Preset de configuración | Plataforma |
|---|---|
| `macos-arm64-debug`, `macos-arm64-release` | macOS arm64 (Metal) |
| `linux-x86_64-debug`, `linux-x86_64-release` | Linux x86_64 (CUDA/Vulkan) |
| `windows-x64-debug`, `windows-x64-release` | Windows x64 (Vulkan, CUDA, D3D12) |
| `macos-arm64-webgpu`, `linux-x86_64-webgpu` | el build release con el backend WebGPU (Dawn) junto al propio de la plataforma; solo se abre con `ATHENEA_BACKEND=webgpu` |
| `ios-arm64-debug`, `ios-arm64-release` | iOS arm64 (Metal): el motor y su delegate de Hydra como librerías estáticas, sin la CLI, el host AOFX, el servidor MCP ni las pruebas |
| `macos-arm64-blender` | macOS arm64: hdAthenea para Blender (Metal) |
| `linux-x86_64-blender` | Linux x86_64: hdAthenea para Blender (CUDA/Vulkan) |
| `windows-x64-blender` | Windows x64: hdAthenea para Blender (CUDA/Vulkan) |

Los presets debug compilan `Debug`; los release, `RelWithDebInfo`. Cada preset de escritorio tiene un preset de build y uno de pruebas con el mismo nombre; las pruebas se ejecutan de una en una, porque comparten la GPU.

### El add-on de Blender

<figure markdown>
  ![Los ajustes del add-on en Blender: Render Engine Athenea, render final por raster o path trace, y la comparación con Cycles.](assets/blender/4_render_settings.png)
  <figcaption>Los ajustes del add-on en Blender: Render Engine Athenea, render final por raster o path trace, y la comparación con Cycles.</figcaption>
</figure>

El add-on de Blender se compila contra cabeceras que coinciden con el OpenUSD propio de Blender: `scripts/build-usd-blender.sh` en macOS y Linux (`BLENDER_LIB` nombra la carpeta `lib` de Blender en Linux), `scripts\build-usd-blender.ps1 -BlenderDir <carpeta>` en Windows, y después el preset `macos-arm64-blender`, `linux-x86_64-blender` o `windows-x64-blender`. Contra el OpenUSD de Blender en Linux solo se compila el plugin, ningún programa. Los pasos están en [Gaussian splats en Blender](tutorials/blender.md) y en la sección *Dependencias y toolchain* del manual de desarrollo.

## El entorno de ejecución

| Variable | Qué hace |
|---|---|
| `ATHENEA_SHADER_DIR` | de dónde se leen los shaders de Slang; `athenea info` imprime el directorio en uso |
| `PXR_PLUGINPATH_NAME` | apunta una aplicación USD que no sea `athenea` (usdview, Blender) a `<build>/plugin/usd` |
| `ATHENEA_MATERIALX_ROOT` | un directorio `libraries/` de MaterialX que se lee en lugar del del host, para un host cuyo MaterialX es anterior al generador de Slang |
| `AOFX_PLUGIN_PATH` | directorios extra de bundles AOFX |
| `ATHENEA_BACKEND` | orden de dispositivos, p. ej. `metal,cuda,vulkan,d3d12`; `athenea --backend <orden>` antes del subcomando lo fija para una ejecución |
| `ATHENEA_PROGRESS` | `0`: `athenea stage` no imprime la línea de progreso mientras se acumula una imagen de path tracing |
| `ATHENEA_GPU_BUDGET` | la memoria del dispositivo que puede ocupar esta ejecución, en MiB |
| `ATHENEA_SHADER_CACHE` | dónde se cachean los shaders compilados entre ejecuciones |

## Comprobar el dispositivo

!!! tip "El peón de ejemplo"
    Para comprobar una instalación de punta a punta, renderiza el peón de [athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) y compáralo con su path trace:

    ```sh
    athenea stage pawn_gs.usda --camera /World/Cam -o gs.exr
    athenea stage pawn_mesh.usda --camera /World/Cam --technique rt --path-total 64 -o pt.exr
    athenea compare gs.exr pt.exr
    ```

`athenea info` imprime el dispositivo, lo que puede hacer (ray tracing por pipeline o por consultas inline, media precisión), el directorio de shaders y las dependencias opcionales que encontró la compilación. En Metal hay consultas de rayos inline y estructuras de aceleración, pero no pipelines de ray tracing. CUDA tiene el pipeline (OptiX, con sus cabeceras y un driver que lo cargue) y no tiene consultas de rayos: el path tracer y todos los bakes trazan allí a través del BVH de cómputo de la escena, así que también funcionan bajo WSL2, que no carga OptiX. Vulkan tiene consultas de rayos inline.

```sh
build/macos-arm64-release/bin/athenea info
```

Un comando imprime sus errores por la salida de error y termina con `1`; una GPU sin memoria termina con `3`; el éxito, con `0`.

## Qué se pierde con cada dependencia opcional que falte

| Falta | Qué se pierde |
|---|---|
| OpenColorIO | la transformación de vista de OCIO; AgX y ACES 2.0 siguen funcionando |
| Open Image Denoise | `--denoise` no hace nada |
| libwebp | nada por defecto: se descarga y se compila; con `ATHENEA_FETCH_CODECS=OFF`, se rechazan las nubes `.sog` |
| OpenVDB | se rechazan los campos de volumen `.vdb` |
| Cabeceras de OptiX (CUDA) | el ray tracing por pipeline en CUDA (`--visibility rays`, la ruta por hardware del ray tracer de splats); el path tracer y los bakes trazan a través del BVH de cómputo con ellas o sin ellas |
| zstd | nada por defecto: se descarga y se compila; con `ATHENEA_FETCH_CODECS=OFF`, se rechazan las nubes `.spz` |
| genlock | `athenea live` |
