<p class="kicker">athenea</p>

# Un baker de relight para 3D Gaussian splatting

athenea convierte assets USD de producción en Gaussian splats y hace el bake, en cada Gaussian, del transporte de luz que le da relight al dibujar. El resultado se juzga contra un path trace de la malla original con la misma cámara y la misma luz. El baker se apoya en un renderer de USD e Hydra en el que cada paso que toca datos de la escena es un kernel de cómputo en la GPU.

Estas páginas describen la versión de escritorio de la rama pública `main`, en la release 0.8.1: cómo se instala y se compila, y cómo un asset USD se convierte en una nube con relight. Los archivos de la release para macOS, Windows y Linux están en [Instalación de escritorio](install.md#descargas).

## En el navegador, en vivo

La parte web de athenea se puede ver ya en [sparkwebgpu.lucab.co.uk](https://sparkwebgpu.lucab.co.uk) (WebGPU: Chrome, Edge o Safari 26+), con el formato web cargado por páginas y reiluminado al momento.

| | | |
|:---:|:---:|:---:|
| [![El Corvette entero, en streaming](assets/web-corvette-5120.jpg)](https://sparkwebgpu.lucab.co.uk/pieces.html?set=car-compact-tx) | [![El peón reiluminable](assets/web-pawn.jpg)](https://sparkwebgpu.lucab.co.uk/pawn.html) | [![El gorrión animado](assets/web-sparrow.jpg)](https://sparkwebgpu.lucab.co.uk/sparrow.html) |
| **[El Corvette entero, en streaming](https://sparkwebgpu.lucab.co.uk/pieces.html?set=car-compact-tx)**<br>149 M de Gaussians por páginas de nivel de detalle; cambia el HDRI y la pintura, el cromo y el cristal lo siguen. | **[El peón reiluminable](https://sparkwebgpu.lucab.co.uk/pawn.html)**<br>1,4 M de Gaussians con una cabeza de vidrio que hace de lente. | **[El gorrión animado](https://sparkwebgpu.lucab.co.uk/sparrow.html)**<br>1,5 M de Gaussians con skinning y 12 animaciones, reiluminado mientras se mueve. |

## De dónde viene athenea

athenea viene de [Falcor](https://github.com/NVIDIAGameWorks/Falcor), de NVIDIA.
Sigue el diseño de Falcor: un solo código de shaders en Slang compilado para la
GPU que tenga la máquina, un frame dibujado como techniques sobre un visibility
buffer que todas las rutas rellenan igual, y un renderer de referencia contra el
que se prueban las rutas rápidas. Está escrito de nuevo sobre esa forma, no
compilado a partir del código de Falcor, y su escena llega de OpenUSD a través
de un render delegate de Hydra 2.0.

De renderer de splats ha pasado a baker de relight: el transporte de luz trazado
por el path tracer dentro de cada Gaussian, niveles de detalle, un formato web
comprimido y las integraciones con Blender y OpenFX. Lo que significa un stage lo
toma de la [especificación de OpenUSD](https://openusd.org/release/spec.html), y la
conversión de mallas en Gaussians de [mesh2splat](https://github.com/electronicarts/mesh2splat),
de Electronic Arts. Desde la 0.8.1, una pieza que dispersa la luz por dentro, como el
mármol, la lleva a su transfer con un solve de difusión en una rejilla, según
VolS-GS (arXiv 2610.04007): cualquier cielo la reilumina y un frame no paga
nada por ello.
[Background](https://github.com/jesusluque/athenea/blob/main/docs/background.md)
detalla lo que debe a cada uno.

## Un motor de render para Blender

<figure markdown>
  ![El peón en Blender 5.3, dibujado por athenea bajo el HDRI del atardecer de Venecia](assets/blender-addon-venice.jpg)
  <figcaption>Blender 5.3 con el add-on de athenea: las Gaussians del peón reiluminadas por el HDRI del World (atardecer de Venecia, Poly Haven, CC0) en el viewport. Render Engine: Athenea.</figcaption>
</figure>

El add-on hace de athenea el motor de render de Blender: el viewport y F12 dibujan las Gaussians reiluminadas por el cielo del World, convierte las mallas en Gaussians reiluminables (mesh2splat con el transfer del path tracer), añade un shadow catcher para el suelo, exporta a SPZ, PLY, glTF y USD, y compara con Cycles desde el panel. Importa cualquier nube que athenea lee (una nube USD, un `.athc` o `.athz`, una captura, una escena neural), traza una escena neural desde la cámara de la escena y ejecuta los efectos AOFX sobre el último render. Para Blender 5.3 en macOS, Linux y Windows: ver [Gaussian splats en Blender](tutorials/blender.md).

<p align="center"><img src="assets/pawn-venice.jpg" width="440" alt="F12 del peón bajo el atardecer de Venecia, dibujado por athenea en Blender"></p>

## Un renderer dentro de Nuke y Natron

El nodo OpenFX dibuja un stage USD, o cualquier fichero que athenea lee, a través de la cámara del nodo o la del stage, por raster o por path tracing, y entrega RGBA, depth, posición en mundo y Cryptomatte; un plate conectado a su entrada queda bajo el render. Crea una escena neural desde su vista, y un segundo nodo ejecuta un efecto AOFX como filtro. El motor corre fuera del proceso. Ver [OpenFX (Nuke, Natron)](ofx.md).

## El flujo

| Paso | Comando | Qué produce |
|---|---|---|
| 1. Conversión y bake | `athenea mesh2splat` | un `UsdVolParticleField3DGaussianSplat`: un Gaussian por celda, con su material y, con `--transfer`, cuánto le llega de un cielo desde cada dirección |
| 2. Relight y render | `athenea stage`, `athenea view` | la nube dibujada bajo las luces del stage, por raster o por path trace, con el mismo delegate de Hydra que carga un DCC |
| 3. Referencia | `athenea stage --technique rt` | las mallas originales con path trace desde la misma cámara |
| 4. Juicio | `athenea compare` | el error relativo HDR y la distribución de códigos de 8 bits entre las dos imágenes, medidos en la GPU |

<figure markdown>
  ![El peón del Open Chess Set como Gaussians con relight y como mallas con path trace](assets/pawn-gs-pt.jpg)
  <figcaption>El peón del Open Chess Set de la ASWF (CC BY 4.0): a la izquierda, su nube de Gaussians con relight al dibujar; a la derecha, las mallas con path trace (1024 caminos por píxel). Misma cámara y mismo cielo: PSNR 35,7 dB, SSIM 0,97. Véanse los <a href="tutorials/render-compare/">tutoriales</a> y los <a href="credits/">créditos</a>.</figcaption>
</figure>

## Ejemplo y material de prueba: el peón

[athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) (601 MB) trae el peón del Open Chess Set de la ASWF
como mallas originales y como la nube reiluminable que athenea horneó a partir de
ellas, con una cámara y dos cielos, listo para renderizar, comparar y abrir en
Blender, Nuke o Natron. La nube conserva todos sus lados, así que se puede orbitar:

```sh
athenea stage pawn_gs.usda   --camera /World/Cam -o gs.exr                                 # la nube
athenea stage pawn_mesh.usda --camera /World/Cam --technique rt --path-total 64 -o pt.exr  # las mallas, con path trace
athenea compare gs.exr pt.exr                                                              # PSNR 30 dB here; 35.6 dB at 1024 paths
athenea stage pawn_gs_venice.usda --camera /World/Cam -o venice.exr                        # reiluminada bajo otro cielo
```

## En movimiento

Cada clip abre el vídeo completo.

| | |
|:---:|:---:|
| [![La luz del path trace, en tiempo real](assets/clip-relight.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/relight-reel.mp4) | [![El Corvette entero en un iPhone](assets/clip-iphone.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/corvette-iphone.mp4) |
| La luz del path trace, en tiempo real | El Corvette entero en un iPhone |
| [![El cielo gira, el mismo fichero lo sigue](assets/clip-corvette-sky.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/corvette-sky-turns.mp4) | [![Un gorrión con skinning en vuelo](assets/clip-sparrow.webp)](https://github.com/jesusluque/athenea/releases/download/docs-2026-10-19/sparrow-flight.mp4) |
| El cielo gira, el mismo fichero lo sigue | Un gorrión con skinning en vuelo (de Nestaeric, [Fab](https://www.fab.com/listings/63e05d9a-2421-4c79-98f0-bf577b55403f)) |

## Por dónde empezar

- [Instalación de escritorio](install.md): los archivos de la release y dónde va cada uno, y después los requisitos, los presets de CMake y el entorno de ejecución en macOS (Apple Silicon, Metal), Linux (x86_64, CUDA) y Windows (x64, Vulkan y CUDA).
- [De un asset USD a una nube con bake](tutorials/usd-to-cloud.md): un peón del Open Chess Set de la ASWF, convertido con un bake de transfer.
- [Render y comparación con el path trace](tutorials/render-compare.md): el mismo peón dibujado como Gaussians y como mallas, y medido.
- [Preparar un stage USD](tutorials/authoring-usd.md): rutas del plugin, materiales, luces, render settings y los schemas que lee el motor.
- [Nubes grandes y niveles de detalle](tutorials/large-clouds.md): niveles, decimación y streaming dentro de un presupuesto de GPU.
- [Volúmenes: de un VDB a gaussianas volumétricas](tutorials/volumes.md): una simulación de OpenVDB ajustada como un medio de gaussianas, dibujada por el raster, devuelta al path tracer y enviada a un navegador.
- [Cómo se mueven las gaussianas](tutorials/motion.md): skinning, un esqueleto en el navegador, la geometría predicha de un stream, un volumen arrastrado por su flujo, transforms de USD y motion blur.
- [Una escena encontrada al renderizar](tutorials/found-scenes.md): un stage con path tracing a lo largo de un recorrido de vistas, convertido en una escena de gaussianas que se dibuja desde cualquier vista y se exporta para un navegador.
- [Gaussian splats en Blender](tutorials/blender.md) y [OpenFX (Nuke, Natron)](ofx.md): el mismo motor dentro de un DCC y de un compositor.

Las tablas completas de opciones están en [`docs/operations.es.md`](https://github.com/jesusluque/athenea/blob/main/docs/operations.es.md), que estas páginas siguen.
