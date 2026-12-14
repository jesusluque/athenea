# OpenFX (Nuke, Natron)

`Athenea.ofx.bundle` es athenea como renderer dentro de un compositor. Su nodo **Athenea 3DGS** (grupo *Athenea*) dibuja un stage USD (sus mallas, luces y gaussianas) o cualquier otro fichero que athenea lee, a través de la cámara del nodo o de una del stage, al formato del proyecto y en el tiempo del frame, por raster o por path tracing. Saca floats RGBA lineales y premultiplicados y las demás capas del frame (profundidad, posición en el mundo, Cryptomatte), sobre una plancha cuando hay una conectada a su entrada opcional. Una nube que admite relight (un transfer) la ilumina un cielo que el artista elige en el nodo. El nodo también crea una escena neural desde su vista, y un segundo nodo, **Athenea Effect**, ejecuta un efecto AOFX como filtro.

El código está en `integrations/ofx`. El manual de operación lo describe en la sección 6.1 de [`docs/operations.es.md`](https://github.com/jesusluque/athenea/blob/main/docs/operations.es.md), y el diseño y las medidas están en las secciones *The OpenFX plugin* e *Inside Nuke, Natron and Blender* de [`docs/decisions.md`](https://github.com/jesusluque/athenea/blob/main/docs/decisions.md).

## El motor fuera de proceso

<figure markdown>
  ![Natron con el nodo Athenea 3DGS: el grafo de nodos (Athenea3DGS hacia el Viewer), sus parámetros (nube, cámara, cielo, salida) y el peón bajo el atardecer de Venecia.](assets/natron-ui.jpg)
  <figcaption>Natron con el nodo Athenea 3DGS: el grafo de nodos (Athenea3DGS hacia el Viewer), sus parámetros (nube, cámara, cielo, salida) y el peón bajo el atardecer de Venecia.</figcaption>
</figure>

El plugin no carga nada del motor. Un compositor lleva su propio OpenUSD y su propio TBB, y el motor trae uno de cada; dos de cualquiera de ellos en un proceso comparten símbolos. Por eso el plugin enlaza solo la librería de soporte de OpenFX y un parser de JSON, y arranca `athenea-mcp`, el servidor MCP del motor, como proceso hijo la primera vez que renderiza.

- El servidor mantiene abiertos el dispositivo y el stage entre frames, así que un frame de path tracing después del primero cuesta solo sus propios paths.
- Cada frame vuelve como números en un fichero del directorio temporal, nunca como imagen: floats RGBA, después la profundidad, después las capas pedidas, con la fila de abajo primero y premultiplicados, como está una imagen de OpenFX.
- Hay un servidor para todo el proceso del host, haga el host las instancias del nodo que haga (Natron hace una por hilo de render), así que una nube se carga una vez. Los renders le llegan de uno en uno.
- Un dispositivo perdido o un fallo de un kernel terminan el servidor, no el host; el frame siguiente lo arranca otra vez.

## Compilación

El plugin se compila con el motor cuando `ATHENEA_BUILD_OFX` está activado, que es lo predeterminado. La build de CMake lo compila en macOS, Linux y Windows (las carpetas del bundle `MacOS`, `Linux-x86-64` y `Win64`). Se ha ejecutado en Natron sobre macOS y sobre Windows (ver *Medidas*), y en los tres sistemas a través de un host de prueba que renderiza un frame y lo compara con `athenea stage`. Necesita el submódulo `third_party/openfx`, que es el OpenFX de Natron: su librería de soporte lleva la extensión multiplano (los planos de Foundry y los planos propios de Natron).

```sh
cmake --preset macos-arm64-release          # o linux-x86_64-release, windows-x64-release
cmake --build --preset macos-arm64-release
```

El bundle se escribe en `<build>/ofx/Athenea.ofx.bundle`, organizado como OpenFX organiza uno:

| Ruta dentro del bundle | Qué contiene |
|---|---|
| `Contents/MacOS/Athenea.ofx` (macOS), `Contents/Linux-x86-64/Athenea.ofx` (Linux), `Contents/Win64/Athenea.ofx` (Windows) | el plugin |
| `Contents/Info.plist` (macOS) | la descripción del bundle |
| `Contents/Resources/bin/athenea-mcp` | el servidor que arranca el plugin |
| `Contents/Resources/shaders` | los shaders que compila el servidor, para que un bundle copiado fuera del árbol de build renderice |
| `Contents/Resources/aofx` | los efectos AOFX que ejecuta el nodo *Athenea Effect* |

## Instalación

Una release lleva el bundle de cada sistema, autocontenido ([descargas](install.md#descargas)). Se copia o enlaza el bundle, entero, en un directorio donde el host busque plugins OpenFX, o se nombra su directorio en `OFX_PLUGIN_PATH`.

| Sistema | Directorio |
|---|---|
| macOS | `/Library/OFX/Plugins` |
| Windows | `C:\Program Files\Common Files\OFX\Plugins` |
| Linux | `/usr/OFX/Plugins` |

Un bundle ejecutado desde un árbol de build de Windows, no desde una release, necesita las carpetas de DLL del toolchain (OpenUSD, Slang, OIDN, OpenColorIO) en el `PATH` del host, o que `ATHENEA_MCP` nombre un servidor que las tenga al lado; sin ellas el nodo informa de que el servidor de render dejó de escuchar.

| Variable | Qué hace |
|---|---|
| `ATHENEA_MCP` | el servidor que arranca el plugin, en lugar del `athenea-mcp` de `Contents/Resources/bin` y de uno del `PATH` |
| `ATHENEA_OFX_DEBUG` | con cualquier valor: el plugin imprime por la salida de error la petición de cada frame y la respuesta del servidor (su tiempo) |

## Parámetros

!!! tip "El peón de ejemplo"
    El peón de [athenea-example-pawn.zip](https://github.com/jesusluque/athenea/releases/download/v0.3.0/athenea-example-pawn.zip) en el nodo: `cloud` = `pawn_gs.usda`, translate `0 0.048 0.18`, distancia focal 50, apertura horizontal 36, near 0.01, y cualquier `sky` (su carpeta `hdri/` trae dos). Es el frame de las imágenes de esta página.

<figure markdown>
  ![El cielo en el nodo: la misma nube bajo un cielo, el mismo cielo girado 120 grados, y el interior de un taller.](assets/ofx-skies.jpg)
  <figcaption>El cielo en el nodo: la misma nube bajo un cielo, el mismo cielo girado 120 grados, y el interior de un taller.</figcaption>
</figure>

| Parámetro | Valor | Por defecto | Notas |
|---|---|---|---|
| `cloud` | fichero o directorio | ninguno | lo que se dibuja: un stage USD, una captura (`.ply`, `.splat`, `.spz`, `.sog`), un `.athc` o `.athz`, un vídeo `.athv`, un `.vdb`, o una escena neural (un directorio `.aths`). Vacío no dibuja nada |
| `translate` | 3 números | `0 0 5` | dónde está la cámara, en las unidades de la nube |
| `rotate` | 3 números, grados | `0 0 0` | alrededor de x, y y z |
| `rot_order` | `XYZ` … `ZYX` | `ZXY` | el orden en que se aplican las rotaciones, la primera letra primero; ZXY es el de Nuke por defecto |
| `focal` | mm | `50` | |
| `haperture` | mm | `24.576` | |
| `vaperture` | mm | `0` | 0 se ajusta al aspecto del formato, contando el aspecto de píxel, como Nuke ajusta una cámara a su formato |
| `near`, `far` | unidades de la escena | `0.1`, `10000` | los planos de recorte |
| `time_offset` | frames | `0` | se suma al frame para dar el tiempo USD de la nube, para una nube animada (con skinning) |
| `sky` | fichero | ninguno | una imagen HDR (`.hdr` o `.exr` lat-long) en todos los domos del stage; vacío conserva el del propio stage |
| `sky_rotation` | grados | `0` | alrededor del eje vertical del stage |
| `sky_visible` | sí/no | sí | apagado deja el fondo transparente, para componer sobre una plancha; el cielo sigue iluminando |
| `output` | `rgba`, `depth`, `P`, `CryptoObject00` … `02` | `rgba` | la capa que muestra en RGBA un host que no admite planos; `depth` es la z de vista en todos los canales |
| `technique` | `Raster`, `Path traced` | `Raster` | path traced: las mallas, las luces y las gaussianas del stage, cada píxel con sus paths |
| `viewer_paths` | 1–65536 | `16` | paths por píxel en los frames del viewer (los renders interactivos o draft del host) |
| `render_paths` | 1–65536 | `256` | paths por píxel en los frames de un render (un nodo Write, una secuencia); también lo que traza *Shoot* |
| `bounces` | 0–64 | `4` | rebotes después del primer impacto |
| `denoise` | sí/no | no | los frames de un render pasan por el denoiser (OIDN) una vez completos; nunca los del viewer |
| `stage_camera` | ruta de prim | vacío | una cámara del stage en lugar de la del nodo; `P` no se calcula a través de ella |
| `from_stage` | botón | | pone keys de `stage_camera` (o de la primera cámara del stage) en los knobs de cámara del nodo a lo largo del timeline, y vacía `stage_camera` |
| `motion_blur` | frames, 0–4 | `0` | el shutter, centrado en el frame: el movimiento de una nube animada integrado sobre él |
| `eye_separation` | unidades de la escena | `0` | estéreo: en un proyecto con vistas, la vista 0 (izquierda) es la cámara desplazada la mitad de esto a lo largo de su propio x hacia la izquierda y la vista 1 (derecha) hacia la derecha; una cámara del stage no se desplaza |
| `reload` | botón | | el servidor arranca de nuevo: cada fichero se lee otra vez |
| `groups` | texto | vacío | los grupos de luces de un `.aths`, `NAME=LEVEL` o `NAME=R,G,B`, separados por `;`; `*` nombra todos los grupos no nombrados |
| `glass` | sí/no | no | el vidrio macizo de un `.aths` muestra lo que dobla y refleja desde esta vista |
| `lod` | píxeles | `0` | un `.aths` cortado para la vista; 0 el más fino |
| `shoot_to` | directorio | vacío | el `.aths` que *Shoot* crea o al que añade |
| `shoot` | botón | | el stage de `cloud` trazado por path tracing desde la cámara de este frame hacia `shoot_to` (`athenea neural-scene shoot`, con `render_paths`, `bounces`, `denoise` y el tamaño del proyecto). El host espera hasta que está escrito |

**La cámara.** La matriz se construye como Nuke construye la de un nodo Camera: las rotaciones en el orden elegido y luego la traslación, mirando hacia −z con +y arriba. Los knobs de un nodo Camera (`translate`, `rotate`, `rot_order`, `focal`, `haperture`) se enlazan a estos por expresión, así que la nube se mueve con la cámara de la plancha. El nodo renderiza frames enteros, no tiles.

**Cámaras de Nuke y Natron.** `integrations/ofx/nuke/menu.py` (en `NUKE_PATH`) añade *Nodes > Athenea > Athenea 3DGS (camera)*, el nodo junto a una Camera con sus knobs enlazados, *Link to selected Camera*, y *Camera from Athenea node*, que crea una Camera con las keys de la página de cámara del nodo. En un Natron con el sistema 3D, `integrations/ofx/natron` (en `NATRON_PLUGIN_PATH`) añade *Athenea > Camera3D from Athenea node* y *Athenea > Link Athenea node to Camera3D*.

**El cielo.** El cielo solo se cambia cuando cambia, porque cada cambio es una edición de sesión que Hydra sincroniza. El primer frame después de un cambio prepara el cielo nuevo (sus armónicos y su cadena prefiltrada); los frames siguientes cuestan lo que costaban. Fijar `cloud`, o *Reload*, muestra el domo propio del stage en `sky` y su giro en `sky_rotation`, así que el campo dice qué cielo se dibuja; un cielo elegido a mano se conserva.

**Viewer y render.** Un nodo con path tracing dibuja los frames del viewer con `viewer_paths` y sin denoiser, y los de un render con `render_paths`: el host dice cuál es cuál (el estado de render interactivo y la calidad draft de OpenFX).

**Una plancha.** La única entrada del nodo es opcional; conectada, el render queda sobre ella (premultiplicado: `out = render + (1 − alpha) · plate`) en la capa de color, y el formato sigue siendo el del proyecto.

**Athenea Effect.** El segundo nodo del bundle (`uk.co.lucab.athenea.aofx`, grupo *Athenea*) es un efecto AOFX como filtro: `effect` lo nombra (por defecto `rt.sparrow.aofx.measure`), `params` da sus parámetros como los toma `athenea aofx run --param` (`name=value;...`), y *List effects* muestra lo que encontró el servidor. Su `Source` y su `Reference` opcional se escriben como EXR, el servidor ejecuta el efecto en el dispositivo y el nodo lee el resultado.

## Capas

<figure markdown>
  ![Lo que da el nodo, de un solo render: RGBA (reiluminado, premultiplicado), profundidad, P (posición en el mundo) y Cryptomatte (un id por objeto: el cuerpo y la cabeza de vidrio).](assets/ofx-outputs.jpg)
  <figcaption>Lo que da el nodo, de un solo render: RGBA (reiluminado, premultiplicado), profundidad, P (posición en el mundo) y Cryptomatte (un id por objeto: el cuerpo y la cabeza de vidrio).</figcaption>
</figure>

| Capa | Canales | Contenido |
|---|---|---|
| color | `R G B A` | lineal, premultiplicado |
| `depth` | `Z` | la z de vista, 0 donde no se dibujó nada |
| `P` | `X Y Z A` | la posición en el mundo, calculada en el dispositivo a partir de la profundidad; `A` 1 donde se dibujó algo |
| `CryptoObject00` … `CryptoObject02` | `R G B A` | las capas del Cryptomatte: id, cobertura, id, cobertura |

Las Gaussians escriben el color, la profundidad y el Cryptomatte; `P` se deriva de la profundidad. Para las Gaussians no se escriben normales ni vectores de movimiento. Una escena neural (`.aths`) da color y profundidad; sus capas `P` y Cryptomatte vuelven vacías.

**Natron**, un host que admite planos, recibe todas las capas como planos de la salida del nodo, diga lo que diga `output`, dibujadas en una sola llamada; solo se dibujan los planos que pide el host. El writer de Natron usa por defecto half floats, que redondearían un id de Cryptomatte en otro: el matte se escribe con profundidad de bits float de 32 bits.

**Nuke** solo admite de un nodo OpenFX sus propios planos, así que allí `output` elige la capa que muestra RGBA; un nodo por capa da todas.

El manifest del Cryptomatte no llega al host, porque OpenFX no lleva metadatos: un matte se elige por id y no por nombre.

## Medidas

De las secciones *The OpenFX plugin* e *Inside Nuke, Natron and Blender* de `docs/decisions.md` y de `CHANGELOG.md`. Los tiempos del servidor son los que imprime `ATHENEA_OFX_DEBUG`.

| Caso | Resultado |
|---|---|
| Esfera unidad, 96k Gaussians, 640 × 360, por el host de prueba de OpenFX (`tests/ofx`), frente al render propio de `athenea-mcp` con la misma cámara | idéntico (relMSE 0); un frame en caliente le cuesta al servidor 16 ms |
| `P` frente a la profundidad, nube del gorrión, 480 × 270 | la distancia a lo largo del eje de vista, dentro de 7e-8 relativo; cada píxel cubierto se reproyecta sobre su propio centro |
| Nube con transfer del peón, 1024 × 1024, cielo cambiado | unos 0,4 s el primer frame tras el cambio, 50 ms los siguientes; devolver el cielo del stage dibuja un frame idéntico al del stage (relMSE 0) |
| Peón en Natron, 1920 × 1080, todos los planos, float de 32 bits | un EXR de 21 canales; color y `P` idénticos a los frames del host de prueba con la misma cámara (relMSE 0; `P` dentro de 1e-6) |
| Nube con transfer del Corvette (3 M Gaussians, 2,9 GB), 24 frames en Natron, 1920 × 1080, todos los planos | primer frame 7,5 s (el stage abierto y subido); 120–170 ms por frame con el cielo quieto; 190–220 ms con el cielo girando en cada frame; 14 s desde el primer render hasta la última escritura |
| El nodo frente a `athenea stage` por la misma cámara del stage, un cuadrado iluminado a 320 × 180, por raster y por path tracing | p99 de 8 bits 0, máximo 0 |
| Un `.spz` a través del servidor | convertido en un stage una vez (19 s con la conversión); 84 ms por frame después |
| Un frame de un `.aths` a través del servidor, que conserva su dispositivo y su librería de shaders (Apple M5 Pro) | 113 ms, donde el programa arrancado de nuevo tardaba 3319 ms |

## Pendiente

- El nodo no se ha ejecutado dentro de Nuke: el orden de las rotaciones de Nuke está tomado de su documentación, y el menú de Nuke está sin probar. No se ha ejecutado en Natron sobre Linux.
- La entrada de cámara propia de Nuke (su extensión de cámara de OpenFX) en lugar de knobs enlazados.
- Normales y vectores de movimiento de las Gaussians, que el rasterizador no escribe.
- El cielo como entrada de imagen del nodo en lugar de un fichero.
- Un frame de un `.athv` que aún no existe se decodifica con los 23 siguientes, así que una secuencia reproducida hacia delante decodifica el vídeo una vez cada 24 frames; un decoder que se conserve entre llamadas no está hecho.
- Un frame de un `.aths` lee de disco las piezas de la escena en cada llamada.
- Un bundle firmado.
