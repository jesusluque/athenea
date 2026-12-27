[English](development.md) · Español

# Trabajar en athenea

Este documento es para quien cambia el motor: qué forma tiene, qué reglas
sigue y qué evita cada una, cómo se trabaja en el árbol, cómo se añaden las
cosas que se añaden a menudo, cómo se hornea una gaussiana, y cómo se
comprueba todo eso.

| Documento | Responde de |
|---|---|
| [`README.md`](../README.md) | por qué existe el motor, y una invocación de cada cosa |
| [`operations.es.md`](operations.es.md) | cómo se ejecuta, y cómo se autoriza una escena para él |
| **este** | cómo está hecho, y cómo se cambia |
| [`decisions.md`](decisions.md) | por qué es así, contra qué, y cuánto midió |

Este documento enlaza libremente al código y al registro de decisiones. Cita
una decisión por el título de su sección, nunca por número de línea, y cita
una especificación que ya vive en una cabecera en vez de copiarla. Las reglas
están en [`CLAUDE.md`](../CLAUDE.md), que es la copia que manda; el §2 de aquí
dice para qué está cada una. Mantenerlo al día: un módulo, una regla, una
manera de añadir algo o un paso del horneado que cambien, cambian este fichero
y su versión inglesa en el mismo commit.

## 1. La forma del motor

### 1.1 Los módulos, y la cabecera que especifica cada uno

`modules/<nombre>` es una librería estática `athenea::<nombre>`. Están listados en
`modules/CMakeLists.txt` en orden de dependencia, y cada uno enlaza solo con
los de arriba. `CLAUDE.md` tiene la tabla de qué guarda cada uno; lo que sigue
es la otra mitad — por cada módulo, la cabecera cuyo comentario es la
especificación real de ese subsistema. Cuando una de ellas y este documento no
coinciden, la cabecera tiene razón.

| # | Módulo | Léete esto primero |
|---|---|---|
| 1 | core | `core/Result.h` (la convención de errores), `core/Platform.h` (toda la superficie del sistema operativo), `core/Hash.h` |
| 2 | ui | `ui/Controls.h` (qué es un panel), `ui/ViewerPanels.h` (los paneles del visor), `ui/GaussianPanel.h` y `ui/GaussianReport.h` (el panel Gaussians, y el registro que el motor rellena para él) — descritos una vez, dibujados por `athenea view` y la app de iOS |
| 3 | sched | `sched/FrameClock.h` — genlock, PTP y alineamiento ST 2059-1 |
| 4 | image | `image/Image.h` — la imagen de host que el host AOFX pasa de un lado a otro |
| 5 | io | `io/Sog.h`, `io/Exr.h`, `io/Vdb.h` — uno por formato, cada uno con su layout; `io/SplatWriters.h` para los ficheros estándar que escribe `athenea flatten` |
| 6 | gpu | `gpu/Device.h` (backends, el directorio de shaders, la caché), `gpu/ComputeKernel.h` (enlace por nombre), `gpu/AsyncReadback.h` (números de un frame sin esperarlo) |
| 7 | gpu_host | `gpu_host/Context.h` — un dispositivo, dos runtimes encima, un hilo que le habla |
| 8 | colour | `colour/ColourCompiler.h` (OpenColorIO como compilador de funciones Slang y LUTs), `colour/ColourNames.h` (qué significa el nombre de un espacio de color) |
| 9 | scene | `scene/GpuClouds.h` — el layout de nube que leen todos los renderers; `scene/SplatInfluences.h` — las influencias de un rig, empaquetadas en el dispositivo |
| 10 | render | `render/TileRasterizer.h` y `shaders/athenea/splat/frame.slang` (el pipeline), `render/GaussianRayTracer.h`, `render/Flatten.h` (una nube TX como armónicos estándar), `render/SplatVolume.h` (un medio de gaussianas, §6.14) |
| 11 | geom | `geom/Skinner.h`, `geom/Subdivision.h` |
| 12 | material | `material/MaterialCompiler.h` — MaterialX a Slang |
| 13 | light | `light/LightTable.h` — una luz en el dispositivo; la región de las luces de malla al principio de sus palabras de luz, dispuesta en `shaders/athenea/light/mesh_lights.slang`; `light/LtcTable.h` — la tabla LTC, ajustada en el dispositivo (`ltc_fit.slang`), y `ltc.slang`, el factor de forma y la integral LTC de un polígono |
| 14 | world | `world/GpuScene.h` — la escena tal como la lee cada técnica; `world/VolumeSplats.h` — las gaussianas volumétricas y las grids de las que vienen y a las que vuelven (§6.13) |
| 15 | technique | `technique/PathTracer.h`, `technique/SplatVisibility.h`, `technique/Environment.h`, `technique/DisplayTransform.h`, `technique/MaterialPrograms.h`, `technique/MeshLights.h` (mallas emisoras como luces: un rebuild que las agrupa en clusters, un refit por frame, y sus rectángulos y cortes por celda como texturas que leen los splats reiluminados, `render::SplatLights::meshRects`), `technique/VolumeSplatShading.h` (lo que las gaussianas de un medio mandan a la cámara, §6.14) |
| 16 | lod | `lod/Athc.h` — **la única especificación del formato `.athc`**, como un mapa de páginas; `lod/Athz.h` — lo mismo para `.athz` (páginas que decodifica una GPU: capas, rANS, la tabla de páginas), con `shaders/athenea/lod/athz_common.slang` para la codificación en sí; `shaders/athenea/lod/lod_decimate.slang` para lo que conserva un diezmado, `lod_attributes.slang` para lo que lleva (`usd::decimateStage` es todo el proceso); `SolidLayer` de `lod/Lod.h` y `packSolidBlob`/`packAnchor` de `common/packing.slang` para la capa sólida de SSF; `lod/SolidField.h` y `lod/ssf_field.slang` para su campo y la rejilla de vecinos por celdas Morton; `lod/Solidify.h` y `lod/ssf_solidify.slang` para solidificar una nube, `lod/ssf_splat.slang` para dibujar la capa como gaussianas (Modo A) |
| 17 | usd | `usd/MeshStage.h` (leer una escena sin Hydra), `src/Engine.h` (el frame), `usd/Migrate.h` (en qué se convirtieron los nombres de lucabRTrender, y `athenea migrate`), `usd/ShadowCatcher.h` (dónde se pone un shadow catcher: el suelo encontrado, el parche sobre él -- también el de un light catcher), `usd/LightGroups.h` (las lámparas de un coche: los grupos y estados de la escena, sus pesos por frame, y `athenea lights merge`) |
| 18 | mcp | `mcp/Server.h` — el transporte JSON-RPC y qué es una herramienta |
| 19 | aofx | `aofx/Features.h`, `aofx/Version.h` — el ABI, copiado literal de su propio repositorio |
| 20 | view | `view/Viewer.h` — las opciones de la ventana |
| 13 | light | `light/LightTable.h` — una luz en el dispositivo |
| 14 | world | `world/GpuScene.h` — la escena tal como la lee cada técnica |
| 15 | technique | `technique/PathTracer.h`, `technique/SplatVisibility.h`, `technique/Environment.h`, `technique/DisplayTransform.h`, `technique/MaterialPrograms.h` |
| 16 | lod | `lod/Athc.h` — **la única especificación del formato `.athc`**, como un mapa de páginas; `lod/ChunkSource.h` (de dónde vienen los chunks de una nube en streaming, y qué hilo puede hacer qué), `lod/SplatStream.h` (streams en vivo: páginas empujadas por épocas); `shaders/athenea/lod/lod_decimate.slang` para lo que conserva un diezmado, `lod_attributes.slang` para lo que lleva (`usd::decimateStage` es todo el proceso) |
| 17 | video | `video/Planes.h` (una nube como planos de vídeo, y el lado del host de sus kernels: `shaders/athenea/scene/video_planes_*.slang`), `video/Athv.h` — **la única especificación del formato `.athv`**, `video/Codec.h` (el códec hardware como entrada y salida, y dónde está cada plataforma), `video/VideoStream.h` (un vídeo reproducido en un stream en vivo a través de `lod/DevicePages.h`) |
| 18 | bridge | `bridge/Frames.h` — **la única especificación del anillo de frames** que lee otro proceso (render_subscribe), y qué hilo hace qué; `bridge/CameraQueue.h` (cámaras con sus instantes, qué se rechaza), `bridge/ClientPages.h` (páginas en vivo que escribió el dispositivo de otro proceso); `gpu/SharedFence.h` para los fences que comparten los dos procesos |
| 19 | usd | `usd/MeshStage.h` (leer una escena sin Hydra), `src/Engine.h` (el frame), `usd/Migrate.h` (en qué se convirtieron los nombres de lucabRTrender, y `athenea migrate`), `usd/ShadowCatcher.h` (dónde se pone un shadow catcher: el suelo encontrado, el parche sobre él -- también el de un light catcher), `usd/LightGroups.h` (las lámparas de un coche: los grupos y estados de la escena, sus pesos por frame, y `athenea lights merge`) |
| 20 | mcp | `mcp/Server.h` — el transporte JSON-RPC y qué es una herramienta; `src/FrameLoop.h` (el hilo del frame de la sesión: toda herramienta que llega al dispositivo, y los frames de una suscripción) |
| 20 | aofx | `aofx/Features.h`, `aofx/Version.h` — el ABI, copiado literal de su propio repositorio |
| 21 | view | `view/Viewer.h` — las opciones de la ventana |

Una cosa que parece una violación y no lo es: `render` (10) enlaza `aofx::aofx`
(21). Ese target es solo cabeceras, una librería `INTERFACE`, y lo que `render`
le toma son `Mat4` y `Vec3`. La regla de orden es sobre librerías compiladas.

### 1.2 Una GPU, un hilo

El `Sync` de Hydra corre en el hilo que le dé el host, y puede correr en
varios a la vez. No toca el dispositivo nunca: coge el lock y le entrega al
motor registros de CPU. El hilo del render pass los compromete después —
subidas, abrir `.athc`, construir estructuras de aceleración — y dibuja. Así
el dispositivo tiene exactamente un interlocutor, y todo lo relativo al orden
se sigue de ahí.

`gpu_host::Context` es donde encaja el otro runtime: gpe adopta el dispositivo
que abrió slang-rhi, así que un `MTLDevice`, un contexto CUDA o un `VkDevice`
y su cola sirven a los dos y los buffers se comparten sin copias. gpe tiene un
backend por build (Metal, CUDA o Vulkan); un dispositivo de render para el que
no tiene backend deja el contexto sin gpe, y sin aofx con él. El cruce en sí -- adoptar, una vista
slang-rhi de un buffer gpe, un handle gpe sobre un buffer slang-rhi -- son
tres funciones libres en `gpu_host/Views.h`, sobre el dispositivo y el pool
desnudos; los métodos del contexto las llaman, y también un programa que ya
tiene hilo de GPU y pool propios y sólo quiere el cruce.

La misma regla vale dentro del motor dondequiera que se encuentren hilos:
**un solo hilo llama al dispositivo, el hilo del frame**. Un
`lod::StreamingPool` es el modelo. Su hilo del frame es el que lo abrió
(`core/FrameThread.h`), y toda llamada que graba un comando lo pregunta antes
y rechaza cualquier otro hilo con un error, en todos los builds. Sus hilos
cargadores leen y descomprimen, y copian a un buffer de staging que el hilo
del frame mapeó una vez al abrir; nunca llegan al dispositivo. Los
productores -- un receptor de red, otro proceso, un fichero que se reproduce
-- sólo empujan `lod::PageUpdate`s a una `lod::PageQueue`. Una función nueva
que pertenece a uno de ellos dice a cuál en su comentario (hilo del frame,
hilos cargadores, cualquier hilo), y un test la llama desde el equivocado.

**Entre procesos el orden es el de los dispositivos.** Lo que otro proceso
escribe para el motor, o lee de él, lo ordena un fence que comparten
(`gpu::SharedFence`): el dispositivo que lee espera en él, el dispositivo que
escribió lo sube, y ningún host espera a ninguno. En Metal es un
`MTLSharedEvent` que viaja como puerto Mach (`platform::HandleServer`); un
event que no hizo slang-rhi se ata a uno que sí hizo con una cadena de events,
así que nada depende del orden en que empiezan los command buffers. En el
servidor MCP el hilo del frame es el de la sesión (`mcp/src/FrameLoop.h`):
toda herramienta que toca la escena o el dispositivo corre ahí entre frames, y
solo las herramientas que encolan (`stream_commit`, `camera_set`) responden
desde el hilo del servidor.

### 1.3 Un frame, rasterizado

1. `Engine::render` toma la proyección, los ajustes y la petición de AOVs.
   Antes de fijar la tabla de luces, `technique::MeshLights::plan` decide si
   las mallas emisoras se vuelven a agrupar en clusters (un rebuild, que
   espera a los recuentos con los que dimensiona la región) y la tabla
   reserva esa región delante de sus palabras de luz; después,
   `MeshLights::write` la reconstruye o la reajusta, y el refit se graba sin
   ninguna espera.
2. Mallas: `world::GpuScene` guarda los pools y los registros de instancia;
   una ruta de visibilidad escribe `(instancia + 1, triángulo)` por píxel en
   el buffer de visibilidad. Las tres rutas escriben lo mismo —
   `VisibilityRaster`, `VisibilityTrace`, `VisibilityBvh` — y un test las
   obliga a ello.
3. `technique::MaterialShading` (o `HeadlightShading`) reconstruye la
   superficie desde ese buffer y la sombrea. Donde el dispositivo traza rayos
   son tres kernels: `drawLobes` evalúa el material y escribe las direcciones
   de las muestras de sus lóbulos, `traceShadows` traza el rayo de sombra de
   cada muestra de luz y de lóbulo en un bit, y `shadeMaterials` ilumina el
   píxel con esos bits. Un kernel que evalúa un material no contiene ninguna
   ray query: en Metal las dos cosas juntas escribían filas de basura. Las
   luces de malla en forma cerrada añaden dos kernels: `meshLightCut` toma el
   corte de su árbol de cada tile, y `meshShadowFilter` filtra el cociente de
   sombra que `traceShadows` midió junto a sus bits
   (`shaders/athenea/light/mesh_light_cut.slang`).
   `AovShading` reconstruye la misma
   superficie para los ids, las normales y los primvars; `CryptoShading` para
   el plano de ids de la matte.
4. Los puntos, donde los haya, se rasterizan en una capa propia y se componen
   con las mallas por z de vista (`layers_nearest.slang`).
5. Esa capa opaca se le entrega a `render::TileRasterizer` como su `under`, y
   los splats se proyectan, ordenan, reparten por tiles y mezclan encima, en
   luz lineal como la capa que tienen debajo. Las etapas del pipeline están
   nombradas en `shaders/athenea/splat/frame.slang`.
   Mientras un panel lo pide (`RenderSettings::countSplats`), cuatro kernels
   pequeños cuentan lo que hizo la proyección -- por qué se descartó cada
   splat descartado, que la proyección deja en la clave de profundidad del
   hueco descartado, y la parte de cada nube -- y `gpu::AsyncReadback` copia
   las cuentas fuera con el propio submit del frame y un fence. Un frame que
   las pide las espera, así que son las de ese frame cuando vuelve (en CUDA un
   fence es un valor del propio host, fijado en el submit, y nunca dice que
   una copia haya terminado); un frame que no las pide no espera nada por
   ellas.
   Una nube dibujada muchas veces (`SplatInstance::instanceRows`, un
   ParticleField bajo un instancer) es una sola proyección sobre pares de una
   instancia y una gaussiana: `splat_instances.slang` decide antes el lugar de
   cada instancia y cuántas gaussianas dibuja (frustum, su tamaño en pantalla,
   el presupuesto, dos prefix sums) y escribe su registro, y el hilo de la
   proyección encuentra su par en esos registros. Por eso la proyección toma
   dónde está una nube -- sus filas de objeto a vista, de objeto a mundo y del
   obturador, el ojo en su espacio -- de valores por hilo que rellena
   `loadObject`, nunca de `params` directamente: un lector de ellos añadido a
   `splat_project.slang` lee `gM*`, `gW*`, `gS*`, `gEye`, `gEyeWorld`. Los
   slots de una nube instanciada son sus pares reservados
   (`render::splatSlotsOf`), que es lo que suma cualquier cuenta de slots de
   un frame.
6. Los domes se pintan detrás, se aplica la exposición y el frame está. Lo que
   lo convierte en algo que mirar es `technique::DisplayTransform`, y solo lo
   llaman un viewer o una vista previa.
7. Nada entre las pasadas espera al dispositivo. Cada pasada envía su batch y
   la siguiente se envía detrás en la única cola, que es todo el orden que
   necesitan; el frame espera una vez, al final de `StageRenderer::execute`,
   donde un host toma la imagen. Lo que aún espera dentro de un frame es lo
   que lee un número de vuelta para decidir lo siguiente -- los recuentos de
   visibles y de pares de un frame de splats, que dimensionan sus buffers --
   y `ATHENEA_STAGES`, que espera para medir. `ATHENEA_SYNC_TRACE=1` nombra
   cada espera por su línea, y `athenea_usd_tests "[sync]"` cuenta las
   esperas de un frame estable en cada ruta de mallas (`Device::syncs()`):
   una pasada que añade una falla ahí. Una estructura construida en espacio
   de mundo -- el nivel superior del trazado de rayos -- se mantiene mientras
   lo hace `GpuScene::placementRevision()`, así que una cámara que se mueve
   no reconstruye nada de ella.

### 1.3.1 Lo que un frame rasterizado de splats puede además guardar, y con qué puede dibujarse

Cuatro cosas van sobre el rasterizador de splats sin cambiar un frame que no pide
ninguna (la rama `neural`; `docs/decisions.md`, 11 nov, tiene lo que midió
cada una):

- **Las gaussianas de una superficie, por la más cercana** (`RenderSettings::surfaceNearest`, en
  `splat_blend.slang`): por encima de 0, las gaussianas que se siguen dentro
  de un 5 % de una profundidad son una superficie en ese píxel; lo que cubren
  es lo de la mezcla, y el color es el suyo pesado por la opacidad y por lo
  cerca que queda cada centro del píxel. Solo cambia el color: los pesos, la
  profundidad, los mattes y los lifts son los de la mezcla. `neural-scene
  shoot` y `render` lo ponen para una escena hecha de los píxeles de unos
  frames; nada más lo hace.
- **La trace** (`RenderSettings::trace`, `shaders/athenea/splat/splat_trace.slang`):
  las cuatro gaussianas de más peso de cada píxel por slot, peso y profundidad, con lo
  que no cupo en la lista y lo que cerró el recorrido. La guardan los entry points
  con trace del blend; `ReferenceRenderer` guarda la del recorrido exacto, que es
  contra lo que la mide `[trace]`.
- **Un lift** (`render/SplatLift.h`, `splat_lift.slang`): una máscara sobre un frame
  llevada a las gaussianas -- por la trace, o mientras el frame hace el blend
  (`contributionMode` 3) -- y dibujada como matte desde la trace de otro frame.
  `athenea lift` es su comando.
- **Una apariencia neural** (`render/NeuralAppearance.h`, `render/NeuralFit.h`,
  `shaders/athenea/neural/`): los colores de una nube desde un latente por gaussiana y
  un perceptrón, decodificados una vez por gaussiana visible tras su proyección
  (`SplatInstance::neural`), iluminada o no; ajustada en el dispositivo por
  `NeuralFit::step`, cuyo backward pass está escrito a mano y cuyos gradientes de
  color lleva de vuelta el blend (`contributionMode` 4); guardada junto a la
  nube como un `.athn` (`io/NeuralFile.h`). `athenea neural-fit` ajusta una y
  `athenea render --neural` dibuja con ella. Un decoder una vez por píxel
  (`RenderSettings::neuralFeatures`, `neural_pixel.slang`) está para cronometrarlo
  y nada lo ajusta.
  Una nube split (`NeuralCloud::split`) tiene dos redes, y a la primera nunca se le dice
  la vista; con `RenderSettings::neuralKeep` el rasteriser guarda esa
  primera respuesta por gaussiana (`neuralMatt`) y la vuelve a decir solo para los
  chunks de 1024 gaussianas que la nube ha sellado como cambiados (`NeuralCloud::touch`)
  o cuando las luces del frame son otras. Quien escriba los latentes de una nube
  fuera de un fit llama a `touch`.
  Un frame quieto (`RenderSettings::still`) conserva la geometría del frame anterior --
  lo que se ve, su orden, las listas de los tiles -- y ejecuta solo los kernels
  que escriben colores y el blend, para una cámara y unas nubes que no se han
  movido; el rasteriser comprueba la proyección y cada nube y si no
  dibuja el frame entero (`FrameStats::still` dice cuál hizo).
- **Una pared de luz como textura** (`render/NeuralWall.h`,
  `shaders/athenea/neural/neural_wall.slang`): las lecturas que cada gaussiana hace de la imagen
  de una pared LED -- u, v, un nivel de mip y el logaritmo de una ganancia por canal, seis
  números por lectura -- sumadas a su color tras la proyección
  (`SplatInstance::wall`), se dibuje la nube con lo que se dibuje. Las imágenes de la
  pared son pirámides en un buffer (`NeuralWall::pattern`, `picture`);
  `NeuralWall::step` ajusta las lecturas por las derivadas de la propia lectura, con el
  blend llevando el error de vuelta como hace para una apariencia neural.
  `athenea wall-fit` es su comando.
  En vez de lecturas una gaussiana puede guardar un grid: un peso por texel de un nivel
  grueso de la pared y una ganancia por canal (el `gridLevel` de `NeuralWall::start`),
  que es la forma de lo que toma una cosa mate. Una pared ajustada se hace más fina
  (`NeuralWall::finer`) para mostrar imágenes de la resolución real de la pared.
  Las nubes de las que aprende un fit son las de una malla bajo una luz cada una y deben
  seguir gaussiana por gaussiana: `scene::CloudLoader::keepFaint` conserva en su sitio
  los registros que un bake vació.
- **Una escena neural** (`io/NeuralScene.h`, `apps/athenea/src/CmdNeuralScene.cpp`):
  un directorio de piezas, cada una con sus gaussianas y su propia apariencia neural,
  bajo un manifest (`scene.json`) que el lector y el escritor enmarcan y no
  calculan. Para añadir algo que guarde una escena -- las lecturas de una pared, el
  campo de sombra de una luz -- se da a la pieza o a la escena una clave en los structs de
  `NeuralScene`, se lee con un valor por defecto para que los manifests antiguos sigan cargando, y
  se sube `kVersion` solo cuando un lector antiguo dibujaría mal la escena.
  `render/Discovery.h` (`shaders/athenea/neural/scene_discover.slang`) es de lo que
  está hecha una mirada: sella las gaussianas que las contribuciones de un frame dicen que se
  vieron, las cuenta, y devuelve una pieza con las no vistas sin
  opacidad, que es como se dibuja la escena tal como se conoce. `Discovery::fromFrame`
  (`scene_frame.slang`) crea gaussianas a partir del color y la profundidad de un frame, un
  disco por píxel que la escena no tiene ya, como los registros de un PLY de 3DGS.
  `Discovery::fromRender` (`scene_render.slang`) es la misma mirada tomada por el
  path tracer del propio motor, que le da más que una imagen: los planos de
  `technique::PathAux` (`pathGuides` en `PathTracer.cpp`) -- la normal de la
  superficie, de qué está hecha, y donde deja pasar la vista lo que hay
  detrás. Sus registros son propios (`Discovery::renderEncoding`, 26 floats)
  y se quedan en el dispositivo. Para darle a una gaussiana algo más de su superficie,
  escríbelo en `pathGuides` en un plano (sube `PathAux::kPlanes`), léelo en
  `renderPack`, y dale un campo al registro: uno que `io::SplatEncoding` nombre
  donde el loader le dé uso, o uno después de esos, que solo guarda el fichero.
  `athenea neural-scene shoot` (`CmdNeuralScene.cpp`) es el bucle: una
  pasada del render cada vez, y una mirada cuando están los caminos de una huella.
  El ancho de una gaussiana es su level of detail: aquello sobre lo que se pone
  una mirada más fina se sella como refinado y no como ido (el `only` de
  `frameSeenThrough`, en un registro propio), cada gaussiana más fina guarda en su
  registro el ancho de su padre, y `Discovery::cut` (`discoverCut`) elige una
  gaussiana o lo que se puso encima según sus anchos en pantalla, sin recorrer
  ni guardar ningún árbol.
  `render/SceneGlass.h` (`scene_glass.slang`) es lo que el vidrio macizo muestra
  desde una vista: de qué está hecha una gaussiana se reúne en la nube del corte
  junto a ella (`pbr` y `normals` como los guarda toda nube, y `matter`: lo que
  tiñe un cruce y el índice), y `see` escribe el color de cada gaussiana de vidrio
  con dos rayos lanzados por el árbol que el ray tracer de gaussianas construye
  sobre esa nube (`GaussianRayTracer::treeOf`, los recorridos de
  `rt/rt_glass.slang`). Un kernel que quiere un rayo a través de las gaussianas
  de una nube toma el árbol de ahí; no construye uno.
  Lo que `neural-scene export` entrega se elige también en el dispositivo:
  `Discovery::recordsOf` (`scene_level.slang`) reúne los registros de una pieza
  por clase -- lente, espejo, el resto -- donde un corte los dibuja, y
  `Discovery::worldWidths` es la proyección bajo la cual ese corte es un level
  of detail en las unidades de la escena, sea cual sea el ojo.
  De qué prim se hizo una gaussiana (`scene_matte.slang`) es el id Cryptomatte
  del motor en el píxel del centro de su celda, guardado junto a los registros
  de la pieza y cargado como el `crypto` de la nube: un matte por objeto es
  entonces el propio Cryptomatte del rasterizador de la escena dibujada, sumado
  sobre los ids pedidos (`Discovery::matte`). Lo que reúne las gaussianas de un
  corte reúne sus ids (`gatherPrims`); un array por gaussiana añadido a una
  escena encontrada va por el mismo camino, un fichero índice a índice y un
  gather junto a `gatherCut`.
  Un cambio en cómo una mirada crea o retira gaussianas se califica con
  `scripts/examples/neural-scene-qa`: `make_materials_stage.py` (catorce
  bolas de un material cada una) con `qa.py`, y `make_animated_stage.py` (un
  stage que se mueve) con `qa_time.py`; `qa_options.py` toma un mismo recorrido
  una vez por cada opción de `shoot`, `qa.py --frame` admite cualquier stage,
  encuadrado por el motor, y `qa_relight.py` escribe un fichero de lámparas como
  luces UsdLux sobre el stage, hace el path tracing de eso y compara ahí la
  escena dibujada con `--lamps`. Dos filas a un dB de distancia no se distinguen con
  él: de qué frame del recorrido queda cada gaussiana mueve la cifra eso mismo.
  Ejecutan el motor y ponen en una tabla lo que imprime; tanto los huecos del 14 nov como el path tracer que no se
  reiniciaba se encontraron mirando las imágenes que dejan, no por una cifra.

Un kernel que añade algo a `shaders/athenea/neural/neural_appearance.slang` lo añade a
las dos pasadas: la forward y, a mano, la backward junto a ella, y las diferencias
centrales de `[neural]` son las que dicen que las dos siguen de acuerdo.

### 1.4 Un frame, trazado

La diferencia empieza en el paso 3: `technique::PathTracer` integra desde el
mismo buffer de visibilidad, así que las dos rutas sombrean la misma
superficie construida igual, y se pueden comparar píxel a píxel. Los splats
los sigue componiendo el rasterizador sobre lo que produjo el trazador. Un
frame de solo splats lo traza entero `render::GaussianRayTracer`, cuyas dos
rutas (estructuras de aceleración por hardware, BVH por compute) comparten
`shaders/athenea/rt/rt_integrate.slang`.

Los rayos del propio path tracer -- un rebote, un rayo de sombra, los de un
horneado -- van por uno de tres caminos, y su kernel generado lleva exactamente
uno: ray queries en línea donde el dispositivo los tiene (Metal, Vulkan,
D3D12); los BVH por compute de la escena (`world::BvhScene`, recorridos por
`technique/bvh_rays.slang`) donde no los tiene y el frame los trae
(`MaterialFrame::bvh`), que es lo que hace el motor en CUDA; y un pipeline de
OptiX sólo para quien llame en un dispositivo CUDA sin darle BVH.
`PathSettings::computeBvh` toma la ruta del BVH también en un dispositivo con
rayos en línea, y así se comprueban la una contra la otra.

### 1.5 La capa de shaders

`shaders/athenea/<área>` refleja los módulos: `common`, `algo`, `scene`, `splat`,
`rt`, `points`, `reference`, `lod`, `geom`, `world`, `material`, `light`,
`technique`, `volume`, `usd`, `view`, y `test` para los kernels de
comprobación.

- **El contrato entre módulos es `common/packing.slang`**: cómo se empaquetan
  en cuatro palabras la opacidad, la escala, el cuaternión y el color DC de un
  splat, en una la normal de sombreado opcional (`packNormal`), en una la
  emisión opcional (`packRgb9e5`) y en tres las capas opcionales sobre la base
  -- specular, coat, sheen -- (`packLobes`), y en una por grupo las capas
  opcionales de las lámparas (`packRgb9e5` por `kLightLayerScale`). Todo lo
  que escribe una nube y todo lo que la lee pasa por ahí. Un buffer opcional
  de `GpuSplats` (`pbr`, `normals`, `emission`, `lobes`, `lightLayers`) se
  enlaza tenga o no la nube -- la forma en
  su lugar -- y un flag en los parámetros dice cuál.
- **El índice de un splat no es el de su registro.** La validación descarta
  lo que no se puede dibujar; `GpuSplats::origin` dice de qué registro vino
  cada splat conservado. Cualquier otra cosa que un fichero guarde por
  gaussiana y un kernel lea por splat pasa por `CloudLoader::keptOnly`, y de
  vuelta por `toRecords` para escribirse.
- **Todo splat se mezcla en luz lineal**, Rec.709 lineal, como las mallas, los
  puntos y las luces; el sRGB sólo aparece donde se enseña una imagen
  (`DisplayTransform`, OpenColorIO). Una nube dice en qué espacio están sus
  colores (`GpuSplats::linear`, `primvars:athenea:splat:linear`): los de una
  captura son el sRGB en el que se entrenó y se hacen lineales splat a splat,
  justo después de evaluar los armónicos (`common/color.slang`, `cloudLight`),
  en toda proyección -- la del rasterizador, el shade del trazador de rayos,
  las de las referencias. Nada después decodifica ni codifica un color: ni la
  mezcla, ni la reiluminación, ni un grade, ni un bake. Todo lo que copia una
  nube copia el flag.
- Un fichero declara `module <nombre>;` igual que su nombre de fichero. Un
  hermano se importa a secas (`import frame;`), otra área por su ruta con
  puntos (`import athenea.common.packing;`). Todo lo que use otro módulo va
  `public`, buffers incluidos.
- En C++ un módulo se nombra por su ruta con barras:
  `ComputeKernel::create(library, "athenea/technique/crypto_ids", "cryptoIdsPass")`.
- Un kernel que evalúa materiales tiene que recorrer sus píxeles en orden de
  quad (`atheneaQuadPixel`), porque el bump toma sus derivadas de pantalla del
  quad del hilo. Uno que los recorra en orden de raster saca el bump plano y
  nadie avisa.
- Un nodo de MaterialX que empuja un lóbulo (`atheneaPushLobe`) se añade a
  `lobesPushed` (`technique/src/MaterialPrograms.cpp`) con cuántos empuja:
  las pilas de lóbulos tienen la profundidad que pueden empujar los
  materiales del frame, y un nodo que la cuenta no conoce no empuja nada en
  ellas: sus lóbulos se descartan y nadie avisa. Una superficie cuyo grafo es
  un solo nodo (`athenea_preview_bsdf`, cinco; `athenea_open_pbr_bsdf`, once;
  `athenea_standard_surface_bsdf` y `athenea_gltf_pbr_bsdf`, ocho cada uno) se
  añade con todos los que empuja.
- El nodo único de OpenPBR Surface, el de Standard Surface y el de glTF PBR
  están escritos a
  mano a partir del nodegraph de MaterialX, y un MaterialX cuyo grafo haya
  cambiado los deja como estaban. Al actualizar MaterialX: (1) `python3
  scripts/materialx/make_surface_node_mtlx.py <raíz>/libraries` vuelve a
  escribir `shaders/athenea/material/mx/athenea_open_pbr_surface.mtlx`,
  `athenea_standard_surface.mtlx` y `athenea_gltf_pbr.mtlx` -- el grafo de MaterialX sin sus nodos BSDF
  y VDF y con el nodo único en su lugar --, y su diff enseña un nodo de los
  que leían los closures que haya cambiado; (2) se compila, para que se
  copien los shaders; (3) `athenea_material_tests "[openpbr]"`,
  `"[standardsurface]"` y `"[gltfpbr]"` compilan la superficie por las dos
  rutas (`MaterialCompilerOptions::openPbr`, `standardSurface`, `gltfPbr`) y
  comparan, en el dispositivo, las pilas de lóbulos que construyen sobre
  diecinueve, veintiséis y veinticinco juegos de parámetros, con y sin las
  marcas que pide un bake (`kAtheneaMarkLobes`). Esos tests son los que dicen
  si `athenea_open_pbr_bsdf.slang`, `athenea_standard_surface_bsdf.slang` y
  `athenea_gltf_pbr_bsdf.slang` siguen coincidiendo: una cuenta, un tipo, un flag o un valor que se aparte más de
  1e-5 los hace fallar, y la línea que imprimen dice en qué juego y cuál de
  ellos.
- Una superficie recibe su nodo único por los mismos pasos: sus lóbulos,
  pesos y marcas leídos de un módulo generado del grafo de MaterialX
  (`ATHENEA_SHADER_DUMP`) y escritos como `athenea_<superficie>_bsdf.slang`
  sobre los pasos que los nodos comparten (`athenea_surface_node.slang`: el
  empuje de un closure, el efecto de una capa y el de un multiply de color
  sobre un lóbulo); una entrada en `make_surface_node_mtlx.py` (las entradas
  del nodo, su nodedef) y en `kSurfaceNodes`
  (`material/src/MaterialCompiler.cpp`: el grafo que sustituye, su fichero,
  su variable de entorno, su opción); su cuenta en `lobesPushed`; y un caso
  de test sobre `compareRoutes` (`tests/material/test_material_compiler.cpp`)
  cuyos juegos alcancen cada lóbulo y cada combinador del grafo.
- **Un kernel del raster de splats sigue siendo WGSL.** Un atómico es un
  `Atomic<T>` (`.add`, `.max`, `.load`, `.store`), también en memoria de
  grupo, nunca `InterlockedAdd` sobre un valor normal: WGSL solo tiene
  atómicos como tipo, y la misma fuente da a Metal y a CUDA los suyos. Una
  barrera solo va bajo un control de flujo que es el mismo para todo el grupo
  -- límites desde `SV_GroupID` y no desde el píxel, una decisión sobre
  memoria de grupo leída con `workgroupUniformLoad` -- o Tint rechaza el
  kernel. `scripts/wgsl-report.py` los comprueba todos.

## 2. Las reglas, y qué evita cada una

Las reglas están en [`CLAUDE.md`](../CLAUDE.md). Aquí está el fallo del que
salió cada una, porque una regla de la que se olvida el motivo es una regla
que se discute.

**Nada de aritmética en CPU sobre datos de escena.** No es un defecto sino un
diseño: un camino por CPU que existe es un camino por CPU que se usa, y
entonces dos implementaciones se separan y la lenta se convierte en el
oráculo. Así que `SLANG_RHI_ENABLE_CPU` está apagado, la verdad de referencia
es un renderer de GPU (`render::ReferenceRenderer`), la comparación es un
kernel (`compareImages`), y un test se lee contadores, no píxeles. La CPU lee
ficheros, analiza cabeceras, descomprime y lleva cuentas.

**Los parámetros de shader se enlazan por nombre.** Enlazar por slot es contar
slots, y contar slots es como salieron los bugs de la D30 de openFXplayer: un
parámetro añadido en medio de una estructura mueve a todos los de después, y
nada deja de compilar. `cursor["nombre"].setBinding(...)` falla en voz alta.

**Un `import` nombra su módulo entero.** `import athenea.rt.rt_common;`, nunca
`import rt_common;` desde un fichero vecino. Slang distingue las dos grafías
por nombre y solo las hace un módulo por el fichero donde las encontró; con
sus módulos binarios guardados en una carpeta propia (`ATHENEA_MODULE_CACHE`)
se encuentran en ficheros distintos, el módulo se carga dos veces y cada nombre
que trae es un "ambiguous reference" -- 169 de los 189 casos de la batería usd
la noche en que la caché se pasó por ella por primera vez. El test
`shader_imports_whole` falla con un import sin calificar.

**Un struct que una función de shader solo lee se recibe `__constref`.** Slang
entrega un parámetro normal por copia: el struct entero se copia a una local
antes de cada llamada, y un kernel que lleva uno grande -- una pila de
lóbulos, un estado de shading, las entradas de un material, el registro de
una luz -- gasta su tiempo copiándolo (el path tracer: de 17,1 s por rebote a
7,1 s, la misma imagen). Una función que cambia su parámetro como copia de
trabajo lo deja normal (`atheneaPushLobe`): Slang no rechaza una escritura en
un parámetro `__constref`, el compilador de Metal sí, y otro backend puede
escribir en la variable del llamador.

**Un kernel guarda en la memoria de un hilo solo lo que vuelve a leer.** Un
struct local es memoria del hilo, y un kernel que hace shading tiene ahí
varios de los más grandes que hay (un estado de shading es una pila de
lóbulos y lo que el camino vuelve a leer de las entradas de un material,
1,2 KB). También es lo que un kernel copia: los rebotes del path tracer fueron
un quinto más rápidos cuando un lóbulo pasó de 224 bytes a 128 en Metal -- un
`float3` junto a un `float` es ahí un `float4`, leído a través de propiedades
(el `Lobe` de `lobes.slang`), porque Metal da a un `float3` dieciséis bytes
propios. Así que un estado se escribe donde se guarda, no en una local que
luego se copia, y `scripts/kernel-memory.py` dice lo que guarda cada kernel
generado (sección 3.2).

**A un kernel que hace shading se le exige dibujar lo mismo dos veces, y un
cambio en uno no está bien hasta que lo hace cada variante suya.** En Metal un
cambio que no altera ningún significado ha hecho que un kernel dibuje otros
valores: los fotogramas del path tracer diferían de una ejecución a otra en
una escena de materiales OpenPBR, una tira de píxeles del ancho de un grupo
SIMD aquí y allá, y una línea que no cambiaba nada lo convertía en medio
fotograma; un `Found` puesto a cero donde se declara, y más tarde la copia
elegida entre dos de ellos sustituida por una escritura, hicieron que el
kernel con medios dibujara basura mientras el kernel sin ellos dibujaba la
misma imagen bit a bit. No es el tamaño de lo que guarda un hilo: un array de
128 KB en la memoria de un hilo se lee como se escribió y a 256 KB Metal
rechaza el pipeline (`athenea_gpu_tests "[threadmemory]"`), donde estos
kernels guardan de 15 a 35 KB (`docs/decisions.md`, «What a thread's memory
bears» y «A lobe of 128 bytes»). Del kernel con medios se conoce la clase de
causa y no el sitio: lee una local que nadie escribió. Con el compilador de
Apple inicializando todas las locales (`ATHENEA_METAL_LOCALS=zero`) ese kernel
sale bien a cualquier nivel de optimización y desde cualquiera de los dos
textos, y una escena con niebla dibujada por una compilación de otra
disposición es la misma imagen tres veces donde difería en 6.200 píxeles de
129.600; ningún inicializador suelto en el texto del propio
kernel lo consigue, y las matemáticas rápidas, el nivel de optimización y la
validación de Metal solo lo mueven de sitio (`docs/decisions.md`, «The kernel
with media reads an undefined local»). Así que una local no se pone a cero
«por si acaso» -- un inicializador que arregla una disposición no es un
arreglo --, y `athenea_usd_tests "[repeat]"` dibuja con cada kernel que hace
shading -- los caminos con y sin un medio, el raster, las guías, un bake --
desde dos renderers y pide que no difieran en un bit, junto a los tests que
atan cada uno a su forma cerrada.

**Lo que gana el kernel del path tracer se deja fuera del que lleva medios
hasta que `[repeat]` pase con ello dentro.** La elección de una luz por su
alcance y por lo que se ha visto de ella (`reachOn()`, 4 dic) dibuja una sola
imagen dos veces en el kernel sin medios, y en el kernel con medios dos
ejecuciones de un frame a través de una niebla se separaron en miles de
floats; cuál de las dos cosas es -- lo que aguanta la memoria de un hilo, o
algo propio de las cuentas que solo ese kernel enseña -- no se buscó. Una
constante la deja fuera (`!kVolumes`): el kernel con medios es el texto que
era. Quien añada al kernel ejecuta `[repeat]` antes que nada, y
guarda de la misma forma lo que ese kernel no aguante.

**`ATHENEA_METAL_LOCALS=zero|pattern` distingue una local indefinida de una
causa real.** Es un discriminador para quien desarrolla, leído donde se crea
el dispositivo (`modules/gpu/src/Device.cpp`) y apagado salvo que se pida: en
Metal todos los kernels se compilan con `-ftrivial-auto-var-init`, con sus
locales a cero o con un patrón antes de escribirse. Un kernel que cambia entre
dos cargas, o con una edición sin significado, y que sale bien e igual dos
veces con `zero` lee una local indefinida; uno que sigue cambiando tiene otra
causa (el Sponza plano con el caballero de cristal sigue cambiando un píxel
entre cargas con él, de causa desconocida). No es una forma de ejecutar: a la
escena de materiales le costó un 8 % por vista y al Sponza plano con cristal
cinco minutos de compilación donde eran 50 s. La caché de shaders no sabe
nada de él, así que pide un `ATHENEA_SHADER_CACHE` vacío. Y Vulkan y CUDA no
tienen esa red: un kernel tiene que estar bien sin ella.

**Una escena con medios compila todos sus kernels con las locales
definidas.** Desde el primer volumen que una escena entrega al motor, su
`ShaderLibrary` enlaza cada kernel con `-ftrivial-auto-var-init=zero` en
Metal (`ShaderLibrary::defineLocals`, que pide `Engine::setVolume`), y el
módulo de dispatch de los materiales toma otro nombre, de modo que los
kernels que se llaman como él se hacen de nuevo. Un kernel enlazado así se
compone con un módulo de un solo export (`athenea_locals_defined`) y es para
la caché de shaders otro programa que el enlazado sin ello. Es el
interruptor de arriba, limitado a las escenas cuyos frames lo necesitan: el
kernel con medios compilado así él solo (`definedLocals` de `loadSource`)
seguía separándose entre dos cargas, y también con los kernels de los
materiales a su lado; el frame de `[repeat]` a través de una niebla sale bit
a bit con todos los kernels de la escena compilados así
(`docs/decisions.md`, «A stage with media has every kernel compiled with its
locals defined», que recoge lo que cuesta). Una escena sin medios compila lo
que compilaba. Un kernel que su dueño hizo antes de llegar el primer volumen
se queda como se enlazó.

**Un test que mide tiempo sale del segundo plano.** Un test lanzado por un
trabajo que corre en segundo plano (`taskpolicy -b`, como los de la cola de
la GPU) ve sus temporizadores retrasados decenas de milisegundos, y uno que
pide despertar dentro de un milisegundo falla solo por eso.
`platform::leaveBackground()` devuelve el proceso a la banda de primer plano
donde lo pusieron en segundo plano, y no hace nada en otro caso; los tests
del reloj de frames lo llaman al empezar.

**`Result<T>` y `ATHENEA_TRY`, sin excepciones.** Un renderer que lanza a través
de un command buffer deja el dispositivo en un estado que nadie sabe
describir. Donde una dependencia lanza — OpenUSD lo hace — la excepción se
captura en el borde de ese módulo y se convierte en un `Error`.

**El sistema operativo vive en `core/Platform`.** Cada llamada al sistema que
hace el motor fuera de sus dependencias está detrás de una cabecera, así que
el port a Windows tiene un fichero por el que empezar y no una búsqueda. El otro sitio
donde se llama a un framework es el códec de vídeo hardware
(`modules/video/src/VideoToolbox.mm` en Apple, `modules/video/src/Nvenc.cpp`
y `Nvdec.cpp` en las demás plataformas, con los puntos de entrada del driver
de CUDA que comparten en `Cuda.h`): el codificador y el decodificador son
entrada y salida de función fija, como leer un fichero, y la imagen
decodificada se pasa al dispositivo como una textura donde la dejó el
decodificador (en CUDA, copiada en el dispositivo a una: un array de CUDA no
puede ser un alias de memoria lineal); nada ahí calcula sobre un valor. NVENC,
NVDEC y el driver de CUDA no se enlazan:
se abren en tiempo de ejecución con `platform::SharedLibrary` (el modo de
llegar a cualquier biblioteca de driver que el motor no enlaza), con los
tipos de la API tomados de las cabeceras MIT incluidas en
`third_party/nv-codec-headers`. Un
fichero que un comando escribe para que otro paso lo lea se escribe con
`platform::writeAtomically`: con un nombre parcial a su lado, renombrado al
completarse, así que un fallo no deja medio fichero con el nombre pedido.

**aofx solo cambia de manera aditiva.** Los bundles de openFXplayer tienen que
seguir cargando, así que las cabeceras del SDK se copian literales de su
propio repositorio y las congela `aofx_sdk_manifest`, que calcula el hash de
cada una y falla ante cualquier edición, alta o baja. Un parámetro se añade
apilando un `ParamDesc`, nunca cambiando uno.

**Un Slang, un slang-rhi, un TBB.** Dos TBB en un proceso son dos pools de
hilos peleándose por los mismos núcleos, y es invisible hasta que algo va
misteriosamente lento. `athenea info` los cuenta y el test `single_tbb` afirma la
cuenta.

**`docs/decisions.md` se actualiza con el cambio.** El registro es lo que hace
discutible una decisión un año después: qué se decidió, contra qué, cuánto
midió, qué no está hecho.

## 3. Trabajar en el árbol

### 3.1 Compilar y probar

```sh
cmake --preset macos-arm64-debug && cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug                     # todos los tests, uno a uno
ctest --test-dir build/macos-arm64-debug -R lod      # los que casan con el nombre
build/macos-arm64-debug/bin/athenea_lod_tests "chunks*"  # un caso, o una [etiqueta]
cmake --build build/macos-arm64-debug --target athenea_render_tests
```

Los requisitos, sus versiones y prefijos, y los cuatro presets están en el
*Building* del README. Los tests corren uno a uno porque comparten una GPU:
cada preset de test pone `jobs: 1`, y correr dos suites a la vez es como un
tiempo deja de significar nada.

**La puerta TX.** Un cambio en el sombreado o en la conversión pasa la puerta
antes que nada: `ctest -L tx_gate` (y `tx_conversions_render_like_the_mesh`,
cuya bola de vidrio también se compara con el primer transfer). Convierte el
peón del OpenChessSet bajo su cielo de taller (`ATHENEA_BENCH_DIR`) y el
Corvette (`ATHENEA_ASSETS_DIR`, con la etiqueta `slow`) con `--transfer` y con
el primer transfer, mediante `--validate`, y falla donde un material sale más
de un 5% peor en TX (`tests/regress/tx_against_first.cmake`); sus imágenes
GT|malla|nube quedan en `build/<preset>/tests/tx_gate`. Una máquina sin esos
recursos se lo salta.

**La puerta de materiales.** `bench/matx` mide TX material a material sobre
el shader ball de MaterialX: todos los ejemplos de MaterialX de las familias
OpenPbr, StandardSurface y DisneyPrincipled (fase 1) y los ejemplos de
OpenPBR de la propuesta 086 (fase 2, descargados de un commit fijo), cada uno
ligado a toda la bola sobre un suelo gris, convertidos con `--transfer` y
medidos con `--validate` bajo el cielo autoshop y goegap. Las escenas
generadas, la bola convertida y las descargas no están en git; los scripts
las rehacen en la CPU:

```sh
cd bench/matx
python3 build_ball.py && bash fetch_phase2.sh && python3 build_stages.py   # CPU
MATX_BIN=../../build/<preset>/bin/athenea python3 run_matx.py --phase 1     # GPU, reanudable
python3 report_matx.py                                                      # tablas, hojas de contactos
python3 compare_matx.py                                                     # frente a baseline.csv
```

`ctest -L matx` ejecuta seis, uno por clase de lóbulo, bajo los dos cielos
(unos diez minutos) y falla donde el relMSE de TX es más de un 5% peor que
en `baseline.csv` o la razón de medias de un canal se ha movido más de 0,05.
`matx_sampled` (misma etiqueta) convierte los cinco cuyo color base solo
puede decir el material -- ladrillo, latón, madera, mármol, ónice, cobre -- y exige
que conserven su color frente a la malla trazada (`check_sampled.py`). Un
metal entre ellos se juzga solo por su tono mientras su nivel espera la luz
de TX bajo un sol compacto: cada canal sobre el verde a menos de un 5 % del
GT en dos ventanas fijas de la bola (el lado del cuerpo que mira al cielo y
el núcleo del hueco; las medias son las del efecto Measure), y la regla de
1,25 de la media donde cada canal es al menos 0,70 del GT -- por debajo se
lista como pendiente del nivel de TX y no falla. Una ventana queda pendiente
igual donde su propio nivel está por debajo de 0,90 del GT (el tono se mueve
con el nivel ahí) y cuenta en otro caso.
`METAL_LEVEL_WAITS_ON_TX` devuelve los metales a la regla completa cuando
llegue el arreglo de TX.
`compare_matx.py --write-baseline` reescribe la referencia a partir de un
barrido (con `--gate`, solo los seis materiales del gate); cambia en el
commit cuyo efecto registra. `MATX_MX_RESOURCES`,
`MATX_AUTOSHOP`, `MATX_WORK` y `MATX_OUT` dicen dónde están las entradas y
adónde van las salidas (`matx_common.py`). El GT trazado se guarda por
material y cielo, con una clave de la escena, el cuadro, los caminos y los
shaders del path tracer, así que cada ejecución se mide frente al mismo GT;
`GT_EPOCH` en `matx_common.py` lo sube el commit que cambia el C++ del path
tracer.

### 3.2 Un cambio de solo shader

Los shaders se compilan en ejecución, no van dentro del binario, así que un
cambio en un `.slang` que ya existe necesita el paso de copia que hace
cualquier build y ninguna recompilación de C++. Un fichero de shader **nuevo**
necesita reconfigurar CMake, porque el glob que los copia es
`CONFIGURE_DEPENDS`.

Un fichero no se copia tal cual: `nanovdb/PNanoVDB.h`, que incluyen los
shaders de volumen, viene del prefijo de USD a través de
`cmake/PatchPNanoVDB.cmake`, que lee su tabla de constantes de tipo de grid
a través de una función indexada solo con literales. Indexada
dinámicamente, Slang deja esa tabla como un array en la pila de un hilo de
Metal, y los kernels que guardaban varias dibujaban valores erróneos. Una
comprobación con `slangc` contra la cabecera del propio prefijo no compila,
por tanto, lo que compila el motor; para eso, `-I` debe apuntar a
`build/<preset>/shaders`.

Para comprobar que un shader compila sin compilar nada más:

```sh
~/tools/slang/bin/slangc shaders/athenea/<dir>/<fichero>.slang -I shaders \
    -target metal -entry <entry> -stage compute -o /dev/null
```

Para WGSL, lo que compila un navegador, `-target wgsl` hace lo mismo con un
kernel, y `scripts/wgsl-report.py --markdown` con todos los kernels del raster
de splats y del efecto Measure a la vez: si compila cada uno, sus storage
buffers y sus bytes de workgroup frente a los límites de la web, y los
veredictos de Naga y de Tint (Tint por el backend nulo de Dawn,
`scripts/wgsl-tint.cpp`). Todo en la CPU. Naga solo no basta como
comprobación: aceptó una barrera bajo una rama sobre memoria de grupo que Tint
rechaza.

**El visor web** (`docs/operations.es.md` 3.6) es `web/` -- la página, el
motor y sus módulos en JavaScript -- y los kernels que despacha:
`shaders/athenea/web/` para los que en nativo pasan de los límites de la web
(decodificación, los registros SPZ, proyección, blend, presentación, el
reordenado y la lista del LOD), y los del propio motor para el resto (prefijo,
compactación, el radix por trozos, gather, emisión, rangos, caja, la
construcción y el corte del LOD), compilados por `scripts/web-kernels.py`. Un
módulo es `web/lib/modules/<id>.js`: su manifiesto (los campos de la 081:
tier, requires, arenas, ganchos, flags, ui) y sus ganchos (`load`, `prepare`,
`set`, `after`, `stats`, `dispose`); uno nuevo se añade a `MODULES` en
`lib/engine.js` y sus kernels a la lista del script. `lib/engine.js` repite el
orden de `TileRasterizer::render`, `RadixSort::sort` (la ruta por trozos),
`PrefixSum::apply` y `LodBuilder::build` hasta que W-host sea el C++ del motor
en wasm: un cambio en un dispatch de allí, o en un kernel que usa la web (los
nombres de sus vinculaciones, su uniform), es también un cambio aquí, y `node
check.mjs` sobre un directorio reconstruido dice si siguen de acuerdo. Corre en
la CPU sobre un sustituto de WebGPU que valida lo que valida un navegador y no
calcula nada.

Los shaders generados — los materiales, los kernels de sombreado y de path
tracing — los escribe `ATHENEA_SHADER_DUMP=<dir>`, y compilan con `slangc -I
shaders -I <dir>`, que es como se mide el tiempo de compilación de un kernel
fuera del proceso. `scripts/kernel-memory.py <dir>` lee del mismo volcado lo
que cada kernel guarda en la memoria de un hilo, sin dispositivo: slangc a
Metal, el front end de Apple a LLVM IR (`xcrun metal -S -emit-llvm`), y cada
local que sigue siendo memoria, sumada -- la de la entrada, la cadena de
llamadas más profunda y todas las funciones que alcanza (`-v` lista las
mayores y lo que contienen).

### 3.3 Mirar dentro de una ejecución

| Variable | Qué hace |
|---|---|
| `ATHENEA_SHADER_DUMP` | escribe cada módulo Slang generado en ese directorio |
| `ATHENEA_MTLX_DUMP` | escribe el documento MaterialX que se le da al generador, uno por material |
| `ATHENEA_OPENPBR_GRAPH` | con cualquier valor: OpenPBR Surface se compila desde el grafo de nodos BSDF del propio MaterialX en vez de desde el nodo único del motor (`athenea_open_pbr_bsdf`), para comparar las dos rutas en una misma compilación (imágenes y tiempos; `athenea_material_tests "[openpbr]"` compara sus pilas de lóbulos sin ella, mediante `MaterialCompilerOptions::openPbr`, a la que da valor cuando quien llama deja la elección al entorno) |
| `ATHENEA_STANDARD_SURFACE_GRAPH` | lo mismo para Autodesk Standard Surface: el grafo de MaterialX en vez del nodo único del motor (`athenea_standard_surface_bsdf`); `athenea_material_tests "[standardsurface]"` compara los dos sin ella, mediante `MaterialCompilerOptions::standardSurface` |
| `ATHENEA_GLTF_PBR_GRAPH` | lo mismo para glTF PBR: el grafo de MaterialX en vez del nodo único del motor (`athenea_gltf_pbr_bsdf`); `athenea_material_tests "[gltfpbr]"` compara los dos sin ella, mediante `MaterialCompilerOptions::gltfPbr` |
| `ATHENEA_SHADOW_DEBUG` | loguea los mapas de sombra de nube: emisores, luces, texels, transmitancia media |
| `ATHENEA_VISIBILITY_DEBUG` | loguea los factores de visibilidad por partes |
| `ATHENEA_CUDA_LDG` | `=1` deja en su sitio el camino de caché de solo lectura de CUDA, reproduciendo un defecto que el prelude normalmente esquiva |
| `ATHENEA_OPTIX_INCLUDE` | las cabeceras de OptiX que se le dan a nvrtc, por encima de la ruta de compilación |
| `ATHENEA_TEST_DUMP` | un directorio para las imágenes que vuelcan los tests; sin él no vuelcan nada |
| `ATHENEA_VIEW_SWITCH_AT` | `=N`: el viewer cambia de técnica en el frame N, como haría un clic, para ejecuciones `--frames` reproducibles |
| `ATHENEA_VIEW_ORBIT` | `=R`: la cámara libre del viewer gira R radianes alrededor de su objetivo en cada frame, como haría un arrastre, para medir una cámara en movimiento con `--frames` |
| `ATHENEA_STAGES` | `=1`: una línea por frame rasterizado de splats diciendo adónde fue -- commit, visibilidad por partes, proyección, recuentos, orden por profundidad, emisión, orden por tile, blend -- y, con mallas, una línea para la capa de mallas -- su preparación y dentro de ella el mapa de sombra de las nubes, visibilidad, direcciones de lóbulo, rayos de sombra, sombreado, los domos leídos prefiltrados --; esperando cada etapa, así que el frame es más lento |
| `ATHENEA_SYNC_TRACE` | `=1`: una línea cada vez que el host espera al dispositivo -- un batch enviado y esperado, un buffer leído de vuelta, un buffer creado con datos donde esa copia espera (CUDA, más de 16 MiB) -- con el fichero y la línea que lo pidió; un frame estable de mallas espera una vez |
| `ATHENEA_PORTABLE_SORT` | `=1`: todo radix sort toma las pasadas por trozos, como antes de la ruta por tiles; para apartar la ruta por tiles de un backend |
| `ATHENEA_ORACLE_*` | las entradas del oráculo de Storm en paralelo; son siete, documentadas donde el test las lee |
| `HDX_MSAA_SAMPLE_COUNT` | tiene que ser `1` para el oráculo de Storm; ctest lo pone, y el test falla explicándolo si no |

`ATHENEA_BACKEND` corre toda la suite sobre un backend: `cuda`, `vulkan`, `metal`,
`d3d12`. Sin ella el dispositivo de un test es el orden de dibujo de la plataforma,
que en Windows empieza por Vulkan; un dispositivo que vayan a compartir gpe o
los códecs de NVIDIA se pide con `gpu::DevicePurpose::Shared` (allí CUDA
primero), como hacen `gpu_host::Context` y los comandos de vídeo.

### 3.4 Una release

Una versión es la línea `project()` y una entrada de `CHANGELOG.md`, con la
etiqueta `vX.Y.Z` en `main` (con las reglas del propio changelog). Sus
ficheros se compilan del commit etiquetado en cada sistema, desde el árbol de
compilación de un preset release:

| Paso | macOS | Linux | Windows |
|---|---|---|---|
| archivo | `scripts/package.sh <build> <out>` (`.zip`) | `scripts/package.sh <build> <out>` (`.tar.gz`, necesita `patchelf`) | `scripts\package.ps1 <build> <out>` (`.zip`); el paquete por usuario es `cpack` sobre la instalación (3.6) |
| instalador | `scripts/installer-macos.sh <carpeta>` (`.pkg`) | `scripts/installer-linux.sh <carpeta>` (`.deb`) | `scripts\installer-windows.ps1 <carpeta>` (`.exe`, Inno Setup 6) |
| add-on de Blender | `scripts/package-blender-addon.sh` desde `macos-arm64-blender` | `scripts/package-blender-addon.sh` desde `linux-x86_64-blender` (`BLENDER_LIB`) | `scripts\package-blender-addon.ps1` desde `windows-x64-blender` (`BLENDER_DIR`) |

`ATHENEA_CUDA_RUNTIME` nombra el runtime de CUDA que lleva el archivo. En
Linux es una carpeta con `lib/` (`libnvrtc.so` entre sus bibliotecas, el
nombre que pide slang-rhi) e `include/`; el paquete lleva las dos y el motor
apunta `CUDA_PATH` a él, como en Windows, y sin ella las bibliotecas salen del
toolkit del build sin cabeceras. En Windows es una carpeta con `bin\` e
`include\`, como los archivos redistribuibles
de NVIDIA de NVRTC, nvJitLink y cudart descomprimidos juntos; sin ella las DLL
del runtime salen del toolkit que usó la compilación, sin cabeceras, y una
máquina sin toolkit no puede abrir CUDA. `ATHENEA_DXC` nombra una carpeta con
`dxcompiler.dll` y `dxil.dll` de DXC, con los que D3D12 compila los kernels,
y las licencias de esa release de DXC (`LICENSE-MS.txt`, que permite
distribuir `dxil.dll`, `LICENSE-LLVM.txt`, `LICENCE-MIT.txt`); el archivo los
lleva de ahí, y se para si falta alguno. `package.*` copia las bibliotecas de los prefijos que encontró la compilación
(`CMakeCache.txt`) y hace sus rutas relativas a cada programa: `rpath`
`@executable_path/../lib` en macOS (y firma ad hoc), `$ORIGIN/../lib` en
Linux, cada DLL junto a los programas en Windows. La release se publica con
`gh release create vX.Y.Z` y los nueve ficheros.

### 3.5 Otra máquina

`scripts/remote-test.sh user@host [preset] [rama]` empuja la rama, compila y
corre la suite allí, y trae `LastTest.log` de vuelta a
`build/remote/<preset>/`. El host es el primer argumento o `ATHENEA_REMOTE`, y
el checkout allí es `ATHENEA_REMOTE_DIR` (por defecto `~/athenea`). Extrae del log los mensajes de skip, porque un skip
no es un pass.

### 3.6 La instalación

`cmake --install` dispone el prefijo como está dispuesto el árbol de build --
`bin/`, `plugin/usd/`, `aofx/`, con los shaders en `share/athenea/shaders`
donde el árbol tiene `shaders/` --, así que cada ruta por la que busca el
código es relativa a la imagen que busca y vale para los dos (operations.md
§1.1 tiene la tabla). Las reglas están junto a lo que instalan: los programas
en `apps/*/CMakeLists.txt`, hdAthenea y los schemas en `modules/usd`, los
bundles en `AofxBundle.cmake`, los shaders, `genlock-cli` y los ficheros de
licencia en el nivel superior. Un fichero que un binario lee en tiempo de
ejecución necesita por tanto tres cosas en el mismo commit: una regla de
instalación, una búsqueda desde `platform::executableDir()` o
`platform::moduleDir()` que lo encuentre en las dos disposiciones
(`gpu::findShaderDirectory` pregunta por `shaders` y luego por
`share/athenea/shaders` en cada nivel; las órdenes que cargan bundles
preguntan por `<exe>/../aofx` antes que por los del árbol de build), y su
línea en esa tabla. Las bibliotecas del toolchain no se
copian: `INSTALL_RPATH` empieza en `<prefijo>/lib`, luego `SLANG_ROOT` (Slang
se carga en tiempo de ejecución, así que nada lo enlaza), luego lo que añade
`CMAKE_INSTALL_RPATH_USE_LINK_PATH` -- los directorios de USD, OIDN y
OpenColorIO contra los que se enlazó el binario. El `BUILD_RPATH` de un
programa empieza con la misma entrada `<prefijo>/lib`, porque en macOS la
instalación reescribe solo las entradas que difieren y añade las nuevas al
final.

Cada regla posterior a las dependencias es del componente `athenea`
(`CMAKE_INSTALL_DEFAULT_COMPONENT_NAME`, definido antes de la primera),
porque las dependencias de FetchContent traen reglas propias (las cabeceras y
las configuraciones de CMake de expat) que un paquete no debe llevar;
`cmake/Package.cmake` empaqueta solo ese componente (`CPACK_COMPONENTS_ALL`,
un ZIP). En Windows añade lo que cargan los programas:
`cmake/InstallRuntime.cmake`, un script de instalación, copia las DLL del
toolchain, `lib/usd`, `plugin/usd` de OpenUSD y `libraries` de MaterialX,
NVRTC y nvJitLink de CUDA y los ficheros de licencia de cada uno, e
`InstallRequiredSystemLibraries` el runtime de MSVC después de ellos; luego
el script ejecuta `file(GET_RUNTIME_DEPENDENCIES)` (dumpbin) sobre los
programas instalados, hdAthenea y los bundles, y hace fallar la instalación
ante una DLL que no se resuelve ni en `bin/` ni bajo la carpeta de Windows.
Una DLL que se carga por nombre en tiempo de ejecución, que no aparece en
ninguna tabla de importaciones (el compilador de Slang, NVRTC, los
dispositivos de OIDN), se copia por su carpeta o su patrón, y la comprobación
nunca la encuentra: una nueva necesita su línea en ese script.
`packaging/windows/` contiene lo que el paquete lleva en su raíz --
`install.ps1`, `uninstall.ps1`, `INSTALL.md` --, y
`ATHENEA_PACKAGE_BLENDER_ADDON` nombra el zip del add-on
(`scripts/package-blender-addon.ps1`, desde un build `windows-x64-blender`)
que se lleva en `blender/`. Los dos instaladores se mantienen separados a
propósito: `install.ps1` escribe solo el entorno del usuario
(`HKCU\Environment`) y anota lo que escribió en `<prefijo>\install.json`, que
`uninstall.ps1` deshace; el de Inno Setup (3.4) instala para la máquina. Un
programa de instalación para la ruta por usuario sería WiX o Inno Setup con
`PrivilegesRequired=lowest`, sobre la misma carpeta.

## 4. Cómo se añade algo

### 4.1 Un kernel

1. Escribe `shaders/athenea/<área>/<nombre>.slang`: `module <nombre>;`, los
   buffers que declara, un `ConstantBuffer<Params>`, y `[shader("compute")]
   [numthreads(...)] void <entry>(uint3 tid: SV_DispatchThreadID)`. El entry
   no puede llamarse `main`; Metal lo reserva.
2. `gpu::ComputeKernel::create(library, "athenea/<área>/<nombre>", "<entry>")`.
3. Despáchalo con **hilos**, no con grupos — la cuenta de grupos sale del
   `[numthreads]` reflejado, así que el kernel se comprueba los límites él
   mismo:

```cpp
kernel.dispatch(batch, {count, 1, 1}, [&](rhi::ShaderCursor cursor) {
    cursor["positions"].setBinding(cloud.positions.rhi());
    cursor["params"]["count"].setData(count);
});
ATHENEA_TRY(batch.submit(true));
```

Todo nombre que declare el shader tiene que estar enlazado, lo lea o no esta
vez. Para eso están los buffers de relleno del rasterizador.

### 4.2 Un test

Añade fuentes a un `athenea_test(...)` de `tests/CMakeLists.txt`, o crea uno. El
helper enlaza Catch2, depende de la copia de shaders, pone `ATHENEA_SHADER_DIR` y
registra los casos. Una etiqueta por binario: `gpu` (la de por defecto), `gpe`
(necesita el dispositivo de gpe), `display` (necesita ventana), para que una
máquina que no tenga una los excluya por etiqueta en vez de leer sus skips
como aprobados.

En el cuerpo del test:

```cpp
ATHENEA_REQUIRE_GPU(gpu);                        // o SKIP("no GPU device")
gpu::Buffer stats = test::uintBuffer(*gpu->device, 8, "check.stats");
gpu::ComputeKernel check = test::kernel(*gpu, "athenea/test/thing_check");
// despacha, envía, y lee contadores — nunca píxeles
std::array<uint32_t, 8> row = test::reduceStats(*gpu, stats, rows);
```

Un test de algo que comparte el dispositivo con gpe o con los códecs de vídeo
(NVENC, NVDEC) usa `ATHENEA_REQUIRE_SHARED_GPU(gpu)`: el dispositivo que abren
esos programas (`DevicePurpose::Shared`), CUDA en Windows, donde el dispositivo
de los tests es Vulkan.

`test::dumpPpm` y los volcados a EXR escriben solo cuando `ATHENEA_TEST_DUMP`
nombra un directorio, y no se afirma nada sobre ellos: son para que los mire
una persona.

La primera etiqueta es el área (`[render]`, `[usd]`, `[technique]`), y el
resto la estrechan (`[crypto]`, `[mis]`, `[chi2]`).

### 4.3 Una AOV

Cinco sitios, y un nombre que falte en cualquiera de ellos falla en silencio:

| Dónde | Qué añadir |
|---|---|
| `modules/usd/src/Engine.h` | un valor en `enum class AovKind` |
| `modules/usd/src/Engine.cpp`, `Engine::aovView` | dónde vive en el dispositivo: buffer, tipo de fuente, stride, offset |
| `modules/usd/src/RenderPass.cpp` | del token de Hydra (o su prefijo) a `AovSource`, y qué tiene que calcular el frame en `AovRequest` |
| `modules/usd/src/RenderDelegate.cpp`, `GetDefaultAovDescriptor` | el formato que reserva Hydra y su valor de limpieza. Si falta aquí, el buffer no se reserva nunca |
| `modules/usd/src/StageRenderer.cpp`, `displaySource` | del nombre a un `DisplaySource::Kind`, para `athenea view --aov` y la vista previa de MCP |

Otros dos sitios llevan la lista como prosa y envejecerán sin avisar: la
cadena de ayuda de la herramienta MCP en `modules/mcp/src/Tools.cpp`, y el
comentario sobre `StageRenderer::displaySource`.

### 4.4 Un schema codeless

Dos ficheros escritos a mano, sin C++ generado:

- `modules/usd/schemas/generatedSchema.usda` — la clase, en la forma en que la
  escribe `usdGenSchema`. Cada propiedad es un `primvars:athenea:*` para que
  herede hacia abajo y el delegate la lea como primvar.
- `modules/usd/schemas/plugInfo.json` — una entrada en `Types` con
  `schemaKind: "singleApplyAPI"` y `bases: ["UsdAPISchemaBase"]`.

Los dos se copian junto a `hdAthenea` en
`<build>/plugin/usd/atheneaSchemas/resources/`, así que un `PXR_PLUGINPATH_NAME`
encuentra el delegate y los schemas juntos. El adaptador de prim que lee los
primvars nuevos va en `modules/usd/src/`.

### 4.5 Un módulo

Añádelo a `modules/CMakeLists.txt` **en orden de dependencia** y dale
`athenea_add_module(<nombre> SOURCES ...)`. Sus cabeceras públicas van en
`modules/<nombre>/include/athenea/<nombre>/`, las privadas junto a sus fuentes.
Escribe el comentario de cabecera que va a ser su especificación: la tabla del
§1.1 de este documento es el índice de esas cabeceras, y un módulo sin una es
un módulo que nadie puede leer.

### 4.6 Un subcomando

`apps/athenea/src/Cmd<Nombre>.cpp` con un `void add<Nombre>(CLI::App&)`, declarado
en `Commands.h` y llamado desde `main.cpp`; el fichero va a la librería
`athenea_commands` (`apps/athenea/CMakeLists.txt`), sobre la que el programa
`athenea` es `main.cpp` y que también enlaza `athenea-mcp`. Las opciones se registran en el
subcomando y se leen en su callback; un error se imprime en stderr y el
callback lanza `CLI::RuntimeError(1)`. Y luego se documenta: una opción que no
esté en [`operations.es.md`](operations.es.md) no existe para quien ejecuta el
motor.

Un comando imprime con `cli::out` y `cli::err` (`Output.h`), con el formato
de printf, no con `std::printf`: en el binario son stdout y stderr, y
ejecutado dentro de otro proceso van al sumidero de ese host. `athenea
mesh2splat`, `athenea flatten`, `athenea compare`, `athenea neural-scene`,
`athenea convert` y `athenea aofx` también se compilan dentro de hdAthenea cuando
`ATHENEA_HYDRA_COMMANDS` está activo (lo está por defecto en la compilación
para Blender): `Embedded.cpp` exporta `athenea_embedded_abi()` (3), y
`athenea_mesh2splat`, `athenea_flatten`, `athenea_compare`,
`athenea_neural_scene`, `athenea_convert` y `athenea_aofx`, cada uno `(argc, argv, sink, user)`: los argumentos del
comando sin `athenea <comando>`, que devuelve su código de salida (2 si ya
hay otro comando en curso, 4 si se le paró) y manda sus líneas a
`sink(error, text, user)`. `athenea_request_cancel()` pide desde cualquier
hilo que el comando en curso pare: un comando mira con
`cli::cancelRequested()` entre sus lotes (mesh2splat entre los trozos del
transfer y entre niveles de detalle) y falla con `ErrorCode::Cancelled`; la
marca se borra cuando empieza el siguiente comando. Un bucle largo de un
comando que ejecuta un host mira también. Así es como un host con un USD
propio (Blender) convierte sin cargar un segundo: el stage que lee y escribe
es el USD del plugin, que es el del host. hdAthenea compila entonces
`StageRenderer`, `Export`, `MeshStage`, `ShadowCatcher` y `BindingPurposes`
junto a las fuentes del delegate, y enlaza `aofx_host` y CLI11.

### 4.7 Un plugin aofx

Un bundle bajo `plugins/<nombre>`, compilado con el helper de CMake del SDK.
El efecto declara sus entradas y sus parámetros y recibe imágenes y números —
no ve USD, ni una escena, ni una API de dispositivo, que es justo por lo que
el mismo binario corre en openFXplayer. `athenea mesh2splat` es el ejemplo más
grande del árbol, y el §6 de este documento es lo que hace. `plugins/measure`
es el más pequeño que sustituye código del motor: `athenea compare` lo corre
por el host (`aofx_host::renderEffect`) en vez de llamar a
`render::imageStats`, `compareHdr` y `compareImages`, así que el comando y un
nodo de QC del compositor son una sola implementación. Sus kernels son los de
esas tres, reescritos para el binding por orden -- las mismas sumas en el
mismo orden, así que los dígitos impresos son los mismos -- y
`athenea_aofx_tests "[measure]"` sujeta cada número que adjunta a los suyos.
Un port de kernels del motor a un bundle se sujeta así a los originales: los
originales se quedan, como referencia de los tests. `plugins/vdb2splat` es un
ajuste que corre en muchas pasadas, con sus buffers de trabajo en el scratch
del host y sus umbrales bisecados sobre cuentas que lee de vuelta (§6.13): un
efecto puede iterar, mientras lo que lea sean cuentas.

## 5. El banco de pruebas

Diecinueve binarios, uno por área, todos bajo `tests/`.

| Binario | Cubre |
|---|---|
| `athenea_core_tests` | el hash con el que Cryptomatte nombra las cosas, y su manifest |
| `athenea_gpu_tests` | prefix sum, radix sort, texturas, uniforms |
| `athenea_scene_tests` | cargar y decodificar nubes |
| `athenea_render_tests` | el rasterizador contra la referencia, puntos, ray tracing, movimiento, lente, SPZ, SOG |
| `athenea_geom_tests` | mallas, skinning, curvas, subdivisión |
| `athenea_material_tests` | el texture store, los lobes, el compilador de MaterialX |
| `athenea_technique_tests` | visibilidad, display, materiales, luces, sombras y visibilidad de splats |
| `athenea_lod_tests` | construir niveles, elegir el corte, `.athc` y su capa sólida (`test_athc_solid.cpp`, comprobada por `test/ssf_check.slang`), el campo sólido (`test_ssf_field.cpp`, `test/ssf_field_check.slang`), la solidificación (`test_solidify.cpp`, `test/ssf_solidify_check.slang`), `.athz` (`[athz]`: ida y vuelta bit a bit, tablas, CRC, prefijos, el pool, exportación a SPZ) |
| `athenea_video_tests` | planos de vídeo por un mosaico y por el códec hardware (se salta donde no hay; la ida y vuelta por NVDEC en CUDA), un codificador que lee memoria del dispositivo frente a su entrada desde el host (NVENC en CUDA), `.athv` |
| `athenea_volume_tests` | volúmenes |
| `athenea_usd_tests` | el delegate de punta a punta |
| `athenea_storm_oracle_tests` | Storm como oráculo de geometría; su propio proceso y dispositivo, y `HDX_MSAA_SAMPLE_COUNT=1` |
| `athenea_mcp_tests` | el servidor JSON-RPC y sus herramientas; el puente: handles por token, fences compartidos, frames leídos donde están, y athenea-mcp arrancado como segundo proceso, alimentado y leído; `[formats]`: una captura, un `.athc` y un `.aths` dibujados como la escena o el comando por el que se hacen |
| `athenea_host_tests` | el plugin por `UsdImagingGLEngine`; **no enlaza `athenea::usd` a propósito** |
| `athenea_view_tests` | el viewer; etiqueta `display` |
| `athenea_gpu_host_tests` | gpe adoptando el dispositivo de slang-rhi; etiqueta `gpe` |
| `athenea_aofx_tests` | el SDK, el host, el efecto mesh2splat, y el efecto Measure frente a la comparación de render; etiqueta `gpe` |
| `athenea_coverage_tests` | lo que cubre una superficie convertida frente a su malla (`tests/data/coverage`); necesita el fixture `mesh2splat_coverage`, que ctest corre antes, y sin él se salta; etiqueta `gpe` |
| `athenea_sched_tests` | el reloj de frame y PTP |

Y diez tests que no son de Catch2: `aofx_sdk_manifest` (los hashes del SDK),
`literal_pieces_fit_msvc` (cada trozo de raw string del que se generan los
kernels por debajo de los 16380 caracteres de MSVC, `tests/CheckLiteralPieces.cmake`),
`single_tbb` (un TBB en el proceso), los dos `mesh2splat_density_*`, que
corren el CLI de verdad y afirman sobre la línea que imprime, los cuatro
`compare_cli_*`, que corren `athenea compare` sobre dos renders de fixture
(`tests/data/compare`) y sujetan lo que imprime al texto que imprimía antes de
correr el efecto Measure (`tests/aofx/CheckCompare.cmake`), y
`mesh2splat_coverage`, el CLI de verdad convirtiendo los planos que mide
`athenea_coverage_tests` (un fixture: `athenea_test(... FIXTURES <nombre>)`
hace que todos los casos de un binario lo requieran). Y un caso de
Catch2 que ctest corre aparte, `materialx_root`: `athenea_usd_tests
"[materialx_root]"` con `ATHENEA_MATERIALX_ROOT` definida, porque el motor lee
la variable una vez por proceso. El caso está oculto (`[.materialx_root]`), así
que el descubrimiento que registra todos los demás casos lo deja fuera. Otros
dos corren en pareja: `volume_ply_bake` (`athenea_usd_tests "[ply]"`, que hornea
un stage de dos medios en dos PLY con `ATHENEA_VOLUME_PLY`, definida desde el
caso con `platform::setEnv`, en el directorio que nombra
`ATHENEA_TEST_VOLUME_PLY_DIR`) es el fixture de `volume_ply_encode`, el
`athenea video-encode --volume --cells --check` real sobre esos dos ficheros.

**Por qué `athenea_host_tests` no enlaza nada.** Conduce el plugin como lo hace un
host, por su nombre. Si además enlazara `athenea::usd`, una plantilla instanciada
en los dos — el `make_shared` del render pass — se ataría a la copia del
ejecutable, y el pass dejaría de reconocer los render buffers del plugin. El
test existe para atrapar justo eso.

**El patrón de oráculo.** Un test genera su entrada con un kernel, comprueba
el resultado con un kernel, y se lee un puñado de números. Un kernel de
comprobación vive en `shaders/athenea/test/`, recibe los buffers que comprueba más
uno de `stats`, y hace `InterlockedAdd` sobre un contador por cada propiedad
que prueba — así un fallo dice cuántos píxeles estaban mal, no solo que algo
lo estaba.

Un tiempo que valga la pena guardar va a `decisions.md` con el hardware y el
preset en el pie, no en un comentario.

**Validar una conversión** (`athenea mesh2splat --validate`,
`apps/athenea/src/Mesh2SplatValidate.cpp`). `usd::stageMaterialGroups` lee
los enlaces de la escena (mallas y sus GeomSubsets) en el procesador; la
conversión corre una vez por grupo con todas las demás mallas en `--hide`, por
el mismo `runConversion` que el comando corre una vez; los fotogramas son de
`StageRenderer`; la máscara, el enmascarado y las imágenes lado a lado son
`athenea/usd/m2s_validate.slang`; los números son los del efecto Measure,
sobre la caja de la máscara, divididos por la suma de la máscara.

## 6. Hornear una gaussiana, entero

Aquí se llaman horneado tres cosas distintas, y pasan en este orden: la
**conversión** de una malla en gaussianas, el **bake de luz** que llena esas
gaussianas con la radiancia que sale de la superficie, y el **horneado de
visibilidad** que registra lo que una nube con esqueleto proyecta sobre sí
misma. Las dos primeras son `athenea mesh2splat`; la tercera es `athenea visibility`.
Lo que sigue son las tres, desde la frontera hacia dentro.

### 6.1 La frontera: un host, y un efecto que no ha oído hablar de USD

La conversión es un efecto AOFX. Recibe una imagen de triángulos, hasta tres
mapas y un puñado de números, y escribe registros de gaussiana en la imagen
que le dan. Eso es todo lo que se le puede dar a un efecto AOFX — y es
exactamente por lo que el mismo binario corre sin cambios dentro de
openFXplayer.

Así que la escena es trabajo del host, en `apps/athenea/src/CmdMesh2Splat.cpp`:
abrirla, leer sus mallas, triangularlas en el dispositivo, empaquetar los
triángulos en una imagen, convertir cada textura que nombra un material en
filas de float4 lineal, correr el efecto una vez por malla, y escribir lo que
vuelve como un `UsdVolParticleField3DGaussianSplat`.

Las imágenes viven en el almacenamiento de imágenes del propio host AOFX, que
en un dispositivo de memoria unificada es la memoria que lee un kernel. Los
triángulos se escriben donde los va a leer el efecto y no se copia nada. Los
registros se quedan en el dispositivo desde ahí hasta el fichero: la imagen de
cada pasada se coloca en los buffers de la propia nube con
`athenea/usd/mesh2splat_gather` (registros, los rayos del bake, las
articulaciones), el desplazamiento de los rayos sale de la caja de la nube con
`mesh2splat_span`, el bake responde en un buffer del dispositivo que
`mesh2splat_bake` escribe en los registros, y la exportación los decodifica
donde están (`usd::DeviceSplatRecords`). Lo que cruza al procesador son
cuentas y, al final, los valores que guarda un array de USD — que son asunto
del procesador por definición.

### 6.2 La vida de una gaussiana, en quince líneas

1. Una malla se triangula en el dispositivo y se empaqueta en una imagen: seis
   `float4` por entrada — posición con `u`, normal con `v`, tres veces.
2. Su caja se reduce en el dispositivo, y de ahí sale el tamaño de celda.
3. Un hilo coge un triángulo. Lo proyecta sobre los dos ejes hacia los que
   menos apunta su normal, y recorre las celdas de esa proyección que cubre su
   caja.
4. Una celda cuyo centro cae dentro del triángulo, y que un mapa de recorte no
   borra, es una gaussiana.
5. Un escaneo por prefijo sobre los triángulos convierte esas cuentas en el
   slot que ocuparán las gaussianas de cada triángulo.
6. El emit recorre otra vez las mismas celdas. En cada una interpola la
   posición, la normal y los dos juegos de coordenadas de textura, y muestrea
   allí los mapas.
7. Los dos tamaños de la gaussiana sobre la superficie son de una celda de
   ancho, escalados por `--sigma`; el tercero es una fracción de ellos.
8. Su marco es la arista más larga del triángulo, la normal de la superficie y
   el producto vectorial de las dos; ese marco se vuelve un cuaternión.
9. Su opacidad es la del material por lo que lea el mapa de recorte.
10. Su color es el color del material por el mapa de albedo, teñido hacia el
    color de transmisión.
11. Su metallic y su roughness son los del material por los del mapa.
12. Su id es el hash Cryptomatte del prim del que vino.
13. Se escribe el registro, y el slot avanza.
14. Después, salvo `--no-bake`, se traza un rayo desde la gaussiana a lo largo
    de su normal de sombreado y la luz que vuelve se ajusta a armónicos.
15. La nube entera se ordena según su superficie -- por malla, y luego a lo
    largo de una curva de Hilbert sobre st -- y se escribe en una escena USD,
    con los primvars y los schemas que dicen qué lleva y en qué punto de su
    origen está cada gaussiana.

### 6.3 Leer la escena, sin Hydra

`usd::MeshStage` abre la escena directamente. Hydra es la interfaz de un
renderer a una escena, y esto no es renderizar: quiere las mallas tal como se
autorizaron, sus materiales estrechados a lo que puede llevar una gaussiana, y
nada compuesto para un frame.

`geom::MeshBuilder` triangula en el dispositivo, en el orden de `HdMeshUtil`,
así que las caras de una nube convertida se corresponden con lo que habría
dibujado Hydra.

**Una malla de varios materiales.** Los GeomSubsets de la familia
`materialBind` de una malla se leen con el material que enlaza cada uno
(`StageMesh::subsets`) y se le pasan al builder, que dice en el dispositivo en
qué subset está cada triángulo (`GpuMesh::triangleSubsets`). La conversión
corre entonces una *pieza* cada vez: los triángulos de cada subset, listados
en el orden de la malla por `athenea/usd/mesh2splat_subset` (una marca, una
suma de prefijos, un scatter) y empaquetados como una malla propia (el
`listed` de `mesh_pack`), con el material de ese subset; y los triángulos que
no reclama ningún subset, con el de la malla. Las gaussianas de una pieza
conservan el id Cryptomatte de la malla: el matte nombra prims como Hydra.

La imagen de triángulos (`shaders/athenea/usd/mesh_pack.slang`) son seis `float4`
por entrada: por cada una de las tres esquinas, la posición con la primera
coordenada de textura en `w`, y luego la normal con la segunda en `w`. Un
segundo juego de uv, donde el material use uno, viaja en una imagen propia.

Las texturas se vuelven filas de `float4` lineal por `material::TextureStore`.
Un mapa viaja a dieciséis bytes por texel donde el fichero guarda uno, así que
un mapa de 4k son 268 MB en el dispositivo y un coche con quince no cabe. La
conversión muestrea un mapa una vez por celda, y a `--resolution 512` el
modelo tiene 512 celdas de lado, así que casi todo un mapa de 4k se tira antes
de mirarlo: `--texture-size` los limita a 1024 por defecto, y `0` los lee tal
cual.

Una textura que se lee con un sampler distinto del de la ranura 0 (repeat,
lineal) se empareja con él mediante `TextureStore::sampleWith(id, sampler)`
allí donde se elige el sampler. En CUDA la textura se lee con el sampler con
el que se hizo su vista, y la tabla hace cada vista con el que se nombra ahí;
sin el emparejamiento repite en ambos sentidos y solo lee el nivel 0
(`docs/decisions.md`, el port a CUDA).

El displacement de un material se lee como una altura: el `displacement` de
UsdPreviewSurface a través del `scale` y el `bias` de UsdUVTexture en el canal
conectado (`StageTexture::scale`, `bias`), o un `ND_displacement_float` de
MaterialX al que apunte el terminal de displacement del material, por su
`scale`. El resultado es `StageMaterial::displacementMap`,
`displacementScale` y `displacementBias`; `StageMesh::displacementUnit` es la
raíz cúbica del volumen de la transformación, porque una altura se escribe en
las unidades de la propia malla.

**Las celdas y el presupuesto, antes de convertir nada.** Lo que recorrerá
cada pieza se calcula en el dispositivo sobre las cajas que plegó el
empaquetado (`athenea/usd/mesh2splat_cells`): la celda del modelo, las cotas
derivadas por malla, la celda que recorre cada pieza -- desde la cámara de
`--cell-from-camera` si se da una -- y lo que se le pasa al efecto para ella.
Después se cuenta cada pieza (una pasada con sitio para una gaussiana: el
efecto cuenta todo lo que escribiría una pasada), y si el total pasa de
`--max-splats` el presupuesto se reparte en proporción a lo que quiere cada
una y las celdas se calculan otra vez con cada pieza engrosada por
`sqrt(quiere / parte)`. El host hace la aritmética entera de las partes
-- cuentas y huecos -- y le pasa al efecto los números del kernel.

### 6.4 Un solo kernel: contar, escanear, emitir

`plugins/mesh2splat/mesh2splat.slang` deriva de la conversión de mesh2splat
(Electronic Arts, BSD 3-Clause con una cláusula sobre las marcas de EA),
portada de su pipeline de OpenGL a un kernel de compute. El suyo
es un geometry shader y un fragment shader; aquí no hay rasterizador, así que
los fragmentos se recorren — las mismas muestras que habría producido el
rasterizador, a la misma densidad, conservando el append atómico que hace que
el orden de la salida no sea asunto de nadie.

**La proyección.** Un triángulo se proyecta sobre los dos ejes hacia los que
menos apunta su normal — su elección triplanar —, con la posición tomada
relativa a la caja y dividida por un rango. Eso es lo que rasteriza su render
target, así que una celda suya es `rango / resolution` del mundo.

**La jacobiana.** `J = V (O)^-1`, el mapa de esa proyección al espacio. Sus
columnas son cuánto se mueve en el mundo un paso de una unidad de proyección;
un paso de una celda es eso partido por la resolución, y una gaussiana mide
`--sigma` de una celda.

**Qué caja, y cómo de grande es una celda.** El `rango` es donde difieren las
dos densidades. Por modelo es el mayor de los dos extents del plano de
proyección, lo que hace que una celda dependa de hacia dónde mira un
triángulo: en un coche de 0.77 de ancho, 1.92 de largo y 0.60 de alto, un
panel mirando al frente recorría una celda 2.5 veces más fina que el capó. Por
malla, `cellByLongest` mide cada triángulo contra el lado largo de su propia
malla, así que una malla tiene una celda haga lo que haga cada triángulo.
Luego la celda se acota en unidades de mundo entre `--cell-min` y
`--cell-max`, y `perCell` se recalcula **solo donde un límite muerde**, así
que una ejecución sin acotar conserva `1 / resolution` exacto y sus centros de
celda donde estaban.

`decisions.md: "The density is a mesh's own, not the stage's"` tiene las
medidas: un suelo de dieciséis unidades le dio a un coche de 1.9 un octavo de
las celdas que tiene convertido solo.

**Una gaussiana no puede ser mayor que el triángulo sobre el que está.** Las
columnas de la jacobiana llevan `1 / determinante`, y una astilla vista casi
de canto por su propia proyección tiene un determinante justo por encima del
suelo, así que las columnas se disparan: en el coche bmw27, 1859 triángulos
así dibujaron púas blancas de metros a lo ancho del frame. Los dos tamaños se
recortan a la arista más larga del triángulo, que es la cota siempre cierta,
hiciera lo que hiciera la proyección.

**Contar.** Un hilo por triángulo, sobre las celdas de su caja en la rejilla
de proyección, probando el centro de cada una contra el triángulo y contra el
mapa de recorte. `--max-cells` limita cuántas celdas puede recorrer un
triángulo; lo que no pudo recorrer se informa, así que un techo que muerde se
ve.

**Escanear.** Una suma por prefijo sobre los triángulos convierte las cuentas
en offsets, en un workgroup de 256 hilos y tres fases: cada hilo suma su
tramo, el hilo cero recorre los totales de tramo en una suma corrida, y cada
hilo recorre su tramo otra vez dejando la suya. La otra opción era un escaneo
en serie en un hilo; el peón tiene 42 892 triángulos y el zorro tiene más.

El escaneo es también donde se aplica el presupuesto: los slots son un prefijo
en orden de malla, así que un presupuesto corto conserva enteros los primeros
triángulos y corta en el límite de uno, nunca a la mitad. El primer triángulo
en el que corta queda registrado, y el siguiente tramo del host arranca ahí.

**Tramos.** Una malla cuyos triángulos quieren más de lo que permiten el
presupuesto o el techo se convierte por tramos: el host vuelve a correr el
efecto desde el triángulo que registró el corte, hasta que todo quepa o no
quepa más. Y cuando una ejecución quiere más gaussianas de las que le dio la
primera estimación, el host vuelve a correr esa malla con la cuenta exacta que
pidió — el log dice cuántas mallas hubo que correr dos veces, que es el
indicador más barato de que una estimación está mal afinada.

**Emitir.** El mismo recorrido otra vez, escribiendo los registros. Un
triángulo que no atrapó ninguna celda — más pequeño que una celda, o mal
colocado — se lleva igualmente una gaussiana en su centroide: una superficie
que existe tiene que dibujarse, y la cuenta y el emit tienen que estar de
acuerdo en eso o los slots que se le dieron a un triángulo no son los que
rellena.

Siguen siendo dos kernels, y el compilador contrae cada uno a su manera: el
centro de una celda justo sobre la arista que comparten dos triángulos puede
quedar dentro para uno y fuera para el otro. Así que el emit escribe
exactamente los slots que le dio la cuenta — desde su inicio hasta el del
triángulo siguiente —, para en el último, y escribe un slot para el que no
tiene nada como una gaussiana transparente en el centro del triángulo.

**Relieve.** Donde el material desplaza, cada celda mide cuánto la estira el
relieve en cada eje de la proyección — la tangente de la superficie elevada
frente a la de la plana, por diferencias centrales de media celda — y la
cuenta y el emit la parten en `ceil(0.8 * stretch)` gaussianas por eje, con
`--displace-refine` como tope. Una celda que quería más se cuenta en el sexto
contador. El relieve se lee en el punto de la propia subcelda, también fuera
del triángulo: el plano, las normales y las coordenadas de textura del
triángulo siguen más allá de su arista, y recortada hacia dentro una subcelda
leía la altura de un punto en el que no estaba.

**Bloques.** Con `simplify`, la cuenta y el emit recorren el triángulo con
`m2sWalkBlocks`: un árbol de bloques alineado a la rejilla de celdas, de
2^levels celdas de lado arriba, en profundidad sobre una pila de dieciséis (así
que cinco niveles como mucho). Un bloque es una sola gaussiana
(`m2sBlockIsOne`) cuando él y un bloque más allá de cada lado caen dentro del
triángulo, con un margen en las esquinas, y todos los centros de celda de ese
alcance coinciden dentro de la tolerancia en color, metallic y roughness,
recorte (por encima del corte en todas partes), normal de sombreado y normal
del relieve, sin ninguna celda que el relieve partiría. El bloque se lee antes
que su entorno: es donde más a menudo falla. Si no, se apilan sus cuatro
hijos, y una celda sola es lo que siempre fue. Un triángulo en el que el
recorrido no encuentra nada cae en la única gaussiana de su centro.

**Dónde está, y el orden que se sigue de ello.** Con `writeSource` el efecto
escribe una entrada más por registro, la última: el triángulo (de la imagen de
la pasada), la celda en la que cae su punto contada desde la primera celda del
recorrido del triángulo (la de un bloque o una celda partida es la celda en la
que está su centro), y su rango entre las gaussianas del triángulo -- bits, no
números. El gather (`mesh2splat_gather`) lo convierte en las coordenadas de
origen de la nube: el rango de la malla entre las de la escena por ruta de
prim, el triángulo de la propia malla (el triángulo listado de un subset
devuelto a la numeración de la malla), la celda, el rango, y el `st` del punto,
que el registro ya llevaba (NaN donde la malla no tiene). Cuando han entrado
todas las pasadas, `mesh2splat_order` da a cada gaussiana su clave
(`shaders/athenea/common/source_order.slang`): el rango de la malla, después la
tesela unidad del `st` y su índice de Hilbert a 2^16 por unidad, o sin `st` el
triángulo y el índice de Morton de su celda; una gaussiana que un lector
descartaría (sin posición finita, sin tamaño válido, con una opacidad por debajo
de un paso de ocho bits) toma la clave más alta. Un radix sort estable de las
claves es la permutación por la que pasa en el dispositivo cada buffer de una
gaussiana de largo -- los registros, los rayos, las articulaciones y sus
gradientes, los samplings, los operadores de forma, las coordenadas de origen
-- y las listas que el host guarda de una gaussiana de largo (los ids
Cryptomatte, las paredes finas, las cáscaras cerradas, los metales Schlick, la
roughness del material) pasan por ella como palabras. Así el orden es función
solo de la superficie: el índice i es el mismo punto en cada ejecución, en
cada frame en que se posa o se aplana una nube con esqueleto, y el orden de una
conversión más gruesa es el de la más fina restringido a ella
(`docs/decisions.md`, "A gaussian's place on its source"). De ahí sale también
un id de 64 bits, el hash de la ruta de la malla con el triángulo, la celda y
el rango: el mismo en cada ejecución a una densidad, una comprobación del orden
y no el orden mismo.

### 6.5 Qué lleva una gaussiana

**La posición** es la mezcla baricéntrica de las esquinas del triángulo en el
centro de la celda.

**Los tres tamaños.** Dos son las columnas de la jacobiana por `--sigma`
partido por la resolución — la gaussiana es tan ancha como una celda, medida
en el mundo. El tercero es `--flatness` por el menor de esos dos, y que sea
una *fracción* y no una longitud es justo el punto: mesh2splat escribe `1e-7`
ahí, un número en las unidades del propio modelo, así que lo fina que es una
gaussiana dependería de lo grande que resulte ser el modelo. El peón de
ajedrez mide 66 mm y se trazaba bien; el zorro de Khronos mide cien unidades,
lo que hace el mismo `1e-7` mil quinientas veces más extremo, y el ray tracer
— que integra densidad a lo largo del rayo en vez de proyectar una elipse —
veía un fantasma donde el rasterizador veía un zorro.

**El marco.** La tangente es la arista más larga del triángulo, el eje corto
es la normal de la superficie (o la del mapa de normales, con
`--normal-map-turns`), y el tercero es perpendicular a los dos. No las
columnas de la jacobiana: la gaussiana es un disco en el plano del triángulo,
se hubiera parametrizado ese plano como se hubiera parametrizado. El marco se
vuelve un cuaternión, y un marco que colapsa no escribe gaussiana.

**La opacidad** es `--opacity` por lo que lea el mapa de recorte, y el valor
del mapa **es** la opacidad y no un sí o un no. La barba de una pluma es un
texel de alfa 0.3, y una gaussiana de opacidad 0.3 mezcla como mezclaba la
tarjeta; cortada a la mitad, cada barba era una gaussiana entera o nada.
`--opacity-cut` es donde el mapa deja de significar *fino* y empieza a
significar *ausente*.

**El color** es el color del material por el mapa de albedo, y luego llevado
hacia el color de transmisión por la transmisión del material. Su conversión
no tiene canal ninguno para la transmisión, así que el cristal salía como una
gaussiana blanca opaca.

**Metallic y roughness** son los valores del material por los del mapa, azul y
verde como los empaqueta glTF. Los suyos venían por defecto a (0.1, 0.5) e
ignoraban el material, así que toda conversión salía del mismo plástico.

**El mapa de normales**, donde lo hay, se lee en el marco tangente y se vuelve
la normal de sombreado de la gaussiana — y, con `--normal-map-turns`, también
su eje corto. La normal de sombreado se escribe diga lo que diga el flag
(`primvars:athenea:splat:normal`, tres floats más por registro): una nube
reiluminada se ilumina con ella y conserva el relieve, mientras el disco sigue
sobre la cara.

**La transmisión** va a un canal propio en vez de bajar la opacidad. Un
material translúcido no es uno transparente, y bajar aquí la opacidad diría
que sí lo es.

**La emisión**, donde algún material de la escena emite luz: el color del
material por su peso (`StageMaterial::emission`, leído en cada uno de los
cuatro vocabularios), por su mapa donde lo hay -- el clip `Emission` del
efecto, leído como rgb o en un canal (`emissionChannel`) --, escrita por el
efecto en una entrada propia del registro, la última, y por el host en
`record[20..22]` (`primvars:athenea:splat:emission`; los armónicos empiezan en
23). Las nubes reiluminadas y con transfer la suman al dibujarse; el bake se la
encuentra en su primer vértice y la guarda en los colores. Añadir una entrada
de material que lleve una gaussiana son los mismos cinco sitios:
`StageMaterial` y `materialOf`, un clip o un parámetro del efecto, `m2sWrite`
del kernel (y `m2sLookAt`, para que `--simplify` la compare), la disposición
del registro en `convert`/`recordFloats`, y el campo del encoding que leen la
exportación y la decodificación.

**Lo que el material pone sobre su base**, donde algún material de la escena
pone algo (`StageMaterial::layered`): el peso, el color y el índice del
specular, el peso, la roughness y el índice del coat, el color y la roughness
del sheen, el oscurecimiento del coat, constantes del material, enviadas al
efecto como `writeLobes` y nueve parámetros -- y los mapas sobre ellas como
clips `Layer0`..`Layer2`, cada uno con la entrada que representa
(`layer<k>Target`), muestreados por gaussiana en `m2sLayersAt` -- y escritas
en cuatro entradas propias después de todo lo demás; el gather las pone en los trece últimos
floats del registro, tras los armónicos
(`io::SplatEncoding::lobes`, en el orden de `SplatLobes` de packing.slang). En
el dispositivo son `GpuSplats::lobes`, tres palabras por splat (`packLobes`),
y `splat_relight` las lee para las dos rutas (`splatLobesOf`): el coat y el
specular son el mismo GGX que ya tenía, el sheen el Imageworks de la librería
de lóbulos, cada uno en capa según la regla del `layer` de MaterialX
(`splatLayers`). Los lóbulos simples (`plainLobes`) son lo que lee una nube
sin ellos, y deben reflejar bit a bit como antes (la comprobación de lóbulos).

**La metalness del bake.** El gather escribe además un cuarto de la metalness
de cada gaussiana en la w de la tercera entrada de su rayo (`1 + m/4` en
relieve, `m/4` plana), así que `w > 0.5` sigue diciendo relieve; `bakeBody`
la lee (`bakeMetalness`) y conserva un lóbulo Schlick como el metal que es
siempre que el material sea metal en algo y no esté escrito con un conductor,
sea cual sea su reflectividad.

**Fibras** (`mesh2splat --fibres`, propuesta 106). `usd::MeshStage` lee unas
`BasisCurves` lineales como un `StageMesh` con `fibres` activado: cada segmento
un triángulo (a, b, b), el `UVMap` de la curva como `st`, sus `widths` como
`st2` (ancho, 0) -- solo contabilidad. El modo `fibre` del efecto
(`m2sFibreEmit`) cuenta y escribe `fibrePerSegment` gaussianas por segmento en
forma cerrada, con el primer eje en la tangente y sigma transversal
`w / (o √(2π))`, y pone el radio de la hebra en la w de los tamaños del
registro. El gather lee esa w como marca: la tercera entrada del rayo pasa a
ser la tangente con w igual a menos el radio, y el bake del trazador
(`bakeFibre`, `bakeFacingOf`) gira la normal de cada muestra alrededor de la
tangente entre ocho estratos y baja sobre la hebra desde ese lado, así que la
transferencia de una fibra es el promedio azimutal de un Lambert (el difuso de
Kajiya-Kay). Una pieza de fibras nunca es `closed`, y lo que cuenta es su
propio presupuesto.

**Joints y pesos**, con `--skinned`: cuatro de cada por gaussiana, mezclados
desde las esquinas del triángulo, para que la nube se deforme con el esqueleto
que llevaba la malla; y cómo cambian esos pesos a lo largo de la gaussiana,
para que se estire a través de un pliegue como su triángulo (§6.7).

**En qué punto de su origen está**: el rango de su malla, su triángulo, su
celda, su `st` y su id (§6.4), escritos como `primvars:athenea:splat:source*`.
Es de lo que está hecho el orden de la nube, y lo que dispone sus planos de
vídeo como una textura (`athenea video-encode --layout uv`).

**El id Cryptomatte** es el hash de la ruta del prim origen, heredado por cada
gaussiana que la conversión hace de los triángulos de ese prim. Es lo que
permite nombrar un coche convertido pieza a pieza en una matte en vez de como
una nube; `decisions.md: "A pixel says which prims it saw: Cryptomatte"`.

**El relieve**, donde el material desplaza: la gaussiana está en el punto
plano más la normal por la altura, su eje corto es la normal del relieve (el
producto vectorial de las dos tangentes elevadas) y su primer eje la tangente
elevada en u, y sus dos tamaños son los de la celda plana por el estiramiento
entre la partición — no más de lo que valen 1.25 celdas donde la partición
llegó al tope, porque el polo de las coordenadas de textura de una esfera
estira sin límite y, dimensionada por eso, una gaussiana era un pincho que
cruzaba el frame. Tres entradas más por registro llevan lo que necesitan el
bake y un movimiento posterior del relieve: el punto plano con la altura, la
normal plana y la normal del relieve.

**Lo que solo el material puede decir.** Los campos de material del registro
se leen en el procesador a partir del stage (§6.3): una constante, o un mapa
que muestrea el efecto. Una entrada que calcula un grafo, un mapa repetido, un
shader de superficie desconocido o un color de coat no caben así, y
`MeshStage` marca qué campos (`StageMaterial::sampled`) y avisa. Un bake TX de
un material así los lee del propio material: el primer vértice del path tracer
evalúa de todos modos el material compilado en la gaussiana, y con
`BakePoints::material` reduce esa pila de lóbulos a los números de la
gaussiana (`athenea/material/material_sample`) y los promedia sobre las
muestras en seis planos tras los del transfer; `m2sTransferInto` escribe en su
registro los campos que nombra la palabra `samplings` de la gaussiana. Los dos
últimos planos son el medio del subsurface -- el color y el recorrido libre
medio que lleva un lóbulo marcado `kFlagSubsurface` --, que van a un buffer
propio (`sssSampled`), porque en el registro no caben, y que el solve de
difusión promedia por área sobre cada parte (`sssMediumSum`, `sssMedium`). Un
nodo de superficie que añade un lóbulo de subsurface lo empuja con
`athenea_node_subsurface`, con su radio. La
reducción lee dos cosas que los closures dejan en cada lóbulo: los colores que
le ponen los nodos `multiply` (`lobeTint`, por donde el color del coat llega a
la base) y de cuántos nodos `layer` es la base (`lobeLayersOver`, por donde se
distingue un coat del especular), en un kernel que exporta `kAtheneaMarkLobes`
como verdadero -- una constante de enlace, falsa en todos los demás, así que
ningún otro kernel crece por ella. Un material de constantes y mapas simples no
muestrea nada.

### 6.6 El bake de luz

Salvo `--no-bake`, a la conversión le sigue un path trace cuya cámara es una
lista de rayos en vez de un frame.

**Dónde arranca un rayo.** Desde la posición de la gaussiana, a lo largo de la
normal de sombreado, desplazado `1e-4` de la diagonal **del modelo**. Tomado
como fracción de la unidad de la escena — una milésima, con suelo de uno — el
peón de ajedrez, de 66 mm en una escena cuya unidad es el metro, arrancaba sus
rayos a un milímetro de la superficie: más grueso que el anillo de oro bajo la
bola de cristal y lo bastante alto para arrancar dentro de la bola, así que el
rayo bajaba a la superficie equivocada y el anillo horneó gris, el color del
cuerpo de mármol, donde la malla lee oro (`decisions.md: "The bake's ray
started a millimetre off the model"`).

**Sobre una huella.** La `w` de la normal de un punto, donde no es cero, es el
ancho de la gaussiana, y cada una de sus muestras baja sobre un punto de un
disco de la mitad de ese ancho en vez de sobre el centro. La conversión la pone
cuando `--simplify` está activo, así que la gaussiana de un bloque lleva la luz
del bloque.

**Quién los traza.** `StageRenderer::bakePoints` toma dos `float4` por punto —
el punto con su desplazamiento, y luego su normal — y despacha el path tracer
sobre ellos como si fueran píxeles. `bakePointsOnDevice` es lo mismo con los
rayos ya en el dispositivo en la disposición de tres `float4` del kernel y la
respuesta dejada allí, las entradas de un punto juntas
(`athenea/usd/bake_gather`); la conversión abre el renderer en su propio
dispositivo y usa esa. Traza en pasadas de como mucho
`StageRenderer::kBakeBatch` puntos (2^19), así que los planos y las sumas del
tracer tienen el tamaño de la pasada y la respuesta es el único buffer del
tamaño de la nube; cada pasada saca sus propios caminos, así que el lote
cambia el ruido de una respuesta, no su media. Es el mismo integrador que usa un frame,
compilado con su constante de bake en cierto: no una segunda implementación.

**El bake en dos mitades.** Lo que llama la conversión es
`StageRenderer::bakeSplitOnDevice`: el mismo tracer con `BakePoints::split`,
que no ajusta nada y escribe sumas -- cada armónico contra la luz directa (la
emisión en el primer vértice, la estimación del siguiente evento desde él, y
lo que su propia muestra encontró de una luz, con MIS a ambos lados) y contra
la indirecta, y después la muestra más brillante, los momentos de la
luminancia y los pasos que dieron los caminos (`athenea/usd/bake_resolve`
tiene la disposición). Las sumas se suman, así que una segunda pasada en las
gaussianas que la necesitan se añade encima (`allotBakePasses`: sqrt(varianza
relativa / coste) por gaussiana, MARS con la gaussiana como celda), y el
ajuste (`common/bake_fit.slang`, el del propio tracer, sacado de él) se hace
una vez sobre todos los caminos que tomó una gaussiana, cada mitad por su
cuenta. Entre el ajuste y `combineBake`, que suma las mitades y las acota como
lo hace el bake del tracer, la conversión puede pasar las mitades al filtro de
bake de splats (`plugins/splatbakefilter`, un efecto AOFX: à-trous sobre una
rejilla hash de las gaussianas, con pesos por distancia en el plano tangente,
normal, id Cryptomatte y el ruido de cada una), empaquetadas en imágenes y de
vuelta por `athenea/usd/bake_filter_io`. `bakePointsOnDevice` sigue siendo lo
que era, el ajuste en el tracer, para una transferencia y para los tests que
lo piden. La respuesta de un transfer TX pasa por el mismo filtro antes de
escribirse (`athenea/usd/transfer_filter_io`): el rgb de la mitad indirecta y
el campo reflejado, con una varianza dada al filtro que nunca lo detiene, ya
que un transfer no guarda momentos.

**La luz de los grupos de emisión** (`mesh2splat --light-groups`,
`lightmap --light-groups`) es un horneado más por los mismos rayos:
`StageRenderer::bakeGroupsOnDevice` pide al frame los grupos como salidas de
grupo de luz (`BakeRequest::lightGroups`), así que el tracer suma la luz de
cada camino que viene de los emisores de un grupo al plano de ese grupo en
sus sumas, y la rama del horneado simple escribe sus medias junto al color;
el engine copia los planos fuera y `bake_gather` los coloca con los grupos de
un punto juntos. Con `groupsIndirect` un grupo se queda solo con lo que llegó
tras un rebote: la emisión encontrada desde el segundo rebote, y un paso de
luz elegido en un vértice más allá del primero.
`athenea/usd/mesh2splat_layers` reempaqueta la respuesta en una capa por
grupo para el fichero; el lightmap esparce cada grupo en un atlas propio
(`lightmapScatterGroup`), con los grupos a nivel 0 en el atlas principal.

**Una gaussiana elevada** se hornea desde el punto plano que tiene debajo,
bajando por la normal plana — un rayo desde donde está empezaría bajo la
superficie allí donde el relieve la hundió — con una tercera entrada, su
orientación, junto a las dos. La normal de sombreado del impacto pasa a ser
esa orientación, así que su material, normal map incluido, se ilumina según lo
gira el relieve, y las direcciones que se proyectan son las del hemisferio de
esa orientación. Un rebote desde ese primer vértice por debajo de la
superficie plana se cierra: encontraría la malla plana, iluminada, donde está
el relieve. La sombra del relieve sobre sí mismo no se hornea; en el trazador
no hay nada ahí.

**Las direcciones se estratifican, no se sortean.** La radiancia que sale de
una superficie brillante oscila en órdenes de magnitud por el hemisferio, así
que unas direcciones tomadas al azar dejan una gaussiana en el espejo del sol
y a su vecina en ninguna parte — sal y pimienta que más caminos apenas tocan.
Una rejilla con un jitter en cada celda lo cubre por igual, y la misma cuenta
responde entonces a otra pregunta.

**Qué se queda, y qué se tira.** En el primer vértice la pila de lobes del
material se reduce a su *cuerpo*: los lobes difusos, que llevan la textura y
la luz que le llegó, lo que el material transmite, y el reflejo de un
conductor — un metal no tiene más cuerpo que ese, y tirarlo dejaría el oro
negro. Lo que se tira es el pulido dieléctrico y el sheen, que el renderer
devuelve en el frame a partir del metallic y el roughness que lleva la
gaussiana, y los devuelve *con una dirección dentro*. Un reflejo es justo la
parte de una superficie que un color no puede guardar: horneado, es el mismo
desde todas las direcciones, y el mármol del ajedrez volvió como plástico gris
liso con su veteado desaparecido, la textura enterrada bajo un tres por ciento
de especular.

Un metal no siempre es un `conductor_bsdf`. MaterialX escribe el metal de
OpenPBR — y el de Standard Surface — como un Schlick generalizado, el mismo
reflejo bajo otro nodo. Tirado como pulido, un metal escrito así hornea a
nada: cada una de las 27 016 gaussianas cromadas de un Mustang guardó el DC
que decodifica a negro, contra el 0.19 de la malla. Lo que distingue a los dos
es la reflectividad a incidencia normal: la de un dieléctrico es la que da su
índice de refracción, 0.04 a 1.5 y 0.17 al 2.42 del diamante, mientras que la
de un conductor es la mitad de la luz o más. Así que un Schlick cuyo F0 pase
de un quinto es el metal que representa.

**El ajuste.** El resultado se proyecta sobre armónicos esféricos del grado
que pida `--bake-degree`, sobre la mitad de la esfera a la que mira la
superficie. La base es ortonormal sobre la esfera entera y sobre nada más, así
que ajustada coeficiente a coeficiente sobre un hemisferio cada uno explica la
misma luz otra vez y su suma se pasa — medido, el peón volvió diez veces
demasiado brillante. El ajuste es en su lugar un sistema lineal pequeño, con
un suelo bajo el pivote de Cholesky para que la dirección que los datos no
pudieron ver quede acotada en vez de amplificada. `decisions.md: "The bake
fits the harmonics, and no longer projects them"` tiene la aritmética y lo que
midió cada intento.

**Una gaussiana bajo la que el bake no encontró nada** se queda con opacidad
cero, no con un color cero. Los coeficientes vuelven a cero, y cero no es «sin
color»: el término constante se guarda desplazado a donde lo entrena 3DGS, así
que un cero ahí decodifica a negro. Una nube salida de mesh2splat es casi toda
discos, así que uno de ellos visto de canto en una silueta es una astilla
negra — que es lo que el anillo de oro del peón tenía por fleco, cuarenta y
cuatro de ellas en 729 073.

**El fit se hace en luz lineal, y se queda ahí**: una nube se mezcla en luz
lineal, así que el bake escribe luz y el fichero lo dice
(`primvars:athenea:splat:linear`). Lo que sigue haciendo `bakeEncode` es acotar
la serie: se relee sobre la mitad de la esfera ajustada, se recorta entre nada
y el sample más brillante que devolvieron los caminos, se refleja sobre la
otra mitad y se proyecta sobre la esfera entera. Mientras las nubes se
mezclaban en sRGB el fit también se codificaba — sample a sample al
principio, que es otra cantidad (la curva es cóncava, así que un punto junto a
un muro con medio hemisferio tapado se ajustaba en 0.2098 contra los 0.309 de
luz que tiene), y luego el fit entero. Ninguna de las dos codificaciones
existe ya.

**Un bake que mide el cielo en vez de la luz.** `--transfer` lanza los mismos
rayos con una tercera variante del kernel, `kTransfer`. El primer vértice no
es el del material: la superficie se toma como un Lambert blanco, la dirección
es la del sample estratificado, y lo que vale un camino es `2 cos(theta)` — un
hemisferio uniforme de densidad `1/2pi` contra un estimador que quiere
`cos/pi`. Un camino que escapa paga la base leída donde salió, `Y_k(omega)`;
uno que no escapa no paga nada. No hay fit, porque la acumulación **es** la
proyección.

De los mismos rayos salen dos mitades: un camino que escapó desde el primer
vértice es el transfer directo, que es geometría y no tiene color, y uno que
escapó tras rebotar lleva el color de aquello en lo que rebotó, que es la
global illumination estática de la nube. Nueve escalares y veintisiete floats
por gaussiana, en f16, escritos como dos primvars. Lo que hace luego un frame
es `<T, L_SH>` con los nueve coeficientes del cielo bajo el que está la nube
(`technique::Environment`), por el albedo; y un metal no tiene cuerpo ninguno
y se va entero al reflejo prefiltrado con `f0 = albedo`. Ese reflejo lee una
mip chain del domo: ocho niveles octaédricos cuya base sigue la resolución del
propio cielo -- 2048 de lado para una imagen de 4k, 256 para un domo que sólo
es un color -- y que la roughness recorre como su raíz cuadrada, de modo que
los téxels de un nivel son del ancho del lóbulo que guarda.

**El sol.** `technique::Environment` busca además la fuente más brillante de
cada domo y la entrega como dirección e irradiancia (`env_sun.slang`),
dejándola fuera de los nueve coeficientes (`env_project` se salta su cono) y
sumándola de vuelta sobre el cuerpo en `relitByDome`. Los dos lados suman los
mismos téxeles lat-long con la misma medida, que es lo que hace el cambio
neutro en energía. Su visibilidad es `splatSunOpen`: donde la nube lleva `shadowBits`
-- sesenta y cuatro bits por gaussiana que `kTransfer` traza una vez, en la
primera muestra, un rayo por celda de una rejilla octaédrica de 8 x 8, escritos
como un plano después de la cobertura -- las cuatro celdas alrededor del sol
pesadas bilinealmente, dejando fuera las que quedan bajo el horizonte de la
gaussiana; si no, `splatSunShare`, el transfer leído en esa dirección sobre la
misma truncatura de un hemisferio abierto, exactamente uno donde no ocluye
nada. La polish conserva el sol del propio mapa y le quita la parte que no pasa
como un lóbulo GGX analítico, recortado en cero, así que un metal también
queda sombreado. Una nube sin transfer recibe el sol de vuelta sin sombra.

**Las celdas del transfer TX** (docs/decisions.md, tarea TX). `BakePoints::cellSide`
16 o 32 (`path.transfer` 2 o 3 en el kernel) sustituye los 64 rayos por uno
por celda de una rejilla octaédrica de 16 x 16 o 32 x 32 sobre la esfera
entera, incluida la mitad de detrás -- `pathOccluded` arranca un rayo bajo la
superficie desde su lado de atrás --, escritos cuatro palabras por plano, un
plano por cada 128 celdas, según se trazan, así que nada del tamaño de la
rejilla se queda en registros (`technique::transferPlanes` dice cuántos
planos siguen a los coeficientes). `m2sTransferInto` los escribe como 8 o 32
enteros por gaussiana, y cada lector distingue la disposición por ese número
(`GpuSplats::shadowWords`, el parámetro `shadowBits` del frame).
`splat_relight` los lee con `splatCellsOpen` (cuatro celdas bilineales,
dejando fuera las que quedan detrás de un eje), `splatLobeOpen` (el centro del
lóbulo y un anillo al ángulo al que lo abre su roughness) y `splatOpenToward`
(la dirección de una luz).

**El campo reflejado.** En el mismo modo, un camino que escapa después de su
primer rebote suma además, en dieciséis sumas rgb, el throughput pasado su
primer vértice (la radiancia que llegó por su primera dirección bajo un cielo
blanco) por `Y_j` de esa primera dirección y por `2 pi`: una proyección de la
luz rebotada que llega, por dirección de llegada. Las sumas son las
indirectas del bake partido, que un transfer no usa, y salen como dieciséis
planos después de las celdas. Los valores de un transfer por gaussiana son
una tirada cuyo número es su disposición
(`athenea/common/transfer_layout.slang`): 9 o 16 directos, tres veces eso
indirectos, 48 de campo. `splatFieldCoupling` escala el campo a un cielo,
`splatFieldAlong` lo lee estrechado a un lóbulo y `splatIndirectAlong` lee la
mitad indirecta a lo largo de una luz (el rebote del sol).

**Grado 3.** `technique::Environment` proyecta dieciséis coeficientes de cada
cielo (`kEnvCoefficients`, `kEnvironmentCoefficients`), un hilo por cada uno
como antes, así que los nueve primeros son las mismas sumas; la irradiancia y
el primer transfer leen esos nueve (`kEnvIrradianceCoefficients`). Un transfer
de dieciséis coeficientes directos se multiplica por los dieciséis, igual que
su mitad indirecta de cuarenta y ocho.

**Luces que no son el cielo.** `relitSplat` da a una luz que no es un domo,
en una nube con las celdas, la parte de los bits sobre el cono que subtiende
(`splatConeOpen`, `lightHalfAngle`) como su sombra -- la más oscura de esa y
de una medida -- y suma `splatLightBounce`: la mitad indirecta leída a lo
largo de la luz, sobre el cuerpo y el sheen, y el campo reflejado escalado a
ella donde los lóbulos de la base y del coat están cerrados.

**El vidrio en el transfer.** En el primer vértice de un transfer TX el
kernel anota si el material transmite (un lóbulo que no sólo refleja, leído
antes de que `bakeBody` quite el dieléctrico como pulido); si transmite, la
primera dirección se toma sobre la esfera entera (`bakeSphereDirection`,
densidad `1/4pi`, el estimador del frente `4 cos`), y una muestra tomada
detrás alimenta sólo el campo. `relitByDome` lee, para una gaussiana que
transmite con el campo y sin nada trazado, el cielo donde los bits de detrás
están abiertos y el campo donde están cerrados, a lo largo de `-wo`. Los
kernels dan a una gaussiana que transmite su propio índice desde sus capas
cuando la nube se dobla.

**Decir otra cosa de un prim.** El id de Cryptomatte que lleva una gaussiana
es también una selección -- todo lo que vino de un mismo prim -- así que
`render::SplatOverride` es una fila con ese id como clave: metallic,
roughness, transmission y un tinte, en un buffer que recorren los dos kernels
de sombreado (`shaders/athenea/common/splat_override.slang`). Un valor negativo
deja lo que lleve la gaussiana, y `replaceColour` hace del tinte el color en
vez de un factor sobre él; `athenea stage --splat-override` escribe filas por ruta
de prim a través del manifest. `render::measureSplatId` responde en el otro
sentido, con un kernel que cuenta las gaussianas de un id y los límites de lo
que llevan. Ninguno toca el fichero: la tabla es del frame, y vaciarla
devuelve la nube.

Una fila también puede poner imágenes sobre su prim (`albedoMap`,
`roughnessMap`, `normalMap`): proyectadas por los tres ejes del mundo y
mezcladas por la normal de sombreado, porque una nube capturada no tiene
coordenadas de textura. La proyección está en los treinta y un bindings de
Metal, así que las imágenes no son una tabla de texturas: el motor escribe la
cadena de mips de cada una en el mismo buffer de overrides, después de las
filas, con `usd/texture_rows` (su `base` es dónde empieza un nivel), y el
sombreado la lee con sus propias muestras bilineales. El nivel que lee una
gaussiana lo fija su propio tamaño, no la cámara. `athenea stage
--splat-override-map` las nombra.

**Una pared fina.** Un dieléctrico bajo un `surface` con `thin_walled`
activado (el `geometry_thin_walled` de OpenPBR; el `thin_walled` propio de
standard_surface, que su grafo no conecta al constructor, así que el
constructor toma la entrada del grafo cuando la suya no tiene conexión) es una
lámina:
`kFlagThinWalled`, que pone `atheneaPushLobe` a partir de `gAtheneaThinWalled`, que a
su vez fija el constructor de superficie compilado antes de su BSDF. Refleja
`2R / (1 + R)` y deja pasar el resto en línea recta, como una delta. Una gaussiana convertida de
una (`thinWalled`, el bit 24 de `pbr`) es tan transparente como la lámina:
`scene::thinWallOpacity` fija su opacidad, y el frame sombrea sólo su reflejo,
escalado por `1/R0`.

**Una nube bajo un obturador.** Dos cosas mueven una gaussiana durante él: un
esqueleto (`motion`, de `splat_skin.slang`) y objeto-a-vista (`viewStep`). Lo
segundo es `V_close M_close - V_open M_open`: `ParticleField` muestrea el
transform del prim a lo largo del obturador y le da el paso a `Engine`, y los
extremos de la cámara vienen de la proyección. Los dos llegan al único término
de rango uno del rasterizador; el trazador dibuja una nube en el instante del
frame.

**Qué es entonces la nube.** Horneada, sus colores son la luz sobre el cuerpo
del material y el frame añade el pulido: eso es `relight` con `litBody`. Sin
hornear, son un albedo y el frame los ilumina enteros: `relight` solo. En los
dos casos la nube se escribe como relit, porque una malla convertida no es una
captura y sus colores no fueron nunca radiancia que alguien fotografió.

### 6.7 El esqueleto

`--skinned` construye las gaussianas en la pose de bind y le da a cada una los
cuatro joints y pesos mezclados del triángulo sobre el que está. Una malla que
no lleva nadie ocupa igualmente su sitio en el rig: las mallas con esqueleto
de una escena rara vez son todas, y las influencias tienen que quedar una a
una con las gaussianas o la nube y su rig no se ponen de acuerdo sobre quién
es quién. Esas gaussianas se llevan cuatro joints de peso cero, que el skinner
lee como *deja esta donde la puso la pose de bind*.

El fichero lleva el rig, no los frames: las transformaciones de los joints son
una matriz por joint, muestreadas sobre el rango que pida `--range`, y todo lo
demás es estático. En un pájaro de 4 269 858 gaussianas solo ese array tiene
muestras de tiempo, y son 609 matrices — que es lo que hace que una nube
animada cueste kilobytes por frame en vez de decenas de megabytes.

Cada gaussiana guarda además los gradientes de sus pesos: la regla del
cociente sobre los cuatro pesos retenidos, a partir de los gradientes
baricéntricos del triángulo, a lo largo de los dos ejes de reposo de la
gaussiana, para los tres primeros joints (el del cuarto es menos su suma) —
una novena entrada del registro, y `jointWeightGradients` en el fichero. El
skinner lleva el marco con el Jacobiano entero de la mezcla con ellos, las
partes lineales de los joints y `sum (X_k q) grad w_k`, y toma los
autovectores exactos de la covarianza posada en el plano para los dos ejes en
lugar de reortogonalizarlos, que tiraría la cizalla. Una nube sin ellos se
lleva solo con las partes lineales de los joints.

El skinner gira la normal de sombreado con el marco, con el mismo Jacobiano y
como una normal (`(J a) x (J b)` para dos direcciones `a`, `b` de su superficie,
que es la inversa traspuesta salvo escala), así que el relieve de un miembro
se dobla con él.

Un bake se rechaza con `--skinned`, porque la luz horneada en una pose está
mal en todas las demás.

**Un transfer que gira con la gaussiana** (propuesta 014 B). Un transfer no se
rechaza: con `--skinned` (o `--transfer-lobes`) se guarda como lóbulos zonales
en el marco propio de cada gaussiana, que una pose gira. Los pasos, en
`Converter::transfer`:

1. `framesForBake` decodifica los registros como los decodifica un frame
   (`CloudLoader`), así que el marco contra el que se escriben los lóbulos es el
   cuaternión empaquetado que lee un renderizador. Para una nube con esqueleto
   luego la posa en `--time` con `SplatSkinner` -- las transformaciones de los
   joints en ese instante, `MeshStage::skeletonTransforms` -- y mueve cada rayo
   del bake con su gaussiana (`athenea/usd/transfer_zonal_io`, `zonalPoseRays`:
   el punto posado, y el giro del marco de reposo al posado), porque la escena
   que traza el bake está posada en `--time` y la nube se construyó en la pose
   de bind.
2. `kTransfer` hornea los nueve armónicos como para cualquier transfer, sólo la
   mitad directa.
3. `fitZonal` los empaqueta, con los bits y el marco de cada gaussiana, en una
   imagen (`zonalPack`) para el bundle `SplatTransferZonal`
   (`plugins/splattransferzonal`, un efecto AOFX), que ajusta uno o dos lóbulos
   buscando el eje que conserva más energía de los armónicos y proyectando
   sobre él, reajusta los dos uno contra otro, escribe los ejes en el marco de
   la gaussiana, dispone los sesenta y cuatro bits sobre ese marco, y adjunta
   un histograma de su error relativo; `zonalUnpack` escribe la respuesta como
   `transferZonal` (diez floats por gaussiana) y los bits.

El frame los lee con `splatTransferFrame` (`splat_relight.slang`), que llaman
los dos kernels de sombreado con la rotación actual de la gaussiana y las filas
de la instancia: cada eje pasa al mundo por el marco y las filas, los lóbulos
se convierten en nueve armónicos (`z_l sqrt(4 pi / (2l + 1)) Y_lm(a)`, cerrado),
y todo lo que viene después -- el producto del cuerpo con el cielo, la parte
del sol, la apertura -- lee esos como leía los guardados. `splatSunOpen` busca
el sol en el marco donde los bits son del marco. Un `transferCount` de 10 es lo
que dice que el transfer de una nube es zonal (`GpuSplats::isZonal`).

### 6.8 El horneado de visibilidad

Una nube con esqueleto no puede llevar una visibilidad horneada, porque el ala
se mueve y se lleva su sombra. Pero una parte de un cuerpo cambia muy poco de
forma entre poses, así que `athenea visibility` le da a cada parte un campo
propio: sobre una rejilla de sondas (`--grid` por lado), en cada dirección (un
mapa octaédrico de `--octave` por lado), cuánto de un rayo que sale de esa
sonda detienen las gaussianas de la parte, horneado en la pose en que se ató
la nube. Un rayo se detiene cuando la transmitancia baja de `--cut`.

Las partes salen del rig: la jerarquía de joints se corta en `--parts`
subárboles, y un subárbol con menos de `--min-joints` joints se queda con el
de su padre. Cada gaussiana pertenece a la parte cuyo joint más la lleva.

Al renderizar, una gaussiana le pregunta a cada parte, en el marco actual de
esa parte, y multiplica las respuestas: una lectura de tabla por parte, por
luz y por gaussiana, y ningún rayo. Lo que se cede es que una parte se toma
como rígida y que las partes ocluyen independientemente. `decisions.md: "A
cloud shadows itself by part: baked once, read every frame, no ray"`.

### 6.9 Qué se escribe en el fichero

Un `UsdVolParticleField3DGaussianSplat` en `/World/Splats`, con los atributos
estándar — posiciones, orientaciones, escalas, opacidades, el grado de
armónicos y sus coeficientes, el extent — y una cámara que lo encuadra salvo
`--no-camera`.

Al lado, los primvars que dicen lo que necesita este motor y los schemas que
los declaran: `AtheneaSplatLightingAPI` (`relight`, `litBody`, `linear` --
los colores de toda conversión son luz lineal -- y metallic, roughness,
transmission, la normal de sombreado y la emisión por gaussiana), `AtheneaSplatSkinningAPI` donde la nube
tiene esqueleto, `AtheneaSplatCryptomatteAPI` con un id por gaussiana y el
manifest que los nombra, las coordenadas de origen (`sourceMesh`,
`sourceTriangle`, `sourceCell`, `sourceUv` donde alguna malla tiene `st`,
`sourceId`, y las constantes `sourceMeshes` y `sourceOrder`), y
`AtheneaSplatVisibilityAPI` una vez que ha corrido `athenea visibility`. Un shadow catcher dice `catcher`, un light catcher
`lightCatcher`; `athenea lights merge` añade a una copia un
`lightLayer:<grupo>` por grupo de lámparas. La referencia de atributos es
[`operations.es.md §4.3`](operations.es.md#43-los-schemas-de-api).

Cada slot se escribe, sobreviviera o no una gaussiana en él: uno vacío lleva
opacidad cero y no estira el extent de la nube hasta donde esté. El orden pone
cada slot vacío al final, así que un lector que los descarta deja cada otra
gaussiana en su índice. Conservar los
slots es lo que mantiene los arrays por gaussiana índice a índice, que es lo
que permite leer las influencias del esqueleto, los ids y los armónicos con el
mismo índice.

**O un `.athc`.** Con `-o x.athc` los registros van del dispositivo a una nube
en el dispositivo (`CloudLoader::upload` de un buffer del dispositivo), a
niveles de detalle allí (`lod::LodBuilder`), y fuera como los bytes del
fichero (`lod::writeAthc`). Un `.athc` guarda posiciones, forma, armónicos y
las normales de sombreado; no tiene sitio para el material con que refleja
una nube reiluminada, los ids Cryptomatte, el índice de un vidrio, el eje
vertical y la unidad, un esqueleto o un transfer -- los dos últimos se
rechazan, el resto se dice. Sus niveles están en orden de Morton, no en el
orden de la superficie, y no lleva coordenadas de origen.

### 6.10 Cómo se comprueba cada fase, y qué midió

| Fase | Lo comprueba | Qué afirma |
|---|---|---|
| la proyección y la celda | `athenea_aofx_tests "[mesh2splat]"` | un cuadrado unidad a una resolución conocida da una cuenta conocida, y cada gaussiana tiene un ancho conocido |
| la celda acotada | los mismos, casos `[cell]` | un límite que muerde cambia la cuenta, y uno que no la deja bit a bit |
| densidad por malla | `ctest -R mesh2splat_density` | el plano pequeño de una escena de dos mallas saca decenas de gaussianas por modelo y centenares por malla |
| GeomSubsets | `athenea_mesh2splat_tests` (tras el fixture `mesh2splat_outputs`) | dos caras enlazadas en rojo y azul sobre una malla verde salen rojas y azules, tantas de cada, nada verde |
| el presupuesto | los mismos | dos mallas iguales con un presupuesto de la mitad de lo que quieren conservan más o menos la mitad cada una |
| la celda desde una cámara | los mismos | la tarjeta a tres unidades de la lente tiene más del triple que la que está a siete |
| salida `.athc` | los mismos | las mismas tarjetas como `.athc` y como escena se dibujan igual (p99 como mucho 1) |
| los rayos del bake en el dispositivo | `athenea_usd_tests "[mesh2splat]"` | cada rayo empieza a `1e-4` de la diagonal de la caja; el bake del dispositivo responde lo que el del host; las pasadas responden como una |
| el bake en dos mitades | `athenea_usd_tests "[split]"` | directa e indirecta ajustadas por separado y combinadas responden lo que el bake entero, a 1e-4, y cada punto junto a una pared iluminada tiene luz indirecta |
| las pasadas adaptativas | `athenea_usd_tests "[adaptive]"` | con sumas cuya varianza difiere cien veces, la mitad ruidosa recibe de 8 a 12 veces las pasadas de la tranquila, y entre las dos el presupuesto con un 5 % |
| el filtro del bake | `athenea_aofx_tests "[bakefilter]"` | un escalón de luz ruidoso sobre un plano vuelve con menos de una cuarta parte de su error, cada lado del escalón a menos de 0.05 de su propia luz |
| entero o nada | `athenea_core_tests "[platform]"` | un escritor que falla no deja fichero ni parcial |
| el mapa de recorte | `athenea_aofx_tests` | un alfa de 0.3 se vuelve una opacidad de 0.3, no una gaussiana o nada |
| el bake de luz | casos de bake de `athenea_usd_tests` | un plano lambertiano vuelve con la radiancia que dice la aritmética, y un metal no sale negro |
| el ajuste de armónicos | los mismos | el ajuste reproduce una función direccional conocida dentro de tolerancia |
| los ids | `athenea_usd_tests "[crypto]"` | los ids que nombra la matte de un frame son exactamente los prims que leyó la conversión |
| el horneado de visibilidad | `athenea_technique_tests` | un factor horneado coincide con uno trazado dentro de tolerancia |
| el relieve | `athenea_aofx_tests "[displacement]"` | bajo una tienda de altura cada gaussiana está a la altura que lee el mapa, mira según la pendiente y tiene el tamaño de su parte de una celda partida en dos; una altura constante mueve la superficie y no parte nada |
| la lectura de la altura | `athenea_usd_tests "[displacement]"` | el scale y el bias de UsdUVTexture en el canal conectado, el nodo de MaterialX y su scale, una constante, y una malla escalada por dos |
| el bake del relieve | los mismos | puntos de un plano llano orientados 40 grados hornean lo que hornea un plano girado de verdad 40, dentro de un 3 % |
| los bloques | `athenea_aofx_tests "[simplify]"` | un cuadrado de un color a 64 celdas saca 2144 gaussianas frente a 4160, todas sobre él, de ese color y de una, dos, cuatro u ocho celdas de ancho; bajo un damero de casillas de cuatro celdas, ni una menos |

Medido, y registrado en `decisions.md` con el hardware en el pie:

| Qué | Número |
|---|---|
| el peón de ajedrez, convertido | 729 073 gaussianas, 25 s a 64 caminos (debug) |
| su cuerpo contra el de la malla | 0.099 / 0.097 / 0.085 contra 0.085 / 0.099 / 0.098 |
| horneado entero, contra cuerpo más pulido, contra relit | 0.137, 0.110, 0.044 — la malla lee 0.085 |
| 64 caminos contra 256 | indistinguibles |
| el Mustang, por modelo contra por malla | 375 199 contra 934 338 gaussianas |

### 6.11 Los fallos que le dieron forma

Cada uno es una línea aquí y una sección allí; el registro tiene el síntoma,
la causa y la medida.

- Los programas del bake se compilaron ciegos a la variante de bake, y una
  gaussiana de 729 073 volvió iluminada.
- Un bake no tiene cámara, así que no puede tener headlight: lo que quedaría
  horneado es una lámpara puesta donde estuviera la cámara de un píxel.
- Horneado a lo largo de la normal, el mármol volvió como plástico pulido — el
  motivo de que exista `bakeBody`.
- Direcciones sorteadas al azar daban sal y pimienta que cuadruplicar los
  caminos no tocó; estratificadas, la misma cuenta salió limpia.
- Un rayo que arrancaba en la superficie horneaba negro a ángulo rasante.
- Un rayo que arrancaba a un milímetro del modelo horneó gris el anillo de oro
  del peón.
- La conversión leía la pose de reposo donde la escena estaba posada, así que
  una nube con esqueleto se construía de un pájaro que ya había salido de su
  bind pose.
- Un slot sin nada dentro se conserva, para que los arrays queden índice a
  índice.
- Un USDZ llega gris, porque nadie declaró el binding que espera.
- La cuenta y el emit, dos kernels, discreparon sobre el centro de una celda
  justo en la diagonal de un cuadrado en cuanto el emit cambió de forma: tres
  slots dados, dos escritos, y el tercero una gaussiana de tamaño cero en el
  origen.
- La red de material perdía el espacio de color de una textura y el albedo
  volvía lineal donde era sRGB.
- La opacidad es cobertura, no cristal: el valor de un mapa de recorte es la
  opacidad de la gaussiana.
- La densidad es de la malla, no de la escena — y hizo falta un suelo bajo un
  coche para verlo.
- El fit promediaba sus samples en el espacio codificado, así que toda zona de
  contacto de toda nube horneada estaba un tercio oscura — cosa que sólo podía
  enseñar un occluder, y la enseñó la esquina de un transfer.
- `--glass-opacity` se enviaba a la conversión con el nombre de un edit, así
  que el número no llegaba a ninguna parte y todo cristal salía opaco.

### 6.12 Aplanado para un visor estándar (`athenea flatten`)

Una nube TX es un máster: se vuelve a sombrear bajo cada cielo. `athenea
flatten` (`apps/athenea/src/CmdFlatten.cpp`, `render/Flatten.h`) la convierte
en lo que puede dibujar un visor que solo conoce armónicos de grado 3, en tres
pasos, todos en el dispositivo:

1. **La matriz del ajuste, una vez** (`shaders/athenea/splat/flatten_fit.slang`).
   En el marco propio de una gaussiana (+z su orientación) las N direcciones
   de Fibonacci y sus pesos son los mismos para todas las gaussianas de una
   clase -- una superficie, con peso `--back-weight` por detrás; una pared
   fina, con peso en toda la esfera --, así que los mínimos cuadrados
   ponderados y regularizados son una sola matriz M (16 x N por clase),
   resuelta con un Cholesky en el dispositivo. Ahí se encuentra también el
   suelo de rugosidad.
2. **El frame** (`splatFlatten`, en `splat_project.slang`). El sombreado relit
   de la proyección es una sola función, `relitToward`, a la que `projectSplat`
   llama para la cámara y `splatFlatten` para un ojo en cada dirección: una
   nube aplanada es lo que dibuja el raster, por construcción. Lo que muestra
   cada dirección -- codificado en sRGB, como lo mostrará un visor -- entra en
   M, las bandas altas se encogen hasta que nada por delante baja de negro, y
   el ajuste se gira al marco del fichero con la regla de 26 puntos de
   Lebedev (exacta para grado 3 por grado 3; sin matrices de Wigner).
   `TileRasterizer::render` hace esto en lugar de dibujar cuando
   `RenderSettings::flatten` está puesto, una porción de 65 536 gaussianas por
   envío; `StageRenderer::flatten` lo pone durante un frame. Un receptor de
   sombra se aplana a negro con la opacidad que le da el frame
   (`catcherOpacity`).
3. **El empaquetado** (`flatten_pack.slang`): floats de PLY, los seis flujos
   de SPZ (cada byte calculado como lo calcula el empaquetador de Niantic,
   cuatro por hilo), bloques de glTF, todo en la unidad elegida (las
   posiciones por ella, ln σ más su logaritmo). `io/SplatWriters.h` los
   enmarca y los escribe; gzip y ZSTD son lo único que se les hace a los
   bytes. Los mismos kernels cuentan lo que perdería cada unidad y miden las
   bandas altas contra el clamp de 8 bits de Spark (un histograma de |c| por
   banda, su percentil 95 encontrado en un kernel de un solo hilo).

No es un bundle AOFX: su sombreado es el sombreado relit del propio motor bajo
el cielo preparado del frame, al que un bundle no llega. Añadir un formato es
un kernel en `flatten_pack.slang`, un método en `FlattenPack`, un escritor en
`io/SplatWriters.h` y una línea en `CmdFlatten.cpp`; el viaje de ida y vuelta
por el lector de este motor es lo que comprueba
`athenea_render_tests "[flatten]"`.

**Procedencia.** `cmake/WriteCommit.cmake` escribe `athenea/Commit.h`
(`ATHENEA_COMMIT`, `git describe --always --dirty`) en cada compilación del
target `athenea`, y lo reescribe solo cuando el commit cambió. Lo que un
fichero aplanado dice de cómo se hizo se construye una vez en
`CmdFlatten.cpp` y se escribe en el sitio que cada formato tiene para ello;
nada de lo que se añada ahí debe depender de la hora ni de la velocidad de la
ejecución, para que otra ejecución escriba los mismos bytes. El cielo, su
giro y sus luces pasan por `skyLayer` (`Mesh2SplatValidate.h`), el mismo
para la escena aplanada y para el GT que traza `--validate`, y el giro de
una cúpula es `usd::stageDomeTurns`: la transformación local que la gira en
torno al eje vertical del mundo hagan lo que hagan sus padres. Qué
materiales mide una validación, cuáles se salta y qué mallas apaga cada
frame es `validateFrames` (`ValidateFrames.h`).

Una secuencia (`--range`) se corta en páginas SPZ por frame; con
`--keep-order` las gaussianas de cada frame van a las páginas en el orden
propio de la escena, que para una nube de mesh2splat es el orden de su
superficie: la gaussiana i de la página de cada frame es la gaussiana i de la
nube, cuyas coordenadas de origen guarda el fichero de la nube
(`athenea_mesh2splat_tests "[source]"`).

### 6.13 Un volumen en gaussianas (`athenea vdb2splat`)

Propuesta 103: la extinción de un volumen de niebla como
μ_t(x) = Σ σ_i G_i(x), con G_i de pico uno -- el modelo cuya transmitancia a lo
largo de un rayo tiene forma cerrada (erf) y es un producto al que no le
importa en qué orden llegan sus factores. Las piezas:

- **`io::readVdbGrid` / `readVdbVec3Grid`** leen la densidad, la temperatura
  y Cd como NanoVDB; `io::writeNanoGrids` escribe grids float de vuelta como
  `.vdb` (de NanoVDB a OpenVDB, una redisposición).
  Un `VdbSelection` con `clip` lee un ladrillo de una grid (su caja de
  índices): el fichero se abre con la carga diferida de OpenVDB y se lee
  recortado a la caja, así que solo se descomprimen las hojas de dentro.
  `io::readVdbCells` lee solo la estructura de una grid -- el origen y la
  cuenta de activos de cada hoja, y cada tile activo cortado en las celdas de
  8³ que cubre -- para el plan de ladrillos.
- **`world::VolumeSplats`** (`shaders/athenea/volume/vdb_splats.slang`) es
  el lado del motor: `packLeaves` dispone las hojas de la grid de densidad
  como la imagen que lee el efecto (513 entradas por hoja; las otras grids se
  leen en los vóxeles de la densidad a través de sus propios árboles);
  `splatToGrid` es la vuelta, la mezcla evaluada en los vóxeles activos de una
  topología y escrita en los valores de la grid en su sitio (un grupo por
  hoja, cada gaussiana cuya caja toca la hoja, enviado por tramos); `fixture`
  y `randomMixture` hacen en el dispositivo los volúmenes de los tests y de
  las medidas; `compare` y `rays` son las métricas; `exportRecords` convierte
  las gaussianas en los registros de un ParticleField en el mundo (la
  covarianza M Σ Mᵀ diagonalizada con rotaciones de Jacobi). Para los
  ladrillos: `boxSums` (la masa de un ladrillo en su núcleo y con su margen,
  y la energía de su núcleo), `select` (los registros cuyo centro cae en una
  caja, o cuya caja la toca, añadidos con un contador atómico: no guardan su
  orden) y `transform` (registros al marco de índices de otra grid: la
  precisión K⁻ᵀ P K⁻¹ factorizada de nuevo).
- **Ladrillos** (`--tile-dir`, `runTiled` de CmdVdb2Splat.cpp): el plan es
  un k-d de las celdas por la celda mediana a lo largo del lado más largo,
  sobre planos de celda, hasta que un ladrillo con su margen tiene
  `--tile-cells`; luego tres pasadas por los ladrillos, el resultado de cada
  ladrillo un fichero para que una ejecución siga donde paró -- sumas,
  ajustes (se quedan las gaussianas centradas en el núcleo) y la pasada de
  las costuras (cada ladrillo otra vez, en caliente desde cada gaussiana de
  los primeros ajustes que lo alcanza: el `Previous` del efecto con
  `keepSlots`, sin rondas de densificar ni de podar). `--measure` devuelve
  cada núcleo desde las gaussianas cuya caja lo toca y suma las sumas. El
  host lee ficheros, planifica cajas y reparte el presupuesto con las sumas
  de los kernels: contabilidad.
- **El efecto Vdb2Splat** (`plugins/vdb2splat`) es el ajuste, cada pasada un
  kernel de `vdb2splat.slang`; su cabecera describe las pasadas:
  1. *Momentos por bloque.* Un grupo por hoja reduce sus 512 vóxeles (en orden
     de Morton, así un bloque de 2³, 4³ y 8³ es una racha) a los momentos
     brutos de sus 73 bloques -- masa, primeros y segundos momentos, y la
     cuenta, la suma y la suma de cuadrados de la temperatura; los bloques de
     16³ vóxeles en adelante suman los de sus ocho hijos, desplazados a su
     propio origen, porque los momentos brutos se suman.
  2. *El error de un bloque*: lo que su gaussiana de momentos deja sola de la
     densidad, Σ (ρ − ρ̂)², más `emissionWeight` veces la dispersión de la
     temperatura en él en unidades de densidad -- decidido por error, no por
     densidad, así una llama de humo fino gana gaussianas.
  3. *El corte*: los bloques cuyo error está por debajo de τ y el de cada
     antecesor por encima (un bloque de 2³ se queda en cualquier caso). El host
     biseca τ sobre la cuenta hasta que el corte tiene `initFraction` del
     presupuesto; una compactación de un solo grupo escribe el corte en orden
     de nodo.
  4. *Refinado*: primero pasos de EM -- cada gaussiana se lleva a los
     momentos de la densidad de la que es responsable, ρ w_i / ρ̂, recogidos
     dentro de su corte y divididos por la parte de masa y de varianza que el
     corte conserva (0,99343 y 0,97489 a 3,5 desviaciones), un punto fijo en
     una mezcla que es la grid -- y luego Adam sobre (μ, log σ, A), con A el
     factor de Cholesky inferior de la precisión, su diagonal por su
     logaritmo y sujeta entre `minStd` y un tercio de `maxBlock`, y cada
     término fuera de la diagonal dentro del doble de la media geométrica de
     las diagonales que tiene al lado. La pasada hacia delante es un grupo
     por hoja sobre las gaussianas cuyas cajas la tocan -- la lista de cada
     hoja se construye en cada iteración (contada con atómicos sobre enteros,
     escaneada en orden de hoja, rellenada y luego ordenada por hueco en
     memoria de grupo, así el orden de las sumas no lo decide ninguna
     carrera) --; el gradiente lo recoge la gaussiana, un grupo cada una
     sobre los vóxeles de su caja, reducido en memoria de grupo: en ningún
     sitio hay atómicos sobre floats.
  5. *Densificar y podar* cada `densifyEvery` iteraciones hasta el 70 % de
     ellas: se libera una gaussiana con una parte despreciable de la masa;
     `splitShare` de los huecos nuevos de la ronda parten las gaussianas
     responsables de más residuo (Σ sobre sus vóxeles de su parte por el
     residuo al cuadrado, recogido con el gradiente) en dos a lo largo de su
     eje más largo, separadas una desviación, cada una con la mitad de la
     masa y el par conservando el segundo momento de la una; y el resto
     nacen en los vóxeles que la mezcla deja más por debajo (el host
     biseca el umbral del residuo sobre la cuenta) en los huecos libres, en
     orden de hueco.
  6. *Atributos* al final, con la geometría fija: la temperatura y el Cd de un
     vóxel son Σ c_i w_i / Σ w_i con w_i = σ_i G_i(x), lineales en c,
     ajustados por mínimos cuadrados ponderados por la densidad, cada paso
     precondicionado por la suma de la fila del hessiano (las partes en un
     vóxel suman uno, así que acota el acoplamiento entre gaussianas que se
     solapan; la diagonal sola se pasaba más o menos en el solape y llevaba
     las temperaturas a cero).
  7. *Una secuencia* (`Previous`, `Velocity`, `keepSlots`): un frame arranca
     de las gaussianas del anterior en sus mismos huecos (v2sWarm), cada una
     llevada por el flujo -- su centro con un paso de punto medio, su
     covarianza con F Σ Fᵀ, F = I + dt ∇u por diferencias centradas -- y
     refinada con Adam; la salida deja cada hueco en su sitio, así un hueco es
     una gaussiana de un frame al siguiente.

  Lo que cruza al procesador son cuentas: la caja de las hojas (para
  dimensionar el scratch), cuántos bloques deja un τ y cuántos vóxeles deja
  por debajo un umbral (para bisecar), y el total de una compactación. El
  orden de la salida es el de los huecos, que no lo decide ninguna carrera.

La vuelta y el ajuste comparten una evaluación -- G cortada a 3,5
desviaciones, la misma caja --, así que el error propio del ajuste es el de la
vuelta hasta los dígitos (`athenea_aofx_tests "[vdb2splat]"` los mantiene a
menos de 10⁻³). Una grid que vuelve es una grid como cualquier otra para
`world::VolumeSet` y medium.slang: nada en el path tracer sabe que fueron
gaussianas.

Lo que aún no hace: nacimientos y muertes en los huecos de una secuencia más
allá de lo que hacen densificar y podar, y el bucle del §3.5 de la propuesta; una topología propia para la
vuelta (se reutiliza la de la entrada, o con ladrillos otra resolución del mismo volumen leída entera); partir una gaussiana que pasa del
tope de tamaño (el tope es un recorte de la diagonal del factor); el
binning para la vuelta y para los rayos, que aún visitan todas las
gaussianas por hoja o por rayo; con ladrillos, la temperatura y Cd, y una
vuelta escrita ladrillo a ladrillo sobre una topología demasiado grande para
leerla entera.

### 6.14 Un medio de gaussianas en el raster

Propuesta 105 §3–§4: las gaussianas que escribe `athenea vdb2splat`, dibujadas
por el raster como el medio que son. Las piezas, en el orden en que las
encuentra un frame:

- **Subida.** Un ParticleField con `primvars:athenea:splat:volume` llega a
  `scene::CloudLoader` sin sus `opacities` (`usd::splatStreams`: la
  validación descartaría las gaussianas tenues de las que está hecho un humo,
  y un medio no tiene opacidad); `CloudLoader::uploadVolume` empaqueta sigma,
  la temperatura y el albedo en dos palabras por gaussiana
  (`scene/volume_pack.slang`) en `GpuSplats::volume`, que es lo que dice que
  una nube es un medio. Las constantes del medio van en la instancia
  (`render::SplatVolume`).
- **Proyección** (`splat/splat_volume.slang`, el `projectVolume_` de
  `TileRasterizer`). La precisión en la vista, P = N⁻ᵀ N⁻¹ con N la parte
  lineal de la vista por R S, y su factor de Cholesky superior U: lo que
  necesita el blend es U (seis floats), m = U c y la extinción de pico, y van
  en conic.w, colour.xyz y surfel del registro y en la entrada de `slopes` del
  slot, con el registro marcado `kVolumeMark`. Los tiles son la imagen del
  elipsoide al nivel del corte -- la cónica (cᵀPc − k) P − (Pc)(Pc)ᵀ en las
  coordenadas del rayo -- una décima más ancha que el corte; donde el
  elipsoide cruza el plano de la cámara la gaussiana toma todos los tiles. La
  clave de profundidad es la del centro.
- **Blend** (`volumeAlpha` de `splat_blend.slang`). En un píxel, para su rayo
  r = ((x − cx)/fx, (y − cy)/fy, 1): u = U r, t* = u·m / |u|², d² = |t* u − m|²,
  y la integral de G sobre la cuerda que corta el elipsoide de 3,5
  desviaciones, recortada en t = 0 y en la capa bajo los splats, con erf. Un
  registro de un medio detrás de esa capa no para el recorrido: su cuerda
  puede llegar por delante de ella.
- **Sombreado** (`technique::VolumeSplatShading`,
  `technique/volume_splat_shade.slang`), un dispatch por medio y frame, antes
  del raster: la emisión (una constante, y el cuerpo negro de la tabla de
  `volume_blackbody.slang`, construida en el dispositivo una vez), el
  scattering simple de cada luz a través de la transmitancia que da el mapa
  de sombras de nubes en el centro de la gaussiana (para una luz distante,
  tres lecturas a lo largo de la luz a través de la gaussiana, Gauss-Hermite),
  un término de cúpula con las direcciones de cúpula del mapa, y las octavas
  de Wrenninge.
- **Sombras** (`technique/splat_shadow_volume.slang`). La gaussiana de un
  medio suma al mapa su propia profundidad óptica a lo largo de la luz, con
  la huella 2D que tiene ahí la gaussiana de una superficie y el pico de la
  integral de línea, en un total y tres pares de Fourier propios del medio
  tras las palabras de las superficies (`shadowStrideOf` de
  `splat_shadow_read.slang`, `ShadowMapJob::mediumCoefficients`): la
  transmitancia de un receptor es la de las superficies leída como antes por
  la del medio a su profundidad, así que el mapa sombrea las mallas y las
  nubes con el medio y el medio con ellas y consigo mismo, y una superficie
  detrás de un humo conserva su lado iluminado. Un frame solo de splats
  construye el mapa donde hay un medio entre ellos; el alcance del medio (la
  caja de sus centros ensanchada 3,5 desviaciones, `restBounds`) es de lo que
  se dimensiona el mapa.

Lo que no hace: el §2b de la propuesta (las gaussianas como medio del path
tracer), los momentos para un blend independiente del orden (§3, b), la
imagen de una cúpula con textura, la luz que rebota en el suelo hacia el
medio, las ediciones sobre un medio, un medio en un `.athc` o bajo niveles de
detalle, y `UsdVol` convertido en medio al cargar (§5).

## 7. Dependencias y toolchain

**Obligatorio.** Slang en `SLANG_ROOT` (un error fatal nombra la release si
falta), OpenUSD con MaterialX y su generador de Slang en `ATHENEA_USD_ROOT`, zlib,
y un compilador de C++20 con Ninja y CMake.

**Traído al configurar.** slang-rhi (fijado a un commit y parcheado), CLI11,
nlohmann_json, tinyexr, Catch2 bajo `BUILD_TESTING`, y GLFW con Dear ImGui
para el viewer.

**Opcional, y qué se pierde sin cada uno**: OpenColorIO (su view transform),
Open Image Denoise (el denoising), libwebp (`.sog`), OpenVDB (`.vdb`), zstd
(`.spz`), las cabeceras de OptiX (los pipelines de rayos en CUDA). Todos se
buscan solo en su propio prefijo, y cada uno imprime una línea de estado al
configurar diciendo si se encontró. Esa línea es el diagnóstico.

**Dawn, solo si se pide.** `ATHENEA_WEBGPU=ON` (los presets `*-webgpu`) enciende
el backend WebGPU de slang-rhi sobre Dawn tal como lo deja
`scripts/build-dawn.sh` en `ATHENEA_DAWN_ROOT`: los binarios contra los que está
escrito slang-rhi, en la versión que nombra su propio CMake, y el
`FetchPackage(dawn)` de slang-rhi apunta ahí, así que el configurado no
descarga nada. Si falta Dawn es un error fatal que nombra el script. `libdawn`
se copia a `bin/`, donde slang-rhi lo abre por nombre en ejecución.
`gpu::Backend::WebGPU` nunca es la preferencia de una plataforma; solo se abre
si se nombra.

**Los seis parches a slang-rhi** están en `cmake/patches/`, aplicados al
traerlo por un script que se salta los ya aplicados, porque FetchContent
vuelve a correr el comando sobre un árbol que puede llevarlos ya:

| Parche | Qué arregla |
|---|---|
| longitud del array de render targets en Metal | un array de render target cuya longitud Metal informaba mal |
| formato de vista de textura en Metal | una vista creada con el formato equivocado |
| símbolos del driver de CUDA | un símbolo del driver tapado por el del runtime |
| estructuras de aceleración en Metal | su manejo en Metal |
| errores de command buffer en Metal | un command buffer que fallaba en el dispositivo (sin memoria) disparaba un assert y abortaba el proceso; ahora el siguiente `submit` o `waitOnHost` devuelve `SLANG_E_OUT_OF_MEMORY`, que `gpu::CommandBatch::submit` convierte en `OutOfMemory` |
| límites del dispositivo WebGPU | un dispositivo WebGPU pedía todos los límites de su adaptador, y nada podía bajarlos; un `WGPUDeviceExtendedDesc` en la cadena del dispositivo baja ahora cuatro, que es como `ATHENEA_WEBGPU_WEB_LIMITS` sujeta una ejecución nativa a los de un navegador |

**hdAthenea para Blender** (rama `blender`). El objetivo es la compilación
de desarrollo de Blender (la diaria de la 5.3 alfa), cuyas bibliotecas se
mueven. Blender carga su propio OpenUSD, oneTBB, MaterialX, OpenColorIO y
OIDN, así que el plugin se compila contra cabeceras que coinciden con ellos y
se enlaza con las bibliotecas de Blender:

1. `scripts/build-usd-blender.sh [tag]` (una vez por cada USD al que se mueva
   Blender; v26.08 por defecto, el que lleva la diaria del 4 de octubre de
   2026 -- `nm libusd_ms.dylib` lo nombra): OpenUSD configurado como lo
   compila Blender -- monolítico, namespace `pxrBlender_v<versión>`, Python
   activado (las cabeceras de 3.13, de `uv python install 3.13`), el
   `usd_ctor.diff` de Blender como el renombre `pxrctor` -> `pxbctor`,
   aplicado a una copia de las fuentes para que un árbol compartido quede
   como está -- con oneTBB 2022.3, MaterialX 1.39.4 y OpenSubdiv 3.7.0, en
   `~/tools/usd-<versión>-blender`. Solo se compilan los targets de cabeceras
   de USD. El preset y `USD_VERSION` en el `__init__.py` del add-on nombran
   la versión; `register()` rechaza otra.
2. `cmake --preset macos-arm64-blender && cmake --build --preset
   macos-arm64-blender`: `cmake/BlenderUsd.cmake` sustituye a
   `find_package(pxr)`, cada target de USD un nombre para la `libusd_ms` de
   Blender, y compila `MaterialXGenSlang` desde las fuentes de 1.39.5 en el
   namespace de 1.39.4 sobre los shims de `integrations/blender/materialx`.
   Solo se compilan `hdAthenea` (con mesh2splat, flatten y compare dentro,
   `ATHENEA_HYDRA_COMMANDS`), los shaders y los bundles Mesh2Splat,
   SplatBakeFilter, SplatTransferZonal y Measure; sin ctest.

   En Linux el mismo script se ejecuta con `BLENDER_LIB=<blender>/lib`
   (Blender trae `libusd_ms.so`), y el preset es `linux-x86_64-blender`, que
   lee también `BLENDER_LIB`. Ese build no tiene `athenea` ni
   `athenea-mcp`: la `libusd_ms.so` de Blender deja los símbolos de Python
   al ejecutable de Blender, así que ningún otro programa la carga, y los
   dos targets quedan fuera de `all` ahí (`ATHENEA_BLENDER_NO_PROGRAMS`);
   los tests del add-on toman `ATHENEA_CLI` de un build
   `linux-x86_64-release`. En Windows, `scripts\build-usd-blender.ps1
   -BlenderDir <carpeta con blender.exe>` compila las cabeceras en
   `D:\tools\usd-<version>-blender`, OpenSubdiv 3.7.0 para el configure de
   USD (Blender lo enlaza dentro de `usd_ms.dll`), y una import library por
   cada DLL de Blender (`usd_ms`, `tbb12`, `MaterialX*`, `opencolorio_2_5`,
   OIDN) a partir de sus exports, con `python313.lib` al lado; el preset es
   `windows-x64-blender`, con `BLENDER_DIR` definido. El plugin lleva al
   lado las DLL de Slang y de zlib, y el add-on pone esa carpeta en el `PATH`
   antes de que USD lo abra, porque USD carga los plugins con `LoadLibrary`.
3. El add-on es `integrations/blender/athenea_hydra`, una extensión de
   Blender (manual de operaciones, 4.1.1): `__init__.py` el motor de render,
   sus ajustes y su panel y el hook de exportación USD; `commands.py` los
   puntos de entrada por ctypes y el trabajo que los ejecuta en un hilo (sus
   líneas, su progreso, su cancelación); `convert.py` la conversión y su
   panel; `export.py` la exportación con flatten; `look.py` la comparación
   con Cycles. Es contabilidad: exporta, compone stages, entrega argumentos
   y lee las líneas y los números de compare. Una elección por asset es del
   motor, nunca una opción nueva del panel; una opción es un override en
   *Overrides*.
4. Sus tests son scripts de Blender sin ventana, `tests/blender/run.sh
   [cpu|gpu|scenes|all] [salida]`: `test_module.py` (cpu: el registro, los ajustes de
   render, los stages y argumentos de una conversión y de una exportación; no
   abre ningún dispositivo); `tx_module.py` (gpu: el cubo sobre un suelo bajo
   forest.exr convertido con su catcher, renderizado frente al GT trazado,
   comparado con Cycles, exportado, traído como Blender splats, parado) y
   `viewport_readback.py` (gpu: el mapeo del color en float frente a media).
   Los de gpu usan el `athenea compare` de una compilación de escritorio
   (`ATHENEA_CLI`).
   `radiance_scenes.py` (scenes: escenas de gaussianas escritas en otro
   sitio, un `.usdc` cada una junto a `hdri/`, en la carpeta que dice
   `ATHENEA_SCENES_DIR` -- no están en el repositorio; cada una se abre como
   un Empty con `athenea_cloud` bajo un cielo de esa carpeta, se renderiza, y
   su cobertura se mantiene a menos de 0.05 de la cifra que el test guarda
   para ella; `athenea stage` debe dibujar el mismo fichero desde la misma
   cámara). `all` son los tres primeros.
5. El paquete es `scripts/package-blender-addon.sh` (`.ps1` en Windows; manual de operaciones,
   4.1.1). `integrations/blender/THIRD_PARTY_LICENSES.md` es su lista de
   terceros: lo que lleva el paquete y lo que deja a Blender. Una biblioteca
   añadida al paquete, o una dependencia de cabeceras nueva, añade su fila
   ahí y su línea `licence <componente> <ficheros>` al script en el mismo
   commit; el script se para ante un fichero de licencia que no encuentra,
   nunca sale sin él. Una biblioteca que se lleva se renombra `@loader_path`
   y se firma ad hoc ahí.

**El backend de gpe.** Metal en un Mac y CUDA donde se encuentra nvcc, por
defecto; `-DGPE_BACKEND_WANTED=Vulkan` construye gpe para Vulkan, con sus
kernels y los de cada bundle AOFX compilados a SPIR-V, y el dispositivo de
render prueba entonces Vulkan primero (en un Mac Metal sigue primero). Sólo
necesita las cabeceras de Vulkan, que slang-rhi ya ha traído; el loader del
driver se abre en tiempo de ejecución. En un Mac corre sobre MoltenVK
(`brew install molten-vk vulkan-loader`), que prueba el backend y nada de su
velocidad.

**Submódulos.** `third_party/gpe` sigue la rama `lrt-fixes`,
`third_party/aopenfx` `cuda-half`, `third_party/genlock` `main`. Un cambio en
gpe o aopenfx se commitea en el submódulo y se sube antes de mover el pin aquí,
para que un clon encuentre el commit fijado. El repositorio de genlock es
privado y su entrada lleva `update = none`: un clon lo omite y compila sin
`athenea live` (`ATHENEA_WITH_GENLOCK` apagado); `git submodule update --init
--checkout third_party/genlock` lo trae donde está disponible.

**Licencias.** athenea es Apache-2.0: `LICENSE` y `NOTICE` en la raíz. Cada
componente de terceros que el árbol contiene, compila dentro o enlaza está en
`THIRD_PARTY_NOTICES.md` con el texto de su licencia literal, y una
dependencia nueva o un fichero derivado del código de otro añade su entrada
ahí en el mismo commit. Un fichero derivado conserva en su cabecera el aviso
de copyright y la licencia del original, como
`plugins/mesh2splat/mesh2splat.slang` conserva los de mesh2splat (BSD
3-Clause con una cláusula sobre las marcas de EA), y su propia línea
`// Copyright (c) 2026 jesus luque.` para los cambios, la primera. Debajo van
la línea de copyright del original y una línea `SPDX-License-Identifier`
(`Apache-2.0 AND MIT` para código de athenea sobre un original MIT, como
`Sog.cpp`; `Apache-2.0` para el port de ACES). gpe y genlock, los submódulos
del propio autor, también son Apache-2.0, cada uno con su `LICENSE` y su
`NOTICE`. El build copia los tres
ficheros junto a `bin/`, dentro del `Contents/Resources` de cada bundle AOFX y
en `hdAthenea/resources`, y `cmake --install` los pone en `share/doc/athenea`
y dentro de los bundles instalados.

## 8. El registro de diseño

`docs/decisions.md` es el registro: una sección por subsistema o por trabajo,
añadida al final, nunca reordenada. Una sección dice qué se decidió y contra
qué alternativa, qué lo comprueba, qué se midió (con el hardware y el preset),
y qué no está hecho. Los hitos M0 a M11 son también secciones suyas, y el
trabajo posterior se pliega dentro del hito que posee el subsistema en vez de
añadirse como uno nuevo.

Qué va ahí y no aquí: un número, una derrota, una alternativa rechazada, una
medida. Qué va aquí y no ahí: cómo funciona la cosa ahora, y cómo se cambia.

### 8.1 Versiones

Una sola versión, en la línea `project(athenea VERSION X.Y.Z)` del CMakeLists
principal; el CLI la toma de ahí (`athenea --version`, `athenea info`). Una
versión publicada es una etiqueta `vX.Y.Z` en `main`, hecha solo después de que
el `ctest` entero pase con la GPU presente -- un test que se salta por no tener
dispositivo no es un aprobado, así que antes de etiquetar se lee el número de
tests saltados -- y con una entrada en `CHANGELOG.md` que nombra lo que trae y
sus commits. Una versión menor es un conjunto de trabajo unido; una de parche
arregla lo que publicó una menor. La etiqueta y `main` se suben juntas al
repositorio privado.

## 9. Deudas conocidas

- **Windows.** El motor, los tests y los plugins compilan de forma nativa con
  MSVC (`windows-x64-*`, `scripts/*.ps1`), en CUDA, Vulkan y D3D12. Falta:
  un denoiser en D3D12 (OIDN no tiene dispositivo D3D12), `mesh2splat` en
  D3D12 y Vulkan (gpe, que ejecuta sus kernels AOFX, no tiene ninguno de los
  dos backends), y el add-on de Blender y el bundle OpenFX verificados allí.
- **El ABI en un comentario.** El comentario de cabecera del `CMakeLists.txt`
  raíz todavía dice que aofx está en el ABI 23; el código va por el 25 desde
  hace tiempo. La regla no puede atrapar un número escrito en prosa.
- **Un módulo que falta en una tabla.** `image` es un módulo real del orden de
  dependencia y no está en la tabla de `CLAUDE.md`.
- **La lista de AOVs, tres veces.** `StageRenderer::displaySource` es la
  verdad; el comentario que tiene encima y la cadena de ayuda de la
  herramienta MCP la repiten, y las dos van ya con retraso respecto a las
  salidas Cryptomatte.
- **Los huecos de Cryptomatte**, escritos donde toca: la ruta trazada de
  splats solos no escribe matte, los puntos no llevan id, y una silueta de
  malla no tiene cobertura subpíxel porque la visibilidad es una muestra.

## 10. Glosario

Los mismos términos que [`operations.es.md`](operations.es.md#10-glosario),
con los que solo importan por dentro:

| Término | English | Qué significa aquí |
|---|---|---|
| buffer de visibilidad | visibility buffer | `(instancia + 1, triángulo)` por píxel, lo que escriben las tres rutas de malla |
| pila de lobes | lobe stack | a lo que evalúa un material en un punto: una lista de términos con peso |
| kernel de comprobación | check kernel | un oráculo de GPU en `shaders/athenea/test`, que cuenta lo que está mal |
| registro | record | un splat tal como lo guarda un fichero, antes de decodificar |
| slot | slot | el índice de un splat proyectado dentro del buffer proj de un frame |
| par | pair | una entrada (tile, splat) que recorre el blend |

## Construir dentro de otro proyecto

El motor se construye como subdirectorio de otro proyecto CMake -- el
compositor para el que se escribió lo construye dentro de su propio árbol --
y el mismo `CMakeLists.txt` sirve a las dos formas. Lo que el padre pone,
antes de `add_subdirectory`:

| variable | significado | valor por defecto standalone |
|---|---|---|
| `ATHENEA_EMBEDDED` | el padre aporta gpe, genlock, aopenfx y spz; el motor deja sus directorios de salida fuera de los del padre | `OFF` |
| `ATHENEA_BUILD_APPS` | `athenea` y `athenea-mcp` | `ON` |
| `ATHENEA_BUILD_PLUGINS` | los bundles de `plugins/` | `ON` |
| `ATHENEA_BUILD_OFX` | `Athenea.ofx.bundle`, el plugin OpenFX de `integrations/ofx` (macOS, Linux y Windows; enlaza solo la biblioteca de soporte de `third_party/openfx` y maneja `athenea-mcp`) | `ON` |
| `ATHENEA_BUILD_VIEW` | `athenea view` (GLFW, Dear ImGui) | `ON` |
| `ATHENEA_WITH_GENLOCK` | el módulo sched, `athenea live` y sus tests, contra genlock | `ON` si `third_party/genlock` está descargado; `OFF` si no y en iOS |
| `ATHENEA_SHADER_OUTPUT_DIR` | dónde se copian los shaders para el compilador en tiempo de ejecución | `<build>/shaders` |
| `AOFX_BUNDLE_DIR` | dónde deja un bundle `aofx_add_bundle` | `<build>/aofx` |
| `AOFX_BUNDLE_ID_PREFIX` | el prefijo DNS inverso del `Info.plist` de un bundle | `rt.sparrow.aofxp.` |

Todo target que un padre pueda tener ya -- `gpe`, `genlock::genlock`,
`aofx::aofx`, `aofx::host`, `slang-rhi`, `nlohmann_json::nlohmann_json`,
`OpenColorIO::OpenColorIO`, `Catch2::Catch2WithMain` -- se busca por nombre
antes de crearlo, y `ofxp::spz` sustituye a la copia propia de spz del motor.
Las rutas propias del motor pasan por `ATHENEA_ROOT` y `ATHENEA_BUILD`, nunca por
`CMAKE_SOURCE_DIR` ni `CMAKE_BINARY_DIR`, que son las del padre; y los módulos
CMake propios se incluyen por ruta, porque un padre bien puede tener un
`cmake/Warnings.cmake` propio antes en la ruta de módulos. `ATHENEA_USD_ROOT` es
ahora variable de caché, así que un build fuera de los presets puede decir
dónde está OpenUSD. Una cosa que saber de un directorio de build que ya
configuró una vez: `find_package` guarda `TBB_DIR` en la caché, y una ruta de
prefijos que cambie después no se consulta -- `cmake -UTBB_DIR` cuando
`athenea info` cuenta dos.

`athenea::engine` es lo que enlaza quien embebe: el renderizador entero, sin el
visor, el servidor MCP, los plugins del host -- ni `athenea::usd`, que quien
embebe y lee stages enlaza al lado, con un USD construido contra el TBB que
tenga el resto de su proceso. `athenea::io` toma el `TBB::tbb` que el padre haya
encontrado antes de buscar el propio de USD, por la misma razón: un TBB.

Quien embebe y ya maneja la GPU le pasa su dispositivo a un stage:
`usd::StageRenderer::open(path, device)` construye el delegado de render y el
motor sobre ese `gpu::Device` en vez de abrir un segundo, y todas las llamadas
al renderizador salen entonces del único hilo de GPU de quien embebe. Listar
los prims de un stage no necesita renderizador: `usd::outline(path, prim)` y
`usd::stageCameras(path)` leen sólo el stage -- sin Hydra, sin dispositivo --
para una vista en árbol en el hilo que la dibuje. `setPrimVisible(prim,
visible)` oculta un prim con una opinión de sesión y, para mostrarlo, borra esa
opinión en vez de forzar `inherited`. `setPrimTransform(prim, localToParent)` coloca un prim con una matriz de la
misma manera (la convención del motor: la traslación en la última columna): la
primera llamada deja un solo `xformOp:transform` en el session layer y las
siguientes solo cambian el valor de ese op, así que un host mueve prims en cada
frame sin reabrir el stage; `clearPrimTransform(prim)` devuelve el transform
autorado. `scripts/build-usd.sh` con
`ATHENEA_USD_TBB=<prefijo>` enlaza en el prefijo de USD un TBB que el proceso ya
tiene, en vez de construir otro (el OpenImageIO del compositor trae el de
Homebrew); OpenVDB 10.1 se construye entonces con `tbb/version.h` incluido a
la fuerza, que oneTBB 2021.12 y posteriores necesitan. `drawImage(camera,
time, width, height, technique)` es `render` sin la lectura -- los streams
asentados, un fotograma trazado reunido -- para quien embebe y lleva el
fotograma más allá desde `displaySource` por su cuenta.
`setShaderTexture(shader, input, file)` apunta la entrada de fichero de un
shader a otra textura como opinión de sesión (vacío devuelve la del stage).
Una textura llamada `aofx://<nombre>` la rellena quien embebe desde un buffer
del dispositivo en cada fotograma (`updateExternalTexture`); nunca se lee de
disco.
`usd::registerPlugins(directory)` hace lo que `PXR_PLUGINPATH_NAME`, para un
programa que no puede ponerla antes de que USD arranque (los esquemas de athenea,
desde `<build>/plugin/usd/atheneaSchemas/resources`).
