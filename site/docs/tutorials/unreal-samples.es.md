# Los athenea Samples para Unreal: cómo se hornearon las nubes

El proyecto *athenea Samples* para Unreal Engine contiene cinco niveles de
nubes horneadas por athenea: una galería de materiales, un final de ajedrez,
tres objetos bajo un cielo de estudio y bajo un cielo de exterior, y los
mismos objetos iluminados por lámparas. Esta página recoge los comandos con
que se hizo cada nube, las opciones que importan y el error medido de cada
una frente a un path trace de su origen. Cómo se abren los niveles y qué
muestra cada uno está en los tutoriales del propio plugin
(`Docs/athenea/tutorial-samples.md` en el repositorio atheneaUE5).

Todas las nubes son nubes TX (`--transfer`): cada gaussiana guarda cómo
responde a la luz de cada dirección, así que el sky light y las lámparas del
nivel la reiluminan al dibujar, y la misma nube sirve para el nivel de estudio
y para el de exterior. Las nubes se hornearon con athenea 0.8.1 en un M5 Pro.

## Fuentes y licencias

| Nivel | Fuente | Licencia |
|---|---|---|
| `L_Materials` | 16 materiales de MaterialX 1.39 `resources/Materials/Examples` (standard_surface, OpenPBR) sobre la shader ball de MaterialX | Apache-2.0 |
| `L_Chess` | El Open Chess Set (Academy Software Foundation): seis piezas y el tablero; un peón blanco revestido con un mármol de athenea con subsurface scattering | CC BY 4.0 |
| `L_Studio`, `L_Outdoor`, `L_Lamps` | una esfera, un toro y una caja de vidrio, generados para los samples | Apache-2.0 |
| Cielos | Poly Haven `autoshop_01`, `kloofendal_48d_partly_cloudy_puresky` | CC0 |

## La galería de materiales

Cada material se asigna a la shader ball y se hornea solo, con las celdas
dimensionadas desde una cámara que ve la bola con 256 píxeles de ancho, como
queda en la rejilla 4x4 de un frame 1080p:

```sh
athenea mesh2splat stages/<material>.usda --prim /World/ShaderBall --transfer \
  --cell-from-camera /World/Camera --camera-pixels 256 --max-splats 120000 \
  --bake-samples 64 --bake-extra 0 \
  --validate refs/<material> --validate-camera /World/Camera \
  --validate-size 512 512 --validate-paths 256
athenea convert <material>.usdc <material>.athc
athenea convert <material>.athc <material>.athz
```

`--validate` renderiza la malla de origen con el path tracer (256 caminos por
píxel) y la nube con el raster, desde la misma cámara, y escribe el relMSE y
la media de cada material. El transfer de un material con subsurface lo rehace
la resolución de difusión (`--subsurface-grid`, activa por defecto). La sombra
de la rejilla es un único shadow catcher horneado para las dieciséis bolas
juntas (`stages/board.usda`), de modo que no se solapan dos catchers.

| Material | relMSE, 120k gaussianas | relMSE, 600k | Media / path trace (G) | `.athz` |
|---|---|---|---|---|
| wood_tiled | 0.012 | 0.010 | 0.99 | 23.4 MB |
| velvet | 0.036 | 0.038 | 1.31 | 13.2 MB |
| ketchup | 0.041 | 0.042 | 0.36 | 21.7 MB |
| brick_procedural | 0.043 | 0.032 | 1.00 | 30.7 MB |
| plastic | 0.056 | 0.051 | 1.06 | 24.3 MB |
| jade | 0.065 | 0.048 | 0.77 | 24.9 MB |
| pearl | 0.090 | 0.075 | 0.70 | 21.4 MB |
| copper | 0.110 | 0.098 | 0.80 | 23.8 MB |
| carpaint | 0.123 | 0.111 | 1.14 | 24.3 MB |
| marble_solid | 0.158 | 0.134 | 0.96 | 20.5 MB |
| thin_film | 0.238 | 0.262 | 0.77 | 13.1 MB |
| aluminum_brushed | 0.324 | 0.389 | 0.76 | 18.2 MB |
| gold | 0.908 | 0.993 | 0.80 | 23.4 MB |
| chrome | 1.324 | 1.470 | 0.78 | 13.2 MB |
| glass_tinted | 1.351 | 1.931 | 0.72 | 30.0 MB |
| glass | 2.147 | 3.512 | 1.17 | 14.9 MB |

El path tracer toma el subsurface como difuso (las medias del ketchup y de la
perla frente a él son las de una bola difusa), mientras que la nube conserva
la luz que la resolución lleva a través del medio. Los reflejos nítidos
(cromo, oro) y el vidrio transparente son donde el transfer de una gaussiana
más se aparta de un path trace. El transfer de una bola se hornea en 2 a 11 s
(mediana 9,4 s).

## El final de ajedrez

Las piezas y el tablero se hornean en una sola pasada, con las celdas desde la
cámara del nivel a 1280 píxeles:

```sh
athenea mesh2splat stages/chess.usda --prim /World/Set --transfer \
  --cell-from-camera /World/Cam --camera-pixels 1280 \
  --bake-samples 64 --bake-extra 0 \
  --validate refs/chess --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
athenea mesh2splat stages/chess.usda --prim /World/Set --shadow-catcher --transfer \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/chess/chess_catcher.usdc
```

| Parte | Gaussianas | relMSE | Media / path trace (G) | `.athz` |
|---|---|---|---|---|
| Tablero | 2 996 777 | 0.050 | 0.96 | 434.9 MB |
| Reina blanca | 183 501 | 0.072 | 0.92 | 49.8 MB |
| Rey blanco | 153 194 | 0.055 | 0.96 | 41.7 MB |
| Torre negra | 97 212 | 0.025 | 0.82 | 20.7 MB |
| Caballo negro | 73 477 | 0.028 | 0.83 | 20.4 MB |
| Peón de mármol | 54 436 | 0.068 | 0.87 | 12.0 MB |
| Peón blanco, cuerpo | 53 051 | 0.039 | 0.97 | 13.8 MB |
| Peón blanco, cabeza de vidrio | 7 001 | 0.663 | 1.38 | 2.9 MB |

El peón de mármol lleva un peso de subsurface de 1. Su luz llega a través del
medio por el transfer, y el frame rebaja por ese peso la difusa directa de un
sol y de una lámpara para que se cuente una sola vez (athenea 0.8.2; el plugin
de Unreal hace lo mismo).

## Los objetos, bajo dos cielos y bajo lámparas

```sh
athenea mesh2splat stages/studio.usda --prim /World/Set --transfer \
  --bake-samples 64 --bake-extra 0 --validate refs/objects --validate-paths 256
athenea mesh2splat stages/studio.usda --prim /World/Set --shadow-catcher --transfer \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/objects/objects_catcher.usdc
athenea mesh2splat stages/lamps.usda --prim /World/Set --light-catcher \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/objects/lamps_light_catcher.usdc
```

Los tres objetos se hornean una vez y se dibujan en tres niveles. El nivel de
exterior cambia el cielo, y athenea saca su sol del mapa a una luz propia. El
nivel de lámparas dibuja las mismas nubes bajo una lámpara esférica, una
rectangular y un foco, sobre un light catcher: la respuesta del propio suelo a
las lámparas, que un light catcher hornea en lugar de un transfer
(`--light-catcher` no admite `--transfer`).

| Objeto | Gaussianas | relMSE | Media / path trace (G) | `.athz` |
|---|---|---|---|---|
| Esfera de plástico rojo | 149 650 | 0.033 | 0.94 | 36.9 MB |
| Toro de oro cepillado | 213 101 | 0.124 | 0.87 | 47.1 MB |
| Caja de vidrio | 312 132 | 0.124 | 0.43 | 56.8 MB |

## Qué cargan los niveles

Los niveles cargan cada nube desde su `.athz` y cada catcher desde su
`.usdc`:

- Un `.athz` guarda las mismas gaussianas que un `.athc`, con el transfer
  empaquetado sin pérdida, en un 25 a 60 % de su tamaño. Una bola de 120 000
  gaussianas ocupa unos 53 MB como `.athc` y de 13 a 30 MB como `.athz`.
- Un catcher va en `.usdc`, porque su `.athc` ocupa de 5 a 7 veces más.

El conjunto ocupa unos 1,25 GB.

Un `.athc` o un `.athz` guarda las gaussianas de una nube, pero no los valores
propios de su prim: si se reilumina, el índice de refracción de su vidrio, su
tabla de subsurface. Un stage que transmite uno lo nombra en un ParticleField
mediante `AtheneaStreamedAssetAPI` y escribe esos valores a su lado:

```usda
def ParticleField3DGaussianSplat "Marble" (
    prepend apiSchemas = ["AtheneaStreamedAssetAPI"]
)
{
    asset primvars:athenea:asset = @clouds/chess/Marble.athz@ (interpolation = "constant")
    bool primvars:athenea:splat:relight = 1 (interpolation = "constant")
    bool primvars:athenea:splat:linear = 1 (interpolation = "constant")
    int[] primvars:athenea:splat:subsurfaceIds = [-1660235199] (interpolation = "constant")
    float[] primvars:athenea:splat:subsurfaceWeights = [1] (interpolation = "constant")
}
```

Sin `relight` la nube se dibuja en su color base, sin iluminar. Los stages de
los niveles (`levels/<nivel>_athz.usda`) llevan
esos valores copiados de cada nube fuente, y `manifest.json` los lista por
nombre de prim. En Unreal un `.athz` se importa directamente, y el índice de su
vidrio y su peso de subsurface se ponen en el asset importado (`GlassIor`,
`Subsurface`) a partir de ese manifest.

athenea aún no reilumina una nube TX que lee en streaming de un `.athz` o de un
`.athc`: ese camino dibuja los gaussianos sin su transfer, en su color base,
aunque `relight` esté activado (`docs/decisions.md`, «Not done»). Por eso el
frame de referencia de athenea para cada nivel sale del stage que referencia
las nubes `.usdc` completas, `levels/<nivel>.usda`. El stage de cada nivel tiene
un prim RenderSettings que renderiza su frame a 1920x1080 con el domo oculto
(`athenea:domeVisible` desactivado), el frame con el que el test
`Athenea.Samples` del plugin compara su captura:

```sh
athenea stage levels/L_Chess.usda --render-settings /Render/Settings
```

En athenea un shadow catcher solo escribe el alfa del frame, la sombra para
componer, y ningún color; la comparación oculta también el catcher de Unreal.
