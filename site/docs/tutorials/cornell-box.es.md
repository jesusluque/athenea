# Una habitación cerrada: la Cornell box, horneada

Este tutorial convierte la Cornell box en gaussianas con su luz horneada y compara el raster de athenea de la nube con un path trace de las mallas. También muestra por qué un transfer TX, el modo que usan los demás tutoriales, no sirve para esta escena. Los comandos y los números de esta página salen de una ejecución en un Apple M5 Pro (Metal) con athenea 0.8.2.

## La escena

La caja se construye con los datos medidos del Cornell Program of Computer Graphics ([graphics.cornell.edu/online/box/data.html](https://www.graphics.cornell.edu/online/box/data.html)). Esos datos dan las paredes, los dos bloques, la abertura de la luz y la cámara en milímetros. Las reflectancias son el ajuste RGB habitual de los espectros medidos:

| superficie | color |
|---|---|
| paredes blancas, suelo, techo y bloques | 0.725 0.71 0.68 |
| pared roja | 0.63 0.065 0.05 |
| pared verde | 0.14 0.45 0.091 |

La luz es una `RectLight` de 130 x 105 mm justo bajo el techo, con `normalize` desactivado, intensidad 17 y color (1, 0.706, 0.235), y mira hacia abajo. Una `RectLight` emite a lo largo de su propio eje -Z, así que está girada -90 grados sobre X.

[make_cornell.py](files/make_cornell.py) escribe el stage, `cornell.usda`, en metros y con Y hacia arriba. Contiene una malla por color de pared, los dos bloques ligados al material blanco, la luz, una cámara que reproduce la vista de 39,3 grados de pbrt y unos `RenderSettings` a 1024 x 1024:

```sh
python3 make_cornell.py
```

## La conversión

```sh
athenea mesh2splat cornell.usda --prim /World/Box \
  --cell-from-camera /World/Cam --camera-pixels 1024 \
  --max-splats 1500000 --max-cells 4194304 --bake-samples 256 \
  --validate cornell_baked --validate-camera /World/Cam --validate-size 1024 1024 --validate-paths 1024
```

- **Sin `--transfer`**: cada gaussiana guarda la luz que le llega en esta habitación, incluido el sangrado de color de las paredes. La nube no necesita entonces ninguna luz al dibujarse, y no cambia si se añade una luz.
- **`--cell-from-camera` con `--camera-pixels 1024`**: las gaussianas son tan finas como un píxel de esa cámara a su distancia.
- **`--max-cells 4194304`**: con las 262144 celdas por defecto la pared del fondo se quedaba sin gaussianas, porque las paredes y el suelo de una habitación ocupan muchas más celdas que un objeto solo.
- **`--bake-samples 256`**: caminos por gaussiana. Una habitación iluminada por una lámpara pequeña es sobre todo luz indirecta, que tiene más ruido que un cielo.

La conversión tardó 171 s y escribió 2,9 millones de gaussianas en tres nubes, una por material: Green (879 763), Red (883 519) y White (1,5 millones, el límite del presupuesto, así que sus celdas son 1,58 veces más gruesas).

## Frente al path trace

`--validate` hace un path trace de las mallas desde la misma cámara con 1024 caminos por píxel y compara los píxeles de cada material con el raster de su nube:

| material | relMSE | media, gaussianas / path trace |
|---|---|---|
| Green | 0.0139 | 1.34 a 1.44 |
| Red | 0.0266 | 1.33 a 1.44 |
| White | 0.0472 | 0.49 a 0.56 |

![Izquierda: el path trace, 1024 caminos por píxel. Derecha: el raster de athenea de las nubes horneadas.](../assets/tutorials/cornell-pt-vs-baked.jpg)

En el fotograma completo coinciden la luz, las sombras de los bloques y el sangrado de las paredes roja y verde sobre las blancas, y la nube no tiene nada del ruido del path trace. La media del fotograma completo es 0,66 de la del path trace, sobre todo porque el path trace dibuja la abertura de la lámpara, que no tiene gaussianas.

Para dibujar el fotograma completo a partir de las nubes, referéncialas bajo un mismo `World` con la misma cámara y renderiza ese stage:

```sh
athenea stage cornell_gs.usda --render-settings /Render/Settings
```

## Por qué no un transfer TX

La misma conversión con `--transfer` da una nube cuya media es unas 0,02 veces la del path trace: casi negra. Un transfer TX guarda cuánto de un *cielo* llega a cada gaussiana, para que un fotograma pueda reiluminarla bajo cualquier cielo. Una caja cerrada no tiene cielo: toda su luz viene de una lámpara dentro de ella. El transfer añade la luz directa de la lámpara al dibujar, pero no la luz que rebota en las paredes, que es la mayor parte de lo que ilumina esta habitación.

Para un interior iluminado por sus propias lámparas, hornea la luz. Usa un transfer TX para objetos y escenas iluminados por un cielo, que es lo que hacen los demás tutoriales.
