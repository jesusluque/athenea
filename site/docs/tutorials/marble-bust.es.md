# Piedra en la que entra la luz: un busto de mármol

Este tutorial convierte un busto de mármol texturizado en gaussianas con su luz horneada, incluida la que se dispersa bajo la superficie, y compara el resultado con un path trace de la malla. Los comandos y las cifras de esta página salen de una ejecución en un Apple M5 Pro (Metal) con athenea 0.8.3 y la corrección de subsurface que le sigue.

## El asset

El busto es `marble_bust_01` de Poly Haven ([polyhaven.com/a/marble_bust_01](https://polyhaven.com/a/marble_bust_01)), CC0, a 4k: una malla, un mapa de color, uno de normales, uno de roughness (`marble_bust_01_rough_4k.exr`) y un `standard_surface` de MaterialX con `subsurface = 1`. La luz es `autoshop_01` ([polyhaven.com/a/autoshop_01](https://polyhaven.com/a/autoshop_01)), CC0, un HDRI de 4k.

Descarga la exportación USD con todos sus mapas. Si falta un mapa que el material nombra, el material no se puede leer y el busto cae a un blanco por defecto sin color ni mapa de normales; el log dice qué fichero falló.

El radio de dispersión no es una constante en este material: un grafo multiplica (0.5, 0.3, 0.3) por un mapa por 0.15. `mesh2splat` lo lee del material e imprime el medio que usó: un recorrido libre medio de 2.8, 1.7 y 1.7 cm y un color de 0.36, 0.32 y 0.27.

## Los stages

- [bust.usda](files/marble/bust.usda): el busto sobre un suelo gris bajo el HDRI, dos cámaras (`/World/Cam`, `/World/CamBack`). Pon `marble_bust_01_4k.usdc` y `autoshop_01_4k.hdr` a su lado.
- [bust_gs.usda](files/marble/bust_gs.usda): las gaussianas, las mismas cámaras y el mismo domo.

## El horneado

```sh
athenea mesh2splat bust.usda --prim /World/Set/Bust --transfer \
  --cell-from-camera /World/Cam --camera-pixels 960 --max-splats 600000 \
  --bake-samples 64 --bake-extra 0 -o bust.usdc \
  --validate bust_check --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
```

- **`--transfer`**: cada gaussiana guarda la luz que le llega, directa y un rebote, vista desde cada dirección.
- **`--cell-from-camera /World/Cam --camera-pixels 960`**: gaussianas del tamaño de un píxel de una vista de 960 píxeles de ancho desde esa cámara, para que se conserve la talla del pelo.
- **`--max-splats 600000`**: el máximo de gaussianas escritas. Se escribieron 599 916.
- **`--bake-samples 64`**: caminos por gaussiana.
- **`--validate`**: escribe el path trace, la malla en la ruta raster y las gaussianas, lado a lado, con sus errores.

Como el material tiene `subsurface`, corre un solve de difusión en una rejilla de 64 celdas de lado (celdas de 8.6 mm). La luz que sale a menos de media celda de donde entró se queda con la luz propia de cada gaussiana, que lleva las cavidades y el mapa de normales. La rejilla lleva el resto bajo la superficie, y sale con el color del punto por donde sale. El horneado tardó 21.1 s y el solve 1.7 s. El `.usdc` ocupa 309 MB.

## Frente al path trace

![El busto: el path trace a la izquierda, la malla en la ruta raster en el centro, las gaussianas a la derecha](../assets/tutorials/marble-bust-pt-mesh-gs.jpg)

relMSE frente al path trace a 960x540, 256 caminos:

| | relMSE | media R G B |
|---|---|---|
| path trace de la malla | — | 0.183 0.188 0.156 |
| la malla, raster | 0.084 | 0.209 0.210 0.167 |
| las gaussianas | 0.080 | 0.191 0.197 0.161 |

A 1920x1080 las gaussianas dibujan un fotograma en 27.3 ms (mediana de 30, tras los 615 ms del primero). El path trace de la malla tardó 31.5 s para 512 caminos por píxel.

![Las gaussianas desde la cámara frontal, 1920x1080](../assets/tutorials/marble-bust-gs-front.jpg)

![Las gaussianas desde detrás](../assets/tutorials/marble-bust-gs-back.jpg)

## Límites

- Sobre el propio busto las gaussianas salen un 10 % más oscuras que el path trace, y algo menos azules. No lo causa el solve: con el solve apagado salen un 9 % más oscuras.
- El path tracer sombrea el lóbulo de subsurface como difuso. Las gaussianas dispersan la luz bajo la superficie, así que los dos difieren donde la piedra es fina, en las orejas y la nariz.
- La luz está horneada. Mover el busto o cambiar el HDRI obliga a hornear de nuevo.
