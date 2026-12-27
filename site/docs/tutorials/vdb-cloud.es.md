# Un volumen en gaussianas: una nube OpenVDB

Este tutorial ajusta una nube de humo OpenVDB con gaussianas volumétricas, las dibuja en la ruta raster como un medio participante y compara el frame con un path trace del grid original bajo las mismas luces. Los comandos y las cifras de esta página salen de una ejecución en un Apple M5 Pro (Metal) con athenea 0.8.3.

## El volumen

La nube es `cloud_01_variant_0000.vdb`, del pack de nubes de EmberGen de JangaFX ([jangafx.com/software/embergen/download/free-vdb-animations](https://jangafx.com/software/embergen/download/free-vdb-animations)), publicado bajo CC0 1.0. Tiene un grid `density` de 19 129 hojas con un vóxel de 1 unidad, 42 MB como NanoVDB.

## El ajuste

```sh
athenea vdb2splat cloud_01_variant_0000.vdb -n 300000 --measure -o cloud_01.usdc
```

- **`-n 300000`**: el máximo de gaussianas que se escriben. El primer corte tenía 179 995, y el resto nacieron donde el residuo era mayor.
- **`--measure`**: imprime cuánto se acercan las gaussianas al grid. Sobre los vóxeles activos, el error L2 relativo de la densidad es 0.108. En 4096 rayos aleatorios, la transmitancia a través de las gaussianas difiere de la de ratio tracking a través del grid en 0.0058 de media, con profundidades ópticas de hasta 38.

El ajuste tardó 4.0 s y escribió un `.usdc` de 19.2 MB: un `ParticleField3DGaussianSplat` con `primvars:athenea:splat:volume = true` y una cámara que lo encuadra.

## Los stages

Los dos stages comparten una cámara y las mismas luces: un sol de 6 lux a 0.53 grados y un dome constante de color (0.35, 0.45, 0.6).

- [cloud_vdb.usda](files/vdb/cloud_vdb.usda) es la referencia: un `Volume` cuyo campo `density` es el grid del `.vdb`.
- [cloud_gs.usda](files/vdb/cloud_gs.usda) referencia `cloud_01.usdc`.

El sol lleva `normalize = 1`, así que su intensidad es la iluminancia que deja sobre una superficie que lo mira. Sin él, la intensidad de una `DistantLight` es la radiancia de su disco, y una intensidad de 6 a 0.53 grados casi no ilumina (operations §3.2, «Una `DistantLight` está en las unidades de UsdLux»).

```sh
athenea stage cloud_vdb.usda --camera /World/Cam --size 1024x576 \
  --technique rt --path-bounces 8 --path-samples 8 --path-total 512 -o cloud_pt.exr
athenea stage cloud_gs.usda --camera /World/Cam --size 1024x576 --technique raster -o cloud_gs.exr
```

- **`--path-bounces 8`**: `athenea stage` traza un rebote por defecto. En una nube de albedo 0.8 la mayor parte de la luz se ha dispersado más de una vez: con un rebote, la referencia tiene 0.74 de lo que tiene con ocho.

## Frente al path trace

![La nube: a la izquierda, el path trace del grid; a la derecha, las gaussianas en la ruta raster](../assets/tutorials/vdb-cloud-pt-vs-gs.jpg)

Sobre los píxeles que cubre la nube (11.7 % del frame):

| | media R G B | relMSE |
|---|---|---|
| path trace del grid, 8 rebotes, 512 caminos | 0.411 0.463 0.541 | — |
| gaussianas, raster | 0.902, 0.915, 0.929 de ella | 0.066 |

El raster dibuja un frame en 15.7 ms (mediana de 30, tras los 349 ms del primer frame). El path trace tardó 11.0 s para 512 caminos por píxel.

Las gaussianas salen algo más oscuras en conjunto, y sus bordes iluminados son más nítidos que los del path trace. El raster ilumina cada gaussiana con el sol a través del cloud shadow map, con las octavas de Wrenninge para lo que se dispersa más de una vez, y con el color del dome por la transmitancia en seis direcciones. El path trace sigue cada rebote. Solo con el sol, las gaussianas tienen 0.81 de la referencia (relMSE 0.19), así que la mayor parte de la diferencia está en cómo se aproxima la luz que se dispersa muchas veces.

## Límites

- El raster toma el color de un dome, no su imagen.
- Un humo fino iluminado sobre todo por el dome sale más claro que su path trace. El humo de la hoguera de JangaFX, a 12 veces su densidad, midió 1.30 veces la referencia, y a esa densidad la retícula inicial de las gaussianas se ve como una trama regular de puntos.
- El path tracer sombrea un `Volume` solo por su densidad. Un fuego ajustado con su temperatura (`vdb2splat --temperature flames`) brilla en la ruta raster como un cuerpo negro, y no tiene referencia path traced con la que compararlo.
