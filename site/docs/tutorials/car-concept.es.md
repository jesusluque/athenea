# Un coche concepto: pintura, llantas y cristal

Este tutorial convierte un coche completo, de 23 materiales, en gaussianas con su luz horneada y compara cada material con un path trace de la malla. Los comandos y las cifras de esta página salen de una ejecución en un Apple M5 Pro (Metal) con athenea 0.8.3 y el arreglo de subsurface que la sigue.

## El asset

El coche es *Car Concept*, de los assets de ejemplo glTF de Khronos ([github.com/KhronosGroup/glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept)): modelo y texturas de Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, CC BY 4.0. Usa pintura con clearcoat, luces emisivas, iridiscencia y transmisión. La luz es `autoshop_01` ([polyhaven.com/a/autoshop_01](https://polyhaven.com/a/autoshop_01)), CC0, un HDRI de 4k.

Convierte el `.glb` a USD con Blender, que exporta los materiales como MaterialX y escribe las texturas en una carpeta `textures/` junto al stage:

```sh
blender -b --python glb2usd.py -- CarConcept.glb CarConcept.usdc
```

[glb2usd.py](files/car/glb2usd.py) importa el glTF en una escena vacía y lo exporta con Y hacia arriba.

## El cristal es fino

Cada ventana de este coche es una sola lámina abierta de triángulos, sin cara interior. El material lleva `KHR_materials_transmission` y no `KHR_materials_volume`, y glTF lo lee como una pared fina: la luz cruza la lámina sin desviarse, y la lámina refleja por sus dos caras.

`mesh2splat` encuentra la lámina abierta y la hornea así. El path tracer lee solo el material: sin la marca de pared fina traza una única superficie, que refleja una vez. Sin la marca, la referencia pinta por tanto un cristal más oscuro que las gaussianas, y el error en el cristal es 1,26 cuando el resto del coche está cerca de 0,1. Es una diferencia de lectura, no de conversión. Con la marca puesta, el cristal del path trace pasa de 0,30 a 0,37 en rojo, a menos de un 7 % de las gaussianas.

`car_thin.usda` pone la marca en el material del cristal, de modo que la referencia y las gaussianas leen el mismo cristal:

```usda
over "World"
{
    over "Set"
    {
        over "Car"
        {
            over "_materials"
            {
                over "Glass"
                {
                    over "bnode__Principled_BSDF"
                    {
                        bool inputs:geometry_thin_walled = 1
                    }
                }
            }
        }
    }
}
```

USD pide un salto de línea después de cada llave de apertura.

![El cristal con la marca puesta: el path trace, la malla en la ruta raster y las gaussianas, recortados al material](../assets/tutorials/car-glass.jpg)

## Los stages

- [car.usda](files/car/car.usda): el coche sobre un suelo gris bajo el HDRI, con una cámara (`/World/Cam`). Pon `CarConcept.usdc`, su carpeta `textures/` y `autoshop_01_4k.hdr` junto a él.
- [car_thin.usda](files/car/car_thin.usda): `car.usda` con el cristal declarado fino.
- [car_gs.usda](files/car/car_gs.usda): las gaussianas, una nube por material, el shadow catcher, la misma cámara y el mismo domo. Espera las nubes en `clouds/`.

## El horneado

```sh
athenea mesh2splat car_thin.usda --prim /World/Set/Car --transfer \
  --cell-from-camera /World/Cam --camera-pixels 960 --max-splats 1000000 \
  --bake-samples 64 --bake-extra 0 \
  --validate car_check --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
athenea mesh2splat car_thin.usda --prim /World/Set/Car --shadow-catcher --transfer \
  --catcher-ground /World/Set/Ground --bake-samples 64 --bake-extra 0 --no-camera \
  -o clouds/car_catcher.usdc
```

- **`--transfer`**: cada gaussiana guarda la luz que le llega, directa y un rebote, vista desde cada dirección. Los reflejos de la pintura y la capa de barniz se mueven con la vista.
- **`--cell-from-camera /World/Cam --camera-pixels 960`**: gaussianas tan pequeñas como un píxel de una vista de 960 píxeles de ancho desde esa cámara. Una celda de 1920 píxeles da 15,3 millones de gaussianas con la misma calidad en los materiales que cubren el fotograma.
- **`--max-splats 1000000`**: el máximo de gaussianas de un material. Dos materiales lo alcanzan, `Material_2` y `Mechanical`.
- **`--validate`**: escribe una tira por material, [path trace | malla en la ruta raster | gaussianas], con sus errores. Con `--validate` las nubes van a `car_check/clouds/`; cópialas a `clouds/`.
- **`--shadow-catcher`**: una segunda conversión, la sombra que el coche arroja sobre el suelo, como gaussianas pintadas en negro sobre lo que hay detrás.

Los dos horneados escriben 4 390 410 gaussianas para el coche y 521 913 para el catcher. Tardaron 12 min 54 s con la validación.

## Frente al path trace

![El coche entero a 1920x1080: a la izquierda el path trace con cristal fino, a la derecha las gaussianas](../assets/tutorials/car-pt-vs-gs.jpg)

relMSE frente al path trace a 960x540, 256 caminos, para cada material que cubre más del 0,1 % del fotograma:

| material | parte del fotograma | gaussianas | la malla, raster |
|---|---|---|---|
| Paint_1_Carmine | 17,1 % | 0,179 | 0,368 |
| Paint_2_Carmine | 3,6 % | 0,021 | 0,049 |
| Glass | 3,2 % | 0,523 | 0,495 |
| Rim1, Rim2 | 3,1 % cada una | 0,092 | 0,206 |
| Tireside, Tiretread | 2,1 % cada una | 0,011 | 0,024 |
| Material_2 | 0,7 % | 0,044 | 0,040 |
| Mechanical | 0,6 % | 0,005 | 0,069 |
| Disc | 0,4 % | 0,126 | 6,662 |
| Brake | 0,1 % | 0,025 | 1,934 |

En una caja alrededor del coche, las gaussianas quedan en 1,00, 1,03 y 0,98 de la media del path trace en R, G y B.

A 1920x1080 las gaussianas pintan un fotograma en 110,2 ms (mediana de 30, tras los 65,4 s del primer fotograma, que carga 4,9 millones de gaussianas). El horneado de 15,3 millones con celda de 1920 píxeles pinta un fotograma en 236,8 ms con la misma calidad.

![Las gaussianas desde la cámara, 1920x1080](../assets/tutorials/car-gs.jpg)

## Límites

- El cristal sale entre un 14 % y un 21 % más claro que el path trace, mientras que la malla en la ruta raster coincide con su media. Su error sigue siendo como el de la malla (0,52 frente a 0,50).
- El interior visto a través del cristal es lo que más se aleja: `Interior_1` sale el doble de claro, y el rojo de `Interior_3_Carmine` mucho más oscuro en verde y azul. Cada uno cubre menos del 0,03 % del fotograma, y la malla en la ruta raster se aleja más en los dos.
- En el path trace el suelo es el suelo gris; en el fotograma de gaussianas es el suelo del propio HDRI, con la sombra del catcher encima. El relMSE del fotograma entero (0,179) mide ese fondo más que el coche.
- La luz está horneada. Mover el coche o cambiar el HDRI obliga a hornear de nuevo.
