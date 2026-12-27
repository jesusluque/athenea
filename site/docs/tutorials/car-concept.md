# A concept car: paint, rims and glass

This tutorial turns a complete car, 23 materials, into gaussians with its light baked in and compares each material with a path trace of the mesh. The commands and numbers on this page come from one run on an Apple M5 Pro (Metal) with athenea 0.8.3 and the subsurface fix that follows it.

## The asset

The car is *Car Concept* from the Khronos glTF sample assets ([github.com/KhronosGroup/glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CarConcept)): model and textures by Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, CC BY 4.0. It uses clearcoat paint, emissive lights, iridescence and transmission. The light is `autoshop_01` ([polyhaven.com/a/autoshop_01](https://polyhaven.com/a/autoshop_01)), CC0, a 4k HDRI.

Convert the `.glb` to USD through Blender, which exports the materials as MaterialX and writes the textures into a `textures/` folder beside the stage:

```sh
blender -b --python glb2usd.py -- CarConcept.glb CarConcept.usdc
```

[glb2usd.py](files/car/glb2usd.py) imports the glTF into an empty scene and exports it with Y up.

## The glass is thin

Every window of this car is one open sheet of triangles, with no inner face. The material carries `KHR_materials_transmission` and no `KHR_materials_volume`, and glTF reads that as a thin wall: light crosses the sheet without bending, and the sheet reflects on both of its sides.

`mesh2splat` finds the open sheet and bakes it that way. The path tracer reads only the material: with no thin-wall flag it traces a single surface, which reflects once. Without the flag the reference therefore draws darker glass than the gaussians, and the error on the glass is 1.26 where the rest of the car is near 0.1. That is a difference in reading, not in conversion. With the flag set, the path trace's glass goes from 0.30 to 0.37 in red, within 7 % of the gaussians.

`car_thin.usda` sets the flag on the glass material, so the reference and the gaussians read the same glass:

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

USD wants a line break after each opening brace.

![The glass with the flag set: the path trace, the mesh on the raster route and the gaussians, cropped to the material](../assets/tutorials/car-glass.jpg)

## The stages

- [car.usda](files/car/car.usda): the car on a grey floor under the HDRI, with a camera (`/World/Cam`). Put `CarConcept.usdc`, its `textures/` folder and `autoshop_01_4k.hdr` beside it.
- [car_thin.usda](files/car/car_thin.usda): `car.usda` with the glass declared thin.
- [car_gs.usda](files/car/car_gs.usda): the gaussians, one cloud for each material, the shadow catcher, the same camera and the same dome. It expects the clouds in `clouds/`.

## The bake

```sh
athenea mesh2splat car_thin.usda --prim /World/Set/Car --transfer \
  --cell-from-camera /World/Cam --camera-pixels 960 --max-splats 1000000 \
  --bake-samples 64 --bake-extra 0 \
  --validate car_check --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
athenea mesh2splat car_thin.usda --prim /World/Set/Car --shadow-catcher --transfer \
  --catcher-ground /World/Set/Ground --bake-samples 64 --bake-extra 0 --no-camera \
  -o clouds/car_catcher.usdc
```

- **`--transfer`**: each gaussian stores the light that reaches it, direct and one bounce, as seen from every direction. The paint's reflections and the coat move with the view.
- **`--cell-from-camera /World/Cam --camera-pixels 960`**: gaussians as small as a pixel of a 960-pixel-wide view from that camera. A 1920-pixel cell gives 15.3 million gaussians for the same quality on the materials that cover the frame.
- **`--max-splats 1000000`**: the most gaussians for one material. Two materials reach it, `Material_2` and `Mechanical`.
- **`--validate`**: writes one strip for each material, [path trace | mesh on the raster route | gaussians], with their errors. With `--validate` the clouds go into `car_check/clouds/`; copy them into `clouds/`.
- **`--shadow-catcher`**: a second conversion, the shadow the car throws on the ground, as gaussians drawn black over what is behind them.

The two bakes write 4 390 410 gaussians for the car and 521 913 for the catcher. They took 12 min 54 s with the validation.

## Against the path trace

![The whole car at 1920x1080: the path trace with thin glass on the left, the gaussians on the right](../assets/tutorials/car-pt-vs-gs.jpg)

relMSE against the path trace at 960x540, 256 paths, for each material that covers more than 0.1 % of the frame:

| material | share of the frame | gaussians | the mesh, raster |
|---|---|---|---|
| Paint_1_Carmine | 17.1 % | 0.179 | 0.368 |
| Paint_2_Carmine | 3.6 % | 0.021 | 0.049 |
| Glass | 3.2 % | 0.523 | 0.495 |
| Rim1, Rim2 | 3.1 % each | 0.092 | 0.206 |
| Tireside, Tiretread | 2.1 % each | 0.011 | 0.024 |
| Material_2 | 0.7 % | 0.044 | 0.040 |
| Mechanical | 0.6 % | 0.005 | 0.069 |
| Disc | 0.4 % | 0.126 | 6.662 |
| Brake | 0.1 % | 0.025 | 1.934 |

On a box around the car the gaussians come out at 1.00, 1.03 and 0.98 of the path trace's mean in R, G and B.

At 1920x1080 the gaussians draw a frame in 110.2 ms (median of 30, after the first frame's 65.4 s, which loads 4.9 million gaussians). The 15.3-million bake at a 1920-pixel cell draws a frame in 236.8 ms for the same quality.

![The gaussians from the camera, 1920x1080](../assets/tutorials/car-gs.jpg)

## Limits

- The glass is 14 % to 21 % brighter than the path trace, where the mesh on the raster route matches its mean. Its error is still about the mesh's (0.52 against 0.50).
- The interior seen through the glass is the part farthest off: `Interior_1` comes out twice as bright, and the red `Interior_3_Carmine` much darker in green and blue. Each covers under 0.03 % of the frame, and the mesh on the raster route is farther off on both.
- In the path trace the floor is the grey ground; in the gaussian frame it is the HDRI's own floor, with the catcher's shadow on it. The whole-frame relMSE (0.179) measures that background more than the car.
- The light is baked. Moving the car or changing the HDRI means baking again.
