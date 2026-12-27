# A closed room: the Cornell box, baked

This tutorial converts the Cornell box into gaussians with its light baked in, and compares athenea's raster of the cloud with a path trace of the meshes. It also shows why a TX transfer, the mode the other tutorials use, does not work for this scene. The commands and numbers on this page come from one run on an Apple M5 Pro (Metal) with athenea 0.8.2.

## The scene

The box is built from the Cornell Program of Computer Graphics' measured data ([graphics.cornell.edu/online/box/data.html](https://www.graphics.cornell.edu/online/box/data.html)). That data gives the walls, the two blocks, the light's opening and the camera in millimetres. The reflectances are the usual RGB fit of the measured spectra:

| surface | colour |
|---|---|
| white walls, floor, ceiling and blocks | 0.725 0.71 0.68 |
| red wall | 0.63 0.065 0.05 |
| green wall | 0.14 0.45 0.091 |

The light is a `RectLight` of 130 x 105 mm just under the ceiling, with `normalize` off, intensity 17 and colour (1, 0.706, 0.235), and it faces down. A `RectLight` emits along its own -Z axis, so it is turned -90 degrees about X.

[make_cornell.py](files/make_cornell.py) writes the stage, `cornell.usda`, in metres with Y up. It holds one mesh a wall colour, the two blocks bound to the white material, the light, a camera that matches pbrt's 39.3-degree view, and a `RenderSettings` at 1024 x 1024:

```sh
python3 make_cornell.py
```

## The conversion

```sh
athenea mesh2splat cornell.usda --prim /World/Box \
  --cell-from-camera /World/Cam --camera-pixels 1024 \
  --max-splats 1500000 --max-cells 4194304 --bake-samples 256 \
  --validate cornell_baked --validate-camera /World/Cam --validate-size 1024 1024 --validate-paths 1024
```

- **No `--transfer`**: each gaussian keeps the light that reaches it in this room, the colour bleeding from the walls included. The cloud then needs no light at draw time, and it does not change if a light is added.
- **`--cell-from-camera` with `--camera-pixels 1024`**: the gaussians are as fine as a pixel of that camera at their distance.
- **`--max-cells 4194304`**: the default of 262144 cells left the back wall without gaussians, because the walls and floor of a room cover far more cells than a single object.
- **`--bake-samples 256`**: paths a gaussian. A room lit by one small lamp is mostly indirect light, which is noisier than a sky.

The conversion took 171 s and wrote 2.9 million gaussians in three clouds, one a material: Green (879 763), Red (883 519) and White (1.5 million, the budget's limit, so its cells are 1.58 times coarser).

## Against the path trace

`--validate` path traces the meshes from the same camera with 1024 paths a pixel, and compares each material's pixels with the raster of its cloud:

| material | relMSE | mean, gaussians / path trace |
|---|---|---|
| Green | 0.0139 | 1.34 to 1.44 |
| Red | 0.0266 | 1.33 to 1.44 |
| White | 0.0472 | 0.49 to 0.56 |

![Left: the path trace, 1024 paths a pixel. Right: athenea's raster of the baked clouds.](../assets/tutorials/cornell-pt-vs-baked.jpg)

In the whole frame the light, the blocks' shadows and the red and green walls bleeding onto the white ones match, and the cloud has none of the path trace's noise. The mean of the whole frame is 0.66 of the path trace's, mostly because the path trace draws the lamp's opening, which has no gaussians.

To draw the whole frame from the clouds, reference them under one `World` with the same camera, and render that stage:

```sh
athenea stage cornell_gs.usda --render-settings /Render/Settings
```

## Why not a TX transfer

The same conversion with `--transfer` gives a cloud whose mean is about 0.02 of the path trace's: almost black. A TX transfer stores how much of a *sky* reaches each gaussian, so that a frame can relight it under any sky. A closed box has no sky: all its light comes from a lamp inside it. The transfer adds the lamp's direct light at draw time, but not the light that bounces off the walls, which is most of what lights this room.

For an interior lit by its own lamps, bake the light in. Use a TX transfer for objects and scenes lit by a sky, which is what the other tutorials do.
