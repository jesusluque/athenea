# Stone that light enters: a marble bust

This tutorial turns a textured marble bust into gaussians with its light baked in, scattering under the surface included, and compares the result with a path trace of the mesh. The commands and numbers on this page come from one run on an Apple M5 Pro (Metal) with athenea 0.8.3 and the subsurface fix that follows it.

## The asset

The bust is `marble_bust_01` from Poly Haven ([polyhaven.com/a/marble_bust_01](https://polyhaven.com/a/marble_bust_01)), CC0, at 4k: a mesh, a colour map, a normal map, a roughness map (`marble_bust_01_rough_4k.exr`) and a MaterialX `standard_surface` with `subsurface = 1`. The light is `autoshop_01` ([polyhaven.com/a/autoshop_01](https://polyhaven.com/a/autoshop_01)), CC0, a 4k HDRI.

Download the USD export with all its maps. If a map the material names is missing, the material cannot be read and the bust falls back to a white default with no colour and no normal map; the log says which file failed.

The scattering radius is not a constant in this material: a graph multiplies (0.5, 0.3, 0.3) by a map times 0.15. `mesh2splat` reads it back from the material and prints the medium it used: a mean free path of 2.8, 1.7 and 1.7 cm and a colour of 0.36, 0.32 and 0.27.

## The stages

- [bust.usda](files/marble/bust.usda): the bust on a grey floor under the HDRI, two cameras (`/World/Cam`, `/World/CamBack`). Put `marble_bust_01_4k.usdc` and `autoshop_01_4k.hdr` beside it.
- [bust_gs.usda](files/marble/bust_gs.usda): the gaussians, the same cameras and the same dome.

## The bake

```sh
athenea mesh2splat bust.usda --prim /World/Set/Bust --transfer \
  --cell-from-camera /World/Cam --camera-pixels 960 --max-splats 600000 \
  --bake-samples 64 --bake-extra 0 -o bust.usdc \
  --validate bust_check --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
```

- **`--transfer`**: each gaussian stores the light that reaches it, direct and one bounce, as seen from every direction.
- **`--cell-from-camera /World/Cam --camera-pixels 960`**: gaussians as small as a pixel of a 960-pixel-wide view from that camera, so the carving of the hair is kept.
- **`--max-splats 600000`**: the most gaussians written. 599 916 were.
- **`--bake-samples 64`**: paths for each gaussian.
- **`--validate`**: writes the path trace, the mesh on the raster route and the gaussians, side by side, with their errors.

Because the material has `subsurface`, a diffusion solve runs on a grid of 64 cells a side (8.6 mm cells). Light that comes out within half a cell of where it went in stays with each gaussian's own light, which holds the cavities and the normal map. The grid carries the rest under the surface, and it comes back out in the colour of the point where it leaves. The bake took 21.1 s and the solve 1.7 s. The `.usdc` is 309 MB.

## Against the path trace

![The bust: the path trace on the left, the mesh on the raster route in the middle, the gaussians on the right](../assets/tutorials/marble-bust-pt-mesh-gs.jpg)

relMSE against the path trace at 960x540, 256 paths:

| | relMSE | mean R G B |
|---|---|---|
| path trace of the mesh | — | 0.183 0.188 0.156 |
| the mesh, raster | 0.084 | 0.209 0.210 0.167 |
| the gaussians | 0.080 | 0.191 0.197 0.161 |

At 1920x1080 the gaussians draw a frame in 27.3 ms (median of 30, after the first frame's 615 ms). The path trace of the mesh took 31.5 s for 512 paths a pixel.

![The gaussians from the front camera, 1920x1080](../assets/tutorials/marble-bust-gs-front.jpg)

![The gaussians from behind](../assets/tutorials/marble-bust-gs-back.jpg)

## Limits

- On the bust itself the gaussians come out about 10 % darker than the path trace, and a little less blue. The solve does not cause this: with the solve off they are 9 % darker.
- The path tracer shades the subsurface lobe as diffuse. The gaussians scatter light under the surface, so the two differ where the stone is thin, at the ears and the nose.
- The light is baked. Moving the bust or changing the HDRI means baking again.
