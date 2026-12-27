# A volume into gaussians: an OpenVDB cloud

This tutorial fits an OpenVDB smoke cloud with volumetric gaussians, draws them on the raster route as a participating medium, and compares the frame with a path trace of the original grid under the same lights. The commands and numbers on this page come from one run on an Apple M5 Pro (Metal) with athenea 0.8.3.

## The volume

The cloud is `cloud_01_variant_0000.vdb` from JangaFX's EmberGen cloud pack ([jangafx.com/software/embergen/download/free-vdb-animations](https://jangafx.com/software/embergen/download/free-vdb-animations)), released under CC0 1.0. It holds one `density` grid of 19 129 leaves at a voxel of 1 unit, 42 MB as NanoVDB.

## The fit

```sh
athenea vdb2splat cloud_01_variant_0000.vdb -n 300000 --measure -o cloud_01.usdc
```

- **`-n 300000`**: the most gaussians written. The first cut held 179 995, and the rest were born where the residual was largest.
- **`--measure`**: prints how close the gaussians are to the grid. Over the active voxels the density's relative L2 error is 0.108. Along 4096 random rays the transmittance through the gaussians differs from ratio tracking through the grid by 0.0058 on average, with optical depths up to 38.

The fit took 4.0 s and wrote a 19.2 MB `.usdc`: a `ParticleField3DGaussianSplat` with `primvars:athenea:splat:volume = true`, and a camera that frames it.

## The stages

The two stages share one camera and one set of lights: a sun of 6 lux at 0.53 degrees, and a constant dome of colour (0.35, 0.45, 0.6).

- [cloud_vdb.usda](files/vdb/cloud_vdb.usda) is the reference: a `Volume` whose `density` field is the `.vdb`'s grid.
- [cloud_gs.usda](files/vdb/cloud_gs.usda) references `cloud_01.usdc`.

The sun carries `normalize = 1`, so its intensity is the illuminance it lays on a surface facing it. Without it, a `DistantLight`'s intensity is the radiance of its disc, and an intensity of 6 at 0.53 degrees lights almost nothing (operations §3.2, "A `DistantLight` is in UsdLux's units").

```sh
athenea stage cloud_vdb.usda --camera /World/Cam --size 1024x576 \
  --technique rt --path-bounces 8 --path-samples 8 --path-total 512 -o cloud_pt.exr
athenea stage cloud_gs.usda --camera /World/Cam --size 1024x576 --technique raster -o cloud_gs.exr
```

- **`--path-bounces 8`**: `athenea stage` traces one bounce by default. In a cloud of albedo 0.8 most of the light has scattered more than once: with one bounce the reference holds 0.74 of what it holds with eight.

## Against the path trace

![The cloud: the path trace of the grid on the left, the gaussians on the raster route on the right](../assets/tutorials/vdb-cloud-pt-vs-gs.jpg)

Over the pixels the cloud covers (11.7 % of the frame):

| | mean R G B | relMSE |
|---|---|---|
| path trace of the grid, 8 bounces, 512 paths | 0.411 0.463 0.541 | — |
| gaussians, raster | 0.902, 0.915, 0.929 of it | 0.066 |

The raster draws a frame in 15.7 ms (median of 30, after the first frame's 349 ms). The path trace took 11.0 s for 512 paths a pixel.

The gaussians are a little darker overall, and their lit edges are sharper than the path trace's. The raster lights each gaussian with the sun through the cloud shadow map, with Wrenninge's octaves for what scatters more than once, and with the dome's colour times the transmittance along six directions. The path trace follows every bounce. Under the sun alone the gaussians hold 0.81 of the reference (relMSE 0.19), so most of the difference is in how light that scatters many times is approximated.

## Limits

- The raster takes a dome's colour, not its image.
- A thin smoke lit mostly by the dome comes out brighter than its path trace. JangaFX's campfire smoke at 12 times its density measured 1.30 times the reference, and at that density the gaussians' initial lattice shows as a regular dotted pattern.
- The path tracer shades a `Volume` by its density alone. A fire fitted with its temperature (`vdb2splat --temperature flames`) glows on the raster route as a black body, and has no path-traced reference to compare against.
