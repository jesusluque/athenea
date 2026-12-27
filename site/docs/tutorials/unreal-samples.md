# The athenea Samples for Unreal: how the clouds were baked

The *athenea Samples* project for Unreal Engine holds five levels of clouds
baked by athenea: a material gallery, a chess endgame, three objects under a
studio sky and under an outdoor sky, and the same objects lit by lamps. This
page gives the commands each cloud was made with, the options that matter and
the measured error of each against a path trace of its source. How the levels
are opened and what each one shows is in the plugin's own tutorials
(`Docs/athenea/tutorial-samples.md` in the atheneaUE5 repository).

Every cloud is a TX cloud (`--transfer`): each gaussian keeps how it answers
light from every direction, so a level's sky light and lamps relight it at
draw time and the same cloud serves the studio and the outdoor level. The
clouds were baked with athenea 0.8.1 on an M5 Pro.

## Sources and licences

| Level | Source | Licence |
|---|---|---|
| `L_Materials` | 16 materials of MaterialX 1.39 `resources/Materials/Examples` (standard_surface, OpenPBR) on MaterialX's shader ball | Apache-2.0 |
| `L_Chess` | The Open Chess Set (Academy Software Foundation): six pieces and the board; one white pawn re-dressed in an athenea marble with subsurface scattering | CC BY 4.0 |
| `L_Studio`, `L_Outdoor`, `L_Lamps` | a sphere, a torus and a glass box, generated for the samples | Apache-2.0 |
| Skies | Poly Haven `autoshop_01`, `kloofendal_48d_partly_cloudy_puresky` | CC0 |

## The material gallery

Each material is bound to the shader ball and baked alone, with its cells
sized from a camera that sees the ball 256 pixels across, as it stands in the
4x4 grid of a 1080p frame:

```sh
athenea mesh2splat stages/<material>.usda --prim /World/ShaderBall --transfer \
  --cell-from-camera /World/Camera --camera-pixels 256 --max-splats 120000 \
  --bake-samples 64 --bake-extra 0 \
  --validate refs/<material> --validate-camera /World/Camera \
  --validate-size 512 512 --validate-paths 256
athenea convert <material>.usdc <material>.athc
athenea convert <material>.athc <material>.athz
```

`--validate` renders the source mesh with the path tracer (256 paths a pixel)
and the cloud with the raster, through the same camera, and writes each
material's relMSE and mean. A subsurface material's transfer is redone by the
diffusion solve (`--subsurface-grid`, on by default). The grid's shadow is one
shadow catcher baked for the sixteen balls together (`stages/board.usda`), so
no two catchers overlap.

| Material | relMSE, 120k gaussians | relMSE, 600k | Mean / path trace (G) | `.athz` |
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

The path tracer takes subsurface as diffuse (the ketchup's and the pearl's
means against it are those of a diffuse ball), while the cloud keeps the
light the solve carries through the medium. Sharp reflections (chrome,
gold) and clear glass are where a gaussian's transfer departs most from a
path trace. A ball's transfer bakes in 2 to 11 s (median 9.4 s).

## The chess endgame

The pieces and the board are baked in one run, with cells from the level's
camera at 1280 pixels:

```sh
athenea mesh2splat stages/chess.usda --prim /World/Set --transfer \
  --cell-from-camera /World/Cam --camera-pixels 1280 \
  --bake-samples 64 --bake-extra 0 \
  --validate refs/chess --validate-camera /World/Cam --validate-size 960 540 --validate-paths 256
athenea mesh2splat stages/chess.usda --prim /World/Set --shadow-catcher --transfer \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/chess/chess_catcher.usdc
```

| Part | Gaussians | relMSE | Mean / path trace (G) | `.athz` |
|---|---|---|---|---|
| Board | 2 996 777 | 0.050 | 0.96 | 434.9 MB |
| White queen | 183 501 | 0.072 | 0.92 | 49.8 MB |
| White king | 153 194 | 0.055 | 0.96 | 41.7 MB |
| Black rook | 97 212 | 0.025 | 0.82 | 20.7 MB |
| Black knight | 73 477 | 0.028 | 0.83 | 20.4 MB |
| Marble pawn | 54 436 | 0.068 | 0.87 | 12.0 MB |
| White pawn, body | 53 051 | 0.039 | 0.97 | 13.8 MB |
| White pawn, glass head | 7 001 | 0.663 | 1.38 | 2.9 MB |

The marble pawn carries a subsurface weight of 1. Its light comes through the
medium by the transfer, and the frame takes a sun's and a lamp's direct
diffuse down by that weight so that it is counted once (athenea 0.8.2; the
Unreal plugin does the same).

## The objects, under two skies and under lamps

```sh
athenea mesh2splat stages/studio.usda --prim /World/Set --transfer \
  --bake-samples 64 --bake-extra 0 --validate refs/objects --validate-paths 256
athenea mesh2splat stages/studio.usda --prim /World/Set --shadow-catcher --transfer \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/objects/objects_catcher.usdc
athenea mesh2splat stages/lamps.usda --prim /World/Set --light-catcher \
  --bake-samples 64 --bake-extra 0 --no-camera -o clouds/objects/lamps_light_catcher.usdc
```

The three objects are baked once and drawn in three levels. The outdoor level
swaps the sky, and athenea takes its sun out of the map into a light of its
own. The lamps' level draws the same clouds under a sphere, a rect and a spot
lamp, over a light catcher: the ground's own response to the lamps, which a
light catcher bakes in place of a transfer (`--light-catcher` does not take
`--transfer`).

| Object | Gaussians | relMSE | Mean / path trace (G) | `.athz` |
|---|---|---|---|---|
| Red plastic sphere | 149 650 | 0.033 | 0.94 | 36.9 MB |
| Brushed gold torus | 213 101 | 0.124 | 0.87 | 47.1 MB |
| Glass box | 312 132 | 0.124 | 0.43 | 56.8 MB |

## What the levels load

The levels load each cloud from its `.athz` and each catcher from its
`.usdc`:

- A `.athz` holds the same gaussians as a `.athc` with the transfer packed
  losslessly, at 25 to 60 % of its size. A ball of 120 000 gaussians is about
  53 MB as a `.athc` and 13 to 30 MB as a `.athz`.
- A catcher is a `.usdc`, since its `.athc` comes to 5 to 7 times as much.

The whole set is about 1.25 GB.

A `.athc` or `.athz` holds a cloud's gaussians but not its prim's own values:
whether it is relit, its glass's index of refraction, its subsurface table. A
stage that streams one names it on a ParticleField through
`AtheneaStreamedAssetAPI` and authors those values beside it:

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

Without `relight` the cloud is drawn in its base colour, unlit. The level
stages (`levels/<level>_athz.usda`) carry these
values copied from each source cloud, and `manifest.json` lists them by prim
name. In Unreal a `.athz` is imported directly, and its glass index and
subsurface weight are set on the imported asset (`GlassIor`, `Subsurface`)
from that manifest.

athenea itself does not yet relight a TX cloud it streams from a `.athz` or a
`.athc`: that path draws the gaussians without their transfer, in their base
colour, even with `relight` on (`docs/decisions.md`, "Not done"). athenea's
reference frame for each level therefore comes from the stage that references
the full `.usdc` clouds, `levels/<level>.usda`. Each level's stage holds a
RenderSettings prim that renders its frame at 1920x1080 with the dome hidden
(`athenea:domeVisible` off), the frame the plugin's `Athenea.Samples` test
compares its capture with:

```sh
athenea stage levels/L_Chess.usda --render-settings /Render/Settings
```

A shadow catcher writes only the frame's alpha in athenea, the shadow to
composite, and no colour; the comparison hides Unreal's catcher too.
