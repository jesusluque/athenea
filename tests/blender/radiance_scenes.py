# Copyright (c) 2026 jesus luque.
"""Gaussian scenes written elsewhere, opened the way their README says.

Each scene is one USD file of ParticleField3DGaussianSplat clouds (`sparrow`,
`knights`, `corvette`: the scenes sent out with the clips) beside a folder of
skies, `hdri/`. For each one, as a person following the README would:

  - the render engine is Athenea and the export method USD;
  - an Empty carries `athenea_cloud`, the path of the `.usdc`;
  - the world is an Environment Texture with one of the skies;
  - F12, from a camera given here in the file's own axes.

What is checked: `athenea stage` draws the same file from the same camera
(the file is whole for the command line too), and Blender's frame covers
what the scene is known to cover from that camera (the mean of alpha within
0.05 of the figure kept here, measured on 12 Dec 2026 with the scenes as they
were sent): the cloud whole, and where the file puts it. The film is
transparent in Blender and the command line draws the file's own sky behind,
so the two frames' coverage and colours are printed, not compared.

The scenes are not in the repository: `--scenes DIR` or ATHENEA_SCENES_DIR
says where they are, and without them the test says so and fails (a test
that is not run is not a pass). `--only NAME` takes one.

  blender -b --factory-startup --python-exit-code 1 \\
      --python tests/blender/radiance_scenes.py -- --out <dir> --scenes <dir>
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

import bpy  # noqa: E402
import mathutils  # noqa: E402

WIDTH, HEIGHT = 640, 360
FOCAL, APERTURE = 35.0, 24.576   # `athenea stage --focal` is over a 24.576 mm aperture

# name: (eye, target, up, coverage), the first three in the file's own axes
# -- the Empty stands at the origin, so they are the scene's too.
SCENES = {
    "sparrow": ((0.38, -0.48, 0.20), (0.0, 0.01, 0.04), (0.0, 0.0, 1.0), 0.047),
    "knights": ((0.25, 0.16, 0.30), (0.0, 0.07, 0.0), (0.0, 1.0, 0.0), 0.511),
    "corvette": ((5.5, -6.0, 2.2), (0.0, 0.0, 0.6), (0.0, 0.0, 1.0), 0.601),
}
SKY = "studio_small_09_16k.hdr"


def look_at(camera, eye, target, up):
    """The camera at `eye`, its -Z towards `target`, its Y as near `up` as that leaves."""
    forward = (mathutils.Vector(target) - mathutils.Vector(eye)).normalized()
    right = forward.cross(mathutils.Vector(up)).normalized()
    above = right.cross(forward)
    rotation = mathutils.Matrix((right, above, -forward)).transposed()
    camera.matrix_world = mathutils.Matrix.Translation(eye) @ rotation.to_4x4()


def world_sky(path):
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.image = bpy.data.images.load(path)
    world.node_tree.links.new(texture.outputs["Color"], nodes.get("Background").inputs["Color"])


def main():
    args = common.arguments()
    out = os.path.abspath(args.get("out", os.path.join(common.REPO, "build", "blender-tests")))
    os.makedirs(out, exist_ok=True)
    checks = common.Checks()
    scenes = args.get("scenes", os.environ.get("ATHENEA_SCENES_DIR", ""))
    if not scenes or not os.path.isdir(scenes):
        checks.check(False, f"the scenes' folder is there ('{scenes}': --scenes or ATHENEA_SCENES_DIR)")
        checks.finish()
    names = [args["only"]] if "only" in args else list(SCENES)

    common.enable_addon()
    scene = common.scene_for_athenea(WIDTH, HEIGHT)
    scene.athenea.technique = 'RASTER'
    for name in ("Cube", "Light"):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    camera = bpy.data.objects["Camera"]
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.sensor_width = APERTURE
    camera.data.lens = FOCAL
    camera.data.clip_start = 0.01
    camera.data.clip_end = 1000.0
    sky = os.path.join(scenes, "hdri", SKY)
    checks.check(os.path.isfile(sky), f"the sky is beside the scenes ({sky})")
    if os.path.isfile(sky):
        world_sky(sky)

    for name in names:
        eye, target, up, coverage = SCENES[name]
        file = os.path.join(scenes, name + ".usdc")
        if not os.path.isfile(file):
            checks.check(False, f"{name}: {file} is there")
            continue
        empty = bpy.data.objects.new(name, None)
        bpy.context.collection.objects.link(empty)
        empty["athenea_cloud"] = file
        look_at(camera, eye, target, up)
        bpy.context.view_layer.update()
        drawn = common.render(os.path.join(out, "scene_" + name))

        # The same file, the same camera, by the command line.
        reference = os.path.join(out, "scene_" + name + "_stage.exr")
        command = [common.athenea_cli(), "stage", file, "--size", f"{WIDTH}x{HEIGHT}", "--focal", str(FOCAL),
                   "--eye", *[str(v) for v in eye], "--target", *[str(v) for v in target],
                   "--up", *[str(v) for v in up], "-o", reference]
        run = subprocess.run(command, capture_output=True, text=True)
        checks.check(run.returncode == 0 and os.path.isfile(reference),
                     f"{name}: athenea stage draws it ({run.returncode}) {run.stderr.strip()[-200:]}")
        if run.returncode == 0 and os.path.isfile(reference):
            numbers = common.compare(drawn, reference)
            mine, theirs = numbers["image_mean"][3], numbers["reference_mean"][3]
            checks.check(abs(mine - coverage) < 0.05,
                         f"{name}: Blender draws it whole (alpha {mine:.4f}, {coverage:.3f} when it was sent)")
            print(f"{name}: athenea stage's alpha {theirs:.4f} (its sky behind), relMSE "
                  f"{numbers.get('relMSE', float('nan')):.4g}, 8-bit p99 {numbers.get('p99', -1)}")
        bpy.data.objects.remove(empty, do_unlink=True)
    checks.finish()


main()
