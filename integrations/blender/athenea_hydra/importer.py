# Copyright (c) 2026 jesus luque.
"""File > Import > Gaussian Splats (Athenea): any cloud athenea reads, drawn by
the engine with the rest of the scene.

The file is not read into Blender: an Empty stands for it, and the USD
export hook references it under the Empty (`_reference_cloud`), which
hdAthenea draws -- a USD cloud whole, a `.athc` streamed. What is not one of
those is made into one first, inside hdAthenea:

- a capture (`.ply`, `.splat`, `.spz`, `.sog`): `athenea convert` into a
  `.usdc` beside it;
- a neural scene (`.aths`, a directory: pick its `scene.json`):
  `athenea neural-scene bake` into a `.athc` beside it.
"""

import os
import time

import bpy
from bpy_extras.io_utils import ImportHelper

from . import commands, convert

_CAPTURES = (".ply", ".splat", ".spz", ".sog")
_DIRECT = (".usd", ".usda", ".usdc", ".usdz", ".athc", ".athz")


class ATHENEA_OT_import_splats(bpy.types.Operator, ImportHelper):
    """Import a Gaussian-splat cloud athenea reads (.ply, .splat, .spz, .sog, .usd, .athc, .athz, or a .aths's scene.json)"""
    bl_idname = "athenea.import_splats"
    bl_label = "Import Gaussian Splats (Athenea)"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: bpy.props.StringProperty(
        default="*.ply;*.splat;*.spz;*.sog;*.usd;*.usda;*.usdc;*.usdz;*.athc;*.athz;scene.json", options={'HIDDEN'})

    def execute(self, context):
        path = os.path.normpath(self.filepath)
        name = os.path.basename(path)
        lower = path.lower()
        started = time.monotonic()
        steps = []
        if name == "scene.json" and os.path.dirname(path).endswith(".aths"):
            aths = os.path.dirname(path)
            cloud = aths[:-5] + ".athc"
            steps.append(commands.Step("neural_scene", ["bake", aths, "-o", cloud], "baking the neural scene"))
            name = os.path.basename(aths)[:-5]
        elif lower.endswith(_CAPTURES):
            cloud = os.path.splitext(path)[0] + ".usdc"
            if not os.path.isfile(cloud) or os.path.getmtime(cloud) < os.path.getmtime(path):
                steps.append(commands.Step("convert", [path, cloud], "converting the capture"))
            name = os.path.splitext(name)[0]
        elif lower.endswith(_DIRECT):
            cloud = path
            name = os.path.splitext(name)[0]
        else:
            self.report({'ERROR'}, f"{path}: not a cloud athenea reads")
            return {'CANCELLED'}
        if steps:
            needed = "athenea_neural_scene" if steps[0].command == "neural_scene" else "athenea_convert"
            if not commands.has_entry(needed):
                self.report({'ERROR'}, "this hdAthenea cannot convert in Blender (ABI 3 needed)")
                return {'CANCELLED'}
            job = commands.Job(steps)
            try:
                job.start()
            except RuntimeError as error:
                self.report({'ERROR'}, str(error))
                return {'CANCELLED'}
            job.wait()
            for line in job.log:
                print("athenea_hydra:", line)
            failure = job.failure()
            if failure or not os.path.exists(cloud):
                self.report({'ERROR'}, failure or f"nothing written at {cloud}")
                return {'CANCELLED'}
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = 'CUBE'
        empty[convert.CLOUD_PROPERTY] = bpy.path.relpath(cloud) if bpy.data.filepath else cloud
        context.scene.collection.objects.link(empty)
        if convert.draw_clouds_with_usd(context.scene):
            self.report({'INFO'}, "Hydra's export method set to USD, which draws a cloud under an Empty")
        for other in context.selected_objects:
            other.select_set(False)
        empty.select_set(True)
        context.view_layer.objects.active = empty
        self.report({'INFO'}, f"{name}: {os.path.basename(cloud)} in {time.monotonic() - started:.1f} s")
        return {'FINISHED'}


def _menu(self, context):
    self.layout.operator(ATHENEA_OT_import_splats.bl_idname, text="Gaussian Splats (Athenea)")


def register():
    bpy.utils.register_class(ATHENEA_OT_import_splats)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    bpy.utils.unregister_class(ATHENEA_OT_import_splats)
