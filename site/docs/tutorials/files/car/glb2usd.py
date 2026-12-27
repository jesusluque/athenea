# Copyright (c) 2026 jesus luque.
# A glTF binary into a USD stage through Blender (background): blender -b --python glb2usd.py -- in.glb out.usdc
import sys, bpy
src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
bpy.ops.wm.usd_export(filepath=dst, export_materials=True, export_textures_mode="NEW", overwrite_textures=True,
                      generate_materialx_network=True, export_global_up_selection="Y")
print("written", dst)
