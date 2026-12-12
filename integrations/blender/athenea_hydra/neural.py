# Copyright (c) 2026 jesus luque.
"""Neural scenes (.aths) and AOFX effects, in Blender.

A neural scene is what `athenea neural-scene shoot` makes of a stage: the
stage path traced from a camera, the render's result gaussians rather than a
picture, kept in pieces under a manifest (`<name>.aths`, a directory). Here:

- **Shoot** writes the scene as Blender's USD export makes it and runs
  `neural-scene shoot` from the scene camera (this frame, or the frame
  range), into the scene's `.aths`; a second shoot adds to it.
- **Render** draws the `.aths` from the scene camera (`neural-scene render`)
  into an image, with its light groups, glass and level of detail.
- **Bring In** freezes the scene into a `.athc` (`neural-scene bake`) under
  an Empty the engine streams, so it renders with the rest of the scene.
- **Effects** lists the AOFX effects found and runs one over the last render.

Every command runs inside hdAthenea (commands.py), on a worker thread, with
the add-on's Job; Esc stops a shoot between its looks.
"""

import os
import time

import bpy

from . import commands, convert


def _abspath(path):
    return os.path.normpath(bpy.path.abspath(path)) if path else ""


def _camera_args(scene):
    """The scene camera as `neural-scene` takes a view: eye, target, up, and
    the focal length over the 24.576 mm aperture its views are drawn with."""
    camera = scene.camera
    m = camera.matrix_world
    eye = m.translation
    ahead = -m.col[2].xyz
    up = m.col[1].xyz
    data = camera.data
    width = scene.render.resolution_x * scene.render.resolution_percentage // 100
    height = scene.render.resolution_y * scene.render.resolution_percentage // 100
    # The sensor's horizontal extent, as Blender fits it to the frame: AUTO
    # lays the sensor width along the frame's longer side.
    fit = data.sensor_fit
    if fit == 'AUTO':
        fit = 'HORIZONTAL' if width >= height else 'VERTICAL'
    if fit == 'HORIZONTAL':
        sensor = data.sensor_width
    else:
        vertical = data.sensor_height if data.sensor_fit == 'VERTICAL' else data.sensor_width
        sensor = vertical * width / max(height, 1)
    focal = data.lens * 24.576 / max(sensor, 1e-6)
    target = eye + ahead
    number = lambda v: f"{v:.9g}"
    return (["--eye", number(eye.x), number(eye.y), number(eye.z),
             "--target", number(target.x), number(target.y), number(target.z),
             "--up", number(up.x), number(up.y), number(up.z),
             "--focal", number(focal), "--size", f"{width}x{height}"])


def _groups_args(settings):
    args = []
    for entry in settings.groups.replace("\n", ";").split(";"):
        entry = entry.strip()
        if entry:
            args += ["--group", entry]
    return args


def _export_stage(context, path):
    """The whole scene, as Blender's USD export writes it (the hook adds the
    clouds' references and the splats' radiance)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    result = bpy.ops.wm.usd_export(
        filepath=path, check_existing=False, selected_objects_only=False, export_textures_mode='NEW',
        overwrite_textures=True, evaluation_mode='RENDER',
        export_animation=context.scene.athenea_neural.all_frames)
    if 'FINISHED' not in result or not os.path.isfile(path):
        raise RuntimeError(f"Blender's USD export did not write {path}")


class AtheneaNeuralSettings(bpy.types.PropertyGroup):
    scene_dir: bpy.props.StringProperty(
        name="Neural Scene", subtype='DIR_PATH', default="//splats/scene.aths",
        description="The .aths directory Shoot makes or adds to, and Render and Bring In read")
    samples: bpy.props.IntProperty(name="Samples", default=64, min=1, max=65536,
                                   description="Paths a pixel the shoot gathers")
    bounces: bpy.props.IntProperty(name="Bounces", default=4, min=0, max=64)
    denoise: bpy.props.BoolProperty(name="Denoise", default=True,
                                    description="Each frame denoised before its last look")
    all_frames: bpy.props.BoolProperty(
        name="Frame Range", default=False,
        description="Shoot every frame of the scene's range (the camera and the scene both moving); off, this frame")
    groups: bpy.props.StringProperty(
        name="Light Groups", default="",
        description="Render: the scene's groups of lights, NAME=LEVEL or NAME=R,G,B, separated by ';' "
                    "('*' names every group not named)")
    glass: bpy.props.BoolProperty(name="Glass", default=False,
                                  description="Render: solid glass shows what it bends and mirrors from the camera")
    lod: bpy.props.FloatProperty(name="Level of Detail", default=0.0, min=0.0, max=64.0,
                                 description="Render: a gaussian narrower than this many pixels drawn in place of "
                                             "finer ones; 0 the finest")
    effect: bpy.props.StringProperty(name="Effect", default="rt.sparrow.aofx.measure",
                                     description="The AOFX effect Run Effect applies to the last render")
    params: bpy.props.StringProperty(name="Parameters", default="",
                                     description="The effect's parameters, name=value separated by ';'")
    progress: bpy.props.FloatProperty(default=0.0, min=0.0, max=1.0, subtype='FACTOR')
    status: bpy.props.StringProperty(default="")


class _JobOperator:
    """A command run as a modal job: progress in the status bar, Esc stops it."""
    _timer = None
    _job = None
    running = False

    def _start(self, context, steps):
        self._job = commands.Job(steps)
        self._job.start()
        type(self).running = True
        self._started = time.monotonic()
        if bpy.app.background or context.window_manager is None or context.window is None:
            self._job.wait()
            return self._done(context)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.2, window=context.window)
        wm.progress_begin(0.0, 1.0)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        settings = context.scene.athenea_neural
        if event.type == 'ESC' and event.value == 'PRESS':
            self._job.cancel()
            settings.status = "stopping"
            return {'RUNNING_MODAL'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        alive = self._job.drain()
        settings.progress = self._job.progress
        if not self._job.cancelled:
            settings.status = self._job.status or settings.status
        context.window_manager.progress_update(settings.progress)
        if context.workspace is not None:
            context.workspace.status_text_set(f"Athenea: {settings.status} (Esc stops)")
        for area in context.screen.areas if context.screen else []:
            if area.type in {'VIEW_3D', 'PROPERTIES', 'IMAGE_EDITOR'}:
                area.tag_redraw()
        if alive:
            return {'RUNNING_MODAL'}
        wm = context.window_manager
        wm.event_timer_remove(self._timer)
        wm.progress_end()
        if context.workspace is not None:
            context.workspace.status_text_set(None)
        return self._done(context)

    def _done(self, context):
        type(self).running = False
        settings = context.scene.athenea_neural
        for line in self._job.log:
            print("athenea_hydra:", line)
        failure = self._job.failure()
        if failure:
            settings.status = failure
            self.report({'WARNING'} if failure == "cancelled" else {'ERROR'}, failure)
            return {'CANCELLED'}
        settings.progress = 1.0
        return self.finished(context, time.monotonic() - self._started)


class ATHENEA_OT_neural_shoot(_JobOperator, bpy.types.Operator):
    """Path trace the scene from the scene camera into a neural scene (.aths): the render's result is gaussians. Esc stops it"""
    bl_idname = "athenea.neural_shoot"
    bl_label = "Shoot to Neural Scene"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return not cls.running and context.scene.camera is not None and bool(bpy.data.filepath)

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        settings = scene.athenea_neural
        aths = _abspath(settings.scene_dir.rstrip("/\\"))
        if not aths.endswith(".aths"):
            self.report({'ERROR'}, "the neural scene is a directory named <name>.aths")
            return {'CANCELLED'}
        stage = os.path.join(os.path.dirname(aths), os.path.basename(aths)[:-5] + "_stage.usdc")
        settings.status = "exporting the scene"
        try:
            _export_stage(context, stage)
        except RuntimeError as error:
            settings.status = str(error)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        args = ["shoot", stage, aths, "--camera", f"{scene.camera.name}_f{scene.frame_current}"]
        args += _camera_args(scene)
        args += ["--samples", str(settings.samples), "--bounces", str(settings.bounces)]
        # Said either way: `shoot` denoises unless told not to.
        args.append("--denoise" if settings.denoise else "--no-denoise")
        if settings.all_frames:
            args += ["--times"] + [str(f) for f in range(scene.frame_start, scene.frame_end + 1, scene.frame_step)]
        else:
            args += ["--time", str(scene.frame_current)]
        self._aths = aths
        try:
            return self._start(context, [commands.Step("neural_scene", args, "shooting")])
        except RuntimeError as error:
            settings.status = str(error)
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

    def finished(self, context, seconds):
        settings = context.scene.athenea_neural
        settings.status = f"shot {convert.blend_relative(self._aths)} in {seconds:.1f} s"
        self.report({'INFO'}, f"Neural scene: {settings.status}")
        return {'FINISHED'}


class ATHENEA_OT_neural_render(_JobOperator, bpy.types.Operator):
    """Draw the neural scene (.aths) from the scene camera into the image 'Athenea Neural Scene'"""
    bl_idname = "athenea.neural_render"
    bl_label = "Render Neural Scene"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.athenea_neural
        return (not cls.running and context.scene.camera is not None and
                os.path.isfile(os.path.join(_abspath(settings.scene_dir.rstrip("/\\")), "scene.json")))

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        settings = scene.athenea_neural
        aths = _abspath(settings.scene_dir.rstrip("/\\"))
        self._exr = os.path.join(os.path.dirname(aths), os.path.basename(aths)[:-5] + "_render.exr")
        args = ["render", aths] + _camera_args(scene) + _groups_args(settings) + ["-o", self._exr]
        if settings.glass:
            args.append("--glass")
        if settings.lod > 0.0:
            args += ["--lod", f"{settings.lod:g}"]
        if scene.frame_current:
            args += ["--at", str(scene.frame_current)]
        try:
            return self._start(context, [commands.Step("neural_scene", args, "drawing the neural scene")])
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

    def finished(self, context, seconds):
        settings = context.scene.athenea_neural
        name = "Athenea Neural Scene"
        old = bpy.data.images.get(name)
        if old is not None:
            bpy.data.images.remove(old)
        image = bpy.data.images.load(self._exr, check_existing=False)
        image.name = name
        for area in context.screen.areas if context.screen else []:
            if area.type == 'IMAGE_EDITOR':
                area.spaces.active.image = image
                break
        settings.status = f"drawn in {seconds:.1f} s"
        self.report({'INFO'}, f"Neural scene drawn into '{name}' in {seconds:.1f} s")
        return {'FINISHED'}


class ATHENEA_OT_neural_bring_in(_JobOperator, bpy.types.Operator):
    """Freeze the neural scene into a .athc (neural-scene bake) under an Empty the engine streams"""
    bl_idname = "athenea.neural_bring_in"
    bl_label = "Bring In Neural Scene"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        settings = context.scene.athenea_neural
        return not cls.running and os.path.isfile(
            os.path.join(_abspath(settings.scene_dir.rstrip("/\\")), "scene.json"))

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        settings = context.scene.athenea_neural
        aths = _abspath(settings.scene_dir.rstrip("/\\"))
        self._athc = os.path.join(os.path.dirname(aths), os.path.basename(aths)[:-5] + ".athc")
        args = ["bake", aths, "-o", self._athc]
        try:
            return self._start(context, [commands.Step("neural_scene", args, "baking the neural scene")])
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

    def finished(self, context, seconds):
        name = os.path.basename(self._athc)[:-5]
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = 'CUBE'
        empty[convert.CLOUD_PROPERTY] = convert.blend_relative(self._athc)
        context.scene.collection.objects.link(empty)
        if convert.draw_clouds_with_usd(context.scene):
            self.report({'INFO'}, "Hydra's export method set to USD, which draws a cloud under an Empty")
        context.scene.athenea_neural.status = f"brought in as {name} in {seconds:.1f} s"
        self.report({'INFO'}, f"Neural scene streamed from {self._athc}")
        return {'FINISHED'}


class ATHENEA_OT_aofx_list(_JobOperator, bpy.types.Operator):
    """List the AOFX effects found into the text 'Athenea AOFX'"""
    bl_idname = "athenea.aofx_list"
    bl_label = "List Effects"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return not cls.running

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        args = ["list"]
        for path in commands.bundle_dirs():
            args += ["--path", path]
        try:
            return self._start(context, [commands.Step("aofx", args, "listing the effects")])
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

    def finished(self, context, seconds):
        text = bpy.data.texts.get("Athenea AOFX") or bpy.data.texts.new("Athenea AOFX")
        text.clear()
        text.write("\n".join(self._job.log) + "\n")
        context.scene.athenea_neural.status = "effects listed in the text 'Athenea AOFX'"
        return {'FINISHED'}


class ATHENEA_OT_aofx_run(_JobOperator, bpy.types.Operator):
    """Run the AOFX effect over the last render (Render Result), into the image 'Athenea Effect'"""
    bl_idname = "athenea.aofx_run"
    bl_label = "Run Effect"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        # Render Result says it has data only while an editor shows it: a
        # background render's is there all the same, and saving it says.
        return not cls.running and bpy.data.images.get("Render Result") is not None and bool(bpy.data.filepath)

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        settings = scene.athenea_neural
        directory = bpy.path.abspath("//splats/effects")
        os.makedirs(directory, exist_ok=True)
        source = os.path.join(directory, "source.exr")
        self._out = os.path.join(directory, "effect.exr")
        image = scene.render.image_settings
        kept = (image.file_format, image.color_depth, image.color_mode)
        image.file_format, image.color_depth, image.color_mode = 'OPEN_EXR', '32', 'RGBA'
        try:
            bpy.data.images["Render Result"].save_render(source, scene=scene)
        finally:
            image.file_format, image.color_depth, image.color_mode = kept
        args = ["run", settings.effect, source, "-o", self._out, "--time", str(scene.frame_current)]
        for entry in settings.params.split(";"):
            if entry.strip():
                args += ["--param", entry.strip()]
        for path in commands.bundle_dirs():
            args += ["--path", path]
        try:
            return self._start(context, [commands.Step("aofx", args, f"running {settings.effect}")])
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}

    def finished(self, context, seconds):
        name = "Athenea Effect"
        old = bpy.data.images.get(name)
        if old is not None:
            bpy.data.images.remove(old)
        image = bpy.data.images.load(self._out, check_existing=False)
        image.name = name
        context.scene.athenea_neural.status = f"{context.scene.athenea_neural.effect} in {seconds:.1f} s"
        return {'FINISHED'}


class VIEW3D_PT_athenea_neural(bpy.types.Panel):
    bl_label = "Neural Scene"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Athenea"

    def draw(self, context):
        settings = context.scene.athenea_neural
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        if not commands.has_entry("athenea_neural_scene"):
            layout.label(text="This hdAthenea has no neural scenes (ABI 3)", icon='ERROR')
            return
        layout.prop(settings, "scene_dir")
        column = layout.column(heading="Shoot")
        column.prop(settings, "samples")
        column.prop(settings, "bounces")
        column.prop(settings, "denoise")
        column.prop(settings, "all_frames")
        layout.operator(ATHENEA_OT_neural_shoot.bl_idname, icon='RENDER_STILL')
        column = layout.column(heading="Render")
        column.prop(settings, "groups")
        column.prop(settings, "glass")
        column.prop(settings, "lod")
        row = layout.row(align=True)
        row.operator(ATHENEA_OT_neural_render.bl_idname, icon='IMAGE_DATA')
        row.operator(ATHENEA_OT_neural_bring_in.bl_idname, icon='IMPORT')
        running = any(op.running for op in (ATHENEA_OT_neural_shoot, ATHENEA_OT_neural_render,
                                            ATHENEA_OT_neural_bring_in, ATHENEA_OT_aofx_list, ATHENEA_OT_aofx_run))
        if running:
            layout.progress(factor=settings.progress, text=settings.status or "working")
        elif settings.status:
            layout.label(text=settings.status)


class VIEW3D_PT_athenea_aofx(bpy.types.Panel):
    bl_label = "AOFX Effects"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Athenea"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        settings = context.scene.athenea_neural
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        if not commands.has_entry("athenea_aofx"):
            layout.label(text="This hdAthenea has no AOFX entry (ABI 3)", icon='ERROR')
            return
        layout.operator(ATHENEA_OT_aofx_list.bl_idname, icon='TEXT')
        layout.prop(settings, "effect")
        layout.prop(settings, "params")
        layout.operator(ATHENEA_OT_aofx_run.bl_idname, icon='NODE_COMPOSITING')


classes = (AtheneaNeuralSettings, ATHENEA_OT_neural_shoot, ATHENEA_OT_neural_render, ATHENEA_OT_neural_bring_in,
           ATHENEA_OT_aofx_list, ATHENEA_OT_aofx_run, VIEW3D_PT_athenea_neural, VIEW3D_PT_athenea_aofx)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.athenea_neural = bpy.props.PointerProperty(type=AtheneaNeuralSettings)


def unregister():
    del bpy.types.Scene.athenea_neural
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
