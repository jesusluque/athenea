# Copyright (c) 2026 jesus luque.
"""Athenea and Natron's 3D Camera (Camera3D, Natron RB-2.6 and later).

An OpenFX node takes no 3D input, so the Athenea 3DGS node follows a Camera3D
the way Nuke's menu.py makes it follow a Camera: its camera knobs linked to the
Camera3D's by expression -- translate, rotate (order XYZ, Camera3D's Rz Ry Rx),
focal length, horizontal aperture, clipping. Moving, keying or tracking the
Camera3D (CameraTracker's, an Alembic camera's) moves what the node draws, and
the 3D viewport shows the camera where the node looks from.

Menu commands (Athenea in the menu bar):

- Camera3D from Athenea node: a Camera3D keyed from the selected Athenea
  node's camera page (after its "Camera from stage", the stage's camera), and
  the node linked to it.
- Link Athenea node to Camera3D: the selected Athenea node(s) follow the
  selected Camera3D.

The Camera3D's Motion page (handheld, push-in, look-at, path) changes what its
getters give, not its knobs, so the node does not follow those.

Install: put this directory in NATRON_PLUGIN_PATH; its initGui.py adds the menu.
"""

import NatronEngine
import NatronGui

ATHENEA_ID = "uk.co.lucab.athenea.splats"
CAMERA_ID = "fr.inria.built-in.Camera3D"

# (Athenea knob, its dimension) -> Camera3D knob
LINKS = [
    (("translate", 0), "translateX"), (("translate", 1), "translateY"), (("translate", 2), "translateZ"),
    (("rotate", 0), "rotateX"), (("rotate", 1), "rotateY"), (("rotate", 2), "rotateZ"),
    (("focal", 0), "focalLength"), (("haperture", 0), "hAperture"),
    (("near", 0), "nearClip"), (("far", 0), "farClip"),
]


def _app():
    return NatronGui.natron.getGuiInstance(0)


def _selected(plugin):
    return [n for n in _app().getSelectedNodes() if n.getPluginID().startswith(plugin)]


def _key_times(param, dimension):
    times = []
    for index in range(param.getNumKeys(dimension)):
        found = param.getKeyTime(index, dimension)
        if isinstance(found, tuple):
            if found[0]:
                times.append(found[1])
        else:
            times.append(found)
    return times


def link(node, camera):
    """Every camera knob of the Athenea `node` follows `camera`'s."""
    name = camera.getScriptName()
    node.getParam("rot_order").setValue(0)   # XYZ: Camera3D's own order
    node.getParam("stage_camera").setValue("")
    for (knob, dimension), theirs in LINKS:
        node.getParam(knob).setExpression("thisGroup.%s.%s.get()" % (name, theirs), False, dimension)


def camera_from_node(node):
    """A Camera3D keyed as the Athenea `node`'s camera page is, and `node` linked to it."""
    app = _app()
    camera = app.createNode(CAMERA_ID)
    camera.setPosition(node.getPosition()[0] - 160, node.getPosition()[1])
    camera.setLabel(node.getLabel() + "_cam")
    for (knob, dimension), theirs in LINKS:
        source = node.getParam(knob)
        target = camera.getParam(theirs)
        times = _key_times(source, dimension)
        if not times:
            target.setValue(source.getValue(dimension))
            continue
        for time in times:
            target.setValueAtTime(source.getValueAtTime(time, dimension), time)
    link(node, camera)
    return camera


def camera_from_selected():
    for node in _selected(ATHENEA_ID):
        camera_from_node(node)


def link_selected():
    cameras = _selected(CAMERA_ID)
    if not cameras:
        NatronGui.natron.warningDialog("Athenea", "Select a Camera3D and the Athenea node(s) to link to it.")
        return
    for node in _selected(ATHENEA_ID):
        link(node, cameras[0])
