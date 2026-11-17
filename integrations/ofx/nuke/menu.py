# Copyright (c) 2026 jesus luque.
"""Athenea in Nuke's menus: Nodes > Athenea > Athenea 3DGS (camera).

An OpenFX node takes no Camera input, so this makes the node beside a Camera
and links the node's camera knobs to the Camera's by expression: translate,
rotate, rotation order, focal length, horizontal aperture, and the clipping
planes. Moving or animating the Camera (or one read from an FBX/Alembic, or
a camera tracker's) moves what the node draws. A selected Camera is used;
otherwise one is made.

Install: put this directory in NUKE_PATH (or copy menu.py into ~/.nuke), and
the bundle in /Library/OFX/Plugins (macOS), C:\\Program Files\\Common
Files\\OFX\\Plugins (Windows) or a directory in OFX_PLUGIN_PATH.
"""

import nuke

OFX_CLASS = "OFXuk.co.lucab.athenea.splats_v0"
ORDERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]


def _camera():
    for node in nuke.selectedNodes():
        if node.Class().startswith("Camera"):
            return node
    return nuke.nodes.Camera3() if hasattr(nuke.nodes, "Camera3") else nuke.nodes.Camera2()


def link(node, camera):
    """Every camera knob of `node` follows `camera`'s."""
    name = camera.fullName()
    for axis, index in (("x", 0), ("y", 1), ("z", 2)):
        node["translate"].setExpression(f"{name}.translate.{axis}", index)
        node["rotate"].setExpression(f"{name}.rotate.{axis}", index)
    # Nuke's rot_order is an enumeration in the same order as the node's.
    node["rot_order"].setExpression(f"{name}.rot_order")
    node["focal"].setExpression(f"{name}.focal")
    node["haperture"].setExpression(f"{name}.haperture")
    node["near"].setExpression(f"{name}.near")
    node["far"].setExpression(f"{name}.far")


def create():
    camera = _camera()
    node = nuke.createNode(OFX_CLASS)
    link(node, camera)
    node.setXYpos(camera.xpos() + 120, camera.ypos())
    return node


menu = nuke.menu("Nodes").addMenu("Athenea")
menu.addCommand("Athenea 3DGS (camera)", create)
menu.addCommand("Link to selected Camera",
                lambda: [link(n, _camera()) for n in nuke.selectedNodes() if n.Class() == OFX_CLASS])
