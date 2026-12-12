# Copyright (c) 2026 jesus luque.
"""Athenea's menu in Natron: Camera3D from an Athenea node, and a link to one."""

import NatronGui

import athenea_natron

NatronGui.natron.addMenuCommand("Athenea/Camera3D from Athenea node",
                                "athenea_natron.camera_from_selected")
NatronGui.natron.addMenuCommand("Athenea/Link Athenea node to Camera3D",
                                "athenea_natron.link_selected")
