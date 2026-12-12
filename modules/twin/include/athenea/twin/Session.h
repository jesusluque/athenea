// Copyright (c) 2026 jesus luque.
#pragma once

#include <map>
#include <memory>
#include <string>

#include "athenea/core/Result.h"
#include "athenea/twin/Apply.h"
#include "athenea/twin/Host.h"
#include "athenea/twin/Physics.h"
#include "athenea/twin/Twin.h"

namespace athenea::twin {

/// THE TWINS A PLAYER HOLDS: one host (kami's world, one clock) and, a twin,
/// what was read of its package and its physics. What `athenea twin` and the
/// MCP server's twin tools both stand on.
struct Player {
    struct Object {
        Twin                     twin;
        std::shared_ptr<Physics> physics;   ///< null: kinematic
        AppliedState             shown;     ///< what its last frame left on the stage
        std::string              at;        ///< where its root stands in the stage drawn, when not at its own path
    };
    std::unique_ptr<Host>         host;
    std::map<std::string, Object> objects;

    /// Opens `file` (a package's root layer) into the world and returns its
    /// first frame, JSON. `physics` is "auto" (MuJoCo where the rig builds,
    /// else kinematic and the twin's `physics.note` says why), "dynamic"
    /// (fails instead) or "kinematic". The host is made on the first call.
    [[nodiscard]] Result<std::string> open(const std::string& file, const std::string& physics = "auto");

    /// The id `open` gave the twin of `file`'s last call, or empty.
    std::string last;

    /// Takes the twin `id` (empty: the selected one) out of the world --
    /// kami's `World.remove`: its links both ways go -- and frees its
    /// physics. Returns what the door answers: `closed`, the twins left and
    /// the selection. What the stage drawn holds of it is the caller's.
    [[nodiscard]] Result<std::string> close(const std::string& id);
};

}   // namespace athenea::twin
