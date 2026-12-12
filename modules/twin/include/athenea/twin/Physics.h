// Copyright (c) 2026 jesus luque.
#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "athenea/core/Result.h"
#include "athenea/twin/Twin.h"

namespace athenea::twin {

/// A TWIN'S BODIES UNDER REAL PHYSICS (flexo SPEC 9, fab/SCHEMA.md «Physics
/// layer»): the MuJoCo model flexo's tools/twin_physics.py builds from the
/// package's own UsdPhysics data, built the same way here on MuJoCo's native
/// library -- the bodies' mass, centre of mass and inertia, the joints'
/// anchors, axes, limits, springs, damping and friction, a convex hull a
/// mesh for collision, the root welded to the world. The twin's function
/// stays the logic: every substep the joints it would set kinematically are
/// position servos' targets, force-limited as a hand or a finger is; MuJoCo
/// steps; the joints' values come back for the scene, and, where the script
/// reads them, `phys.<joint>.q / .qd / .f` and `phys.<body>.contact_N`.
/// Deterministic: a fixed step, fixed solver iterations, no warm start.
///
/// Not here: cables (`twin:physics` "cables"), as in kami; a ball joint; a
/// screw's pitch (a plain hinge).
class Physics {
public:
    /// `declaration` is `twin:physics` (JSON), or empty for the defaults.
    /// Fails with what MuJoCo or the rig said: the caller runs the twin
    /// kinematically and says why.
    [[nodiscard]] static Result<std::unique_ptr<Physics>> create(const std::filesystem::path& file, const Twin& twin,
                                                                 const std::string& declaration);
    ~Physics();
    Physics(const Physics&) = delete;
    Physics& operator=(const Physics&) = delete;

    /// The door the host's JavaScript side calls, JSON in and out:
    /// `reset`; `set_targets` {jv: {joint: value}, off: [joint]} (values in
    /// the spec's units, degrees or millimetres; `off` are servos let go);
    /// `step`; `joint_values`; `feedback` {joints, contacts}; `summary`.
    [[nodiscard]] std::string call(const std::string& method, const std::string& argumentsJson);

    /// Bodies and collision geoms in the model, for a line of log.
    [[nodiscard]] std::string description() const;

private:
    Physics() = default;
    struct State;
    std::unique_ptr<State> state_;
};

/// `twin:physics` of a twin: embedded, else flexo's own file beside its
/// packages (`<flexo>/fab/objects/<id>/twin_physics.json`), else empty.
[[nodiscard]] std::string physicsDeclaration(const Twin& twin);

}   // namespace athenea::twin
