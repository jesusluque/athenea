// Copyright (c) 2026 jesus luque.
#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "athenea/core/Result.h"

namespace athenea::twin {

/// A FLEXO DIGITAL TWIN as its package's USD declares it (flexo docs/SPEC.md
/// 0.3, twin:api 1): what `/<id>/Function` holds -- the controls a user
/// operates, the states the logic computes, the effects that show a state in
/// the scene, the logic's own source in JavaScript and Python -- and the
/// joints the bodies move by. Read once from the composed stage (subLayers,
/// USDA or USDC, are OpenUSD's to compose); nothing here runs anything.

/// What a user operates. Values are in the control's own units; a button or
/// a toggle is 0 or 1.
struct Control {
    std::string id;          ///< `twin:id`, or the prim's name
    std::string kind;        ///< button, toggle, slider, rotary, hinge, drawer, screw
    std::string label;       ///< what is printed on it
    std::string description;
    std::array<double, 2> range{0.0, 1.0};
    double      rest = 0.0;  ///< `twin:default`, else `fab:value`'s default
    std::string part;        ///< the prim it is (`fab:part`), or empty
    std::string joint;       ///< the joint it moves (`fab:joint`), or empty
};

/// A quantity the logic computes.
struct State {
    std::string id;
    std::string unit;
    std::string description;
    double      init = 0.0;
    bool        hasMin = false;
    bool        hasMax = false;
    double      min = 0.0;
    double      max = 0.0;
};

/// How a state shows in the scene: the logic's `effects()` gives one number
/// under `name`, and `kind` says what it does to `targets`.
struct Effect {
    std::string name;        ///< the prim's name, the key in effects()'s result
    std::string kind;        ///< emissive, emissive_texture, material_param, color, visibility, joint, light, scale,
                             ///< polyline, cable
    std::string expression;  ///< `fab:expr`, the law in words (documentation)
    std::string parameter;   ///< `fab:param`
    std::string state;       ///< the state prim it follows, or empty
    std::vector<std::string> targets;
    bool        hasColour = false;
    std::array<double, 3> colour{1.0, 1.0, 1.0};   ///< `twin:color`
    bool        hasNits = false;
    double      nits = 0.0;                         ///< `twin:nits`
    /// A material target's shaders, by `info:id` (the first of each): where
    /// an emissive, colour or material_param effect writes.
    std::map<std::string, std::string> shaders;
    /// Their inputs fed by a connection ("<shader path>.inputs:<name>"): a
    /// value there would be ignored, and is not written.
    std::vector<std::string> connected;
    std::vector<std::string> follow;                ///< `fab:follow`: prims that hide with a visibility's target
    double      scaleBase = 1.0;                    ///< `twin:scaleBase`
    std::string arrayKey;    ///< a cable's or a polyline's array in the state (`twin:<kind>:key`)
    std::string arrayMesh;   ///< its mesh's description, JSON (`twin:<kind>:mesh`)
};

/// A UsdPhysics joint between two bodies.
struct Joint {
    std::string name;
    std::string type;        ///< `fab:type`: revolute, prismatic, screw, ball, fixed
    std::string body0;
    std::string body1;
    std::array<double, 3> position{0.0, 0.0, 0.0};      ///< `physics:localPos0`, metres in body0
    std::array<double, 4> rotation{1.0, 0.0, 0.0, 0.0};  ///< `physics:localRot0`, (w, x, y, z); its X is the axis
    bool        limited = false;
    double      lower = 0.0;   ///< degrees, or metres for a prismatic
    double      upper = 0.0;
    double      rest = 0.0;    ///< `fab:rest`
    double      pitch = 0.0;   ///< `fab:pitch`, a screw's
};

struct Twin {
    std::filesystem::path file;
    std::string id;            ///< the root prim's name
    std::string root;          ///< its path
    int         api = 0;       ///< `twin:api`
    double      fps = 30.0;
    int         substeps = 20;
    std::string scriptJs;
    std::string scriptPython;
    std::string scriptSha256;  ///< as declared
    /// Whether sha256(python + "\n" + js) is what the twin declares; a
    /// runtime refuses one whose is not (SPEC 5.2).
    bool        scriptMatches = false;
    std::string manifest;      ///< `twin:mcp:manifest`, JSON, or empty
    std::string compat;        ///< `twin:compat`, JSON, or empty
    std::string physics;       ///< `twin:physics`, JSON, or empty
    std::string sound;         ///< `twin:sound`, JSON (SPEC 9a, sound_api 0), or empty
    /// THE FACTORY FINISHES (SPEC 0.8.1, 4.1): the root's customData
    /// `twin:variants` as written, JSON, or empty; the variant set it names,
    /// the variants that set has on the stage and the one selected there.
    std::string variants;
    std::string variantSet;
    std::vector<std::string> variantNames;
    std::string variant;
    std::map<std::string, std::string> doc;     ///< `twin:doc:<key>` and `twin:examples`
    std::map<std::string, std::string> ports;   ///< `twin:port:<name>`, JSON each
    std::vector<Control> controls;
    std::vector<State>   states;
    std::vector<Effect>  effects;
    std::vector<Joint>   joints;
    std::vector<std::string> bodies;   ///< the prims under Bodies that carry a transform: what moves
    /// Each body's transform as the stage authored it, local to its parent
    /// (row-major, column vectors): a joint moves the body from there.
    std::vector<std::array<double, 16>> bodyRest;
};

/// The twin of a package's root layer (`package/<id>/<id>.usda`).
[[nodiscard]] Result<Twin> readTwin(const std::filesystem::path& file);

/// The SHA-256 of `bytes`, lower-case hexadecimal.
[[nodiscard]] std::string sha256(const std::string& bytes);

}   // namespace athenea::twin
