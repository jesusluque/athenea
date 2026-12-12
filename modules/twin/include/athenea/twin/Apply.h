// Copyright (c) 2026 jesus luque.
#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "athenea/twin/Twin.h"

namespace athenea::usd {
class StageRenderer;
}

namespace athenea::twin {

/// What a frame changed in the stage that is drawn, and what it could not.
struct Applied {
    size_t      visibility = 0;    ///< prims shown or hidden
    size_t      bodies = 0;        ///< bodies posed
    size_t      values = 0;        ///< attributes set (emission, colour, material parameters, lights, scale)
    size_t      skipped = 0;       ///< effects of a kind not applied yet
    std::string skippedKinds;      ///< those kinds, each once
};

/// What the last frame left on the stage, so the next sets only what moved.
struct AppliedState {
    std::map<std::string, bool>                    visible;
    std::map<std::string, std::array<double, 16>>  pose;
    std::map<std::string, std::vector<double>>     values;
    std::string                                    variant;   ///< the finish last selected on the stage
    /// A DISPLAY AS ONE MESH. The prims a twin shows and hides by the
    /// hundred (a display's pixels) that stand under one parent with one
    /// material are merged into one mesh on the first frame
    /// (StageRenderer::mergeMeshes); from then on each is a place in it.
    struct Display {
        std::string          merged;    ///< the merged mesh's path
        std::vector<uint8_t> visible;   ///< by place
        bool                 dirty = false;
    };
    std::vector<Display>                               displays;
    std::map<std::string, std::pair<size_t, size_t>>   placeOf;   ///< a prim -> (display, place)
    bool                                               displaysMade = false;
};

/// A TWIN'S FRAME ON THE STAGE: `frameJson` is what the host's `frame`
/// returns -- effects by name, each body's pose from the joints -- and it
/// becomes session opinions on `renderer`'s stage, attribute for attribute
/// what flexo's twin_runtime.py make_tracks bakes into a package's USD:
///   visibility   the target, and what follows it, shown above 0.5
///   emissive     UsdPreviewSurface emissiveColor = colour x value; OpenPBR
///                emission_color = colour, emission_luminance = value x nits
///   color        diffuseColor / base_color = colour x value
///   material_param  roughness, opacity, metallic, coat, transmission, thin_film
///   emissive_texture  UsdUVTexture scale, OpenPBR emission_luminance x 100
///   light        inputs:intensity
///   scale        xformOp:transform:fill
///   a body       pose x rest, rest being the transform the stage authored
/// `at` is where the twin's root stands in the stage when it is not at its
/// own path (a twin placed in a world of several). Cables and drawn lines
/// are counted in `skipped`: not done. With `state`, what did not change
/// since the last call is not set again. `emissionScale` multiplies what an
/// emissive effect writes (emissiveColor, emission_luminance, and a
/// UsdUVTexture's scale where no OpenPBR shader takes the luminance): a
/// twin's screens are in cd/m2, and a stage lit in other units asks for
/// them at a fraction.
Applied applyFrame(const Twin& twin, const std::string& frameJson, usd::StageRenderer& renderer,
                   AppliedState* state = nullptr, const std::string& at = {}, double emissionScale = 1.0);

}   // namespace athenea::twin
