// Copyright (c) 2026 jesus luque.
#include "athenea/twin/Apply.h"

#include <algorithm>
#include <set>

#include <nlohmann/json.hpp>

#include "athenea/core/Log.h"
#include "athenea/usd/StageRenderer.h"

namespace athenea::twin {

namespace {

/// How many prims under one parent a twin must show and hide for them to be drawn as one mesh.
constexpr size_t kDisplayLeast = 64;
const char* kPreview = "UsdPreviewSurface";
const char* kOpenPbr = "ND_open_pbr_surface_surfaceshader";

/// A material parameter's input on each shader (flexo's PARAMS).
struct Param {
    const char* name;
    const char* preview;   ///< null: UsdPreviewSurface has none
    const char* openPbr;
};
constexpr Param kParams[] = {{"roughness", "roughness", "specular_roughness"},
                             {"opacity", "opacity", "geometry_opacity"},
                             {"metallic", "metallic", "base_metalness"},
                             {"coat", "clearcoat", "coat_weight"},
                             {"transmission", nullptr, "transmission_weight"},
                             {"thin_film", nullptr, "thin_film_weight"}};

}   // namespace

Applied applyFrame(const Twin& twin, const std::string& frameJson, usd::StageRenderer& renderer, AppliedState* state,
                   const std::string& at, double emissionScale) {
    Applied applied;
    const nlohmann::json frame = nlohmann::json::parse(frameJson, nullptr, false);
    if (frame.is_discarded()) {
        return applied;
    }
    AppliedState local;
    AppliedState& last = state != nullptr ? *state : local;
    // The finish: the selection of the root's variant set, a composition
    // change, so only when it is another than the last frame's.
    if (!twin.variantSet.empty() && frame.contains("variant") && frame["variant"].is_string()) {
        const std::string finish = frame["variant"].get<std::string>();
        if (finish != last.variant && !finish.empty()) {
            const std::string rootAt = at.empty() ? twin.root : at;
            if (renderer.setVariantSelection(rootAt, twin.variantSet, finish)) {
                last.variant = finish;
            }
        }
    }
    // A path of the twin's own, where the twin stands in this stage.
    const auto placed = [&](const std::string& path) {
        return at.empty() || path.rfind(twin.root, 0) != 0 ? path : at + path.substr(twin.root.size());
    };
    std::vector<std::pair<std::string, std::vector<double>>> values;
    const auto put = [&](const std::string& attribute, std::vector<double> numbers) {
        const std::string where = placed(attribute);
        const auto old = last.values.find(where);
        if (old != last.values.end() && old->second == numbers) {
            return;
        }
        last.values[where] = numbers;
        values.emplace_back(where, std::move(numbers));
    };
    // The displays, made once: visibility targets by the hundred under one parent.
    if (!last.displaysMade) {
        last.displaysMade = true;
        std::map<std::string, std::vector<std::string>> byParent;
        for (const Effect& e : twin.effects) {
            if (e.kind != "visibility" || e.targets.size() != 1 || !e.follow.empty()) continue;
            const std::string where = placed(e.targets[0]);
            // By parent and by what a merge needs alike (the material, the layout): a panel's
            // segments and its lamps stand under one body with materials of their own.
            const std::string layout = renderer.meshLayout(where);
            if (layout.empty()) continue;
            byParent[where.substr(0, where.rfind('/')) + "\n" + layout].push_back(where);
        }
        for (auto& [key, prims] : byParent) {
            if (prims.size() < kDisplayLeast) continue;
            const std::string parent = key.substr(0, key.find('\n'));
            // By material: mergeMeshes takes one. Tried whole first, then left as prims.
            const std::string merged = parent + "/athenea_display_" + std::to_string(last.displays.size());
            if (auto made = renderer.mergeMeshes(prims, merged); !made) {
                log::info("twin: {}: {} prims under {} stay prims: {}", twin.id, prims.size(), parent,
                          made.error().message());
                continue;
            }
            AppliedState::Display display;
            display.merged = merged;
            display.visible.assign(prims.size(), 1);
            for (size_t k = 0; k < prims.size(); ++k) {
                last.placeOf[prims[k]] = {last.displays.size(), k};
            }
            last.displays.push_back(std::move(display));
        }
    }
    std::vector<std::pair<std::string, bool>> shown;
    const auto show = [&](const std::string& target, bool visible) {
        const std::string where = placed(target);
        const auto place = last.placeOf.find(where);
        if (place != last.placeOf.end()) {
            AppliedState::Display& display = last.displays[place->second.first];
            const uint8_t now = visible ? 1 : 0;
            if (display.visible[place->second.second] != now) {
                display.visible[place->second.second] = now;
                display.dirty = true;
                ++applied.visibility;
            }
            return;
        }
        const auto old = last.visible.find(where);
        if (old != last.visible.end() && old->second == visible) {
            return;
        }
        last.visible[where] = visible;
        shown.emplace_back(where, visible);
    };
    const nlohmann::json effects = frame.value("effects", nlohmann::json::object());
    std::set<std::string> skipped;
    for (const Effect& e : twin.effects) {
        if (e.kind == "joint" || e.targets.empty()) {
            continue;   // a joint is in the bodies' poses
        }
        const double v = effects.value(e.name, 0.0);
        const auto shader = [&](const char* id) {
            const auto found = e.shaders.find(id);
            return found == e.shaders.end() ? std::string() : found->second;
        };
        const auto isFree = [&](const std::string& input) {
            return std::find(e.connected.begin(), e.connected.end(), input) == e.connected.end();
        };
        const std::string preview = shader(kPreview);
        const std::string openPbr = shader(kOpenPbr);
        const std::vector<double> scaled = {e.colour[0] * v, e.colour[1] * v, e.colour[2] * v};
        if (e.kind == "visibility") {
            for (const std::string& target : e.targets) show(target, v > 0.5);
            for (const std::string& target : e.follow) show(target, v > 0.5);
        } else if (e.kind == "emissive" || e.kind == "color") {
            const bool emissive = e.kind == "emissive";
            if (!preview.empty()) {
                if (emissive) {
                    put(preview + ".inputs:emissiveColor", {scaled[0] * emissionScale, scaled[1] * emissionScale,
                                                             scaled[2] * emissionScale});
                } else {
                    put(preview + ".inputs:diffuseColor", scaled);
                }
            }
            if (!openPbr.empty() && emissive) {
                put(openPbr + ".inputs:emission_color", {e.colour[0], e.colour[1], e.colour[2]});
                put(openPbr + ".inputs:emission_luminance", {v * (e.hasNits ? e.nits : 100.0) * emissionScale});
            } else if (!openPbr.empty() && isFree(openPbr + ".inputs:base_color")) {
                put(openPbr + ".inputs:base_color", scaled);
            }
        } else if (e.kind == "material_param") {
            const std::string name = e.parameter.empty() ? "roughness" : e.parameter;
            const Param* param = nullptr;
            for (const Param& p : kParams) {
                if (name == p.name) param = &p;
            }
            const std::string onPreview = param != nullptr ? (param->preview != nullptr ? param->preview : "") : name;
            const std::string onOpenPbr = param != nullptr ? param->openPbr : name;
            if (!preview.empty() && !onPreview.empty() && isFree(preview + ".inputs:" + onPreview)) {
                put(preview + ".inputs:" + onPreview, {v});
            }
            if (!openPbr.empty() && isFree(openPbr + ".inputs:" + onOpenPbr)) {
                put(openPbr + ".inputs:" + onOpenPbr, {v});
            }
        } else if (e.kind == "emissive_texture") {
            const std::string texture = shader("UsdUVTexture");
            if (!texture.empty()) {
                const double t = openPbr.empty() ? v * emissionScale : v;
                put(texture + ".inputs:scale", {t, t, t, 1.0});
            }
            if (!openPbr.empty()) {
                put(openPbr + ".inputs:emission_luminance", {v * (e.hasNits ? e.nits : 1.0) * 100.0 * emissionScale});
            }
        } else if (e.kind == "light") {
            put(e.targets[0] + ".inputs:intensity", {v});
        } else if (e.kind == "scale") {
            const double s = std::max(v, 1.0e-4);
            // OpenUSD's rows: the fill grows along z from its base.
            put(e.targets[0] + ".xformOp:transform:fill",
                {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, s, 0, 0, 0, e.scaleBase * (1.0 - s), 1});
        } else {
            ++applied.skipped;
            skipped.insert(e.kind);
        }
    }
    for (const std::string& kind : skipped) {
        applied.skippedKinds += (applied.skippedKinds.empty() ? "" : ", ") + kind;
    }
    for (AppliedState::Display& display : last.displays) {
        if (!display.dirty) continue;
        display.dirty = false;
        if (auto set = renderer.setMergedVisible(display.merged, display.visible); !set) {
            log::warn("twin: {}", set.error().toString());
        }
    }
    if (!shown.empty()) {
        if (auto set = renderer.setPrimsVisible(shown); set) {
            applied.visibility += shown.size() - *set;
        } else {
            log::warn("twin: {}", set.error().toString());
        }
    }
    if (!values.empty()) {
        if (auto set = renderer.setAttributes(values); !set) {
            log::warn("twin: {}", set.error().toString());
        }
        applied.values = values.size();
    }
    const nlohmann::json bodies = frame.value("bodies", nlohmann::json::object());
    for (size_t b = 0; b < twin.bodies.size() && b < twin.bodyRest.size(); ++b) {
        const std::string name = twin.bodies[b].substr(twin.bodies[b].rfind('/') + 1);
        const auto found = bodies.find(name);
        if (found == bodies.end() || !found->is_array() || found->size() != 16) {
            continue;
        }
        render::Mat4 placedPose;
        const auto& rest = twin.bodyRest[b];
        for (size_t r = 0; r < 4; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                double sum = 0.0;
                for (size_t k = 0; k < 4; ++k) {
                    sum += (*found)[r * 4 + k].get<double>() * rest[k * 4 + c];
                }
                placedPose.m[r * 4 + c] = sum;
            }
        }
        const std::string where = placed(twin.bodies[b]);
        const auto old = last.pose.find(where);
        if (old != last.pose.end() && old->second == placedPose.m) {
            continue;
        }
        // A body that never left its rest is left as the stage authored it.
        if (old == last.pose.end() && placedPose.m == rest) {
            last.pose[where] = placedPose.m;
            continue;
        }
        if (auto set = renderer.setPrimTransform(where, placedPose); set) {
            last.pose[where] = placedPose.m;
            ++applied.bodies;
        } else {
            log::warn("twin: {}: {}", where, set.error().toString());
        }
    }
    return applied;
}

}   // namespace athenea::twin
