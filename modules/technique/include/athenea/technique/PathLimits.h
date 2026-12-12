// Copyright (c) 2026 jesus luque.
//
// When a path traced by technique::PathTracer stops before its total of
// bounces. Apart from PathTracer.h so that a front end (StageRenderer, the
// viewer's options) can carry it without the tracer's headers.
#pragma once

#include <cstdint>

namespace athenea::technique {

/// A bounce limit of a kind that does not limit: the total alone does.
inline constexpr uint32_t kUnlimitedBounces = 0xFFFFFFFFU;

/// The bounce Russian roulette starts at where nothing says: 0, none. The
/// figures a bake is validated by (docs/decisions.md) were measured without
/// it; `athenea:rouletteDepth` and `--roulette-depth` turn it on (3 is
/// pbrt's and Falcor's depth).
inline constexpr uint32_t kDefaultRouletteDepth = 0;

/// WHEN A PATH STOPS, BEYOND ITS TOTAL OF BOUNCES.
///
/// Russian roulette: past `rouletteDepth` bounces a path whose throughput has
/// fallen below one goes on with that probability and is weighed up by its
/// inverse, so the mean is unchanged and the dim paths stop paying for rays
/// (pbrt-v4's `rrBeta`, Falcor's PathTracer). 0 is off, and the default.
///
/// Bounce limits by kind, after Falcor's PathState (BSD-3, NVIDIA): a path
/// counts its diffuse reflections, its glossy and specular ones, its
/// transmissions (any lobe whose direction crosses the surface) and its
/// scatterings in a medium, and goes on by a lobe only while that kind is
/// under its limit. Unlimited by default: the total and the glass's free
/// crossings decide, as they always did.
struct PathLimits {
    uint32_t rouletteDepth = kDefaultRouletteDepth;
    uint32_t diffuse = kUnlimitedBounces;
    uint32_t glossy = kUnlimitedBounces;
    uint32_t transmission = kUnlimitedBounces;
    uint32_t volume = kUnlimitedBounces;
    [[nodiscard]] bool operator==(const PathLimits&) const = default;
};

}   // namespace athenea::technique
