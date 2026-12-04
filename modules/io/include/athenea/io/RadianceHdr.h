// Copyright (c) 2026 jesus luque.
//
// A Radiance .hdr picture as its file holds it: four bytes a pixel, three
// mantissas and a shared exponent, rows top first. Only the run-length coding
// is undone here -- a container's work, as reading a PLY header -- and what
// the bytes mean (mantissa times two to the exponent less 136) is the texture
// decode kernel's, on the device.
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "athenea/core/Result.h"

namespace athenea::io {

struct RadianceHdr {
    uint32_t width = 0;
    uint32_t height = 0;
    /// `width * height` words, a pixel each: R, G, B, E from the low byte up.
    std::vector<uint32_t> rgbe;
};

/// Reads a picture written `-Y H +X W` (top row first, left to right, what
/// every writer in use makes), flat or with the adaptive run-length coding.
/// Any other orientation, the old run-length coding or XYZE is refused, for a
/// caller to read through another reader.
[[nodiscard]] Result<RadianceHdr> readRadianceHdr(const std::filesystem::path& path);

}   // namespace athenea::io
