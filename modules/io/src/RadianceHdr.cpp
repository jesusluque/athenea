// Copyright (c) 2026 jesus luque.
#include "athenea/io/RadianceHdr.h"

#include <cstdio>
#include <cstring>
#include <string>

namespace athenea::io {

Result<RadianceHdr> readRadianceHdr(const std::filesystem::path& path) {
    std::vector<uint8_t> data;
    {
        std::FILE* file = std::fopen(path.string().c_str(), "rb");
        if (file == nullptr) {
            return Error::make(ErrorCode::IoFailure, "cannot open '{}'", path.string());
        }
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        data.resize(ec ? 0 : static_cast<size_t>(size));
        const size_t got = data.empty() ? 0 : std::fread(data.data(), 1, data.size(), file);
        std::fclose(file);
        if (got != data.size() || data.empty()) {
            return Error::make(ErrorCode::IoFailure, "cannot read '{}'", path.string());
        }
    }
    const auto refuse = [&](const char* why) {
        return Error::make(ErrorCode::Unsupported, "'{}': {}", path.string(), why);
    };
    // The header: lines up to an empty one, then the resolution line.
    size_t at = 0;
    const auto line = [&](std::string& out) {
        out.clear();
        while (at < data.size() && data[at] != '\n') {
            out.push_back(static_cast<char>(data[at++]));
        }
        if (at >= data.size()) {
            return false;
        }
        ++at;
        return true;
    };
    std::string text;
    if (!line(text) || (text.rfind("#?RADIANCE", 0) != 0 && text.rfind("#?RGBE", 0) != 0)) {
        return refuse("not a Radiance picture");
    }
    bool rgbe = false;
    for (;;) {
        if (!line(text)) {
            return refuse("its header does not end");
        }
        if (text.empty()) {
            break;
        }
        if (text.rfind("FORMAT=", 0) == 0) {
            rgbe = text == "FORMAT=32-bit_rle_rgbe";
        }
    }
    if (!rgbe) {
        return refuse("not 32-bit_rle_rgbe");
    }
    int height = 0;
    int width = 0;
    if (!line(text) || std::sscanf(text.c_str(), "-Y %d +X %d", &height, &width) != 2 || width <= 0 || height <= 0) {
        return refuse("rows are not top first, left to right");
    }
    RadianceHdr out;
    out.width = static_cast<uint32_t>(width);
    out.height = static_cast<uint32_t>(height);
    const size_t w = out.width;
    out.rgbe.resize(w * out.height);
    const bool coded = w >= 8 && w < 32768;
    std::vector<uint8_t> row(w * 4);
    for (uint32_t y = 0; y < out.height; ++y) {
        uint32_t* pixels = out.rgbe.data() + size_t{y} * w;
        if (coded && at + 4 <= data.size() && data[at] == 2 && data[at + 1] == 2 && (data[at + 2] & 0x80) == 0) {
            if (((size_t{data[at + 2]} << 8) | data[at + 3]) != w) {
                return refuse("a row's length is not the picture's");
            }
            at += 4;
            // Four planes a row, each in runs: a count over 128 repeats the
            // next byte, any other copies that many.
            for (uint32_t c = 0; c < 4; ++c) {
                uint8_t* plane = row.data() + size_t{c} * w;
                size_t x = 0;
                while (x < w) {
                    if (at >= data.size()) {
                        return refuse("it ends inside a row");
                    }
                    size_t count = data[at++];
                    if (count > 128) {
                        count -= 128;
                        if (x + count > w || at >= data.size()) {
                            return refuse("a run leaves its row");
                        }
                        std::memset(plane + x, data[at++], count);
                    } else {
                        if (count == 0 || x + count > w || at + count > data.size()) {
                            return refuse("a run leaves its row");
                        }
                        std::memcpy(plane + x, data.data() + at, count);
                        at += count;
                    }
                    x += count;
                }
            }
            for (size_t x = 0; x < w; ++x) {
                pixels[x] = uint32_t{row[x]} | (uint32_t{row[w + x]} << 8) | (uint32_t{row[2 * w + x]} << 16) |
                            (uint32_t{row[3 * w + x]} << 24);
            }
        } else {
            // A flat row. The old run-length coding (a pixel of 1, 1, 1, n)
            // is not told from one here: no writer in use makes it.
            if (at + w * 4 > data.size()) {
                return refuse("it ends inside a row");
            }
            std::memcpy(pixels, data.data() + at, w * 4);
            at += w * 4;
        }
    }
    return out;
}

}   // namespace athenea::io
