// Copyright (c) 2026 jesus luque.
//
// `athenea panorama-frames`: a panorama taken from one point, given a depth
// and handed on as the six frames `neural-scene discover` makes gaussians
// of. The picture has no depth of its own; it takes the depth of two
// panoramas drawn from the same point (`athenea stage --equirect`): a
// proxy's -- simple geometry fitted to what the picture shows -- where the
// proxy explains the pixel, and the scene's elsewhere. The choice, the
// picture made linear and the split into faces are kernels
// (shaders/athenea/technique/panorama_frames.slang); the CPU reads the files,
// matches the names of the proxy's prims to their ids and writes the frames.
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "Commands.h"
#include "athenea/gpu/Buffer.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/ComputeKernel.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "athenea/io/Exr.h"

namespace athenea::cli {
namespace {

struct Options {
    std::string              panorama;
    std::string              output;
    std::string              proxy;
    std::string              scene;
    std::string              labels;
    std::string              palette;
    std::string              prims;
    std::vector<std::string> also;
    std::vector<float>       eye{0.0F, 0.0F, 0.0F};
    float                    tolerance = 0.06F;
    uint32_t                 face = 0;
    bool                     srgb = false;
};

struct Face {
    const char*          name;
    std::array<float, 3> forward;
    std::array<float, 3> right;
    std::array<float, 3> up;
};

// As `athenea stage --equirect` draws them: in the panorama's frame, x right,
// y up, looking down -z.
constexpr std::array<Face, 6> kFaces{{
    {"front", {0, 0, -1}, {1, 0, 0}, {0, 1, 0}},
    {"right", {1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
    {"back", {0, 0, 1}, {-1, 0, 0}, {0, 1, 0}},
    {"left", {-1, 0, 0}, {0, 0, -1}, {0, 1, 0}},
    {"up", {0, 1, 0}, {1, 0, 0}, {0, 0, 1}},
    {"down", {0, -1, 0}, {1, 0, 0}, {0, 0, -1}},
}};

constexpr uint32_t kCodes = 6;
constexpr std::array<const char*, kCodes> kCodeNames{"nothing", "exact", "near", "apart", "other label", "no proxy"};

struct ProxyPrim {
    uint32_t id = 0;
    uint32_t mode = 0;
    uint32_t accepts = 0;
    uint32_t pad = 0;
};

const io::ExrChannelData* channelOf(const io::ExrChannels& file, const char* name) {
    for (const io::ExrChannelData& c : file.channels) {
        if (c.name == name) {
            return &c;
        }
    }
    return nullptr;
}

/// A file's R, G and B side by side as the device takes a picture: nothing is computed.
Result<std::vector<std::array<float, 4>>> colourOf(const io::ExrChannels& file, const std::string& path) {
    const io::ExrChannelData* red = channelOf(file, "R");
    const io::ExrChannelData* green = channelOf(file, "G");
    const io::ExrChannelData* blue = channelOf(file, "B");
    if (red == nullptr || green == nullptr || blue == nullptr) {
        return Error::make(ErrorCode::InvalidArgument, "{} wants R, G and B", path);
    }
    const size_t pixels = size_t{file.width} * file.height;
    std::vector<std::array<float, 4>> colour(pixels);
    for (size_t k = 0; k < pixels; ++k) {
        std::memcpy(&colour[k][0], &red->words[k], sizeof(float));
        std::memcpy(&colour[k][1], &green->words[k], sizeof(float));
        std::memcpy(&colour[k][2], &blue->words[k], sizeof(float));
        colour[k][3] = 1.0F;
    }
    return colour;
}

/// The ids' names a panorama carries: {"/World/Sofa": 1234, ...}.
std::map<std::string, uint32_t> manifestOf(const io::ExrChannels& file) {
    std::map<std::string, uint32_t> names;
    for (const io::ExrAttribute& a : file.attributes) {
        if (a.name != "athenea/idManifest") {
            continue;
        }
        const std::string text(a.value.begin(), a.value.end());
        size_t at = 0;
        while ((at = text.find('"', at)) != std::string::npos) {
            const size_t end = text.find('"', at + 1);
            if (end == std::string::npos) break;
            const size_t colon = text.find(':', end);
            if (colon == std::string::npos) break;
            names[text.substr(at + 1, end - at - 1)] = static_cast<uint32_t>(std::strtoul(text.c_str() + colon + 1, nullptr, 10));
            at = colon + 1;
        }
    }
    return names;
}

Result<gpu::Buffer> zeroed(gpu::Device& device, uint64_t count, uint32_t elementBytes, const char* label) {
    gpu::BufferDesc desc;
    desc.bytes = count * elementBytes;
    desc.elementBytes = elementBytes;
    desc.label = label;
    const std::vector<uint8_t> zero(desc.bytes, 0);
    return gpu::Buffer::create(device, desc, zero.data());
}

std::span<const uint32_t> words(const std::vector<float>& floats) {
    return {reinterpret_cast<const uint32_t*>(floats.data()), floats.size()};
}

int run(const Options& o) {
    auto device = gpu::Device::create();
    if (!device) return report(device.error());
    gpu::ShaderLibrary library(*device);
    auto layKernel = gpu::ComputeKernel::create(library, "athenea/technique/panorama_frames", "layPanorama");
    if (!layKernel) return report(layKernel.error());
    auto splitKernel = gpu::ComputeKernel::create(library, "athenea/technique/panorama_frames", "splitFace");
    if (!splitKernel) return report(splitKernel.error());

    auto picture = io::readExrChannels(o.panorama);
    if (!picture) return report(picture.error());
    const uint32_t width = picture->width;
    const uint32_t height = picture->height;
    if (width != height * 2) {
        err("%s is %ux%u: a panorama is twice as wide as it is high\n", o.panorama.c_str(), width, height);
        return kExitFailure;
    }
    const size_t pixels = size_t{width} * height;
    const auto sameSize = [&](const io::ExrChannels& file, const std::string& path) {
        if (file.width == width && file.height == height) {
            return true;
        }
        err("%s is %ux%u, the panorama %ux%u\n", path.c_str(), file.width, file.height, width, height);
        return false;
    };
    auto pictureColour = colourOf(*picture, o.panorama);
    if (!pictureColour) return report(pictureColour.error());
    auto pictureBuffer = gpu::Buffer::fromSpan<std::array<float, 4>>(
        **device, std::span<const std::array<float, 4>>(*pictureColour), "panorama.picture");
    if (!pictureBuffer) return report(pictureBuffer.error());

    // The two depths, and the proxy's ids with their names.
    const auto depthOf = [&](const std::string& path, const char* label, std::map<std::string, uint32_t>* names,
                             std::optional<gpu::Buffer>* ids) -> Result<gpu::Buffer> {
        if (path.empty()) {
            if (ids != nullptr) {
                auto none = zeroed(**device, 1, 4, "panorama.noIds");
                if (!none) return std::move(none).error();
                *ids = std::move(*none);
            }
            return zeroed(**device, 1, 4, label);
        }
        auto file = io::readExrChannels(path);
        if (!file) return std::move(file).error();
        if (!sameSize(*file, path)) return Error(ErrorCode::InvalidArgument, "a depth of another size");
        const io::ExrChannelData* z = channelOf(*file, "Z");
        if (z == nullptr) return Error::make(ErrorCode::InvalidArgument, "{} wants Z", path);
        if (ids != nullptr) {
            const io::ExrChannelData* id = channelOf(*file, "id");
            if (id == nullptr) return Error::make(ErrorCode::InvalidArgument, "{} wants id (athenea stage --equirect)", path);
            auto held = gpu::Buffer::fromSpan<uint32_t>(**device, std::span<const uint32_t>(id->words), "panorama.ids");
            if (!held) return std::move(held).error();
            *ids = std::move(*held);
            *names = manifestOf(*file);
        }
        return gpu::Buffer::fromSpan<uint32_t>(**device, std::span<const uint32_t>(z->words), label);
    };
    std::map<std::string, uint32_t> names;
    std::optional<gpu::Buffer> proxyIds;
    auto proxyDepth = depthOf(o.proxy, "panorama.proxyDepth", &names, &proxyIds);
    if (!proxyDepth) return report(proxyDepth.error());
    auto sceneDepth = depthOf(o.scene, "panorama.sceneDepth", nullptr, nullptr);
    if (!sceneDepth) return report(sceneDepth.error());

    // The labels: an image and the colours it is painted with, a label a line.
    std::vector<std::array<float, 4>> palette;
    if (!o.labels.empty()) {
        std::ifstream in(o.palette);
        if (!in) {
            err("--labels wants --palette, a file of R G B a line: cannot open %s\n", o.palette.c_str());
            return kExitFailure;
        }
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::array<float, 4> c{0, 0, 0, 0};
            if (line.empty() || line[0] == '#' || !(fields >> c[0] >> c[1] >> c[2])) continue;
            palette.push_back(c);
        }
        if (palette.empty() || palette.size() > 32) {
            err("%s: %zu labels; between 1 and 32\n", o.palette.c_str(), palette.size());
            return kExitFailure;
        }
    }
    auto labelBuffer = zeroed(**device, 1, 16, "panorama.noLabels");
    if (!labelBuffer) return report(labelBuffer.error());
    if (!o.labels.empty()) {
        auto file = io::readExrChannels(o.labels);
        if (!file) return report(file.error());
        if (!sameSize(*file, o.labels)) return kExitFailure;
        auto colour = colourOf(*file, o.labels);
        if (!colour) return report(colour.error());
        labelBuffer = gpu::Buffer::fromSpan<std::array<float, 4>>(
            **device, std::span<const std::array<float, 4>>(*colour), "panorama.labels");
        if (!labelBuffer) return report(labelBuffer.error());
    }
    const uint32_t labels = static_cast<uint32_t>(palette.size());
    if (palette.empty()) palette.push_back({0, 0, 0, 0});
    auto paletteBuffer = gpu::Buffer::fromSpan<std::array<float, 4>>(
        **device, std::span<const std::array<float, 4>>(palette), "panorama.palette");
    if (!paletteBuffer) return report(paletteBuffer.error());

    // The proxy's prims: PRIMPATH exact|near LABEL..., a prim a line.
    std::vector<ProxyPrim> prims;
    if (!o.prims.empty()) {
        std::ifstream in(o.prims);
        if (!in) {
            err("cannot open %s\n", o.prims.c_str());
            return kExitFailure;
        }
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::string path;
            std::string mode;
            if (line.empty() || line[0] == '#' || !(fields >> path >> mode)) continue;
            const auto named = names.find(path);
            if (named == names.end()) {
                // A prim the panorama does not show is not an error: it is behind another from here.
                out("%s: not in %s's ids (hidden from this point)\n", path.c_str(), o.proxy.c_str());
                continue;
            }
            if (mode != "exact" && mode != "near") {
                err("%s: %s is exact or near\n", o.prims.c_str(), path.c_str());
                return kExitFailure;
            }
            ProxyPrim prim;
            prim.id = named->second;
            prim.mode = mode == "exact" ? 1U : 2U;
            uint32_t label = 0;
            while (fields >> label) {
                if (label < 32) prim.accepts |= 1U << label;
            }
            prims.push_back(prim);
        }
    }
    if (!o.proxy.empty() && prims.empty()) {
        err("--proxy wants --prims: which of its prims explain which labels\n");
        return kExitFailure;
    }
    const uint32_t primCount = static_cast<uint32_t>(prims.size());
    if (prims.empty()) prims.push_back({});
    auto primBuffer = gpu::Buffer::fromSpan<ProxyPrim>(**device, std::span<const ProxyPrim>(prims), "panorama.prims");
    if (!primBuffer) return report(primBuffer.error());

    auto laidColour = zeroed(**device, pixels, 16, "panorama.laidColour");
    if (!laidColour) return report(laidColour.error());
    auto laidDepth = zeroed(**device, pixels, 4, "panorama.laidDepth");
    if (!laidDepth) return report(laidDepth.error());
    auto laidLabel = zeroed(**device, pixels, 4, "panorama.laidLabel");
    if (!laidLabel) return report(laidLabel.error());
    auto laidCode = zeroed(**device, pixels, 4, "panorama.laidCode");
    if (!laidCode) return report(laidCode.error());
    auto counts = zeroed(**device, uint64_t{labels + 1} * kCodes, 4, "panorama.counts");
    if (!counts) return report(counts.error());
    {
        gpu::CommandBatch batch(**device);
        layKernel->dispatch(batch, {width, height, 1}, [&](rhi::ShaderCursor cursor) {
            cursor["picture"].setBinding(pictureBuffer->rhi());
            cursor["proxyDepth"].setBinding(proxyDepth->rhi());
            cursor["proxyIds"].setBinding(proxyIds->rhi());
            cursor["sceneDepth"].setBinding(sceneDepth->rhi());
            cursor["labelImage"].setBinding(labelBuffer->rhi());
            cursor["palette"].setBinding(paletteBuffer->rhi());
            cursor["prims"].setBinding(primBuffer->rhi());
            cursor["outColour"].setBinding(laidColour->rhi());
            cursor["outDepth"].setBinding(laidDepth->rhi());
            cursor["outLabel"].setBinding(laidLabel->rhi());
            cursor["outCode"].setBinding(laidCode->rhi());
            cursor["counts"].setBinding(counts->rhi());
            rhi::ShaderCursor params = cursor["lay"];
            params["width"].setData(width);
            params["height"].setData(height);
            params["srgb"].setData(o.srgb ? 1U : 0U);
            params["hasProxy"].setData(o.proxy.empty() ? 0U : 1U);
            params["hasScene"].setData(o.scene.empty() ? 0U : 1U);
            params["hasLabels"].setData(labels > 0 ? 1U : 0U);
            params["labels"].setData(labels);
            params["prims"].setData(primCount);
            params["tolerance"].setData(o.tolerance);
        });
        if (auto done = batch.submit(true); !done) return report(done.error());
    }

    std::error_code ignored;
    const std::filesystem::path directory(o.output);
    std::filesystem::create_directories(directory, ignored);

    // The laid panorama, whole: what the faces are cut from, and where each depth came from.
    auto colour = laidColour->readAll<float>(**device);
    if (!colour) return report(colour.error());
    auto depth = laidDepth->readAll<float>(**device);
    if (!depth) return report(depth.error());
    auto label = laidLabel->readAll<uint32_t>(**device);
    if (!label) return report(label.error());
    auto code = laidCode->readAll<uint32_t>(**device);
    if (!code) return report(code.error());
    {
        std::array<std::vector<uint32_t>, 3> planes;
        for (auto& plane : planes) plane.resize(pixels);
        for (size_t k = 0; k < pixels; ++k) {
            for (size_t c = 0; c < 3; ++c) std::memcpy(&planes[c][k], &(*colour)[k * 4 + c], sizeof(float));
        }
        const std::array<io::ExrChannel, 6> channels{{
            {"R", io::ExrChannelType::Float, planes[0]},
            {"G", io::ExrChannelType::Float, planes[1]},
            {"B", io::ExrChannelType::Float, planes[2]},
            {"Z", io::ExrChannelType::Float, words(*depth)},
            {"label", io::ExrChannelType::Uint, *label},
            {"code", io::ExrChannelType::Uint, *code},
        }};
        const std::array<io::ExrAttribute, 1> attributes{
            io::ExrAttribute::text("athenea/projection", "equirectangular")};
        if (auto written = io::writeExrChannels(directory / "laid.exr", width, height, channels, attributes); !written) {
            return report(written.error());
        }
    }
    auto counted = counts->readAll<uint32_t>(**device);
    if (!counted) return report(counted.error());
    out("%-8s %10s", "label", "pixels");
    for (const char* name : kCodeNames) out(" %12s", name);
    out("   proxy's\n");
    std::array<unsigned long long, kCodes> all{};
    for (uint32_t l = 0; l <= labels; ++l) {
        unsigned long long row = 0;
        for (uint32_t c = 0; c < kCodes; ++c) row += (*counted)[l * kCodes + c];
        if (row == 0) continue;
        if (l < labels) out("%-8u %10llu", l, row); else out("%-8s %10llu", "none", row);
        for (uint32_t c = 0; c < kCodes; ++c) {
            out(" %12u", (*counted)[l * kCodes + c]);
            all[c] += (*counted)[l * kCodes + c];
        }
        out("   %5.1f%%\n", 100.0 * ((*counted)[l * kCodes + 1] + (*counted)[l * kCodes + 2]) / static_cast<double>(row));
    }
    out("%-8s %10zu", "all", pixels);
    for (uint32_t c = 0; c < kCodes; ++c) out(" %12llu", all[c]);
    out("   %5.1f%%\n", 100.0 * static_cast<double>(all[1] + all[2]) / static_cast<double>(pixels));

    // The faces: the laid picture, and each --also picture on the same depth.
    const uint32_t side = o.face > 0 ? o.face : (width + 3) / 4;
    const size_t facePixels = size_t{side} * side;
    auto faceColour = zeroed(**device, facePixels, 16, "panorama.faceColour");
    if (!faceColour) return report(faceColour.error());
    auto faceDepth = zeroed(**device, facePixels, 4, "panorama.faceDepth");
    if (!faceDepth) return report(faceDepth.error());
    const auto split = [&](const gpu::Buffer& source, const std::filesystem::path& into) -> Result<void> {
        std::filesystem::create_directories(into, ignored);
        for (const Face& face : kFaces) {
            gpu::CommandBatch batch(**device);
            splitKernel->dispatch(batch, {side, side, 1}, [&](rhi::ShaderCursor cursor) {
                cursor["panorama"].setBinding(source.rhi());
                cursor["distance"].setBinding(laidDepth->rhi());
                cursor["faceColour"].setBinding(faceColour->rhi());
                cursor["faceDepth"].setBinding(faceDepth->rhi());
                rhi::ShaderCursor params = cursor["split"];
                params["forward"].setData(face.forward);
                params["right"].setData(face.right);
                params["up"].setData(face.up);
                params["width"].setData(width);
                params["height"].setData(height);
                params["face"].setData(side);
                params["together"].setData(0.02F);
            });
            ATHENEA_TRY(batch.submit(true));
            auto rgba = faceColour->readAll<float>(**device);
            if (!rgba) return std::move(rgba).error();
            auto z = faceDepth->readAll<float>(**device);
            if (!z) return std::move(z).error();
            ATHENEA_TRY(io::writeExr(into / (std::string(face.name) + ".exr"), side, side, *rgba, *z, false));
        }
        return {};
    };
    if (auto done = split(*laidColour, directory); !done) return report(done.error());
    for (const std::string& also : o.also) {
        const size_t equals = also.find('=');
        if (equals == std::string::npos || equals == 0) {
            err("--also wants NAME=IMAGE.exr\n");
            return kExitFailure;
        }
        const std::string path = also.substr(equals + 1);
        auto file = io::readExrChannels(path);
        if (!file) return report(file.error());
        if (!sameSize(*file, path)) return kExitFailure;
        auto held = colourOf(*file, path);
        if (!held) return report(held.error());
        auto buffer = gpu::Buffer::fromSpan<std::array<float, 4>>(
            **device, std::span<const std::array<float, 4>>(*held), "panorama.also");
        if (!buffer) return report(buffer.error());
        if (auto done = split(*buffer, directory / also.substr(0, equals)); !done) return report(done.error());
    }

    // The faces' views, as `neural-scene discover --views` and `athenea stage --cameras` read them.
    std::ofstream views(directory / "views.txt");
    views << "# athenea panorama-frames: six faces of 90 degrees (--focal 12.288), " << side << " pixels a side\n";
    for (const Face& face : kFaces) {
        views << face.name << ' ' << o.eye[0] << ' ' << o.eye[1] << ' ' << o.eye[2] << ' ' << o.eye[0] + face.forward[0]
              << ' ' << o.eye[1] + face.forward[1] << ' ' << o.eye[2] + face.forward[2] << ' ' << face.up[0] << ' '
              << face.up[1] << ' ' << face.up[2] << '\n';
    }
    out("wrote %s: laid.exr (%ux%u), six faces of %u pixels a side%s, views.txt\n", o.output.c_str(), width, height,
        side, o.also.empty() ? "" : " for the picture and each --also");
    return 0;
}

}   // namespace

void addPanoramaFrames(CLI::App& app) {
    auto o = std::make_shared<Options>();
    CLI::App* cmd = app.add_subcommand(
        "panorama-frames", "a panorama given a depth and split into the six frames neural-scene discover takes");
    cmd->add_option("panorama", o->panorama, "the picture: an equirectangular EXR with R, G and B")->required();
    cmd->add_option("-o,--output", o->output, "the directory the frames are written in")->required();
    cmd->add_flag("--srgb", o->srgb, "the picture's values are display codes: they are made linear");
    cmd->add_option("--scene", o->scene, "the scene's panorama from the same point (athenea stage --equirect): its Z");
    cmd->add_option("--proxy", o->proxy, "a proxy's panorama from the same point: its Z and id");
    cmd->add_option("--prims", o->prims,
                    "which of the proxy's prims explain which labels: PRIMPATH exact|near LABEL... a line");
    cmd->add_option("--labels", o->labels, "the picture's labels, an image painted with the palette's colours");
    cmd->add_option("--palette", o->palette, "the labels' colours, R G B a line in the label image's values");
    cmd->add_option("--tolerance", o->tolerance,
                    "a near prim's depth is taken where it is within this share of the scene's")
        ->check(CLI::NonNegativeNumber);
    cmd->add_option("--face", o->face, "the faces' side in pixels (0: the panorama's width / 4)");
    cmd->add_option("--eye", o->eye, "x y z: where the panorama was taken from, for views.txt")->expected(3);
    cmd->add_option("--also", o->also,
                    "NAME=IMAGE.exr (repeatable): the same faces with that picture's colours, in NAME/");
    cmd->callback([o] { std::exit(run(*o)); });
}

}   // namespace athenea::cli
