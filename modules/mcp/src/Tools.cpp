// Copyright (c) 2026 jesus luque.
//
// Every tool the renderer offers, in one table. What a caller can do here is
// what `athenea` can do from a shell -- open a stage, look at it, set what a frame
// costs, render it, read a pixel, convert a capture -- with the device and the
// stage kept warm between calls, which a shell cannot do.
//
// A render answers with the image as well as the numbers. A model that cannot
// see what it rendered is guessing, and the display transform that makes those
// pixels is the same kernel `athenea view` shows through, so what comes back is
// what the viewer would show.
#include "Tools.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <set>
#include <random>

#include "athenea/core/Hash.h"
#include "athenea/core/PhaseTime.h"
#include "athenea/core/Platform.h"
#include "athenea/gpu/CommandBatch.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/Texture.h"
#include "athenea/io/Exr.h"
#include "athenea/io/Png.h"
#include "athenea/io/Readers.h"
#include "athenea/render/Camera.h"
#include "athenea/technique/Denoiser.h"
#include "athenea/technique/DisplayTransform.h"
#include "athenea/twin/Apply.h"
#include "athenea/usd/Export.h"

namespace athenea::mcp {

/// A twin's frame onto the stage (below, with the twins' tools).
void showTwin(Session& session, const std::string& id);

/// The twins' clock on (defined with the twin tools below): `render` may ask for it first.
nlohmann::json twinStep(Session& session, const nlohmann::json& args);

namespace {

using nlohmann::json;

json object(std::initializer_list<std::pair<const std::string, json>> properties, std::vector<std::string> required = {}) {
    json schema{{"type", "object"}, {"properties", json::object()}};
    for (const auto& [name, property] : properties) {
        schema["properties"][name] = property;
    }
    if (!required.empty()) {
        schema["required"] = required;
    }
    return schema;
}

json field(const char* type, const char* description) {
    return json{{"type", type}, {"description", description}};
}

std::string errorText(const Error& error) {
    return error.toString();
}

/// The lower-case extension of `path` (".usdc"), or "meta.json" for a SOG's
/// unpacked directory file.
std::string kindOf(const std::filesystem::path& path) {
    if (path.filename() == "meta.json") return "meta.json";
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool isUsd(const std::string& kind) { return kind == ".usd" || kind == ".usda" || kind == ".usdc" || kind == ".usdz"; }
bool isCapture(const std::string& kind) {
    return kind == ".ply" || kind == ".splat" || kind == ".spz" || kind == ".sog" || kind == "meta.json";
}

/// Where a stage made for a file that is not one is kept: beside the server's
/// other temporary files, named by the file's path, size and time, so a
/// capture changed on disk is made again and one that is not is made once.
std::filesystem::path madeStagePath(const std::filesystem::path& file, const char* extension) {
    std::error_code error;
    const auto size = std::filesystem::file_size(file, error);
    const auto written = std::filesystem::last_write_time(file, error).time_since_epoch().count();
    const std::string key = std::filesystem::absolute(file).string() + "|" + std::to_string(size) + "|" +
                            std::to_string(static_cast<long long>(written));
    char name[64];
    std::snprintf(name, sizeof name, "%016llx", static_cast<unsigned long long>(std::hash<std::string>{}(key)));
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "athenea-mcp-stages";
    std::filesystem::create_directories(directory, error);
    return directory / (file.stem().string() + "-" + name + extension);
}

/// A USD layer as text, written whole and renamed into place.
Result<void> writeLayer(const std::filesystem::path& path, const std::string& text) {
    const std::filesystem::path partial = path.string() + ".partial";
    {
        std::ofstream file(partial, std::ios::binary | std::ios::trunc);
        file << text;
        if (!file) return Error::make(ErrorCode::IoFailure, "cannot write '{}'", partial.string());
    }
    std::error_code error;
    std::filesystem::rename(partial, path, error);
    if (error) return Error::make(ErrorCode::IoFailure, "cannot write '{}': {}", path.string(), error.message());
    return ok();
}

/// THE STAGE A FILE IS DRAWN AS. A USD stage is itself. Anything else athenea
/// reads is made into one, once, and that stage is what is opened:
///   - a capture (.ply, .splat, .spz, .sog, meta.json): `athenea convert`, run
///     in this process, into a .usdc ParticleField (the GPU decodes it);
///   - a .athc or a .athz: a ParticleField that streams it
///     (AtheneaStreamedAssetAPI), so its levels of detail and its budget are
///     the delegate's (a .athz's pages decoded on the device);
///   - a .vdb: a Volume whose density field is the file's `density` grid,
///     scattering (albedo 0.8, density as the grid says) under the default
///     sky and sun a stage without lights is given;
///   - a .athv (a video of splats): the frame `time` rounds to, from 0,
///     decoded by `athenea video-decode` into a .usdc, one a frame asked for.
/// A .aths is not a stage: it is drawn by `neural-scene render` (renderScene).
Result<std::filesystem::path> resolveStage(Session& session, const std::filesystem::path& file, double time = 0.0) {
    const std::string kind = kindOf(file);
    if (isUsd(kind) || kind == ".aths") return file;
    if (!std::filesystem::exists(file)) {
        return Error::make(ErrorCode::IoFailure, "no file '{}'", file.string());
    }
    const std::string absolute = std::filesystem::absolute(file).generic_string();
    if (isCapture(kind)) {
        const std::filesystem::path made = madeStagePath(file, ".usdc");
        if (std::filesystem::exists(made)) return made;
        if (!session.runCommand) {
            return Error::make(ErrorCode::Unsupported, "'{}': a capture is drawn through `athenea convert`, which "
                               "this server was made without", file.string());
        }
        std::string lines;
        const int code = session.runCommand({"convert", absolute, made.string()}, lines);
        if (code != 0) {
            return Error::make(ErrorCode::IoFailure, "'{}' could not be made into a stage: {}", file.string(), lines);
        }
        return made;
    }
    if (kind == ".athc" || kind == ".athz") {
        const std::filesystem::path made = madeStagePath(file, ".usda");
        if (!std::filesystem::exists(made)) {
            ATHENEA_TRY(writeLayer(made, "#usda 1.0\n(\n    defaultPrim = \"World\"\n)\n\ndef Xform \"World\"\n{\n"
                                         "    def ParticleField3DGaussianSplat \"Cloud\" (\n"
                                         "        prepend apiSchemas = [\"AtheneaStreamedAssetAPI\"]\n    )\n    {\n"
                                         "        asset primvars:athenea:asset = @" + absolute +
                                         "@ ( interpolation = \"constant\" )\n    }\n}\n"));
        }
        return made;
    }
    if (kind == ".athv") {
        const long frame = std::max(0L, std::lround(time));
        const std::filesystem::path made = madeStagePath(file, ("-f" + std::to_string(frame) + ".usdc").c_str());
        if (!std::filesystem::exists(made)) {
            if (!session.runCommand) {
                return Error::make(ErrorCode::Unsupported, "'{}': a video is drawn through `athenea video-decode`, "
                                   "which this server was made without", file.string());
            }
            // The frame and the 23 after it in one decode (a picture is coded
            // against the ones before it): a sequence played forward decodes
            // the video from its start once every 24 frames, not once a frame.
            std::string pattern = made.string();
            pattern.replace(pattern.rfind("-f" + std::to_string(frame) + ".usdc"),
                            3 + std::to_string(frame).size() + 4, "-f{frame}.usdc");
            std::string lines;
            const int code = session.runCommand({"video-decode", absolute, "--frame", std::to_string(frame),
                                                 "--through", std::to_string(frame + 23), "-o", pattern}, lines);
            if (code != 0) {
                return Error::make(ErrorCode::IoFailure, "'{}' frame {}: {}", file.string(), frame, lines);
            }
        }
        // THE VIDEO AS ONE STAGE: a cloud whose variant set `frame` holds a
        // variant a decoded frame, each referencing its .usdc. A frame is then
        // a variant selected on the stage kept open (a resync of one prim),
        // not a stage opened; the stage is written again, and opened again,
        // only when a decode has added frames to it.
        const std::string stem = made.filename().string().substr(0, made.filename().string().rfind("-f"));
        std::vector<std::pair<long, std::filesystem::path>> frames;
        std::error_code listed;
        for (const auto& entry : std::filesystem::directory_iterator(made.parent_path(), listed)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind(stem + "-f", 0) == 0 && entry.path().extension() == ".usdc") {
                frames.emplace_back(std::atol(name.c_str() + stem.size() + 2), entry.path());
            }
        }
        std::sort(frames.begin(), frames.end());
        const std::filesystem::path video = made.parent_path() / (stem + "-video.usda");
        session.videoVariant = "f" + std::to_string(frame);
        session.videoReopen = frames.size() != session.videoFrames || !std::filesystem::exists(video);
        if (session.videoReopen) {
            std::string text = "#usda 1.0\n(\n    defaultPrim = \"World\"\n)\n\ndef Xform \"World\"\n{\n"
                               "    def Xform \"Cloud\" (\n        variants = {\n            string frame = \"" +
                               session.videoVariant + "\"\n        }\n        prepend variantSets = \"frame\"\n    )\n"
                               "    {\n        variantSet \"frame\" = {\n";
            // Each variant a prim of its own name: a frame selected is one
            // prim gone and another come, which the delegate draws anew (the
            // same prim with its reference swapped kept its cloud).
            for (const auto& [index, path] : frames) {
                const std::string name = std::to_string(index);
                text += "            \"f" + name + "\" {\n                def Xform \"F" + name +
                        "\" (\n                    prepend references = @" + path.generic_string() +
                        "@</World>\n                ) {\n                }\n            }\n";
            }
            text += "        }\n    }\n}\n";
            ATHENEA_TRY(writeLayer(video, text));
            session.videoFrames = frames.size();
        }
        return video;
    }
    if (kind == ".vdb") {
        const std::filesystem::path made = madeStagePath(file, ".usda");
        if (!std::filesystem::exists(made)) {
            ATHENEA_TRY(writeLayer(made, "#usda 1.0\n(\n    defaultPrim = \"World\"\n)\n\ndef Xform \"World\"\n{\n"
                                         "    def Volume \"Volume\"\n    {\n"
                                         "        rel field:density = </World/Volume/density>\n"
                                         "        float primvars:athenea:densityScale = 1\n"
                                         "        color3f primvars:athenea:albedo = (0.8, 0.8, 0.8)\n"
                                         "        def OpenVDBAsset \"density\"\n        {\n"
                                         "            asset filePath = @" + absolute + "@\n"
                                         "            token fieldName = \"density\"\n        }\n    }\n}\n"));
        }
        return made;
    }
    return Error::make(ErrorCode::InvalidArgument,
                       "'{}': athenea draws USD stages (.usd/.usda/.usdc), captures (.ply/.splat/.spz/.sog), .athc, .athz, .athv, "
                       ".vdb and neural scenes (.aths)", file.string());
}

/// Opens the stage if a path is given and none is open, or if a different one
/// is asked for. The renderer is what costs: keeping it is the point. A file
/// that is not a stage is drawn through the stage made for it (resolveStage);
/// a .aths opens nothing here.
Result<void> ensureStage(Session& session, const json& args, bool sceneToo = false) {
    std::string path = args.value("stage", std::string{});
    // A video's stage is its frame's: asked again at another time, made again.
    if (path.empty() && kindOf(session.asked) == ".athv") path = session.asked.string();
    if (!path.empty() && (session.asked != std::filesystem::path(path) || kindOf(path) == ".athv")) {
        auto resolved = resolveStage(session, path, args.value("time", 0.0));
        if (!resolved) return std::move(resolved).error();
        if (kindOf(*resolved) == ".aths") {
            session.renderer.reset();
            session.stage = *resolved;
            session.asked = path;
            return ok();
        }
        if (kindOf(path) == ".athv" && session.stage == *resolved && session.open() && !session.videoReopen) {
            // Another frame of the video already open: its variant.
            ATHENEA_TRY(session.renderer->setVariantSelection("/World/Cloud", "frame", session.videoVariant));
            session.asked = path;
            return ok();
        }
        if (session.stage != *resolved || !session.open() || (kindOf(path) == ".athv" && session.videoReopen)) {
            auto opened = usd::StageRenderer::open(*resolved);
            if (!opened) return std::move(opened).error();
            session.renderer = std::move(*opened);
            // Meshes' edges resolved from four samples a pixel, as `athenea
            // stage` draws them (`meshAntialias` asks for another count).
            session.renderer->setMeshAntialias(4);
            if (kindOf(path) == ".athv") {
                ATHENEA_TRY(session.renderer->setVariantSelection("/World/Cloud", "frame", session.videoVariant));
            }
            session.stage = *resolved;
        }
        session.asked = path;
        return ok();
    }
    if (!session.open()) {
        if (kindOf(session.stage) == ".aths") {
            return sceneToo ? ok()
                            : Error(ErrorCode::Unsupported, "a neural scene (.aths) is drawn by 'render' and "
                                                            "worked on by the 'athenea' tool (neural-scene ...)");
        }
        return Error(ErrorCode::InvalidArgument, "no stage is open: call open_stage, or pass 'stage'");
    }
    return ok();
}

/// The settings a frame is drawn with, all optional, all remembered.
void applySettings(Session& session, const json& args) {
    usd::StageRenderer& r = *session.renderer;
    if (args.contains("lightSamples")) r.setLightSamples(args["lightSamples"].get<uint32_t>());
    if (args.contains("chooseLights")) r.setChooseLights(args["chooseLights"].get<bool>());
    if (args.contains("lightChoice")) r.setLightChoice(args["lightChoice"].get<std::string>());
    if (args.contains("splatShadows")) r.setSplatShadows(args["splatShadows"].get<bool>());
    if (args.contains("splatReflections")) r.setSplatReflections(args["splatReflections"].get<bool>());
    if (args.contains("pathSamples")) r.setPathSamples(args["pathSamples"].get<uint32_t>());
    if (args.contains("pathBounces")) r.setPathBounces(args["pathBounces"].get<uint32_t>());
    if (args.contains("pathTotal")) r.setPathTotal(args["pathTotal"].get<uint32_t>());
    if (args.contains("denoise")) r.setDenoise(args["denoise"].get<bool>());
    if (args.contains("meshAntialias")) r.setMeshAntialias(args["meshAntialias"].get<uint32_t>());
    if (args.contains("defaultLights")) {
        (void)r.setDefaultLights(args["defaultLights"].get<bool>());
    }
    if (args.contains("motionBuckets")) r.setMotionBuckets(args["motionBuckets"].get<uint32_t>());
    // The stage's lights dimmed or brightened: the domes, and the rest.
    if (args.contains("skyIntensity") || args.contains("lightScale")) {
        session.skyIntensity = args.value("skyIntensity", session.skyIntensity);
        session.lightScale = args.value("lightScale", session.lightScale);
        (void)r.scaleLights(session.skyIntensity, session.lightScale);
    }
    // What the twins' emissive effects write, times this: the frames again.
    if (args.contains("emissionScale") && args["emissionScale"].get<double>() != session.emissionScale) {
        session.emissionScale = args["emissionScale"].get<double>();
        for (const auto& [id, object] : session.twins.objects) {
            showTwin(session, id);
        }
    }
    // The raster mesh layer's own settings, as `athenea stage` takes them.
    if (args.contains("meshAntialias")) r.setMeshAntialias(args["meshAntialias"].get<uint32_t>());
    if (args.contains("meshLightSamples")) r.setMeshLightSamples(args["meshLightSamples"].get<uint32_t>());
    if (args.contains("screenSpaceReflections")) {
        r.setScreenSpaceReflections(args["screenSpaceReflections"].get<bool>());
    }
    if (args.contains("screenSpaceRefraction")) {
        r.setScreenSpaceRefraction(args["screenSpaceRefraction"].get<bool>());
    }
    if (args.contains("cloudShadows")) r.setCloudShadows(args["cloudShadows"].get<bool>());
    if (args.contains("cloudShadowTexels")) r.setCloudShadowResolution(args["cloudShadowTexels"].get<uint32_t>());
    if (args.contains("cloudShadowTerms")) r.setCloudShadowTerms(args["cloudShadowTerms"].get<uint32_t>());
    if (args.contains("cloudShadowDensity")) {
        r.setCloudShadowDensity(args["cloudShadowDensity"].get<float>());
    }
    // The shutter a cloud's motion blur is integrated over: [open, close] in
    // frames, or one number for 0..that. It beats a stage camera's own, as
    // `--shutter` and the viewer's slider do.
    if (args.contains("shutter")) {
        const json& asked = args["shutter"];
        if (asked.is_array() && asked.size() == 2) {
            r.setShutter(asked[0].get<double>(), asked[1].get<double>());
        } else if (asked.is_number()) {
            r.setShutter(0.0, asked.get<double>());
        }
    }
    // Variant selections, each as USD writes one in a path.
    if (args.contains("variant")) {
        const json& asked = args["variant"];
        if (asked.is_string()) {
            (void)r.setVariantSelection(asked.get<std::string>());
        } else if (asked.is_array()) {
            for (const json& one : asked) {
                if (one.is_string()) {
                    (void)r.setVariantSelection(one.get<std::string>());
                }
            }
        }
    }
    // THE SKY, a compositor's way: one image and one turn for every dome the
    // stage has (a stage with none gets the default dome and sun first), so a
    // relightable cloud is lit by whatever room the artist tries. A dome is
    // set only where it differs, since each set is a session edit Hydra
    // syncs; empty gives back the stage's own image.
    if (args.contains("sky") || args.contains("skyRotation")) {
        if (r.domes().empty() && args.contains("sky") && !args["sky"].get<std::string>().empty()) {
            (void)r.setDefaultLights(true);
        }
        for (const usd::StageDome& dome : r.domes()) {
            if (args.contains("sky")) {
                const std::string sky = args["sky"].get<std::string>();
                if (sky != dome.texture) {
                    (void)r.setDomeTexture(dome.prim, sky);
                }
            }
            if (args.contains("skyRotation")) {
                const float degrees = args["skyRotation"].get<float>();
                if (degrees != dome.rotation) {
                    (void)r.setDomeRotation(dome.prim, degrees);
                }
            }
        }
    }
    if (args.contains("skyVisible")) r.setDomeVisible(args["skyVisible"].get<bool>());
    // A parameter of the gaussians drawn in place of their light, by name or
    // by number (StageRenderer::setSplatView); "light" or 0 puts it back.
    if (args.contains("splatView")) {
        static const char* kViews[] = {"light", "albedo", "roughness", "metallic", "transmission", "ior", "normal",
                                       "opacity", "size", "skyVisibility", "bounce", "openCells", "emission", "field",
                                       "baked", "materialRoughness"};
        const json& asked = args["splatView"];
        uint32_t view = 0;
        if (asked.is_number()) {
            view = asked.get<uint32_t>();
        } else if (asked.is_string()) {
            const std::string name = asked.get<std::string>();
            for (uint32_t k = 0; k < std::size(kViews); ++k) {
                if (name == kViews[k]) view = k;
            }
        }
        r.setSplatView(view < std::size(kViews) ? view : 0u);
    }
    if (args.contains("refine")) r.setRefineLevel(args["refine"].get<uint32_t>());
    if (args.contains("visibility")) {
        (void)r.setMeshVisibility(args["visibility"].get<std::string>());
    }
}

/// The frame as the viewer would show it: the display transform on the device,
/// read back as eight-bit rows and packed into a PNG.
/// The frame as it is shown -- the AOV asked for, through the view transform
/// -- encoded as a PNG, and written to `file` as well where one is given.
Result<std::vector<uint8_t>> preview(usd::StageRenderer& renderer, const std::string& aov, uint32_t width,
                                     uint32_t height, const std::string& view, float exposure,
                                     const std::filesystem::path& file = {}) {
    auto source = renderer.displaySource(aov);
    if (!source) return std::move(source).error();
    auto display = technique::DisplayTransform::create(renderer.library());
    if (!display) return std::move(display).error();
    gpu::TextureDesc desc;
    desc.width = width;
    desc.height = height;
    desc.format = rhi::Format::RGBA8Unorm;
    desc.usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource |
                 rhi::TextureUsage::CopySource;
    desc.label = "mcp.preview";
    auto texture = gpu::Texture::create(renderer.device(), desc);
    if (!texture) return std::move(texture).error();
    technique::DisplaySettings settings;
    settings.view = view == "standard"  ? technique::ViewTransform::Standard
                    : view == "aces"    ? technique::ViewTransform::Aces2
                                        : technique::ViewTransform::AgX;
    settings.display = technique::DisplayEncoding::Srgb;
    settings.exposure = exposure;
    {
        gpu::CommandBatch batch(renderer.device());
        ATHENEA_TRY(display->run(batch, *source, settings, texture->rhi(), width, height));
        ATHENEA_TRY(batch.submit(true));
    }
    auto texels = texture->read(renderer.device(), 0, 0);
    if (!texels) return std::move(texels).error();
    std::span<const uint8_t> bytes(reinterpret_cast<const uint8_t*>(texels->data()), texels->size());
    if (!file.empty()) {
        ATHENEA_TRY(io::writePng(file, width, height, bytes));
    }
    return io::encodePng(width, height, bytes);
}

/// A render or a timing waits for its own frame: a subscription's frames
/// left in flight are put back for it, and left in flight again after.
struct InFlightPause {
    usd::StageRenderer& renderer;
    bool                was;
    explicit InFlightPause(usd::StageRenderer& r) : renderer(r), was(r.frameInFlight()) {
        if (was) renderer.setFrameInFlight(false);
    }
    ~InFlightPause() {
        if (was) renderer.setFrameInFlight(true);
    }
    InFlightPause(const InFlightPause&) = delete;
    InFlightPause& operator=(const InFlightPause&) = delete;
};

json imageAnswer(std::string text, const std::vector<uint8_t>& png) {
    static constexpr char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    encoded.reserve((png.size() + 2) / 3 * 4);
    for (size_t at = 0; at < png.size(); at += 3) {
        const uint32_t a = png[at];
        const uint32_t b = at + 1 < png.size() ? png[at + 1] : 0;
        const uint32_t c = at + 2 < png.size() ? png[at + 2] : 0;
        const uint32_t word = (a << 16) | (b << 8) | c;
        encoded += kBase64[(word >> 18) & 63];
        encoded += kBase64[(word >> 12) & 63];
        encoded += at + 1 < png.size() ? kBase64[(word >> 6) & 63] : '=';
        encoded += at + 2 < png.size() ? kBase64[word & 63] : '=';
    }
    return json{{"content", json::array({json{{"type", "text"}, {"text", std::move(text)}},
                                         json{{"type", "image"}, {"data", std::move(encoded)},
                                              {"mimeType", "image/png"}}})}};
}

// ---- the tools ---------------------------------------------------------------

json openStage(Session& session, const json& args) {
    const std::string path = args.value("stage", std::string{});
    if (path.empty()) {
        return textAnswer("open_stage wants 'stage': a .usd, .usda or .usdc path.", true);
    }
    auto resolved = resolveStage(session, path);
    if (!resolved) return textAnswer(errorText(resolved.error()), true);
    if (kindOf(*resolved) == ".aths") {
        session.renderer.reset();
        session.stage = *resolved;
        session.asked = path;
        std::string lines;
        if (session.runCommand) (void)session.runCommand({"neural-scene", "info", resolved->string()}, lines);
        return textAnswer("Opened the neural scene " + path + "\n" + lines);
    }
    auto opened = usd::StageRenderer::open(*resolved);
    if (!opened) return textAnswer(errorText(opened.error()), true);
    session.renderer = std::move(*opened);
    session.renderer->setMeshAntialias(4);
    session.stage = *resolved;
    session.asked = path;
    std::ostringstream out;
    out << "Opened " << path << (*resolved != std::filesystem::path(path) ? " as " + resolved->string() : std::string())
        << "\n";
    const std::pair<double, double> range = session.renderer->animationRange();
    out << "up axis: " << session.renderer->upAxis() << ", time codes to " << session.renderer->endTimeCode()
        << ", animated over " << range.first << ".." << range.second << "\n";
    for (const usd::StageVariantSet& set : session.renderer->variantSets()) {
        out << "variant set " << set.prim << "{" << set.name << "} = " << set.selected << ", one of "
            << set.variants.size() << ": ";
        for (size_t k = 0; k < set.variants.size() && k < 8; ++k) {
            out << (k == 0 ? "" : ", ") << set.variants[k];
        }
        out << (set.variants.size() > 8 ? ", ... (the variants tool lists them)\n" : "\n");
    }
    const std::vector<std::string> cameras = session.renderer->cameras();
    out << "cameras: " << (cameras.empty() ? std::string("none (render frames one of its own)") : std::string());
    for (const std::string& camera : cameras) {
        out << "\n  " << camera;
    }
    // What a host fills its own fields with: the sky the stage carries (so a
    // field left for "the stage's own" shows which), and its cameras.
    json domes = json::array();
    for (const usd::StageDome& dome : session.renderer->domes()) {
        out << "\ndome " << dome.prim << " (" << dome.rotation << " degrees)"
            << (dome.texture.empty() ? std::string(": a colour") : ": " + dome.texture);
        domes.push_back({{"prim", dome.prim}, {"texture", dome.texture}, {"rotation", dome.rotation}});
    }
    json answer = textAnswer(out.str());
    answer["structuredContent"] = {{"domes", domes}, {"cameras", cameras},
                                   {"range", {range.first, range.second}}};
    return answer;
}

/// A stage camera frame by frame, for a host to key a Camera of its own with:
/// where it stands (camera to world, row by row) and its lens.
json stageCameraTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    const usd::StageRenderer& r = *session.renderer;
    std::string camera = args.value("camera", std::string{});
    if (camera.empty()) {
        const std::vector<std::string> all = r.cameras();
        if (all.empty()) return textAnswer("the stage has no camera", true);
        camera = all.front();
    }
    const double from = args.value("from", 0.0);
    const double to = std::max(from, args.value("to", from));
    const double step = std::max(args.value("step", 1.0), 1e-3);
    json frames = json::array();
    std::ostringstream out;
    for (double t = from; t <= to + 1e-9 && frames.size() < 100000; t += step) {
        auto view = r.stageCamera(camera, t);
        if (!view) return textAnswer(errorText(view.error()), true);
        json xform = json::array();
        for (int k = 0; k < 16; ++k) xform.push_back(view->cameraToWorld.at(k / 4, k % 4));
        const render::Lens& lens = view->lens;
        frames.push_back({{"time", t}, {"xform", xform}, {"focal", lens.focal}, {"haperture", lens.haperture},
                          {"vaperture", lens.vaperture}, {"near", lens.nearZ}, {"far", lens.farZ},
                          {"fStop", lens.fStop}, {"focus", lens.focusDistance}});
    }
    out << camera << ": " << frames.size() << " frames from " << from << " to " << to;
    json answer = textAnswer(out.str());
    answer["structuredContent"] = {{"camera", camera}, {"frames", frames}};
    return answer;
}

json stageTree(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    const std::string path = args.value("path", std::string("/"));
    std::ostringstream out;
    out << path << "\n";
    for (const usd::StagePrim& child : session.renderer->children(path)) {
        out << "  " << child.name << "  " << child.type << (child.hasChildren ? "  [+]" : "")
            << (child.instance ? "  (instance)" : "") << "\n";
    }
    return textAnswer(out.str());
}

/// Every variant set the stage carries, and a selection made on one of them.
///
/// Variant sets are USD's own "pick one of these": what they mean is the
/// asset's business -- an animation, a level of detail, a shirt -- so this
/// lists them and selects one without an opinion about any of it. The
/// selection goes in the session layer, so the file is not touched.
json variantsTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    usd::StageRenderer& r = *session.renderer;
    std::ostringstream out;
    if (args.contains("select")) {
        const std::string selection = args["select"].get<std::string>();
        if (auto set = r.setVariantSelection(selection); !set) {
            return textAnswer(errorText(set.error()), true);
        }
        const std::pair<double, double> range = r.animationRange();
        out << "selected " << selection << ", the stage is now animated over " << range.first << ".." << range.second
            << "\n";
    }
    const std::vector<usd::StageVariantSet> sets = r.variantSets();
    if (sets.empty()) {
        out << "no variant sets on this stage\n";
        return textAnswer(out.str());
    }
    const bool full = args.value("all", false);
    for (const usd::StageVariantSet& set : sets) {
        out << set.prim << "{" << set.name << "} = " << set.selected << "  (" << set.variants.size() << ")\n";
        for (size_t k = 0; k < set.variants.size() && (full || k < 12); ++k) {
            out << "  " << (set.variants[k] == set.selected ? "* " : "  ") << set.variants[k] << "\n";
        }
        if (!full && set.variants.size() > 12) {
            out << "  ... " << set.variants.size() - 12 << " more; pass all=true\n";
        }
    }
    out << "select one with select: \"" << sets[0].prim << "{" << sets[0].name << "=<variant>}\"\n";
    return textAnswer(out.str());
}

json deviceInfo(Session& session, const json& args) {
    (void)args;
    std::ostringstream out;
    if (!session.open()) {
        out << "no stage open, so no device yet: open_stage first, or ask about a stage.\n";
        return textAnswer(out.str());
    }
    const gpu::Caps& caps = session.renderer->device().caps();
    out << "backend        " << caps.apiName << " on " << caps.adapterName << "\n";
    out << "rasterisation  " << (caps.rasterization ? "yes" : "no") << "\n";
    out << "ray queries    " << (caps.rayQuery ? "yes (inline)" : "no") << "\n";
    out << "ray pipelines  " << (caps.rayTracing ? "yes" : "no") << "\n";
    out << "structures     " << (caps.accelerationStructure ? "yes" : "no") << "\n";
    if (caps.optixVersion != 0) {
        out << "optix          " << caps.optixVersion << "\n";
    }
    out << "half           " << (caps.half ? "yes" : "no") << "\n";
    out << "converting stores " << (caps.convertingStores ? "yes" : "no") << "\n";
    out << "denoiser       " << (technique::denoiserBuilt() ? "OIDN" : "none") << "\n";
    out << "ocio           " << (technique::ocioBuilt() ? "yes" : "no") << "\n";
    return textAnswer(out.str());
}

/// A NEURAL SCENE'S FRAME (.aths): `athenea neural-scene render`, run in this
/// process, through the caller's camera (`xform` and the lens, as a
/// compositor holds one; `eye`/`target`/`up`; or one of the scene's own by
/// `camera`), into an EXR read back as a `raw` frame or kept as `output`.
/// What a scene is drawn as rides on its own keys: `groups` ("NAME=LEVEL"
/// each), `glass`, `lod`, `budget`, `at`, `snapshot`, `frame`. The scene is
/// read from its directory each call: its pieces are what a view reads, and a
/// view loads only the pieces it meets.
json renderScene(Session& session, const json& args) {
    if (!session.runCommand) {
        return textAnswer("a neural scene is drawn by `athenea neural-scene render`, which this server was made "
                          "without", true);
    }
    const uint32_t width = args.value("width", 640u);
    const uint32_t height = args.value("height", 360u);
    std::vector<std::string> command{"neural-scene", "render", session.stage.string(),
                                     "--size", std::to_string(width) + "x" + std::to_string(height)};
    const auto number = [](double value) {
        char text[48];
        std::snprintf(text, sizeof text, "%.9g", value);
        return std::string(text);
    };
    if (args.contains("xform")) {
        // The camera looks down its -z with +y up (the engine's matrices:
        // column vectors, translation in the last column, row by row here).
        const std::vector<double> m = args["xform"].get<std::vector<double>>();
        if (m.size() != 16) {
            return textAnswer("'xform' wants sixteen numbers, the camera to world matrix row by row.", true);
        }
        const double eye[3] = {m[3], m[7], m[11]};
        const double ahead[3] = {-m[2], -m[6], -m[10]};
        const double up[3] = {m[1], m[5], m[9]};
        command.insert(command.end(), {"--eye", number(eye[0]), number(eye[1]), number(eye[2]),
                                       "--target", number(eye[0] + ahead[0]), number(eye[1] + ahead[1]),
                                       number(eye[2] + ahead[2]), "--up", number(up[0]), number(up[1]), number(up[2])});
        // The scene's views are over a 24.576 mm aperture: the same field of
        // view from the caller's lens.
        const double focal = args.value("focal", 50.0) * 24.576 / args.value("haperture", 24.576);
        command.insert(command.end(), {"--focal", number(focal)});
    } else if (args.contains("eye") && args.contains("target")) {
        const std::vector<double> eye = args["eye"].get<std::vector<double>>();
        const std::vector<double> at = args["target"].get<std::vector<double>>();
        if (eye.size() != 3 || at.size() != 3) return textAnswer("'eye' and 'target' want three numbers each.", true);
        command.insert(command.end(), {"--eye", number(eye[0]), number(eye[1]), number(eye[2]),
                                       "--target", number(at[0]), number(at[1]), number(at[2])});
        if (args.contains("up")) {
            const std::vector<double> up = args["up"].get<std::vector<double>>();
            if (up.size() == 3) command.insert(command.end(), {"--up", number(up[0]), number(up[1]), number(up[2])});
        }
        command.insert(command.end(), {"--focal", number(args.value("focal", 35.0))});
    } else if (args.contains("camera") && !args["camera"].get<std::string>().empty()) {
        command.insert(command.end(), {"--camera", args["camera"].get<std::string>()});
    }
    if (args.contains("groups")) {
        for (const json& group : args["groups"]) {
            command.insert(command.end(), {"--group", group.get<std::string>()});
        }
    }
    if (args.value("glass", false)) command.push_back("--glass");
    if (args.contains("lod")) command.insert(command.end(), {"--lod", number(args["lod"].get<double>())});
    if (args.contains("budget")) command.insert(command.end(), {"--budget", std::to_string(args["budget"].get<uint64_t>())});
    if (args.contains("at")) command.insert(command.end(), {"--at", number(args["at"].get<double>())});
    if (args.contains("snapshot")) {
        command.insert(command.end(), {"--snapshot", std::to_string(args["snapshot"].get<uint32_t>())});
    }
    const std::string raw = args.value("raw", std::string{});
    std::string exr = args.value("output", std::string{});
    if (exr.empty() || kindOf(exr) == ".png") {
        exr = (std::filesystem::temp_directory_path() /
               ("athenea-mcp-scene-" + std::to_string(platform::processId()) + ".exr")).string();
    }
    command.insert(command.end(), {"-o", exr});
    const auto start = std::chrono::steady_clock::now();
    std::string lines;
    if (const int code = session.runCommand(command, lines); code != 0) {
        return textAnswer("neural-scene render failed (" + std::to_string(code) + "): " + lines, true);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::ostringstream out;
    out << "Rendered " << session.stage.filename().string() << " at " << width << "x" << height
        << ", neural scene in " << std::fixed << ms << " ms\n" << lines;
    if (!raw.empty()) {
        // The frame for a compositor, as a stage's: colour, then depth, then P
        // and the Cryptomatte's layers asked for (the scene has neither: P is
        // left to the caller's own camera, the mattes are `--matte`'s).
        auto read = io::readExrChannels(exr);
        if (!read) return textAnswer(errorText(read.error()), true);
        if (read->width != width || read->height != height) {
            return textAnswer("the scene's frame is " + std::to_string(read->width) + "x" +
                              std::to_string(read->height) + ", not the size asked for", true);
        }
        const size_t pixels = size_t{width} * height;
        const auto channel = [&](const char* name) -> const std::vector<uint32_t>* {
            for (const io::ExrChannelData& data : read->channels) {
                if (data.name == name && data.words.size() == pixels) return &data.words;
            }
            return nullptr;
        };
        std::vector<float> rgba(pixels * 4, 0.0F);
        std::vector<float> depth(pixels, 0.0F);
        const char* names[4] = {"R", "G", "B", "A"};
        for (int c = 0; c < 4; ++c) {
            if (const auto* words = channel(names[c])) {
                for (size_t i = 0; i < pixels; ++i) std::memcpy(&rgba[i * 4 + c], &(*words)[i], 4);
            }
        }
        if (const auto* words = channel("Z")) {
            std::memcpy(depth.data(), words->data(), pixels * 4);
        }
        std::ofstream file(raw, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(rgba.data()), static_cast<std::streamsize>(rgba.size() * 4));
        file.write(reinterpret_cast<const char*>(depth.data()), static_cast<std::streamsize>(depth.size() * 4));
        if (args.contains("layers")) {
            const std::vector<float> empty(pixels * 4, 0.0F);
            for (size_t k = 0; k < args["layers"].size(); ++k) {
                file.write(reinterpret_cast<const char*>(empty.data()), static_cast<std::streamsize>(empty.size() * 4));
            }
        }
        if (!file) return textAnswer("could not write the frame to " + raw, true);
        out << "raw " << raw;
    }
    return textAnswer(out.str());
}

/// `athenea <command> ...` in this process: the commands a host runs without
/// a program of its own (neural-scene, aofx, convert, flatten, mesh2splat,
/// vdb2splat, compare). Answers what the command printed and its exit code.
json commandTool(Session& session, const json& args) {
    if (!session.runCommand) return textAnswer("this server was made without the athenea commands", true);
    if (!args.contains("args") || !args["args"].is_array() || args["args"].empty()) {
        return textAnswer("'args' wants the command and its arguments, as `athenea` takes them", true);
    }
    std::vector<std::string> command;
    for (const json& one : args["args"]) command.push_back(one.is_string() ? one.get<std::string>() : one.dump());
    std::string lines;
    const auto start = std::chrono::steady_clock::now();
    const int code = session.runCommand(command, lines);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::ostringstream out;
    out << "athenea " << command.front() << ": exit " << code << " in " << std::fixed << seconds << " s\n" << lines;
    return textAnswer(out.str(), code != 0);
}

json renderTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args, true); !ready) return textAnswer(errorText(ready.error()), true);
    // The twins' clock on first, in the same call: a player's frame is one request.
    if (args.contains("twinFrames") || args.contains("twinSeconds")) {
        json step = json::object();
        if (args.contains("twinFrames")) step["frames"] = args["twinFrames"];
        if (args.contains("twinSeconds")) step["seconds"] = args["twinSeconds"];
        const json stepped = twinStep(session, step);
        if (stepped.value("isError", false)) return stepped;
    }
    if (!session.open()) return renderScene(session, args);
    applySettings(session, args);
    usd::StageRenderer& renderer = *session.renderer;
    const InFlightPause waitsForItsFrame(renderer);
    const uint32_t width = args.value("width", 640u);
    const uint32_t height = args.value("height", 360u);
    const double time = args.value("time", 0.0);
    const std::string technique = args.value("technique", std::string("raster"));
    const std::string camera = args.value("camera", std::string{});
    std::vector<std::string> outputs =
        args.contains("aovs") ? args["aovs"].get<std::vector<std::string>>() : std::vector<std::string>{};
    // The layers a `raw` frame carries after its colour and depth: P, made
    // from the depth, and the Cryptomatte's layers, which are outputs the
    // frame must keep.
    const std::vector<std::string> layers =
        args.contains("layers") ? args["layers"].get<std::vector<std::string>>() : std::vector<std::string>{};
    for (const std::string& layer : layers) {
        if (layer != "P" && !(layer.size() == 14 && layer.rfind("CryptoObject0", 0) == 0 && layer[13] >= '0' &&
                              layer[13] <= '2')) {
            return textAnswer("layer '" + layer + "': P or CryptoObject00..02.", true);
        }
        if (layer != "P" && std::find(outputs.begin(), outputs.end(), layer) == outputs.end()) {
            outputs.push_back(layer);
        }
    }
    if (!outputs.empty()) {
        renderer.requestOutputs(outputs);
    } else if (args.contains("raw")) {
        // A compositor's frame: no ids, which no edge can be resolved into
        // (a frame that keeps them is drawn at one sample a pixel).
        renderer.requestOutputs({});
    } else {
        renderer.requestOutputs({"primId", "instanceId"});
    }
    const auto start = std::chrono::steady_clock::now();
    Result<usd::StageImage> image = Error(ErrorCode::InternalError, "not rendered");
    std::optional<render::Camera> drawnFrom;   // the camera P is made with, where it is the tool's own
    // A camera of the caller's own beats anything on the stage: it is how you
    // look at something in particular rather than at everything at once.
    if (args.contains("xform")) {
        // A compositor's camera as it holds one: where it stands and how it
        // turns, one matrix (camera to world, row by row, looking down -z
        // with +y up, as USD's and Nuke's do), and the lens in millimetres.
        const std::vector<double> m = args["xform"].get<std::vector<double>>();
        if (m.size() != 16) {
            return textAnswer("'xform' wants sixteen numbers, the camera to world matrix row by row.", true);
        }
        render::Camera own;
        std::copy(m.begin(), m.end(), own.cameraToWorld.m.begin());
        own.lens.focal = args.value("focal", 50.0);
        own.lens.haperture = args.value("haperture", own.lens.haperture);
        own.lens.vaperture = args.value("vaperture", own.lens.haperture * height / std::max(width, 1u));
        own.lens.nearZ = args.value("near", own.lens.nearZ);
        own.lens.farZ = args.value("far", own.lens.farZ);
        image = renderer.render(own, time, width, height, technique);
        drawnFrom = own;
    } else if (args.contains("eye") && args.contains("target")) {
        const std::vector<double> eye = args["eye"].get<std::vector<double>>();
        const std::vector<double> at = args["target"].get<std::vector<double>>();
        if (eye.size() != 3 || at.size() != 3) {
            return textAnswer("'eye' and 'target' want three numbers each.", true);
        }
        const std::vector<double> up =
            args.contains("up") ? args["up"].get<std::vector<double>>() : std::vector<double>{0.0, 1.0, 0.0};
        render::Camera own = render::Camera::lookingAt({eye[0], eye[1], eye[2]}, {at[0], at[1], at[2]},
                                                       {up[0], up[1], up[2]});
        own.lens.focal = args.value("focal", 35.0);
        // A diaphragm, where one is asked for: the raster spreads each splat's
        // covariance by its circle of confusion, the path tracer samples the
        // disk, and both focus at `focus`.
        own.lens.fStop = args.value("fStop", 0.0);
        own.lens.focusDistance = args.value("focus", 0.0);
        image = renderer.render(own, time, width, height, technique);
        drawnFrom = own;
    } else if (camera.empty() && renderer.cameras().empty()) {
        auto framed = renderer.framingCamera(time, args.value("focal", 35.0), technique);
        if (!framed) return textAnswer(errorText(framed.error()), true);
        image = renderer.render(*framed, time, width, height, technique);
        drawnFrom = *framed;
    } else {
        image = renderer.render(camera, time, width, height, technique);
    }
    if (!image) return textAnswer(errorText(image.error()), true);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    session.lastWidth = width;
    session.lastHeight = height;
    session.lastTime = time;
    session.lastCamera = camera;

    std::ostringstream out;
    out << "Rendered " << session.stage.filename().string() << " at " << width << "x" << height << ", " << technique
        << ", time " << time << " in " << std::fixed << ms << " ms";
    // THE FRAME FOR A PROGRAM THAT COMPOSITES IT (the OpenFX plugin): its
    // own numbers, no picture of them. `raw` names a file the caller reads
    // back -- the colour, four floats a pixel, then the depth, one a pixel,
    // both bottom row first, linear and premultiplied, as an OpenFX image
    // lies -- and the answer is text alone, since a PNG of the frame is time
    // the caller would wait for and throw away. After them come the `layers`
    // asked for, four floats a pixel each in the order asked: P (where each
    // pixel lies in the world, alpha 1 where something drew) and the
    // Cryptomatte's layers as a Hydra buffer holds them, (id, coverage, id,
    // coverage). A frame with a matte answers its manifest on a line of its
    // own, the names and ids an EXR's metadata would carry.
    if (args.contains("raw")) {
        const std::string raw = args["raw"].get<std::string>();
        std::ofstream file(raw, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(image->rgba.data()),
                   static_cast<std::streamsize>(image->rgba.size() * sizeof(float)));
        file.write(reinterpret_cast<const char*>(image->depth.data()),
                   static_cast<std::streamsize>(image->depth.size() * sizeof(float)));
        const size_t layerBytes = size_t{width} * height * 4 * sizeof(float);
        bool matte = false;
        for (const std::string& layer : layers) {
            if (layer == "P") {
                if (!drawnFrom) {
                    return textAnswer("layer P needs the tool's own camera ('xform', 'eye'): a stage camera's "
                                      "projection is the delegate's.", true);
                }
                auto position = renderer.worldPosition(*drawnFrom);
                if (!position) return textAnswer(errorText(position.error()), true);
                file.write(reinterpret_cast<const char*>(position->data()), static_cast<std::streamsize>(layerBytes));
                continue;
            }
            auto bytes = renderer.mappedOutput(layer);
            if (!bytes) return textAnswer(errorText(bytes.error()), true);
            if (bytes->size() != layerBytes) {
                return textAnswer("layer " + layer + " is not four floats a pixel", true);
            }
            file.write(reinterpret_cast<const char*>(bytes->data()), static_cast<std::streamsize>(layerBytes));
            matte = true;
        }
        if (!file) {
            return textAnswer("could not write the frame to " + raw, true);
        }
        out << "\nraw " << raw;
        if (matte) {
            json manifest = json::object();
            for (const auto& [name, id] : renderer.cryptoManifest()) {
                manifest[name] = core::hex8(id);
            }
            out << "\nmanifest " << manifest.dump();
        }
        return textAnswer(out.str());
    }
    const std::string aov = args.value("aov", std::string("color"));
    const std::string file = args.value("output", std::string{});
    const bool wantsPng = file.size() > 4 && file.compare(file.size() - 4, 4, ".png") == 0;
    auto png = preview(renderer, aov, width, height, args.value("view", std::string("agx")),
                       static_cast<float>(args.value("exposure", 0.0)), wantsPng ? file : std::string{});
    // WHAT `output` WRITES, and why a PNG is not the same file as an EXR.
    //
    // An EXR is the frame's own numbers, linear and whatever the beauty holds.
    // A PNG is the frame **as it is shown**: the AOV that was asked for, put
    // through the view transform -- which is the only way to keep a
    // Cryptomatte's colours, a normal's or a depth's, since none of them is a
    // colour and the beauty's numbers are not theirs. A caller shooting a
    // sequence of an AOV asks for `.png`; one keeping the light asks for
    // `.exr`.
    if (!file.empty()) {
        if (wantsPng) {
            out << (png ? "\nwrote " + file : "\nPNG not written: " + errorText(png.error()));
        } else if (auto written = io::writeExr(file, width, height, image->rgba, image->depth, false);
                   !written) {
            out << "\nEXR not written: " << errorText(written.error());
        } else {
            out << "\nwrote " << file;
        }
    }
    if (!png) {
        out << "\nno preview: " << errorText(png.error());
        return textAnswer(out.str());
    }
    return imageAnswer(out.str(), *png);
}

json pickTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    if (session.lastWidth == 0) {
        return textAnswer("nothing has been rendered yet: render first, then pick a pixel of that frame.", true);
    }
    const uint32_t x = args.value("x", 0u);
    const uint32_t y = args.value("y", 0u);
    auto picked = session.renderer->pick(x, y);
    if (!picked) return textAnswer(errorText(picked.error()), true);
    if (!picked->has_value()) {
        return textAnswer("nothing at (" + std::to_string(x) + ", " + std::to_string(y) + ")");
    }
    std::ostringstream out;
    out << "prim " << (*picked)->prim << "\nrprim " << (*picked)->rprim;
    if ((*picked)->instance >= 0) {
        out << "\ninstance " << (*picked)->instance;
    }
    return textAnswer(out.str());
}

json boundsTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    auto bounds = session.renderer->bounds();
    if (!bounds) return textAnswer(errorText(bounds.error()), true);
    if (!bounds->has_value()) {
        return textAnswer("nothing drawn yet, so nothing has bounds: render first.");
    }
    const scene::Bounds& b = **bounds;
    std::ostringstream out;
    out << "min " << b.min[0] << ", " << b.min[1] << ", " << b.min[2] << "\n";
    out << "max " << b.max[0] << ", " << b.max[1] << ", " << b.max[2];
    return textAnswer(out.str());
}

json productsTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    const std::string prim = args.value("settings", std::string{});
    if (prim.empty()) {
        return textAnswer("render_products wants 'settings': a UsdRenderSettings prim path.", true);
    }
    auto written = session.renderer->renderProducts(prim, args.value("time", 0.0),
                                                    args.value("directory", std::string{}));
    if (!written) return textAnswer(errorText(written.error()), true);
    std::ostringstream out;
    out << "wrote " << written->size() << " file(s)";
    for (const std::filesystem::path& file : *written) {
        out << "\n  " << file.string();
    }
    return textAnswer(out.str());
}

json convertTool(Session& session, const json& args) {
    const std::string input = args.value("input", std::string{});
    const std::string output = args.value("output", std::string{});
    if (input.empty() || output.empty()) {
        return textAnswer("convert wants 'input' (a .ply, .splat, .spz or .sog) and 'output' (a .usda or .usdc).",
                          true);
    }
    // A capture becomes a stage on the device this session already opened,
    // which is also why the answer can say how many splats survived the read.
    if (!session.open()) {
        return textAnswer("convert needs a device, which the server opens with a stage: open_stage first (any "
                          "stage will do).", true);
    }
    auto raw = io::readSplats(input);
    if (!raw) return textAnswer(errorText(raw.error()), true);
    usd::ExportOptions options;
    options.maxDegree = args.value("degree", 3u);
    options.addCamera = args.value("camera", true);
    options.rotateXDegrees = args.value("rotateX", 0.0);
    if (auto written = usd::writeParticleFieldStage(session.renderer->library(), *raw, output, options); !written) {
        return textAnswer(errorText(written.error()), true);
    }
    std::ostringstream out;
    out << "wrote " << output << "\n" << raw->count << " splats from " << input;
    return textAnswer(out.str());
}

/// What a frame costs, measured the way the CLI measures it: the median of
/// several, since the first pays for every kernel the frame needs.
json timingsTool(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    applySettings(session, args);
    usd::StageRenderer& renderer = *session.renderer;
    const InFlightPause waitsForItsFrame(renderer);
    const uint32_t width = args.value("width", 640u);
    const uint32_t height = args.value("height", 360u);
    const uint32_t frames = std::max(args.value("frames", 5u), 1u);
    const std::string technique = args.value("technique", std::string("raster"));
    const std::string camera = args.value("camera", std::string{});
    // The same camera rules a render follows, so a timing is of the frame a
    // caller would get: a stage without a camera is framed by one of ours.
    std::optional<render::Camera> framing;
    if (camera.empty() && renderer.cameras().empty()) {
        auto framed = renderer.framingCamera(args.value("time", 0.0), args.value("focal", 35.0), technique);
        if (!framed) return textAnswer(errorText(framed.error()), true);
        framing = *framed;
    }
    std::vector<double> ms;
    for (uint32_t k = 0; k < frames; ++k) {
        const auto start = std::chrono::steady_clock::now();
        auto image = framing.has_value()
                         ? renderer.render(*framing, args.value("time", 0.0), width, height, technique)
                         : renderer.render(camera, args.value("time", 0.0), width, height, technique);
        if (!image) return textAnswer(errorText(image.error()), true);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::ostringstream out;
    out << frames << " frames at " << width << "x" << height << ", " << technique << "\n";
    out << "median " << ms[ms.size() / 2] << " ms, first " << ms.front() << ", last " << ms.back()
        << " (sorted; the first frame pays for the kernels the frame needs)";
    return textAnswer(out.str());
}

/// What the session holds, so a caller need not remember what it set.
json settingsTool(Session& session, const json& args) {
    if (session.open()) {
        applySettings(session, args);
    }
    std::ostringstream out;
    if (!session.open()) {
        out << "no stage open\n";
        return textAnswer(out.str());
    }
    out << "stage          " << session.stage.string() << "\n";
    out << "last frame     " << session.lastWidth << "x" << session.lastHeight << " at time " << session.lastTime
        << "\n";
    const std::pair<double, double> range = session.renderer->animationRange();
    out << "animated over  " << range.first << ".." << range.second << "\n";
    for (const usd::StageVariantSet& set : session.renderer->variantSets()) {
        out << "variant set    " << set.prim << "{" << set.name << "} = " << set.selected << " of "
            << set.variants.size() << "\n";
    }
    out << "cloud shadows  a map a light, read with no ray: cloudShadows, cloudShadowTexels, cloudShadowTerms, "
           "cloudShadowDensity\n";
    out << "lens           fStop and focus on a camera of your own: depth of field in both techniques\n";
    out << "AOVs a render can show: color, depth, primId, instanceId, elementId, Neye, normal, albedo, "
           "shadingNormal, primvars:<name>, lightGroup:<name>\n";
    out << "view transforms for the image: agx, aces, standard";
    return textAnswer(out.str());
}

}   // namespace

// --- live streams from another process ----------------------------------------
//
// A producer -- a Python script, a host application -- asks for a ring of
// shared memory, writes SPZ pages into it, and commits an epoch by naming
// where each page lies. The pages are copied out of the ring onto the stream's
// queue before the answer, so the producer may write over them as soon as it
// has it. This thread only enqueues; the stage's render thread decodes.

namespace {

/// An unsigned integer argument within [least, most], or nothing.
std::optional<uint64_t> unsignedArg(const json& value, uint64_t least, uint64_t most) {
    if (!value.is_number_unsigned() && !(value.is_number_integer() && value.get<int64_t>() >= 0)) {
        return std::nullopt;
    }
    const uint64_t v = value.get<uint64_t>();
    if (v < least || v > most) {
        return std::nullopt;
    }
    return v;
}

/// The session's handle server, made on first use. Frame thread (the session's tools).
Result<platform::HandleServer*> sessionHandles(Session& session) {
    if (!session.handles) {
        auto made = platform::HandleServer::create("athenea.bridge");
        if (!made) return std::move(made).error();
        session.handles = std::move(*made);
    }
    return session.handles.get();
}

/// A finite number, or nothing.
std::optional<double> numberArg(const json& args, const char* name) {
    if (!args.contains(name) || !args[name].is_number()) return std::nullopt;
    const double v = args[name].get<double>();
    return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
}

/// `count` finite numbers, or nothing.
std::optional<std::vector<double>> numbersArg(const json& args, const char* name, size_t count) {
    if (!args.contains(name) || !args[name].is_array() || args[name].size() != count) return std::nullopt;
    std::vector<double> out;
    for (const json& v : args[name]) {
        if (!v.is_number()) return std::nullopt;
        const double d = v.get<double>();
        if (!std::isfinite(d)) return std::nullopt;
        out.push_back(d);
    }
    return out;
}

}   // namespace

json streamOpen(Session& session, const json& args) {
    if (!args.contains("name") || !args["name"].is_string() || args["name"].get<std::string>().empty()) {
        return textAnswer("stream_open wants 'name': the stream an AtheneaLiveSourceAPI prim names.", true);
    }
    const std::string name = args["name"].get<std::string>();
    if (session.streams.count(name) != 0) {
        return textAnswer("stream '" + name + "' is open already; stream_close it first.", true);
    }
    uint64_t bytes = uint64_t{64} << 20;
    if (args.contains("ringBytes")) {
        const auto given = unsignedArg(args["ringBytes"], 1, uint64_t{1} << 34);
        if (!given) return textAnswer("stream_open: 'ringBytes' is a size in bytes, 1 to 16 GiB.", true);
        bytes = *given;
    }
    uint32_t chunks = 64;
    if (args.contains("chunks")) {
        const auto given = unsignedArg(args["chunks"], 1, uint64_t{1} << 20);
        if (!given) return textAnswer("stream_open: 'chunks' is a count from 1.", true);
        chunks = static_cast<uint32_t>(*given);
    }
    std::string sync;
    if (args.contains("sync")) {
        sync = args["sync"].is_string() ? args["sync"].get<std::string>() : "?";
        if (sync != "latest" && sync != "clock") {
            return textAnswer("stream_open: 'sync' is latest or clock.", true);
        }
    }
    // ONE PRODUCER A STREAM: a second session (or a second server in this
    // process) that opens a stream another has open is refused.
    auto queue = lod::PageQueue::named(name);
    const uint64_t owner = reinterpret_cast<uintptr_t>(&session);
    if (!queue->claim(owner)) {
        return textAnswer("stream '" + name + "' is open in another session; it has one producer at a time.", true);
    }
    std::shared_ptr<void> claim(nullptr, [queue, owner](void*) { queue->release(owner); });
    // The ring's name: the stream's hash, this process and a random word, so
    // no two processes' rings meet -- and a crashed one's (Linux lists them)
    // is removed.
    const uint32_t hash = core::murmurHash3x86_32(name);
    char prefix[24];
    std::snprintf(prefix, sizeof prefix, "al-%08x-", hash);
    (void)platform::removeStaleSharedMemory(prefix);
    static std::mt19937 random{std::random_device{}()};
    char ring[32];
    std::snprintf(ring, sizeof ring, "%s%x-%08x", prefix, platform::processId(), static_cast<uint32_t>(random()));
    auto memory = platform::SharedMemory::create(ring, static_cast<size_t>(bytes));
    if (!memory) return textAnswer(errorText(memory.error()), true);
    LiveStream stream;
    stream.ring = std::move(*memory);
    stream.queue = queue;
    stream.chunks = chunks;
    stream.claim = std::move(claim);
    json answer{{"ring", ring}, {"bytes", bytes}};
    // RECORDS THE PRODUCER'S DEVICE WRITES (bridge::ClientPages): memory both
    // devices see, and a fence the producer raises when it has written.
    if (args.contains("devicePages")) {
        const json& asked = args["devicePages"];
        const auto records = asked.is_object() && asked.contains("records")
                                 ? unsignedArg(asked["records"], 1, uint64_t{1} << 26)
                                 : std::nullopt;
        const auto degree = asked.is_object() && asked.contains("degree") ? unsignedArg(asked["degree"], 0, 3)
                                                                           : std::optional<uint64_t>(3);
        if (!records || !degree) {
            return textAnswer("stream_open: 'devicePages' is {records: 1 to 2^26, degree: 0 to 3}.", true);
        }
        if (!session.open()) {
            return textAnswer("stream_open: device pages need the device, which opens with a stage: open_stage "
                              "first.", true);
        }
        auto server = sessionHandles(session);
        if (!server) return textAnswer(errorText(server.error()), true);
        auto pages = bridge::ClientPages::create(session.renderer->device(), session.renderer->library(), **server,
                                                 *records, static_cast<uint32_t>(*degree));
        if (!pages) return textAnswer(errorText(pages.error()), true);
        const bridge::ClientPages::Info& info = (*pages)->info();
        char token[17];
        std::snprintf(token, sizeof token, "%016llx", static_cast<unsigned long long>(info.token));
        answer["devicePages"] = json{{"memory", info.memory},   {"bytes", info.bytes},
                                     {"records", info.records}, {"floatsPerRecord", info.floatsPerRecord},
                                     {"degree", info.degree},   {"recordsAt", platform::pageSize()},
                                     {"server", info.server},   {"token", token}};
        const uint64_t key = (*pages)->key();
        stream.devicePagesKey = std::shared_ptr<void>(nullptr, [key](void*) { lod::DevicePages::withdraw(key); });
        stream.devicePages = std::move(*pages);
    }
    queue->setSyncHint(sync == "clock" ? 2 : sync == "latest" ? 1 : 0);
    session.streams.emplace(name, std::move(stream));
    return textAnswer(answer.dump());
}

json streamCommit(Session& session, const json& args) {
    if (!args.contains("name") || !args["name"].is_string()) {
        return textAnswer("stream_commit wants 'name'.", true);
    }
    const std::string name = args["name"].get<std::string>();
    const auto found = session.streams.find(name);
    if (found == session.streams.end()) {
        return textAnswer("no stream '" + name + "': stream_open it first.", true);
    }
    LiveStream& stream = found->second;
    // An epoch from 1, as an integer and not past 2^62: an epoch of 2^64 - 1
    // (a -1 read as unsigned) would leave every later one late for good.
    const auto epoch = args.contains("epoch") ? unsignedArg(args["epoch"], 1, uint64_t{1} << 62) : std::nullopt;
    if (!epoch) {
        return textAnswer("stream_commit wants an 'epoch', an integer from 1.", true);
    }
    if (!args.contains("pages") || !args["pages"].is_array() || args["pages"].empty()) {
        return textAnswer("stream_commit wants 'pages', a list of at least one.", true);
    }
    const json& pages = args["pages"];
    uint32_t epochPages = static_cast<uint32_t>(pages.size());
    if (args.contains("epochPages")) {
        const auto given = unsignedArg(args["epochPages"], pages.size(), uint64_t{1} << 20);
        if (!given) {
            return textAnswer("stream_commit: 'epochPages' is the epoch's pages in all, at least the pages sent.",
                              true);
        }
        epochPages = static_cast<uint32_t>(*given);
    }
    const std::span<std::byte> ring = stream.ring.bytes();
    // The value the `written` fence reaches once the producer's device has
    // written this commit's device pages; 0 when its host already knows.
    uint64_t fence = 0;
    if (args.contains("fence")) {
        const auto given = unsignedArg(args["fence"], 0, ~uint64_t{0});
        if (!given) return textAnswer("stream_commit: 'fence' is the written fence's value, an integer from 0; "
                                      "nothing of the epoch was queued.", true);
        fence = *given;
    }
    uint32_t devicePages = 0;
    std::vector<lod::PageUpdate> updates;
    std::set<uint32_t> chunks;
    const auto refuse = [](const std::string& why) {
        return textAnswer(why + "; nothing of the epoch was queued.", true);
    };
    for (const json& page : pages) {
        if (!page.is_object()) {
            return refuse("a page is an object {chunk, op, offset, bytes, bounds, ptpTime}");
        }
        lod::PageUpdate u;
        u.stream = 0;
        u.epoch = *epoch;
        u.pages = epochPages;
        const auto chunk = page.contains("chunk") ? unsignedArg(page["chunk"], 0, stream.chunks - 1) : std::nullopt;
        if (!chunk) {
            return refuse("a page's chunk is an integer below the stream's " + std::to_string(stream.chunks));
        }
        u.chunk = static_cast<uint32_t>(*chunk);
        if (!chunks.insert(u.chunk).second) {
            return refuse("chunk " + std::to_string(u.chunk) + " twice in one commit");
        }
        if (page.contains("ptpTime")) {
            const auto ptp = unsignedArg(page["ptpTime"], 0, ~uint64_t{0});
            if (!ptp) return refuse("a page's ptpTime is nanoseconds, an integer from 0");
            u.ptpTime = *ptp;
        }
        const std::string op = page.contains("op") && page["op"].is_string() ? page["op"].get<std::string>()
                               : page.contains("op")                         ? "?"
                                                                             : "replace";
        if (op != "add" && op != "replace" && op != "remove") {
            return refuse("a page's op is add, replace or remove");
        }
        u.op = op == "remove" ? lod::PageUpdate::Op::Remove : op == "add" ? lod::PageUpdate::Op::Add
                                                                           : lod::PageUpdate::Op::Replace;
        if (page.contains("bounds")) {
            const json& b = page["bounds"];
            if (!b.is_array() || b.size() != 6 ||
                !std::all_of(b.begin(), b.end(), [](const json& v) { return v.is_number(); })) {
                return refuse("a page's bounds are six numbers");
            }
            for (size_t k = 0; k < 3; ++k) {
                u.bounds.min[k] = b[k].get<float>();
                u.bounds.max[k] = b[k + 3].get<float>();
            }
        }
        if (u.op != lod::PageUpdate::Op::Remove && page.contains("device")) {
            // Records the producer's device wrote: the page is a device page
            // the pool places once the `written` fence reaches `fence`.
            const json& device = page["device"];
            if (stream.devicePages == nullptr) {
                return refuse("a device page on a stream opened without devicePages");
            }
            const auto first = device.is_object() && device.contains("first")
                                   ? unsignedArg(device["first"], 0, stream.devicePages->info().records - 1)
                                   : std::nullopt;
            const auto count = device.is_object() && device.contains("count")
                                   ? unsignedArg(device["count"], 1, uint64_t{1} << 20)
                                   : std::nullopt;
            if (!first || !count) {
                return refuse("a device page is {first, count}: records in the region");
            }
            auto bytes = stream.devicePages->page(*epoch, u.chunk, *first, static_cast<uint32_t>(*count), fence,
                                                  page.value("antialiased", true));
            if (!bytes) return refuse(errorText(bytes.error()));
            u.bytes = std::move(*bytes);
            ++devicePages;
        } else if (u.op != lod::PageUpdate::Op::Remove) {
            const auto offset = page.contains("offset") ? unsignedArg(page["offset"], 0, ring.size()) : std::nullopt;
            const auto size = page.contains("bytes") ? unsignedArg(page["bytes"], 1, ring.size()) : std::nullopt;
            if (!offset || !size || *size > ring.size() - *offset) {
                return refuse("a page of chunk " + std::to_string(u.chunk) + " lies outside the ring");
            }
            u.bytes.assign(ring.begin() + static_cast<std::ptrdiff_t>(*offset),
                           ring.begin() + static_cast<std::ptrdiff_t>(*offset + *size));
        }
        updates.push_back(std::move(u));
    }
    if (devicePages > 0) {
        stream.devicePages->committed(*epoch, devicePages);
    }
    for (lod::PageUpdate& u : updates) {
        stream.queue->push(std::move(u));
    }
    return textAnswer("queued " + std::to_string(updates.size()) + " pages of epoch " + std::to_string(*epoch));
}

json streamClose(Session& session, const json& args) {
    const std::string name = args.contains("name") && args["name"].is_string() ? args["name"].get<std::string>() : "";
    if (session.streams.erase(name) == 0) {
        return textAnswer("no stream '" + name + "'.", true);
    }
    return textAnswer("closed '" + name + "'");
}


// --- cameras with their instants, and frames another process reads ------------------

/// camera_set: a pose, a lens and the PTP instant they were true at, queued;
/// the frame at an instant is drawn from the pose interpolated there. Runs on
/// the server's thread: it only queues.
json cameraSet(Session& session, const json& args) {
    bridge::CameraQueue& cameras = *session.cameras;
    const auto refuse = [&](const std::string& why) {
        cameras.countRefused();
        return textAnswer("camera_set: " + why + "; the camera was not queued.", true);
    };
    const auto ptp = args.contains("ptpTime") ? unsignedArg(args["ptpTime"], 0, ~uint64_t{0}) : std::nullopt;
    if (!ptp) return refuse("'ptpTime' is the instant, nanoseconds, an integer from 0");
    bridge::CameraSample sample;
    sample.ptpNs = *ptp;
    render::Camera& camera = sample.camera;
    if (args.contains("pose")) {
        const auto m = numbersArg(args, "pose", 16);
        if (!m) return refuse("'pose' is sixteen finite numbers, camera to world row by row");
        std::copy(m->begin(), m->end(), camera.cameraToWorld.m.begin());
    } else if (args.contains("position") || args.contains("rotation")) {
        const auto p = numbersArg(args, "position", 3);
        const auto q = numbersArg(args, "rotation", 4);
        if (!p || !q) return refuse("'position' is three numbers and 'rotation' a quaternion x y z w");
        const double n = std::sqrt((*q)[0] * (*q)[0] + (*q)[1] * (*q)[1] + (*q)[2] * (*q)[2] + (*q)[3] * (*q)[3]);
        if (std::abs(n - 1.0) > 1e-3) return refuse("'rotation' is a unit quaternion (its length is 1 within 1e-3)");
        camera.cameraToWorld = bridge::matrixFromQuat({(*q)[0] / n, (*q)[1] / n, (*q)[2] / n, (*q)[3] / n},
                                                      {(*p)[0], (*p)[1], (*p)[2]});
    } else {
        return refuse("a pose: 'pose' (sixteen numbers) or 'position' and 'rotation'");
    }
    const bool pixels = args.contains("fx") || args.contains("fy") || args.contains("cx") || args.contains("cy");
    if (pixels) {
        const auto fx = numberArg(args, "fx");
        const auto fy = numberArg(args, "fy");
        const auto cx = numberArg(args, "cx");
        const auto cy = numberArg(args, "cy");
        const auto res = numbersArg(args, "resolution", 2);
        if (!fx || !fy || !cx || !cy || !res) {
            return refuse("intrinsics in pixels are fx, fy, cx, cy and 'resolution' [width, height]");
        }
        const double w = (*res)[0];
        const double h = (*res)[1];
        if (w < 1.0 || h < 1.0 || *fx <= 0.0 || *fy <= 0.0) {
            return refuse("fx and fy above 0, a resolution of at least one pixel");
        }
        if (std::abs(*fx - *fy) > 1e-3 * *fx) return refuse("square pixels only: fx and fy agree within 1e-3");
        // In millimetres over the default aperture: only their ratios matter.
        const double mmPerPixel = camera.lens.haperture / w;
        camera.lens.focal = *fx * mmPerPixel;
        camera.lens.vaperture = h * mmPerPixel;
        camera.lens.apertureOffset[0] = (w * 0.5 - *cx) * mmPerPixel;
        camera.lens.apertureOffset[1] = (*cy - h * 0.5) * mmPerPixel;
    } else {
        if (args.contains("focal")) {
            const auto focal = numberArg(args, "focal");
            if (!focal) return refuse("'focal' is a finite number, mm");
            camera.lens.focal = *focal;
        }
        if (args.contains("haperture")) {
            const auto a = numberArg(args, "haperture");
            if (!a) return refuse("'haperture' is a finite number, mm");
            camera.lens.haperture = *a;
        }
        camera.lens.vaperture = camera.lens.haperture * 0.75;
        if (args.contains("vaperture")) {
            const auto a = numberArg(args, "vaperture");
            if (!a) return refuse("'vaperture' is a finite number, mm");
            camera.lens.vaperture = *a;
        }
        if (args.contains("apertureOffset")) {
            const auto o = numbersArg(args, "apertureOffset", 2);
            if (!o) return refuse("'apertureOffset' is two finite numbers, mm");
            camera.lens.apertureOffset[0] = (*o)[0];
            camera.lens.apertureOffset[1] = (*o)[1];
        }
    }
    for (const char* plane : {"near", "far"}) {
        if (args.contains(plane)) {
            const auto v = numberArg(args, plane);
            if (!v) return refuse(std::string("'") + plane + "' is a finite number");
            (std::string(plane) == "near" ? camera.lens.nearZ : camera.lens.farZ) = *v;
        }
    }
    if (Result<void> queued = cameras.push(sample); !queued) {
        return textAnswer("camera_set: " + errorText(queued.error()) + "; the camera was not queued.", true);
    }
    const bridge::CameraQueue::Stats stats = cameras.stats();
    return textAnswer(json{{"queued", cameras.size()}, {"accepted", stats.queued}, {"refused", stats.refused},
                           {"replaced", stats.replaced}}
                          .dump());
}

namespace {

/// The engine's AOV a subscription's AOV comes from.
struct AovMap {
    std::string source;   ///< displaySource's name
    uint32_t    component = 0;
};
AovMap sourceOf(const std::string& aov) {
    if (aov == "alpha") return {"color", 3};
    return {aov, 0};
}

/// FRAME THREAD: one frame of the subscription -- the instant, the camera
/// there, the draw left in flight, its AOVs into a slot. Never waits on the
/// device; skips a frame when `maxInFlight` are still on it.
void subscriptionTick(Session& session, int64_t startTaiNs) {
    if (!session.subscription || !session.renderer) {
        return;
    }
    Subscription& sub = *session.subscription;
    usd::StageRenderer& renderer = *session.renderer;
    gpu::Device& device = renderer.device();
    ++sub.ticks;
    const uint64_t inFlight = sub.publisher->observe();
    const uint64_t nowNs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count());
    if (inFlight >= sub.maxInFlight) {
        ++sub.late;
        // A subscriber that stopped releasing holds the device (fence mode):
        // after two seconds its release is raised for it.
        if (sub.stalledSinceNs == 0) {
            sub.stalledSinceNs = nowNs;
        } else if (nowNs - sub.stalledSinceNs > 2'000'000'000ULL) {
            sub.publisher->unblock();
            sub.stalledSinceNs = 0;
        }
        return;
    }
    sub.stalledSinceNs = 0;
    const int64_t instantSigned = sub.timebaseTai ? startTaiNs : startTaiNs - session.frameLoop().taiMinusUtcNs();
    const uint64_t instant = instantSigned > 0 ? static_cast<uint64_t>(instantSigned) : 0;
    session.liveInstant->store(instant);
    const uint64_t syncsBefore = device.syncs();
    bridge::RingRecord record;
    record.instantNs = instant;
    record.time = sub.time;
    Result<void> drawn = ok();
    auto at = session.cameras->at(instant);
    if (!at) {
        sub.lastError = errorText(at.error());
        ++sub.failed;
        return;
    }
    std::optional<render::Camera> used;
    if (at->has_value()) {
        used = (*at)->camera;
        record.cameraSamples = (*at)->samples;
    } else if (sub.framing) {
        used = *sub.framing;
    }
    drawn = used ? renderer.draw(*used, sub.time, sub.width, sub.height)
                 : renderer.draw(sub.camera, sub.time, sub.width, sub.height);
    if (!drawn) {
        sub.lastError = errorText(drawn.error());
        ++sub.failed;
        return;
    }
    if (used) {
        std::copy(used->cameraToWorld.m.begin(), used->cameraToWorld.m.end(), record.cameraToWorld);
        record.focal = used->lens.focal;
        record.haperture = used->lens.haperture;
        record.vaperture = used->lens.vaperture;
        record.windowX = used->lens.apertureOffset[0];
        record.windowY = used->lens.apertureOffset[1];
        record.nearZ = used->lens.nearZ;
        record.farZ = used->lens.farZ;
    }
    for (const usd::StageRenderer::LiveStream& live : renderer.liveStreams()) {
        record.epoch = live.epoch;
        record.epochPtpNs = live.ptpTime;
        break;
    }
    // The AOVs as the frame holds them, a word layout each.
    std::vector<technique::DisplaySource> shown(sub.aovs.size());
    std::vector<bridge::AovSource> sources(sub.aovs.size());
    for (size_t k = 0; k < sub.aovs.size(); ++k) {
        const AovMap map = sourceOf(sub.aovs[k].aov);
        auto source = renderer.displaySource(map.source);
        if (!source) {
            sub.lastError = errorText(source.error());
            ++sub.failed;
            return;
        }
        shown[k] = *source;
        const bool words = source->kind == technique::DisplaySource::Kind::Depth ||
                           source->kind == technique::DisplaySource::Kind::Ids;
        const uint32_t entry = words ? 1u : 4u;
        sources[k].buffer = source->buffer;
        sources[k].stride = source->stride * entry;
        sources[k].offset = source->offset * entry + map.component;
        sources[k].shown = &shown[k];
    }
    record.recordedNs = nowNs;
    const usd::StageRenderer::SplatFrameTotals totals = renderer.splatFrameTotals();
    auto published = sub.publisher->publish(sub.frame + 1, sources, record, {totals.totals, totals.pairCapacity});
    if (!published) {
        sub.lastError = errorText(published.error());
        ++sub.failed;
        return;
    }
    if (*published) {
        ++sub.frame;
        ++sub.drawn;
    } else {
        ++sub.skipped;
    }
    sub.waitsLast = device.syncs() - syncsBefore;
    // Steady: after the first frames, which load, compile and build.
    if (sub.drawn > 8) {
        sub.waitsSteadyMax = std::max(sub.waitsSteadyMax, sub.waitsLast);
        sub.waitsSteadyTotal += sub.waitsLast;
        ++sub.waitsSteadyFrames;
    }
}

json subscriptionStats(const Session& session) {
    if (!session.subscription) return json{{"subscribed", false}};
    const Subscription& sub = *session.subscription;
    const bridge::FramePublisher::Stats p = sub.publisher->stats();
    const bridge::CameraQueue::Stats c = session.cameras->stats();
    return json{{"subscribed", true},
                {"frame", sub.frame},
                {"ticks", sub.ticks},
                {"drawn", sub.drawn},
                {"late", sub.late},
                {"skipped", sub.skipped},
                {"failed", sub.failed},
                {"completed", p.completed},
                {"unblocked", p.unblocked},
                {"hostWaitsLastFrame", sub.waitsLast},
                {"hostWaitsSteadyMax", sub.waitsSteadyMax},
                {"hostWaitsSteadyTotal", sub.waitsSteadyTotal},
                {"steadyFrames", sub.waitsSteadyFrames},
                {"camerasQueued", session.cameras->size()},
                {"camerasAccepted", c.queued},
                {"camerasRefused", c.refused},
                {"lastError", sub.lastError}};
}

}   // namespace

/// render_subscribe: frames drawn at the clock's rate, their AOVs handed over
/// as they lie on the device. FRAME THREAD.
json renderSubscribe(Session& session, const json& args) {
    if (auto ready = ensureStage(session, args); !ready) return textAnswer(errorText(ready.error()), true);
    if (session.subscription) {
        return textAnswer("render_subscribe: a subscription is running; render_unsubscribe it first.", true);
    }
    const auto width = args.contains("width") ? unsignedArg(args["width"], 1, 16384) : std::nullopt;
    const auto height = args.contains("height") ? unsignedArg(args["height"], 1, 16384) : std::nullopt;
    if (!width || !height) return textAnswer("render_subscribe wants 'width' and 'height', 1 to 16384.", true);
    if (!args.contains("aovs") || !args["aovs"].is_array() || args["aovs"].empty()) {
        return textAnswer("render_subscribe wants 'aovs': names, or {name, format} objects.", true);
    }
    bridge::PublisherDesc desc;
    desc.width = static_cast<uint32_t>(*width);
    desc.height = static_cast<uint32_t>(*height);
    for (const json& asked : args["aovs"]) {
        std::string name;
        std::string format;
        if (asked.is_string()) {
            name = asked.get<std::string>();
        } else if (asked.is_object() && asked.contains("name") && asked["name"].is_string()) {
            name = asked["name"].get<std::string>();
            format = asked.contains("format") && asked["format"].is_string() ? asked["format"].get<std::string>()
                                                                              : "?";
        } else {
            return textAnswer("render_subscribe: an AOV is a name or {name, format}.", true);
        }
        auto f = bridge::formatFor(name, format);
        if (!f) return textAnswer("render_subscribe: " + errorText(f.error()), true);
        desc.aovs.push_back({name, *f});
    }
    if (args.contains("slots")) {
        const auto slots = unsignedArg(args["slots"], 2, 8);
        if (!slots) return textAnswer("render_subscribe: 'slots' is 2 to 8.", true);
        desc.slots = static_cast<uint32_t>(*slots);
    }
    const std::string sync = args.value("sync", std::string("fence"));
    if (sync != "fence" && sync != "poll") return textAnswer("render_subscribe: 'sync' is fence or poll.", true);
    desc.fenceSync = sync == "fence";
    FrameRate rate;
    if (args.contains("rate")) {
        const json& r = args["rate"];
        if (r.is_number_integer() && r.get<int64_t>() > 0) {
            rate = {r.get<int64_t>(), 1};
        } else if (r.is_string()) {
            const std::string text = r.get<std::string>();
            const size_t slash = text.find('/');
            try {
                rate = slash == std::string::npos ? FrameRate{std::stoll(text), 1}
                                                  : FrameRate{std::stoll(text.substr(0, slash)),
                                                              std::stoll(text.substr(slash + 1))};
            } catch (...) {
                rate = {0, 0};
            }
        } else {
            rate = {0, 0};
        }
        if (rate.numerator <= 0 || rate.denominator <= 0) {
            return textAnswer("render_subscribe: 'rate' is frames a second, an integer or \"30000/1001\".", true);
        }
    }
    const std::string timebase = args.value("timebase", std::string("utc"));
    if (timebase != "utc" && timebase != "tai") {
        return textAnswer("render_subscribe: 'timebase' is utc (the system clock, as stream_commit's ptpTime) or tai.",
                          true);
    }
    if (args.value("technique", std::string("raster")) != "raster") {
        return textAnswer("render_subscribe draws raster frames: a path traced frame gathers over many.", true);
    }
    auto server = sessionHandles(session);
    if (!server) return textAnswer(errorText(server.error()), true);
    usd::StageRenderer& renderer = *session.renderer;
    // The ids a frame must keep beside colour and depth.
    std::vector<std::string> outputs;
    for (const bridge::AovSpec& a : desc.aovs) {
        if (a.aov != "color" && a.aov != "depth" && a.aov != "alpha") outputs.push_back(a.aov);
    }
    if (!outputs.empty()) renderer.requestOutputs(outputs);
    auto sub = std::make_unique<Subscription>();
    sub->aovs = desc.aovs;
    sub->width = desc.width;
    sub->height = desc.height;
    sub->time = args.value("time", 0.0);
    sub->camera = args.value("camera", std::string{});
    sub->timebaseTai = timebase == "tai";
    if (args.contains("maxInFlight")) {
        const auto m = unsignedArg(args["maxInFlight"], 1, 8);
        if (!m) return textAnswer("render_subscribe: 'maxInFlight' is 1 to 8.", true);
        sub->maxInFlight = static_cast<uint32_t>(*m);
    }
    if (sub->camera.empty() && renderer.cameras().empty()) {
        auto framed = renderer.framingCamera(sub->time, args.value("focal", 35.0));
        if (!framed) return textAnswer(errorText(framed.error()), true);
        sub->framing = *framed;
    }
    auto publisher = bridge::FramePublisher::create(renderer.device(), renderer.library(), **server, desc);
    if (!publisher) return textAnswer(errorText(publisher.error()), true);
    sub->publisher = std::move(*publisher);
    const json info = json::parse(sub->publisher->info().toJson());
    session.subscription = std::move(sub);
    // The frames' instant is the live clock's: the epoch a frame shows and
    // the camera it is drawn from are chosen at the same instant.
    renderer.setLiveClock([instant = session.liveInstant] { return instant->load(); });
    renderer.setFrameInFlight(true);
    Session* owner = &session;
    if (Result<void> ticking = session.frameLoop().setTicker(
            [owner](int64_t, int64_t startTaiNs) { subscriptionTick(*owner, startTaiNs); }, rate);
        !ticking) {
        session.subscription.reset();
        renderer.setFrameInFlight(false);
        return textAnswer(errorText(ticking.error()), true);
    }
    json answer = info;
    answer["rate"] = std::to_string(rate.numerator) + "/" + std::to_string(rate.denominator);
    answer["timebase"] = timebase;
    answer["clock"] = session.frameLoop().clockName();
    return textAnswer(answer.dump());
}

/// render_unsubscribe: the frames stop, a subscriber still holding the device
/// is let go, the ring goes. FRAME THREAD.
json renderUnsubscribe(Session& session, const json& args) {
    (void)args;
    if (!session.subscription) return textAnswer("no subscription.", true);
    (void)session.frameLoop().setTicker(nullptr, {});
    json stats = subscriptionStats(session);
    session.subscription->publisher->unblock();
    // What the device still does with the slots finishes before they go:
    // a wait outside any frame.
    session.renderer->device().waitIdle();
    session.subscription.reset();
    session.renderer->setFrameInFlight(false);
    session.renderer->setLiveClock(nullptr);
    return textAnswer(stats.dump());
}

/// subscription_status: what the frames did. FRAME THREAD, between frames.
json subscriptionStatus(Session& session, const json& args) {
    (void)args;
    return textAnswer(subscriptionStats(session).dump());
}

// ---- flexo's digital twins (modules/twin): kami's tools, on the stage this session draws

/// The twin's frame set on the stage that is open, where that stage is the
/// twin's own package: the next `render` shows it.
void showTwin(Session& session, const std::string& id) {
    auto found = session.twins.objects.find(id);
    if (found == session.twins.objects.end() || !session.open() || !session.twins.host) {
        return;
    }
    twin::Player::Object& object = found->second;
    if (object.at.empty() && std::filesystem::path(object.twin.file) != session.stage) {
        return;
    }
    const PhaseTime phase("twin.show");
    auto frame = session.twins.host->call("frame", json{{"object", id}, {"light", true}}.dump());
    if (frame) {
        (void)twin::applyFrame(object.twin, *frame, *session.renderer, &object.shown, object.at, session.emissionScale);
    }
}

/// The stage of the twins drawn together: each package referenced under
/// /World/t_<id> at its place, its Env switched off where it was asked to be.
Result<void> stageTwins(Session& session) {
    // A new file each time: OpenUSD keeps a layer it has open by its path, and
    // the stage being replaced still holds the last one -- written over, the
    // new stage opened the old twins (a second twin never appeared).
    static uint32_t made = 0;
    std::error_code ignored;
    if (!session.twinStage.empty()) {
        std::filesystem::remove(session.twinStage, ignored);
    }
    session.twinStage = std::filesystem::temp_directory_path() /
                        ("athenea-twins-" + std::to_string(platform::processId()) + "-" + std::to_string(++made) +
                         ".usda");
    {
        std::ofstream out(session.twinStage);
        out << "#usda 1.0\n(\n    upAxis = \"Z\"\n    metersPerUnit = 1\n    defaultPrim = \"World\"\n)\n"
               "def Xform \"World\"\n{\n";
        for (const Session::PlacedTwin& t : session.placedTwins) {
            out << "    def Xform \"t_" << t.id << "\" (\n        references = @"
                << std::filesystem::absolute(t.package).generic_string() << "@\n    )\n    {\n"
                << "        double3 xformOp:translate = (" << t.position[0] << ", " << t.position[1] << ", "
                << t.position[2] << ")\n        float xformOp:rotateZ = " << t.yaw << "\n"
                << "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateZ\"]\n";
            if (!t.env) {
                out << "        over \"Env\" (\n            active = false\n        )\n        {\n        }\n";
            }
            out << "    }\n";
        }
        out << "}\n";
        if (!out) {
            return Error::make(ErrorCode::IoFailure, "cannot write {}", session.twinStage.string());
        }
    }
    auto opened = usd::StageRenderer::open(session.twinStage);
    if (!opened) return std::move(opened).error();
    session.renderer = std::move(*opened);
    session.stage = session.twinStage;
    for (const Session::PlacedTwin& t : session.placedTwins) {
        twin::Player::Object& object = session.twins.objects.at(t.id);
        object.at = "/World/t_" + t.id;
        object.shown = {};
        showTwin(session, t.id);
    }
    return ok();
}

json twinOpen(Session& session, const json& args) {
    const std::string package = args.value("package", std::string{});
    if (package.empty()) {
        return textAnswer("twin_open wants 'package': a flexo package's root layer, <id>.usda.", true);
    }
    auto frame = session.twins.open(package, args.value("physics", std::string("auto")));
    if (!frame) return textAnswer(errorText(frame.error()), true);
    const std::string id = session.twins.last;
    std::string camera;
    if (args.value("show", true)) {
        Session::PlacedTwin placed;
        placed.id = id;
        placed.package = package;
        const bool where = args.contains("position") || args.contains("yaw") || args.contains("env");
        if (args.contains("position") && args["position"].is_array() && args["position"].size() == 3) {
            for (size_t k = 0; k < 3; ++k) placed.position[k] = args["position"][k].get<double>();
        }
        placed.yaw = args.value("yaw", 0.0);
        // The first twin brings its floor, lights and camera; the ones after it stand on those.
        placed.env = args.value("env", session.placedTwins.empty());
        session.placedTwins.push_back(placed);
        if (session.placedTwins.size() == 1 && !where) {
            // One twin where its package put it: the package is the stage.
            auto opened = usd::StageRenderer::open(package);
            if (!opened) return textAnswer(errorText(opened.error()), true);
            session.renderer = std::move(*opened);
            session.stage = package;
            session.twins.objects.at(id).shown = {};
            showTwin(session, id);
        } else {
            if (auto staged = stageTwins(session); !staged) return textAnswer(errorText(staged.error()), true);
        }
        // A camera the stage has: the first under the Env of a twin that brought one, else the stage's first.
        const std::vector<std::string> cameras = session.renderer->cameras();
        for (const Session::PlacedTwin& t : session.placedTwins) {
            if (!t.env || !camera.empty()) continue;
            const twin::Player::Object& placedObject = session.twins.objects.at(t.id);
            const std::string env = (placedObject.at.empty() ? placedObject.twin.root : placedObject.at) + "/Env/";
            for (const std::string& path : cameras) {
                if (path.rfind(env, 0) == 0) {
                    camera = path;
                    break;
                }
            }
        }
        if (camera.empty() && !cameras.empty()) {
            camera = cameras.front();
        }
    }
    auto described = session.twins.host->call("tool", json{{"object", id}, {"name", "list_controls"}}.dump());
    auto manifest = session.twins.host->call("manifest", json{{"object", id}}.dump());
    json out{{"object", id}, {"frame", json::parse(*frame, nullptr, false)}};
    if (described) out["controls"] = json::parse(*described, nullptr, false).value("controls", json::array());
    if (manifest) {
        json names = json::array();
        for (const auto& tool : json::parse(*manifest, nullptr, false).value("tools", json::array())) {
            names.push_back(tool.value("name", std::string{}));
        }
        out["tools"] = std::move(names);
    }
    const twin::Player::Object& object = session.twins.objects.at(id);
    out["physics"] = object.physics ? "dynamic: " + object.physics->description() : std::string("kinematic");
    out["camera"] = camera;
    out["stage"] = session.stage.string();
    out["root"] = object.at.empty() ? object.twin.root : object.at;
    return textAnswer(out.dump());
}

/// One call through to the twins' host, and the stage brought up to date.
json twinDoor(Session& session, const std::string& method, const json& arguments, bool moves) {
    if (!session.twins.host) {
        return textAnswer("no twin is open: call twin_open with a package.", true);
    }
    std::optional<PhaseTime> calling;
    calling.emplace("twin.call");
    auto result = session.twins.host->call(method, arguments.dump());
    calling.reset();
    if (!result) return textAnswer(errorText(result.error()), true);
    if (moves) {
        // One clock: every twin moved.
        for (const auto& [id, object] : session.twins.objects) {
            showTwin(session, id);
        }
    }
    return textAnswer(*result);
}

json twinCall(Session& session, const json& args) {
    const std::string name = args.value("name", std::string{});
    if (name.empty()) {
        return textAnswer("twin_call wants 'name': one of the twin's tools (twin_open lists them), or advance, "
                          "run_script, type_keys, get_state, reset, describe, list_controls, toggle_on, toggle_off, "
                          "open, close, fill, empty.", true);
    }
    json call{{"name", name}, {"arguments", args.value("arguments", json::object())}};
    if (args.contains("object")) call["object"] = args["object"];
    const bool reads = name == "get_state" || name == "describe" || name == "list_controls";
    return twinDoor(session, "tool", call, !reads);
}

json twinOperate(Session& session, const json& args) { return twinDoor(session, "operate", args, true); }
/// twin_sound: the sources as the twin evaluates them, each with where it stands in the world of the stage drawn.
json twinSound(Session& session, const json& args) {
    if (!session.twins.host) {
        return textAnswer("no twin is open: call twin_open with a package.", true);
    }
    auto result = session.twins.host->call("sound", args.dump());
    if (!result) return textAnswer(errorText(result.error()), true);
    json out = json::parse(*result, nullptr, false);
    const auto found = session.twins.objects.find(out.value("object", std::string{}));
    if (found != session.twins.objects.end() && out.contains("sources")) {
        const twin::Player::Object& object = found->second;
        const std::string root = object.at.empty() ? object.twin.root : object.at;
        const bool drawn = session.open() &&
                           (!object.at.empty() || std::filesystem::path(object.twin.file) == session.stage);
        for (json& source : out["sources"]) {
            const std::string prim = source.contains("pos") && source["pos"].is_string()
                                         ? root + "/" + source["pos"].get<std::string>() : root;
            if (drawn) {
                if (auto where = session.renderer->primWorldPosition(prim); where) {
                    source["pos_world"] = {(*where)[0], (*where)[1], (*where)[2]};
                    continue;
                }
                if (auto where = session.renderer->primWorldPosition(root); where) {
                    source["pos_world"] = {(*where)[0], (*where)[1], (*where)[2]};
                }
            }
        }
    }
    return textAnswer(out.dump());
}

json twinSchedule(Session& session, const json& args) { return twinDoor(session, "schedule", args, false); }
json twinStep(Session& session, const json& args) { return twinDoor(session, "step", args, true); }
json twinFrame(Session& session, const json& args) { return twinDoor(session, "frame", args, false); }
json twinList(Session& session, const json&) { return twinDoor(session, "list_objects", json::object(), false); }
json twinPorts(Session& session, const json& args) { return twinDoor(session, "twin_ports", args, false); }
json twinConnect(Session& session, const json& args) { return twinDoor(session, "twin_connect", args, false); }
json twinDisconnect(Session& session, const json& args) { return twinDoor(session, "twin_disconnect", args, false); }
json twinLinks(Session& session, const json&) { return twinDoor(session, "twin_links", json::object(), false); }

/// A twin out of the world, and out of what is drawn: the twins left are
/// staged again without it; the last one closed leaves no stage open.
json twinClose(Session& session, const json& args) {
    if (!session.twins.host) {
        return textAnswer("no twin is open: call twin_open with a package.", true);
    }
    auto closed = session.twins.close(args.value("object", std::string{}));
    if (!closed) return textAnswer(errorText(closed.error()), true);
    json out = json::parse(*closed, nullptr, false);
    const std::string gone = out.is_object() ? out.value("closed", std::string{}) : std::string{};
    const size_t before = session.placedTwins.size();
    std::erase_if(session.placedTwins, [&](const Session::PlacedTwin& t) { return t.id == gone; });
    if (session.placedTwins.size() != before) {
        if (session.placedTwins.empty()) {
            session.renderer.reset();
            session.stage.clear();
        } else {
            // The floor, lights and camera were the first twin's: the first left brings its own.
            if (std::none_of(session.placedTwins.begin(), session.placedTwins.end(),
                             [](const Session::PlacedTwin& t) { return t.env; })) {
                session.placedTwins.front().env = true;
            }
            if (auto staged = stageTwins(session); !staged) return textAnswer(errorText(staged.error()), true);
        }
    }
    if (out.is_object()) out["stage"] = session.stage.string();
    return textAnswer(out.dump());
}

// ---- end of the twins' tools

json textAnswer(std::string text, bool isError) {
    json answer{{"content", json::array({json{{"type", "text"}, {"text", std::move(text)}}})}};
    if (isError) {
        answer["isError"] = true;
    }
    return answer;
}

const std::vector<ToolEntry>& toolTable() {
    static const std::vector<ToolEntry> table = [] {
        std::vector<ToolEntry> tools;
        tools.push_back({"open_stage",
                         "Open a USD stage and keep it open. Answers with its cameras, up axis and time range.",
                         object({{"stage", field("string", "a .usd/.usda/.usdc stage, or a file athenea makes one of: a capture "
                                                            "(.ply/.splat/.spz/.sog), a .athc or .athz, a .athv video, a .vdb; or a neural "
                                                            "scene (.aths)")}}, {"stage"}),
                         openStage});
        tools.push_back({"stage_camera",
                         "A camera of the stage frame by frame, for a host to key its own Camera with: camera to "
                         "world (row by row, scale removed), focal length and apertures as authored (mm), clipping "
                         "range, f-number and focus distance.",
                         object({{"camera", field("string", "a camera prim; omitted, the first")},
                                 {"from", field("number", "first time code, 0 by default")},
                                 {"to", field("number", "last time code, `from` by default")},
                                 {"step", field("number", "time codes between frames, 1 by default")},
                                 {"stage", field("string", "open this stage first")}}),
                         stageCameraTool});
        tools.push_back({"stage_tree", "What is under a prim path ('/' for the root): name, type, whether it has children.",
                         object({{"path", field("string", "prim path, '/' by default")},
                                 {"stage", field("string", "open this stage first")}}),
                         stageTree});
        tools.push_back({"variants",
                         "The variant sets the open stage carries -- USD's \"pick one of these\" -- and a selection "
                         "made on one of them. An asset may package its animations, its levels of detail or its "
                         "looks this way; selecting one recomposes the stage for every render that follows.",
                         object({{"select", field("string", "a selection as USD writes one in a path: "
                                                            "/World{clip=air_fly_A0}")},
                                 {"all", field("boolean", "list every variant, however many there are")},
                                 {"stage", field("string", "open this stage first")}}),
                         variantsTool});
        tools.push_back({"device_info", "The GPU the engine opened and what it can do: rasterisation, inline rays, ray tracing pipelines, OptiX, the denoiser, OCIO.",
                         object({}), deviceInfo});
        tools.push_back({"athenea",
                         "Run an athenea command in the server's process, as `athenea <args...>` would: neural-scene "
                         "(shoot a stage into a .aths, render, info, export), aofx (list, run), convert, flatten, "
                         "mesh2splat, vdb2splat, compare. Answers its lines and exit code.",
                         object({{"args", json{{"type", "array"}, {"items", {{"type", "string"}}},
                                               {"description", "the command and its arguments, without 'athenea'"}}}},
                                {"args"}),
                         commandTool});
        tools.push_back(
            {"render",
             "Render the open stage and answer with the image and its timing. 'technique' is raster or rt (path "
             "traced); path tracing draws until it holds 'pathTotal' paths. Every setting is remembered for the "
             "next call.",
             object({{"stage", field("string", "open this stage first")},
                     {"camera", field("string", "a camera prim; omitted, the first, or a framing camera")},
                     {"width", field("integer", "pixels across, 640 by default")},
                     {"height", field("integer", "pixels down, 360 by default")},
                     {"time", field("number", "USD time code")},
                     {"technique", field("string", "raster | rt")},
                     {"aov", field("string", "which AOV the image shows: color, depth, primId, instanceId, elementId, Neye, normal, albedo, cryptomatte, CryptoObject00..02")},
                     {"aovs", json{{"type", "array"}, {"items", {{"type", "string"}}},
                                   {"description", "AOVs to compute this frame"}}},
                     {"view", field("string", "view transform for the image: agx (default), aces, standard")},
                     {"exposure", field("number", "stops, for the image only")},
                     {"output", field("string", "also write the frame to this file: an EXR of the beauty's own numbers, or, where the name ends in .png, the frame as it is shown -- the AOV asked for, through the view transform")},
                     {"eye", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                  {"description", "a camera of your own: where it is (x y z), with 'target'"}}},
                     {"target", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                     {"description", "where that camera looks"}}},
                     {"up", json{{"type", "array"}, {"items", {{"type", "number"}}}, {"description", "its up vector"}}},
                     {"focal", field("number", "focal length, mm, of a camera of your own or a framing one")},
                     {"xform", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                    {"description", "a camera of your own as a matrix: camera to world, sixteen "
                                                    "numbers row by row, looking down -z with +y up"}}},
                     {"haperture", field("number", "that camera's horizontal aperture, mm (24.576)")},
                     {"vaperture", field("number", "its vertical aperture, mm (the horizontal one at the image's aspect)")},
                     {"near", field("number", "its near clipping plane, scene units")},
                     {"far", field("number", "its far clipping plane, scene units")},
                     {"sky", field("string", "an image for every dome of the stage (a lat-long HDR or EXR); a "
                                             "stage with no dome gets the default dome and sun; empty gives back "
                                             "the stage's own")},
                     {"skyRotation", field("number", "degrees every dome turns about the stage's up axis")},
                     {"skyVisible", field("boolean", "false leaves the background transparent; the sky still lights")},
                     {"splatView", field("string", "a parameter of the gaussians drawn in place of their light: light "
                                                   "(the default), albedo, roughness, metallic, transmission, ior, "
                                                   "normal, opacity, size, skyVisibility, bounce, openCells, "
                                                   "emission, field, baked, materialRoughness")},
                     {"groups", json{{"type", "array"}, {"items", {{"type", "string"}}},
                                     {"description", "a neural scene's groups of lights, NAME=LEVEL or NAME=R,G,B "
                                                     "each (neural-scene render --group)"}}},
                     {"glass", field("boolean", "a neural scene: solid glass shows what it bends and mirrors")},
                     {"meshAntialias", field("integer", "raster: samples a pixel meshes' edges are resolved from, 0 "
                                                        "(one), 4, 8 or 16; 4 when a stage is opened")},
                     {"lod", field("number", "a neural scene: levels of detail, in pixels")},
                     {"budget", field("integer", "a neural scene: levels of detail by a count of gaussians")},
                     {"at", field("number", "a neural scene as it stood at this time")},
                     {"snapshot", field("integer", "a neural scene as it stood at this snapshot, from one")},
                     {"layers", json{{"type", "array"}, {"items", {{"type", "string"}}},
                                     {"description", "with 'raw': layers written after the depth, four floats a "
                                                     "pixel each, in this order: P (world position, from the "
                                                     "tool's own camera), CryptoObject00..02"}}},
                     {"raw", field("string", "write the frame's own numbers to this file instead of answering with "
                                             "an image: RGBA floats then depth floats, bottom row first, linear "
                                             "and premultiplied")},
                     {"lightSamples", field("integer", "samples per light per pixel")},
                     {"chooseLights", field("boolean", "one light a sample, chosen by power")},
                     {"lightChoice", field("string", "rt: what a path's one light a vertex is chosen by: seen (the default), reach or power")},
                     {"splatShadows", field("boolean", "a relit splat cloud shadows itself")},
                     {"splatReflections", field("boolean", "rt: a gaussian reflects the cloud it belongs to rather than only the sky, at one ray each")},
                     {"cloudShadows", field("boolean", "the frame's clouds shadow its meshes and each other, "
                                                       "from a map built at each light -- no ray, on by default")},
                     {"cloudShadowTexels", field("integer", "texels a side of that map, per light (1024)")},
                     {"cloudShadowTerms", field("integer", "terms a texel keeps: 1 the total optical depth (a "
                                                           "floor under a cloud), 3/5/7 with Fourier pairs so a "
                                                           "cloud shadows itself; 0 chooses by what receives")},
                     {"cloudShadowDensity", field("number", "what the cloud's optical depth is multiplied by: "
                                                            "1 is what its opacity says, less lets light "
                                                            "through it")},
                     {"fStop", field("number", "a diaphragm for a camera of your own: depth of field at "
                                               "'focus' (0 is a pinhole)")},
                     {"focus", field("number", "the depth in focus, scene units")},
                     {"pathSamples", field("integer", "rt: paths a pixel each pass")},
                     {"pathBounces", field("integer", "rt: bounces after the first hit")},
                     {"pathTotal", field("integer", "rt: paths a pixel the image is drawn until it holds")},
                     {"denoise", field("boolean", "rt: denoise once the total is reached (OIDN)")},
                     {"defaultLights", field("boolean", "a dome and a sun for a stage that carries no light")},
                     {"motionBuckets", field("integer", "rt: shutter slices")},
                     {"skyIntensity", field("number", "every dome's intensity times this (1 is the stage's own); "
                                                      "remembered")},
                     {"lightScale", field("number", "every other light's intensity times this; a light a twin's "
                                                    "effect drives keeps the twin's value")},
                     {"emissionScale", field("number", "what the open twins' emissive effects write (screens and lamps, in "
                                                       "cd/m2), times this; remembered. Emission a material carries "
                                                       "of its own is not scaled")},
                     {"twinFrames", field("integer", "move the open twins' clock on by this many frames before "
                                                     "drawing (twin_step in the same call)")},
                     {"twinSeconds", field("number", "or by this many seconds")},
                     {"meshAntialias", field("integer", "raster: samples a pixel the mesh layer's edges are resolved "
                                                        "from: 0 (one sample), 4, 8 or 16, as `athenea stage "
                                                        "--mesh-antialias`")},
                     {"meshLightSamples", field("integer", "raster: samples a light on a mesh, as `athenea stage "
                                                           "--mesh-light-samples`")},
                     {"screenSpaceReflections", field("boolean", "raster: meshes reflect what the frame holds")},
                     {"screenSpaceRefraction", field("boolean", "raster: glass bends what the frame holds behind it")},
                     {"shutter", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                      {"description", "[open, close] in frames: what a cloud's motion blur is "
                                                      "integrated over (0.5 is a 180 degree shutter)"}}},
                     {"variant", field("string", "a variant selection to make first: /World{clip=air_fly_A0}")},
                     {"refine", field("integer", "subdivision levels")},
                     {"visibility", field("string", "how meshes are found: automatic | raster | rays | bvh")}}),
             renderTool});
        // Flexo's digital twins, as kami's player offers them.
        tools.push_back({"twin_open",
                         "Open a flexo digital twin (a package's <id>.usda): its logic runs as its USD carries it, "
                         "its bodies under MuJoCo where its rig allows. Opens the package as the stage that "
                         "'render' draws, and answers with its controls, its tools' names and its camera. Several "
                         "twins share one world and one clock.",
                         object({{"package", field("string", "path to the package's root layer, <id>.usda")},
                                 {"physics", field("string", "auto (default) | dynamic | kinematic")},
                                 {"show", field("boolean", "false keeps the stage that is open instead of opening "
                                                           "the package")},
                                 {"position", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                   {"description", "where the twin stands, metres (x y z, Z up); "
                                                                   "given, or with a second twin, the stage drawn is "
                                                                   "one of every twin opened, each at its place"}}},
                                 {"yaw", field("number", "degrees it is turned about +Z")},
                                 {"env", field("boolean", "whether it brings its own floor, lights and camera; by "
                                                          "default the first twin does and the others do not")}},
                                {"package"}),
                         twinOpen});
        tools.push_back({"twin_call",
                         "Call one of a twin's tools: a control's own (press_<id>, toggle_<id>, set_<id>), advance "
                         "{seconds}, run_script {script, settle, duration}, type_keys {keys}, get_state {names, "
                         "effects}, reset, describe {lang}, list_controls, or a compatibility action (toggle_on, "
                         "toggle_off, open {openness}, close, fill {liquid}, empty). The clock moves only with "
                         "these calls; the stage 'render' draws follows.",
                         object({{"name", field("string", "the tool")},
                                 {"arguments", json{{"type", "object"}, {"description", "its arguments"}}},
                                 {"object", field("string", "which twin; the last opened by default")}},
                                {"name"}),
                         twinCall});
        tools.push_back({"twin_operate",
                         "Operate a twin's control by id: press, set, toggle or release.",
                         object({{"control", field("string", "the control's id")},
                                 {"action", field("string", "press | set | toggle | release; by the control's kind "
                                                            "when omitted")},
                                 {"value", field("number", "set: the value, in the control's units")},
                                 {"over", field("number", "set: seconds the move takes")},
                                 {"on", field("boolean", "toggle: which end")},
                                 {"hold_seconds", field("number", "press: how long")},
                                 {"settle", field("number", "seconds the clock runs on after it, 0.5")},
                                 {"object", field("string", "which twin")}},
                                {"control"}),
                         twinOperate});
        tools.push_back({"twin_sound",
                         "A twin's declared sound (twin:sound, flexo SPEC 9a, sound_api 0) at the clock's time now: "
                         "each source with wave, freq (Hz), level_db (SPL at 1 m) and on evaluated over the twin's "
                         "states, its env, partials, sample and sample_hz where declared, its pos (the prim it is "
                         "attached to, relative to the twin's root) and pos_world (where that prim stands in the "
                         "stage drawn, the body's pose included; the twin's root where it has none). A twin that "
                         "declares no sound answers with no sources. Read only.",
                         object({{"object", field("string", "which twin")},
                                 {"declaration", json{{"description", "a twin:sound declaration of the caller's "
                                                                      "({sound_api, sources}, an object or its JSON) "
                                                                      "to evaluate over this twin's states in place "
                                                                      "of the package's own"}}}}),
                         twinSound});
        tools.push_back({"twin_schedule",
                         "Start a twin's actions now and return at once, the clock where it was: the controls move as "
                         "the clock is then moved (twin_step, or render's twinSeconds), frame by frame. Takes a "
                         "'script' of actions, or a tool's 'name' and 'arguments' as twin_call does (a control's own, "
                         "type_keys, run_script). Answers {t, end, seconds, settle, settled, actions}: 'end' is the clock's time at "
                         "which the last action is over, and 'settled' that time plus 'settle' (the arguments', else the "
                         "tool's own: 0.5 s, 1 s for run_script) -- where twin_call would have left the clock.",
                         object({{"script", field("string", "actions: press, set ... over, toggle, type, wait ...")},
                                 {"name", field("string", "or a tool: press_<id>, toggle_<id>, set_<id>, type_keys")},
                                 {"arguments", json{{"type", "object"}, {"description", "that tool's arguments"}}},
                                 {"settle", field("number", "seconds twin_call would run on after the actions")},
                                 {"object", field("string", "which twin")}}),
                         twinSchedule});
        tools.push_back({"twin_step",
                         "Move the twins' clock on with no report: one frame by default, or 'frames', or 'seconds'. "
                         "Answers {t, frame}; the stage 'render' draws follows. What a player calls every frame "
                         "between the calls that operate a control.",
                         object({{"frames", field("integer", "frames of the twins' clock (twin:fps, 30 a second)")},
                                 {"seconds", field("number", "or seconds, rounded to frames")}}),
                         twinStep});
        tools.push_back({"twin_frame",
                         "What a twin shows now, as numbers: states, controls, effects by name, joint values "
                         "(degrees or millimetres), each body's pose (4 x 4, row-major, column vectors, before the "
                         "body's rest transform), and the arrays its cables and drawn lines follow.",
                         object({{"object", field("string", "which twin")}}), twinFrame});
        tools.push_back({"twin_list", "The twins open in this session, and the selected one.", object({}), twinList});
        tools.push_back({"twin_ports", "The ports of the open twins, and their links.",
                         object({{"object", field("string", "one twin only")}}), twinPorts});
        tools.push_back({"twin_connect", "Link an out-port to an in-port of the same kind: \"<id>.<port>\".",
                         object({{"from", field("string", "<id>.<out port>")}, {"to", field("string", "<id>.<in port>")}},
                                {"from", "to"}),
                         twinConnect});
        tools.push_back({"twin_disconnect", "Unlink an in-port.",
                         object({{"to", field("string", "<id>.<in port>")}}, {"to"}), twinDisconnect});
        tools.push_back({"twin_links", "The links between the open twins.", object({}), twinLinks});
        tools.push_back({"twin_close",
                         "Take a twin out of the world: its links go with it, its physics is freed, and the twins "
                         "left are drawn without it (the last one closed leaves no stage open). The clock goes on "
                         "for the rest; a world left empty starts again at 0.",
                         object({{"object", field("string", "which twin; the selected one by default")}}), twinClose});
        // End of the twins' tools.
        tools.push_back({"pick", "What the last frame drew at a pixel: the prim, and which instance of it.",
                         object({{"x", field("integer", "from the left")}, {"y", field("integer", "from the top")}},
                                {"x", "y"}),
                         pickTool});
        tools.push_back({"bounds", "Where what the last frame drew is, in world space.", object({}), boundsTool});
        tools.push_back({"render_products",
                         "Render a UsdRenderSettings prim's products: every render var a layer of its EXR.",
                         object({{"settings", field("string", "the settings prim path")},
                                 {"time", field("number", "USD time code")},
                                 {"directory", field("string", "where the files go")}},
                                {"settings"}),
                         productsTool});
        tools.push_back({"convert",
                         "Turn a splat capture into a USD stage this server can open. The values are computed on "
                         "the device the session already has.",
                         object({{"input", field("string", "a .ply, .splat, .spz or .sog")},
                                 {"output", field("string", "a .usda or .usdc")},
                                 {"degree", field("integer", "harmonic degree cap, 0..3")},
                                 {"rotateX", field("number", "turn the cloud about x (COLMAP captures: 180)")},
                                 {"camera", field("boolean", "add /World/Camera framing it")}},
                                {"input", "output"}),
                         convertTool});
        tools.push_back({"timings",
                         "What a frame costs: several frames of the open stage, and the median of them.",
                         object({{"frames", field("integer", "how many, 5 by default")},
                                 {"width", field("integer", "pixels across")},
                                 {"height", field("integer", "pixels down")},
                                 {"technique", field("string", "raster | rt")},
                                 {"camera", field("string", "a camera prim")},
                                 {"time", field("number", "USD time code")},
                                 {"shutter", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                  {"description", "[open, close] in frames: what a cloud's motion "
                                                                  "blur is integrated over"}}},
                                 {"variant", field("string", "a variant selection: /World{clip=air_fly_A0}")}}),
                         timingsTool});
        tools.push_back({"settings",
                         "What this session holds: the stage, the last frame, and what a render can be asked for.",
                         object({}), settingsTool});
        tools.push_back({"stream_open",
                         "Open a live stream another process feeds: answers with the shared-memory ring "
                         "({\"ring\", \"bytes\"}) to write SPZ pages into. The stage's AtheneaLiveSourceAPI prim "
                         "names the same stream.",
                         object({{"name", field("string", "the stream's name, as primvars:athenea:live:stream says")},
                                 {"devicePages", json{{"type", "object"},
                                                      {"description", "{records, degree}: memory the producer's "
                                                                      "device writes gaussians into, and a fence "
                                                                      "it raises when they are written"}}},
                                 {"chunks", field("integer", "chunk ids a page may name, 64 by default")},
                                 {"ringBytes", field("integer", "the ring's size in bytes, 64 MiB by default")},
                                 {"sync", field("string", "latest (default) | clock: which epoch a frame shows, where the stage does not say")}},
                                {"name"}),
                         streamOpen});
        tools.push_back({"stream_commit",
                         "Queue one epoch's pages, each an SPZ file the producer wrote into the ring. The bytes "
                         "are copied before the answer: the ring may be written over once it comes.",
                         object({{"name", field("string", "the stream")},
                                 {"epoch", field("integer", "from 1, increasing")},
                                 {"epochPages", field("integer", "pages the epoch has in all (this call's, by default)")},
                                 {"fence", field("integer", "device pages: the written fence's value once they "
                                                            "are written")},
                                 {"pages", json{{"type", "array"},
                                                {"description", "{chunk, op: add|replace|remove, offset, bytes, "
                                                                "bounds: [minx, miny, minz, maxx, maxy, maxz], "
                                                                "ptpTime}, or device: {first, count} in place of "
                                                                "offset and bytes"},
                                                {"items", {{"type", "object"}}}}}},
                                {"name", "epoch", "pages"}),
                         streamCommit, true});
        tools.push_back({"stream_close", "Close a stream this session opened and remove its ring.",
                         object({{"name", field("string", "the stream")}}, {"name"}), streamClose});
        tools.push_back({"camera_set",
                         "Queue a camera with the PTP instant it was true at: a subscription's frame is drawn from "
                         "the pose interpolated at the frame's instant (the instant that also picks a live "
                         "stream's epoch). A camera that does not make a frustum is refused and counted.",
                         object({{"ptpTime", field("integer", "the instant, nanoseconds (the live streams' timebase)")},
                                 {"pose", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                               {"description", "camera to world, sixteen numbers row by row, "
                                                               "looking down -z with +y up"}}},
                                 {"position", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                   {"description", "or where it stands (x y z)"}}},
                                 {"rotation", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                   {"description", "and how it turns: a unit quaternion x y z w"}}},
                                 {"focal", field("number", "focal length, mm")},
                                 {"haperture", field("number", "horizontal aperture, mm (24.576)")},
                                 {"vaperture", field("number", "vertical aperture, mm")},
                                 {"apertureOffset", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                         {"description", "the window off the axis, mm, as "
                                                                         "UsdGeomCamera's offsets"}}},
                                 {"fx", field("number", "or intrinsics in pixels: focal length")},
                                 {"fy", field("number", "the same, vertically (square pixels: equal to fx)")},
                                 {"cx", field("number", "principal point, pixels from the left")},
                                 {"cy", field("number", "principal point, pixels from the top")},
                                 {"resolution", json{{"type", "array"}, {"items", {{"type", "number"}}},
                                                     {"description", "[width, height] the pixels are of"}}},
                                 {"near", field("number", "near clipping plane, scene units")},
                                 {"far", field("number", "far clipping plane, scene units")}},
                                {"ptpTime"}),
                         cameraSet, true});
        tools.push_back({"render_subscribe",
                         "Draw the open stage at a frame rate and hand each frame's AOVs to another process as they "
                         "lie on the device: shared memory both devices map, a fence the engine raises to the frame "
                         "number, one the subscriber raises when it is done with a frame. Answers what to open.",
                         object({{"aovs", json{{"type", "array"},
                                               {"description", "names or {name, format}: color (rgba32f, rgba16f, "
                                                               "rgba8), alpha, depth (r32f, r16f), normal, Neye "
                                                               "(rgba32f, rgba16f), primId, instanceId, elementId "
                                                               "(r32u), CryptoObject00..02 (rgba32f)"}}},
                                 {"width", field("integer", "pixels across")},
                                 {"height", field("integer", "pixels down")},
                                 {"slots", field("integer", "frames the ring holds, 2 to 8 (3)")},
                                 {"sync", field("string", "fence (default: the device waits for the subscriber's "
                                                          "release) or poll (a frame is skipped instead)")},
                                 {"rate", field("string", "frames a second: 30 or \"30000/1001\" (30)")},
                                 {"timebase", field("string", "utc (default, the system clock) or tai: what a "
                                                              "frame's instant is counted in")},
                                 {"camera", field("string", "a stage camera to draw from until camera_set")},
                                 {"time", field("number", "USD time code")},
                                 {"maxInFlight", field("integer", "frames on the device before one is skipped (2)")},
                                 {"stage", field("string", "open this stage first")}},
                                {"aovs", "width", "height"}),
                         renderSubscribe});
        tools.push_back({"render_unsubscribe", "Stop the subscription's frames and remove its ring. Answers what "
                                               "the frames did.",
                         object({}), renderUnsubscribe});
        tools.push_back({"subscription_status",
                         "What the subscription's frames did: drawn, late, skipped, the host's waits a frame, the "
                         "cameras queued and refused.",
                         object({}), subscriptionStatus});
        return tools;
    }();
    return table;
}

}   // namespace athenea::mcp
