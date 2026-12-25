// Copyright (c) 2026 jesus luque.
//
// `athenea convert` and `athenea render --stage`: USD in and out.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "Commands.h"
#include "athenea/core/Platform.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "athenea/io/Exr.h"
#include "athenea/io/Readers.h"
#include "athenea/lod/Athc.h"
#include "athenea/render/Discovery.h"
#include "athenea/scene/Asg.h"
#include "athenea/scene/GpuClouds.h"
#include "athenea/usd/Export.h"
#include "athenea/usd/StageRenderer.h"

namespace athenea::cli {

namespace {

/// A path traced image's progress as a line on the error stream: redrawn in
/// place twice a second on a terminal, written every ten seconds anywhere
/// else, and once more when the image holds its total.
class ProgressLine {
public:
    void report(const usd::RenderProgress& at) {
        const auto now = std::chrono::steady_clock::now();
        if (at.pass <= 1) {
            start_ = now;   // an image's first pass: the time and what is left are this image's
            last_ = now - std::chrono::hours(1);
            ++image_;
        }
        const bool whole = at.paths >= at.total;
        const double every = terminal_ ? 0.5 : 10.0;
        if (!whole && std::chrono::duration<double>(now - last_).count() < every) {
            return;
        }
        last_ = now;
        const double took = std::chrono::duration<double>(now - start_).count();
        char line[200];
        int n = std::snprintf(line, sizeof(line), "stage: %u of %u paths a pixel, pass %u, %.1f s", at.paths, at.total,
                              at.pass, took);
        if (images_ > 1 && n > 0 && static_cast<size_t>(n) < sizeof(line)) {
            n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), ", image %u of %u", image_, images_);
        }
        if (!whole && at.paths > 0 && n > 0 && static_cast<size_t>(n) < sizeof(line)) {
            const double left = took * static_cast<double>(at.total - at.paths) / static_cast<double>(at.paths);
            std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), ", about %.1f s left", left);
        }
        if (terminal_) {
            std::fprintf(stderr, "\r%s\x1b[K%s", line, whole ? "\n" : "");
        } else {
            std::fprintf(stderr, "%s\n", line);
        }
        std::fflush(stderr);
    }
    void setImages(uint32_t images) { images_ = images; }

private:
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_ = start_;
    bool terminal_ = platform::errorIsTerminal();
    uint32_t image_ = 0, images_ = 1;
};

} // namespace

void addConvert(CLI::App& app) {
    struct Options {
        std::string input, output, prim;
        unsigned degree = 3;
        double rotateX = 0.0;
        bool noCamera = false;
        uint32_t chunkSplats = uint32_t{1} << 16;
        float maxGroupFraction = 0.5F;
        float mostMergedOpacity = 5.0F;
        AthzConvertOptions athz;
    };
    auto o = std::make_shared<Options>();
    auto* cmd = app.add_subcommand("convert",
                                   "a splat file into a USD ParticleField stage, or into a .athc or .athz with levels "
                                   "of detail; a .athz back into a .athc or an SPZ");
    cmd->add_option("input", o->input,
                    ".ply / .splat / .spz / .sog / meta.json / .asg, or a USD ParticleField (.usd / .usda / .usdc) "
                    "into a .athc; .athc / .athz / .usd into .athz")
        ->required();
    cmd->add_option("--prim", o->prim, "a USD input: the ParticleField (the stage's first by default)");
    cmd->add_option("output", o->output, ".usda / .usdc / .usd / .athc / .athz / .spz")->required();
    cmd->add_option("--athz-run", o->athz.run, ".athz: elements a run (32 to 256, by 32)");
    cmd->add_option("--athz-page-runs", o->athz.pageRuns, ".athz: runs a page");
    cmd->add_option("--athz-table-log", o->athz.tableLog, ".athz: log2 of a rANS table (9 to 12)");
    cmd->add_flag("--athz-raw", o->athz.raw, ".athz: every plane raw bit-packed, no rANS");
    cmd->add_option("--spz-version", o->athz.spzVersion, ".spz from a .athz: 3 (gzip) or 4 (ZSTD)");
    cmd->add_option("--athz-transfer", o->athz.transfer, ".athz: a TX transfer lossless, or cpca (lossy, layer T)");
    cmd->add_option("--transfer-basis", o->athz.transferBasis, ".athz with --athz-transfer cpca: the CPCA basis");
    cmd->add_flag("--athz-skinned", o->athz.skinned, ".athz from a skinned ParticleField: its rig and every frame's "
                                                     "joints as layer K");
    cmd->add_option("--chunk-splats", o->chunkSplats, ".athc: splats per streamed chunk");
    cmd->add_option("--max-group-fraction", o->maxGroupFraction,
                    ".athc: the finest merged level holds at most this many groups per splat");
    cmd->add_option("--merged-opacity", o->mostMergedOpacity,
                    ".athc: the most a merged gaussian's opacity may be (over 1: the harder kernel)")
        ->check(CLI::Range(0.01F, 5.0F));
    cmd->add_option("--degree", o->degree, "harmonic degree cap 0..3");
    cmd->add_option("--rotate-x", o->rotateX, "turn the cloud about x (COLMAP clouds: 180)");
    cmd->add_flag("--no-camera", o->noCamera, "do not add /World/Camera");
    cmd->callback([o] {
        o->athz.degree = o->degree;
        o->athz.chunkSplats = o->chunkSplats;
        if (convertWithAthz(o->input, o->output, o->athz)) {
            return;
        }
        auto device = gpu::Device::create();
        if (!device) {
            cli::fail(device.error());
        }
        gpu::ShaderLibrary library(*device);
        auto loader = scene::CloudLoader::create(library);
        if (!loader) {
            cli::fail(loader.error());
        }
        if (lod::isAthc(o->output)) {
            if (o->rotateX != 0.0) {
                std::fprintf(stderr, "a .athc keeps the cloud as it is: turn it where it is used\n");
                throw CLI::RuntimeError(1);
            }
            // A USD ParticleField is repacked with everything it carries --
            // material, transfer, open directions, curvature (packed, bit 6).
            const std::string ext = std::filesystem::path(o->input).extension().string();
            const bool fromUsd = ext == ".usd" || ext == ".usda" || ext == ".usdc";
            auto splats = fromUsd ? usd::uploadParticleField(library, *loader, o->input, o->prim)
                                  : scene::loadSplatFile(*loader, o->input, o->degree);
            if (splats) {
                if (auto packed = scene::packCurvature(library, *splats); !packed) {
                    cli::fail(packed.error());
                }
            }
            auto builder = splats ? lod::LodBuilder::create(library) : Result<lod::LodBuilder>(splats.error());
            if (!builder) {
                cli::fail(builder.error());
            }
            lod::LodBuildSettings settings;
            settings.chunkSplats = o->chunkSplats;
            settings.maxGroupFraction = o->maxGroupFraction;
            settings.mostMergedOpacity = o->mostMergedOpacity;
            auto built = builder->build(*splats, settings);
            auto written = built ? lod::writeAthc(**device, *built, o->output) : Result<void>(built.error());
            if (!written) {
                cli::fail(written.error());
            }
            out("wrote %s\n", o->output.c_str());
            return;
        }
        if (scene::isAsg(o->input)) {
            // ANCHORED SURFEL GAUSSIANS: decoded on the device, everything they
            // carry written with them.
            auto asg = scene::decodeAsg(library, o->input);
            if (!asg) {
                cli::fail(asg.error());
            }
            gpu::Device& dev = **device;
            auto ids = asg->crypto.readAll<uint32_t>(dev);
            auto thin = asg->thinWalled.readAll<int32_t>(dev);
            auto direct = asg->direct.readAll<float>(dev);
            auto indirect = asg->indirect.readAll<float>(dev);
            auto bits = asg->shadowBits.readAll<int32_t>(dev);
            for (auto* failed : {ids ? nullptr : &ids.error(), thin ? nullptr : &thin.error(),
                                 direct ? nullptr : &direct.error(), indirect ? nullptr : &indirect.error(),
                                 bits ? nullptr : &bits.error()}) {
                if (failed != nullptr) cli::fail(*failed);
            }
            usd::DeviceSplatRecords records;
            records.source = o->input;
            records.count = asg->count;
            records.encoding = asg->encoding;
            records.records = asg->records;
            records.linear = asg->linear;
            usd::ExportOptions options;
            options.addCamera = !o->noCamera;
            options.rotateXDegrees = o->rotateX;
            options.linear = asg->linear;
            options.relight = asg->relight;
            options.metersPerUnit = asg->metersPerUnit;
            options.ior = asg->ior;
            options.cryptoManifest = asg->cryptoManifest;
            options.cryptoObject = *ids;
            options.thinWalled = *thin;
            if (asg->directCount != 0) {
                options.transferDirect = *direct;
                options.transferCoefficients = asg->directCount;
            }
            if (asg->indirectCount != 0) {
                options.transferIndirect = *indirect;
            }
            if (asg->shadowWords != 0) {
                options.shadowBits = *bits;
                options.shadowWords = asg->shadowWords;
            }
            if (auto written = usd::writeParticleFieldStage(library, records, o->output, options); !written) {
                cli::fail(written.error());
            }
            out("wrote %s: %u gaussians from %u anchors\n", o->output.c_str(), asg->count, asg->anchors);
            return;
        }
        auto raw = scene::readSplatRecords(*loader, o->input, o->degree);
        if (!raw) {
            cli::fail(raw.error());
        }
        usd::ExportOptions options;
        options.maxDegree = o->degree;
        options.addCamera = !o->noCamera;
        // metersPerUnit stays 1: no splat file says what its unit is, and a
        // capture's scale is taken as metres (operations.md, 2.4).
        options.rotateXDegrees = o->rotateX;
        if (auto written = usd::writeParticleFieldStage(library, *raw, o->output, options); !written) {
            cli::fail(written.error());
        }
        out("wrote %s\n", o->output.c_str());
    });
}

void addStage(CLI::App& app) {
    struct Options {
        std::string stage, camera, output = "out.exr", size = "1920x1080", technique = "raster",
                    visibility = "automatic", renderSettings;
        double time = 0.0;
        std::vector<double> eye, target, up{0.0, 1.0, 0.0};
        // 0: the near plane the camera derives from how far it stands.
        double focal = 35.0, nearZ = 0.0, farZ = 100000.0;
        double fStop = 0.0, focus = 0.0;
        uint32_t frames = 1;
        uint32_t equirect = 0, equirectFace = 0;
        bool noReadback = false;
        double drift = 0.0;
        uint32_t pathSamples = 1, pathBounces = 1, pathTotal = 1, motionBuckets = 4, refine = 0;
        technique::PathLimits pathLimits;
        bool quiet = false;
        std::string shutter;
        std::vector<std::string> variants;
        std::vector<std::string> splatOverrides;
        std::vector<std::string> splatOverrideMaps;
        uint32_t lightSamples = 1;
        std::string lightChoice;
        float rayMargin = 0.0F;
        uint32_t lodBudget = 0;   ///< the most gaussians a frame's levels of detail draw (0: no limit)
        std::string volumeFilter;
        uint32_t meshLightSamples = 0;
        bool     noMeshLights = false;
        bool denoise = false, frameAll = false, splatShadows = false, defaultLights = false;
        bool transferIndirect = true;
        bool splatDisplayBlend = false;
        bool splatReflections = false;
        bool cloudShadows = true;
        bool domePrefiltered = true;
        bool screenSpaceReflections = false;
        bool skyOcclusion = false;
        bool screenSpaceRefraction = false;
        uint32_t meshAntialias = 4;
        bool antialias = true;
        uint32_t splatView = 0;
        uint32_t cloudShadowTexels = 1024;
        uint32_t cloudShadowTerms = 0;
        double cloudShadowDensity = 1.0;
        std::string lightState;
        std::vector<std::string> lightLevels;   ///< group=level
        std::string cameras;                    ///< a file of views, one a line
        uint32_t turntable = 0;                 ///< views around --target
        std::vector<std::string> mattes;        ///< NAME=PRIMPATH: a matte of the prims at or under a path
    };
    auto o = std::make_shared<Options>();
    auto* cmd = app.add_subcommand("stage", "render a USD stage through the engine's Hydra delegate");
    cmd->add_option("stage", o->stage, ".usd / .usda / .usdc")->required();
    cmd->add_option("--camera", o->camera, "camera prim path (default: the first)");
    cmd->add_option("--time", o->time, "USD time code");
    cmd->add_option("--size", o->size, "WIDTHxHEIGHT");
    cmd->add_option("--technique", o->technique, "raster | rt (the delegate's athenea:technique setting)");
    cmd->add_option("--visibility", o->visibility, "how meshes are seen: automatic | raster | rays | bvh");
    cmd->add_option("--path-samples", o->pathSamples, "rt: paths a pixel each pass");
    cmd->add_option("--path-bounces", o->pathBounces, "rt: bounces after the first hit");
    cmd->add_option("--path-total", o->pathTotal, "rt: paths a pixel the image is drawn until it holds");
    cmd->add_option("--roulette-depth", o->pathLimits.rouletteDepth,
                    "rt: bounces before Russian roulette may end a dim path (0: never)");
    cmd->add_option("--diffuse-bounces", o->pathLimits.diffuse, "rt: diffuse bounces a path may take at most");
    cmd->add_option("--glossy-bounces", o->pathLimits.glossy, "rt: glossy and specular bounces at most");
    cmd->add_option("--transmission-bounces", o->pathLimits.transmission, "rt: transmissions at most");
    cmd->add_option("--volume-bounces", o->pathLimits.volume, "rt: scatterings in a medium at most");
    cmd->add_flag("--quiet", o->quiet, "rt: no progress line on the error stream as the image gathers");
    cmd->add_option("--ray-margin", o->rayMargin, "rt: how far a ray leaves a surface, as a share of its distance from the origin");
    cmd->add_flag("--denoise", o->denoise, "rt: denoise the image once it holds its total (OIDN)");
    cmd->add_flag("--default-lights", o->defaultLights,
                  "a dome and a sun in the session layer, for a stage that brings no lights "
                  "(what athenea view offers)");
    cmd->add_option("--shutter", o->shutter,
                    "OPEN:CLOSE in frames, for a camera of our own (--eye): what a cloud's motion "
                    "blur is integrated over. A stage camera's own shutter is taken without it");
    cmd->add_option("--variant", o->variants,
                    "a variant selection, as USD writes one in a path: /World{clip=air_fly_A0}. "
                    "Repeatable, applied in order, in the session layer");
    cmd->add_option("--light-state", o->lightState,
                    "the stage's light state whose levels its lamp groups take (athenea:lightState)");
    cmd->add_option("--light-level", o->lightLevels,
                    "GROUP=LEVEL: a lamp group's level over the state's (athenea:lightLevel:GROUP). Repeatable")
        ->allow_extra_args(false);
    cmd->add_option("--splat-override", o->splatOverrides,
                    "PRIM=METALLIC,ROUGHNESS,TRANSMISSION[,R,G,B[,REPLACE]]: what the gaussians that came from "
                    "PRIM (a path the cloud's Cryptomatte manifest names, or * for all of them) are "
                    "made of in this frame; -1 leaves a value as the gaussian carries it, and REPLACE 1 makes "
                    "R,G,B the colour instead of a tint on it. Repeatable");
    cmd->add_option("--splat-override-map", o->splatOverrideMaps,
                    "PRIM:KEY=VALUE[,KEY=VALUE...]: images laid on PRIM's gaussians by three planes. Keys: "
                    "albedo, roughness, normal (files), scale (metres a repeat, 1), rotate (degrees, 0), "
                    "sharpness (4), normal-strength (1), mode (replace or multiply; replace). Combines with "
                    "--splat-override on the same prim. Repeatable");
    cmd->add_option("--motion-buckets", o->motionBuckets,
                    "rt: shutter slices for motion blur, 1 to 8 (the shutter is the camera's)");
    cmd->add_option("--refine", o->refine, "subdivision surfaces refined this many levels (0: the control mesh)");
    cmd->add_option("--light-samples", o->lightSamples, "samples per light per pixel");
    cmd->add_option("--light-choice", o->lightChoice,
                    "rt: what a path's one light a vertex is chosen by (athenea:lightChoice)")
        ->check(CLI::IsMember({"power", "reach", "seen"}));
    cmd->add_option("--lod-budget", o->lodBudget,
                    "levels of detail: the most gaussians a frame draws; over it the cut goes coarser until it fits (0: no limit)");
    cmd->add_option("--volume-filter", o->volumeFilter,
                    "rt: how a volume's density is looked up between voxels (athenea:volumeFilter)")
        ->check(CLI::IsMember({"trilinear", "nearest", "stochastic"}));
    cmd->add_option("--mesh-light-samples", o->meshLightSamples,
                    "raster: samples a pixel drawn from the mesh lights (0: closed form)");
    cmd->add_flag("--no-mesh-lights", o->noMeshLights, "emitting meshes are not clustered into lights");
    cmd->add_flag("--splat-shadows", o->splatShadows,
                  "a relit cloud shadows itself: one ray a splat against its own proxies");
    cmd->add_flag("--splat-reflections", o->splatReflections,
                  "rt: a gaussian reflects the cloud it belongs to rather than only the prepared sky, "
                  "at one ray each -- a collar under a glass ball reflects the ball");
    cmd->add_flag("--splat-display-blend", o->splatDisplayBlend,
                  "raster: splats blended as a standard viewer blends them, sRGB values summed "
                  "(athenea:splatDisplayBlend)");
    cmd->add_flag("!--no-transfer-indirect", o->transferIndirect,
                  "a cloud that carries a transfer is drawn without the indirect half of it -- the "
                  "light it bounced off the scene it was converted in (it is added by default), so "
                  "what that half is worth can be seen on the same file");
    cmd->add_option("--splat-view", o->splatView,
                    "a parameter of the gaussians drawn in place of their light (athenea:splatView: 1 albedo, "
                    "6 normal, 7 opacity, 9 sky visibility, 10 bounce, ...; 0 the light)")
        ->check(CLI::Range(0, 15));
    cmd->add_flag("!--no-antialias", o->antialias,
                  "every ray through the middle of its pixel: a gathered frame is not averaged over "
                  "the pixel's area (it is by default)");
    cmd->add_flag("!--no-cloud-shadows", o->cloudShadows,
                  "the frame's clouds do not shadow its meshes (they do by default: a map from each "
                  "light, no ray, so it works where nothing can be traced)");
    cmd->add_flag("--sky-occlusion", o->skyOcclusion,
                  "raster: the domes take a few rays to what stands between a surface and the sky "
                  "(athenea:skyOcclusion)");
    cmd->add_flag("--screen-space-reflections", o->screenSpaceReflections,
                  "raster: the meshes that reflect show the frame's meshes along their reflection "
                  "(athenea:screenSpaceReflections)");
    cmd->add_flag("--screen-space-refraction", o->screenSpaceRefraction,
                  "raster: a transmitting mesh shows the frame drawn without it, bent at its faces "
                  "(athenea:screenSpaceRefraction)");
    cmd->add_option("--mesh-antialias", o->meshAntialias,
                    "raster: the meshes' edges resolved from this many samples a pixel, 4, 8 or 16; 0 draws "
                    "one sample a pixel (athenea:meshAntialias)")
        ->check(CLI::IsMember(std::vector<uint32_t>{0, 4, 8, 16}));
    cmd->add_flag("!--no-dome-prefilter", o->domePrefiltered,
                  "raster: a dome lights a mesh by one sample a pixel and a shadow ray, as it used to (by "
                  "default it is read prefiltered: no sample, no ray, no grain)");
    cmd->add_option("--cloud-shadow-texels", o->cloudShadowTexels,
                    "texels a side of that map, per light (1024)");
    cmd->add_option("--cloud-shadow-density", o->cloudShadowDensity,
                    "what the cloud's optical depth is multiplied by: 1 is what its opacity says, "
                    "less lets light through it, more darkens it");
    cmd->add_option("--cloud-shadow-terms", o->cloudShadowTerms,
                    "terms a texel keeps: 1 the total optical depth (a floor under a cloud), 3/5/7 "
                    "with Fourier pairs so a cloud shadows itself. 0: chosen by what receives");
    cmd->add_option("--eye", o->eye, "a camera of its own at x y z (with --target), not one on the stage")->expected(3);
    cmd->add_option("--target", o->target, "where that camera looks")->expected(3);
    cmd->add_option("--up", o->up, "its up vector")->expected(3);
    cmd->add_flag("--frame-all", o->frameAll,
                  "a camera of its own framing what the stage draws, as athenea view opens (the default on a stage "
                  "without cameras)");
    cmd->add_option("--focal", o->focal, "its focal length, mm (24.576 mm aperture)");
    cmd->add_option("--fstop", o->fStop,
                    "its diaphragm: depth of field at --focus (0 is a pinhole). The raster spreads each "
                    "splat by its circle of confusion; the path tracer samples the disk");
    cmd->add_option("--focus", o->focus, "the depth in focus, scene units");
    cmd->add_option("--near", o->nearZ, "its near clipping distance");
    cmd->add_option("--far", o->farZ, "its far clipping distance");
    cmd->add_option("-o,--output", o->output, "EXR path");
    cmd->add_option("--matte", o->mattes,
                    "NAME=PRIMPATH (repeatable): beside each image written, the matte of the prims at or under "
                    "PRIMPATH from the frame's Cryptomatte -- what they cover of each pixel, in every channel -- as "
                    "<image>_matte_NAME.exr");
    cmd->add_option("--equirect", o->equirect,
                    "a panorama WIDTH pixels wide (height WIDTH/2) from the camera's position and orientation");
    cmd->add_option("--equirect-face", o->equirectFace,
                    "the cube faces a panorama is gathered from, pixels a side (0: WIDTH/4)");
    cmd->add_option("--render-settings", o->renderSettings,
                    "a UsdRenderSettings prim: render its products, each var a layer of its EXR, and stop");
    cmd->add_option("--frames", o->frames,
                    "render this many times and print the time a frame takes (Hydra sync, drawing and the readback)");
    cmd->add_flag("--no-readback", o->noReadback,
                  "with --frames: time the frames as a host that keeps the image on the device sees them -- "
                  "drawn and waited for, not read back; the last frame is read for the output");
    cmd->add_option("--cameras", o->cameras,
                    "a file of views, one a line: NAME EX EY EZ TX TY TZ [UX UY UZ] (# starts a comment). "
                    "The stage is loaded once and each view written to -o's directory as NAME.exr, with "
                    "this command's lens, size and technique");
    cmd->add_option("--turntable", o->turntable,
                    "N views around --target, the first from --eye, each turned 360/N degrees about --up, "
                    "written to -o's directory as f_0000.exr ... from one load of the stage");
    cmd->add_option("--drift", o->drift,
                    "with --frames and a camera of its own: move it this far along its own x axis every frame, "
                    "back and forth, so each frame sees a new view");
    cmd->callback([o] {
        uint32_t width = 0, height = 0;
        if (std::sscanf(o->size.c_str(), "%ux%u", &width, &height) != 2) {
            std::fprintf(stderr, "--size wants WIDTHxHEIGHT\n");
            throw CLI::RuntimeError(1);
        }
        auto renderer = usd::StageRenderer::open(o->stage);
        if (!renderer) {
            cli::fail(renderer.error());
        }
        for (const std::string& selection : o->variants) {
            if (auto set = (*renderer)->setVariantSelection(selection); !set) {
                cli::fail(set.error());
            }
        }
        if (auto set = (*renderer)->setMeshVisibility(o->visibility); !set) {
            cli::fail(set.error());
        }
        (*renderer)->setPathSamples(o->pathSamples);
        (*renderer)->setPathBounces(o->pathBounces);
        (*renderer)->setPathLimits(o->pathLimits);
        (*renderer)->setPathTotal(o->pathTotal);
        auto progress = std::make_shared<ProgressLine>();
        if (!o->quiet && platform::env("ATHENEA_PROGRESS") != "0") {
            (*renderer)->setProgress([progress](const usd::RenderProgress& at) { progress->report(at); });
        }
        if (o->rayMargin > 0.0F) (*renderer)->setRayMargin(o->rayMargin);
        (*renderer)->setDenoise(o->denoise);
        (*renderer)->setMotionBuckets(o->motionBuckets);
        if (!o->shutter.empty()) {
            double open = 0.0;
            double close = 0.0;
            if (std::sscanf(o->shutter.c_str(), "%lf:%lf", &open, &close) != 2) {
                std::fprintf(stderr, "--shutter wants OPEN:CLOSE, in frames\n");
                throw CLI::RuntimeError(1);
            }
            (*renderer)->setShutter(open, close);
        }
        (*renderer)->setRefineLevel(o->refine);
        (*renderer)->setLightSamples(o->lightSamples);
        if (!o->lightChoice.empty()) {
            (*renderer)->setLightChoice(o->lightChoice);
        }
        (*renderer)->setLodBudget(o->lodBudget);
        if (!o->volumeFilter.empty()) {
            (*renderer)->setVolumeFilter(o->volumeFilter);
        }
        (*renderer)->setMeshLightSamples(o->meshLightSamples);
        (*renderer)->setMeshLights(!o->noMeshLights);
        (*renderer)->setSplatShadows(o->splatShadows);
        (*renderer)->setSplatTransferIndirect(o->transferIndirect);
        (*renderer)->setSplatDisplayBlend(o->splatDisplayBlend);
        (*renderer)->setSplatReflections(o->splatReflections);
        (*renderer)->setCloudShadows(o->cloudShadows);
        (*renderer)->setDomePrefiltered(o->domePrefiltered);
        (*renderer)->setScreenSpaceReflections(o->screenSpaceReflections);
        (*renderer)->setSkyOcclusion(o->skyOcclusion);
        (*renderer)->setScreenSpaceRefraction(o->screenSpaceRefraction);
        (*renderer)->setMeshAntialias(o->meshAntialias);
        (*renderer)->setCloudShadowResolution(o->cloudShadowTexels);
        (*renderer)->setCloudShadowTerms(o->cloudShadowTerms);
        (*renderer)->setCloudShadowDensity(static_cast<float>(o->cloudShadowDensity));
        (*renderer)->setAntialias(o->antialias);
        if (o->splatView != 0) {
            (*renderer)->setSplatView(o->splatView);
        }
        // The lamps: a state, and levels over it (usd/LightGroups.h).
        if (!o->lightState.empty()) {
            (*renderer)->setLightState(o->lightState);
        }
        for (const std::string& said : o->lightLevels) {
            const size_t equals = said.find('=');
            char* end = nullptr;
            const float level = equals == std::string::npos ? 0.0F : std::strtof(said.c_str() + equals + 1, &end);
            if (equals == std::string::npos || equals == 0 || end == said.c_str() + equals + 1 || *end != '\0') {
                std::fprintf(stderr, "stage: --light-level %s: write it GROUP=LEVEL\n", said.c_str());
                throw CLI::RuntimeError(kExitFailure);
            }
            const std::string group = said.substr(0, equals);
            const auto& groups = (*renderer)->lightRig().groups;
            if (std::none_of(groups.begin(), groups.end(), [&](const usd::LightGroup& g) { return g.name == group; })) {
                std::fprintf(stderr, "stage: --light-level: the stage carries no light group '%s'\n", group.c_str());
                throw CLI::RuntimeError(kExitFailure);
            }
            (*renderer)->setLightLevel(group, level);
        }
        if (!(*renderer)->lightRig().empty()) {
            std::string said;
            for (const auto& [group, level] : (*renderer)->lightLevels()) {
                said += " " + group + " " + std::to_string(level).substr(0, 4);
            }
            out("stage: lamps%s%s:%s\n", o->lightState.empty() ? "" : " in state ", o->lightState.c_str(),
                        said.c_str());
        }
        if (o->defaultLights) {
            if (auto lit = (*renderer)->setDefaultLights(true); !lit) {
                cli::fail(lit.error());
            }
        }
        if (!o->renderSettings.empty()) {
            const std::filesystem::path directory =
                o->output.empty() ? std::filesystem::path() : std::filesystem::path(o->output).parent_path();
            auto written = (*renderer)->renderProducts(o->renderSettings, o->time, directory);
            if (!written) {
                cli::fail(written.error());
            }
            for (const std::filesystem::path& file : *written) {
                out("wrote %s\n", file.string().c_str());
            }
            return;
        }
        std::optional<render::Camera> own;
        if (o->eye.size() == 3 && o->target.size() == 3) {
            render::Camera camera = render::Camera::lookingAt({o->eye[0], o->eye[1], o->eye[2]},
                                                              {o->target[0], o->target[1], o->target[2]},
                                                              {o->up[0], o->up[1], o->up[2]});
            camera.lens.focal = o->focal;
            camera.lens.fStop = o->fStop;
            camera.lens.focusDistance = o->focus;
            if (o->nearZ > 0.0) {
                camera.lens.nearZ = o->nearZ;
            }
            camera.lens.farZ = o->farZ;
            own = camera;
        } else if (o->frameAll || (o->camera.empty() && (*renderer)->cameras().empty())) {
            auto framed = (*renderer)->framingCamera(o->time, o->focal, o->technique);
            if (!framed) {
                cli::fail(framed.error());
            }
            own = *framed;
            // Said, for whoever wants to look at the stage from somewhere near: where the framing camera
            // stands, and the middle of what the stage draws.
            if (auto box = (*renderer)->bounds(); box && box->has_value()) {
                const auto& b = **box;
                const auto& m = framed->cameraToWorld;
                out("framed: eye %g %g %g target %g %g %g up %g %g %g\n", m.at(0, 3), m.at(1, 3), m.at(2, 3),
                            0.5 * (static_cast<double>(b.min[0]) + b.max[0]), 0.5 * (static_cast<double>(b.min[1]) + b.max[1]),
                            0.5 * (static_cast<double>(b.min[2]) + b.max[2]), m.at(0, 1), m.at(1, 1), m.at(2, 1));
            }
        }
        if (!o->splatOverrides.empty() || !o->splatOverrideMaps.empty()) {
            // The manifest is the cloud's, known once the stage has been
            // committed and a matte asked of it: one small frame that asks,
            // then the rows by prim, and the frames after ask for nothing.
            (*renderer)->requestOutputs({"CryptoObject00"});
            auto warm = own ? (*renderer)->render(*own, o->time, 16, 16, "raster")
                            : (*renderer)->render(o->camera, o->time, 16, 16, "raster");
            if (!warm) {
                cli::fail(warm.error());
            }
            const std::map<std::string, uint32_t> manifest = (*renderer)->cryptoManifest();
            (*renderer)->requestOutputs({});
            // One row a prim: what --splat-override said and what
            // --splat-override-map laid on it go in the same one.
            std::map<uint32_t, render::SplatOverride> rows;
            std::set<uint32_t> told;   // prims --splat-override named
            for (const std::string& said : o->splatOverrides) {
                const size_t equals = said.rfind('=');
                std::array<float, 7> v{-1.0F, -1.0F, -1.0F, 1.0F, 1.0F, 1.0F, 0.0F};
                const int read = equals == std::string::npos
                                     ? 0
                                     : std::sscanf(said.c_str() + equals + 1, "%f,%f,%f,%f,%f,%f,%f", &v[0],
                                                   &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]);
                if (read != 3 && read != 6 && read != 7) {
                    std::fprintf(stderr, "--splat-override wants PRIM=METALLIC,ROUGHNESS,TRANSMISSION[,R,G,B[,REPLACE]]\n");
                    throw CLI::RuntimeError(1);
                }
                const std::string prim = said.substr(0, equals);
                size_t matched = 0;
                for (const auto& [path, id] : manifest) {
                    if (prim != "*" && path != prim) {
                        continue;
                    }
                    render::SplatOverride& row = rows[id];
                    row.id = id;
                    row.metallic = v[0];
                    row.roughness = v[1];
                    row.transmission = v[2];
                    row.tint = {v[3], v[4], v[5]};
                    row.replaceColour = v[6] > 0.5F;
                    told.insert(id);
                    ++matched;
                }
                if (matched == 0) {
                    std::fprintf(stderr, "--splat-override: no cloud names '%s' in its Cryptomatte manifest\n",
                                 prim.c_str());
                    throw CLI::RuntimeError(1);
                }
            }
            for (const std::string& said : o->splatOverrideMaps) {
                const size_t colon = said.find(':');
                if (colon == std::string::npos || colon == 0) {
                    std::fprintf(stderr, "--splat-override-map wants PRIM:KEY=VALUE[,KEY=VALUE...]\n");
                    throw CLI::RuntimeError(1);
                }
                const std::string prim = said.substr(0, colon);
                render::SplatOverride laid;
                std::optional<bool> replace;
                size_t from = colon + 1;
                while (from < said.size()) {
                    const size_t comma = std::min(said.find(',', from), said.size());
                    const std::string pair = said.substr(from, comma - from);
                    from = comma + 1;
                    const size_t eq = pair.find('=');
                    if (eq == std::string::npos) {
                        std::fprintf(stderr, "--splat-override-map: '%s' is not KEY=VALUE\n", pair.c_str());
                        throw CLI::RuntimeError(1);
                    }
                    const std::string key = pair.substr(0, eq);
                    const std::string value = pair.substr(eq + 1);
                    const auto number = [&]() {
                        char* end = nullptr;
                        const float f = std::strtof(value.c_str(), &end);
                        if (end == value.c_str() || *end != '\0') {
                            std::fprintf(stderr, "--splat-override-map: %s wants a number, not '%s'\n",
                                         key.c_str(), value.c_str());
                            throw CLI::RuntimeError(1);
                        }
                        return f;
                    };
                    // A file named from the shell is relative to where the
                    // shell is; the texture store would look beside the stage.
                    const auto file = [&]() {
                        std::error_code missing;
                        return std::filesystem::exists(value, missing)
                                   ? std::filesystem::absolute(value).lexically_normal().string()
                                   : value;
                    };
                    if (key == "albedo") {
                        laid.albedoMap = file();
                    } else if (key == "roughness") {
                        laid.roughnessMap = file();
                    } else if (key == "normal") {
                        laid.normalMap = file();
                    } else if (key == "scale") {
                        laid.metresPerTile = number();
                        if (!(laid.metresPerTile > 0.0F)) {
                            std::fprintf(stderr, "--splat-override-map: scale must be over 0\n");
                            throw CLI::RuntimeError(1);
                        }
                    } else if (key == "rotate") {
                        laid.rotationDegrees = number();
                    } else if (key == "sharpness") {
                        laid.sharpness = number();
                    } else if (key == "normal-strength") {
                        laid.normalStrength = number();
                    } else if (key == "mode" && (value == "replace" || value == "multiply")) {
                        replace = value == "replace";
                    } else {
                        std::fprintf(stderr, "--splat-override-map: unknown key or value '%s'\n", pair.c_str());
                        throw CLI::RuntimeError(1);
                    }
                }
                if (!laid.hasMaps()) {
                    std::fprintf(stderr, "--splat-override-map: %s names no albedo, roughness or normal\n",
                                 prim.c_str());
                    throw CLI::RuntimeError(1);
                }
                size_t matched = 0;
                for (const auto& [path, id] : manifest) {
                    if (prim != "*" && path != prim) {
                        continue;
                    }
                    render::SplatOverride& row = rows[id];
                    row.id = id;
                    row.albedoMap = laid.albedoMap;
                    row.roughnessMap = laid.roughnessMap;
                    row.normalMap = laid.normalMap;
                    row.metresPerTile = laid.metresPerTile;
                    row.rotationDegrees = laid.rotationDegrees;
                    row.sharpness = laid.sharpness;
                    row.normalStrength = laid.normalStrength;
                    // A map is the colour unless said otherwise, here or by
                    // --splat-override's REPLACE.
                    if (replace) {
                        row.replaceColour = *replace;
                    } else if (!told.contains(id)) {
                        row.replaceColour = true;
                    }
                    ++matched;
                }
                if (matched == 0) {
                    std::fprintf(stderr, "--splat-override-map: no cloud names '%s' in its Cryptomatte manifest\n",
                                 prim.c_str());
                    throw CLI::RuntimeError(1);
                }
            }
            for (const auto& [id, row] : rows) {
                (*renderer)->setSplatOverride(row);
            }
        }
        // THE MATTES ASKED FOR (--matte NAME=PRIMPATH): the frames keep their
        // Cryptomatte, and after each a matte is the coverage of the ids whose
        // prims are at or under the path, summed on the device
        // (render::Discovery::matte) -- the same form `neural-scene render
        // --matte` gives of a found scene, so the two are compared as they are.
        std::optional<render::Discovery> matteTool;
        if (!o->mattes.empty()) {
            for (const std::string& said : o->mattes) {
                const size_t eq = said.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 >= said.size()) {
                    std::fprintf(stderr, "--matte takes NAME=PRIMPATH, not '%s'\n", said.c_str());
                    throw CLI::RuntimeError(kExitFailure);
                }
            }
            if (o->output.empty()) {
                std::fprintf(stderr, "--matte writes its mattes beside the image: say where with -o\n");
                throw CLI::RuntimeError(kExitFailure);
            }
            (*renderer)->requestOutputs({"CryptoObject00"});
            auto made = render::Discovery::create((*renderer)->library());
            if (!made) cli::fail(made.error());
            matteTool.emplace(std::move(*made));
        }
        const auto writeMattes = [&](const std::string& image, const std::vector<float>& depth) {
            if (!matteTool) {
                return;
            }
            auto layers = (*renderer)->displaySource("CryptoObject00");
            if (!layers) cli::fail(layers.error());
            if (layers->buffer == nullptr) {
                cli::fail(Error(ErrorCode::InvalidArgument, "the frame kept no Cryptomatte"));
            }
            const std::map<std::string, uint32_t> manifest = (*renderer)->cryptoManifest();
            const std::filesystem::path given = image;
            const std::string stem = (given.parent_path() / given.stem()).string();
            std::vector<std::pair<std::string, std::vector<uint32_t>>> mattes;
            for (const std::string& said : o->mattes) {
                const size_t eq = said.find('=');
                const std::string name = said.substr(0, eq);
                std::string path = said.substr(eq + 1);
                while (path.size() > 1 && path.back() == '/') path.pop_back();
                std::vector<uint32_t> ids;
                for (const auto& [prim, id] : manifest) {
                    if (path == "/" || prim == path ||
                        (prim.size() > path.size() && prim.compare(0, path.size(), path) == 0 && prim[path.size()] == '/')) {
                        ids.push_back(id);
                    }
                }
                if (ids.empty()) {
                    std::fprintf(stderr, "--matte %s: the frame names no prim at or under %s\n", said.c_str(), path.c_str());
                    throw CLI::RuntimeError(kExitFailure);
                }
                const auto before = std::find_if(mattes.begin(), mattes.end(), [&](const auto& m) { return m.first == name; });
                if (before != mattes.end()) {
                    before->second.insert(before->second.end(), ids.begin(), ids.end());
                } else {
                    mattes.emplace_back(name, std::move(ids));
                }
            }
            for (const auto& [name, ids] : mattes) {
                auto cover = matteTool->matte(*layers->buffer, width, height, ids);
                if (!cover) cli::fail(cover.error());
                auto floats = cover->readAll<float>((*renderer)->device());
                if (!floats) cli::fail(floats.error());
                const std::string to = stem + "_matte_" + name + ".exr";
                if (auto written = io::writeExr(to, width, height, *floats, depth); !written) {
                    cli::fail(written.error());
                }
                out("matte %s: %zu prims; wrote %s\n", name.c_str(), ids.size(), to.c_str());
            }
        };
        // Several views from one load: the stage, its textures, its kernels
        // and its acceleration structures are made by the first and reused by
        // the rest, so a view after the first costs its drawing.
        if (!o->cameras.empty() || o->turntable > 0) {
            const auto lensed = [&](const std::array<double, 3>& eye, const std::array<double, 3>& target,
                                    const std::array<double, 3>& up) {
                render::Camera camera = render::Camera::lookingAt({eye[0], eye[1], eye[2]},
                                                                  {target[0], target[1], target[2]},
                                                                  {up[0], up[1], up[2]});
                camera.lens.focal = o->focal;
                camera.lens.fStop = o->fStop;
                camera.lens.focusDistance = o->focus;
                if (o->nearZ > 0.0) {
                    camera.lens.nearZ = o->nearZ;
                }
                camera.lens.farZ = o->farZ;
                return camera;
            };
            std::vector<std::pair<std::string, render::Camera>> views;
            if (!o->cameras.empty()) {
                std::ifstream in(o->cameras);
                if (!in) {
                    std::fprintf(stderr, "stage: --cameras %s cannot be read\n", o->cameras.c_str());
                    throw CLI::RuntimeError(kExitFailure);
                }
                std::string line;
                uint32_t number = 0;
                while (std::getline(in, line)) {
                    ++number;
                    if (const size_t hash = line.find('#'); hash != std::string::npos) {
                        line.resize(hash);
                    }
                    std::istringstream words(line);
                    std::string name;
                    if (!(words >> name)) {
                        continue;
                    }
                    std::array<double, 3> eye{}, target{}, up{o->up[0], o->up[1], o->up[2]};
                    if (!(words >> eye[0] >> eye[1] >> eye[2] >> target[0] >> target[1] >> target[2])) {
                        std::fprintf(stderr, "stage: %s line %u: write NAME EX EY EZ TX TY TZ [UX UY UZ]\n",
                                     o->cameras.c_str(), number);
                        throw CLI::RuntimeError(kExitFailure);
                    }
                    std::array<double, 3> said{};
                    if (words >> said[0] >> said[1] >> said[2]) {
                        up = said;
                    }
                    views.emplace_back(name, lensed(eye, target, up));
                }
            } else {
                if (o->eye.size() != 3 || o->target.size() != 3) {
                    std::fprintf(stderr, "stage: --turntable turns --eye about --target; give both\n");
                    throw CLI::RuntimeError(kExitFailure);
                }
                // Rodrigues' rotation of the eye's offset about the up axis
                // through the target.
                const std::array<double, 3> t{o->target[0], o->target[1], o->target[2]};
                const std::array<double, 3> v{o->eye[0] - t[0], o->eye[1] - t[1], o->eye[2] - t[2]};
                const double un = std::sqrt(o->up[0] * o->up[0] + o->up[1] * o->up[1] + o->up[2] * o->up[2]);
                const std::array<double, 3> k{o->up[0] / un, o->up[1] / un, o->up[2] / un};
                const std::array<double, 3> up{o->up[0], o->up[1], o->up[2]};
                for (uint32_t i = 0; i < o->turntable; ++i) {
                    const double a = 2.0 * 3.14159265358979323846 * double(i) / double(o->turntable);
                    const double c = std::cos(a), sn = std::sin(a);
                    const double kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
                    const std::array<double, 3> kxv{k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2],
                                                    k[0] * v[1] - k[1] * v[0]};
                    std::array<double, 3> eye{};
                    for (int r = 0; r < 3; ++r) {
                        eye[r] = t[r] + v[r] * c + kxv[r] * sn + k[r] * kv * (1.0 - c);
                    }
                    char name[32];
                    std::snprintf(name, sizeof(name), "f_%04u", i);
                    views.emplace_back(name, lensed(eye, t, up));
                }
            }
            if (views.empty()) {
                std::fprintf(stderr, "stage: no view to render\n");
                throw CLI::RuntimeError(kExitFailure);
            }
            // -o names the directory: a path with an extension stands for the
            // directory it is in.
            std::filesystem::path directory(o->output);
            if (directory.has_extension()) {
                directory = directory.parent_path();
            }
            if (!directory.empty()) {
                std::error_code made;
                std::filesystem::create_directories(directory, made);
            }
            std::vector<double> took;
            progress->setImages(static_cast<uint32_t>(views.size()));
            for (const auto& [name, camera] : views) {
                const auto start = std::chrono::steady_clock::now();
                Result<usd::StageImage> view = (*renderer)->render(camera, o->time, width, height, o->technique);
                if (!view) {
                    cli::fail(view.error());
                }
                const std::filesystem::path file = directory / (name + ".exr");
                if (auto written = io::writeExr(file.string(), width, height, view->rgba, view->depth); !written) {
                    cli::fail(written.error());
                }
                took.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                out("wrote %s (%.0f ms)\n", file.string().c_str(), took.back());
                writeMattes(file.string(), view->depth);
            }
            if (took.size() > 1) {
                // The first view loads the stage and compiles; the rest are drawing.
                std::vector<double> steady(took.begin() + 1, took.end());
                std::sort(steady.begin(), steady.end());
                out("%zu views: first %.1f s; then median %.2f s, fastest %.2f s\n", took.size(),
                            took.front() / 1000.0, steady[steady.size() / 2] / 1000.0, steady.front() / 1000.0);
            }
            return;
        }
        // A panorama, asked for or said by the camera (athenea:projection).
        if (o->equirect > 0 || (!own && (*renderer)->cameraProjection(o->camera) == "equirectangular")) {
            const uint32_t across = o->equirect > 0 ? o->equirect : width;
            render::Camera centre;
            if (own) {
                centre = *own;
            } else {
                auto read = (*renderer)->stageCamera(o->camera, o->time);
                if (!read) {
                    cli::fail(read.error());
                }
                centre = *read;
            }
            const auto start = std::chrono::steady_clock::now();
            auto pano = (*renderer)->renderEquirect(centre, o->time, across, o->technique, o->equirectFace);
            if (!pano) {
                cli::fail(pano.error());
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const size_t pixels = size_t{pano->width} * pano->height;
            std::array<std::vector<uint32_t>, 5> planes;
            for (auto& plane : planes) plane.resize(pixels);
            for (size_t k = 0; k < pixels; ++k) {
                for (size_t c = 0; c < 4; ++c) planes[c][k] = std::bit_cast<uint32_t>(pano->rgba[k * 4 + c]);
                planes[4][k] = std::bit_cast<uint32_t>(pano->distance[k]);
            }
            const std::array<io::ExrChannel, 6> channels{{
                {"R", io::ExrChannelType::Half, planes[0]},
                {"G", io::ExrChannelType::Half, planes[1]},
                {"B", io::ExrChannelType::Half, planes[2]},
                {"A", io::ExrChannelType::Half, planes[3]},
                {"Z", io::ExrChannelType::Float, planes[4]},
                {"id", io::ExrChannelType::Uint, pano->ids},
            }};
            // The ids' names travel in the file, as JSON: {"/World/Sofa": 1234, ...}.
            std::string manifest = "{";
            for (const auto& [name, id] : pano->manifest) {
                if (manifest.size() > 1) manifest += ",";
                manifest += "\"" + name + "\":" + std::to_string(id);
            }
            manifest += "}";
            const std::array<io::ExrAttribute, 2> attributes{
                io::ExrAttribute::text("athenea/projection", "equirectangular"),
                io::ExrAttribute::text("athenea/idManifest", manifest)};
            if (auto written = io::writeExrChannels(o->output, pano->width, pano->height, channels, attributes);
                !written) {
                cli::fail(written.error());
            }
            out("wrote %s (%ux%u panorama from %u px faces, %.1f ms)\n", o->output.c_str(), pano->width,
                        pano->height, pano->face, ms);
            return;
        }
        Result<usd::StageImage> image = Error(ErrorCode::InvalidArgument, "no image");
        std::vector<double> ms;
        progress->setImages(std::max(o->frames, uint32_t{1}));
        for (uint32_t frame = 0; frame < std::max(o->frames, uint32_t{1}); ++frame) {
            const auto start = std::chrono::steady_clock::now();
            const bool last = frame + 1 >= std::max(o->frames, uint32_t{1});
            if (own && o->drift != 0.0 && frame > 0) {
                // A camera that moves, as a tracked one does: a step one way
                // on odd frames and back on even ones.
                const double step = (frame % 2 == 1) ? o->drift : -o->drift;
                for (int r = 0; r < 3; ++r) {
                    own->cameraToWorld.at(r, 3) += step * own->cameraToWorld.at(r, 0);
                }
            }
            if (o->noReadback && !last) {
                // What a host drawing into its own window pays: the frame
                // drawn, which returns once the device has run it.
                Result<void> drawn = own ? (*renderer)->draw(*own, o->time, width, height, o->technique)
                                         : (*renderer)->draw(o->camera, o->time, width, height, o->technique);
                if (!drawn) {
                    image = std::move(drawn).error();
                    break;
                }
            } else if (own) {
                image = (*renderer)->render(*own, o->time, width, height, o->technique);
            } else {
                image = (*renderer)->render(o->camera, o->time, width, height, o->technique);
            }
            if (!image && !(o->noReadback && !last)) {
                break;
            }
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        if (ms.size() > 1) {
            // The first frame loads the stage onto the device and compiles; the rest are steady.
            std::vector<double> steady(ms.begin() + 1, ms.end());
            std::sort(steady.begin(), steady.end());
            out("first frame %.1f ms; then median %.2f ms, fastest %.2f ms over %zu frames\n", ms.front(),
                        steady[steady.size() / 2], steady.front(), steady.size());
        }
        if (!image) {
            cli::fail(image.error());
        }
        // What the frame's volumes hold, where it has any: the grids read on
        // the host and the one buffer of words on the device.
        if (const usd::StageRenderer::VolumeCacheCounts v = (*renderer)->volumeCacheCounts(); v.grids > 0) {
            out("volumes: %llu grid(s) read, %.2f MB on the host, %.2f MB on the device\n",
                        static_cast<unsigned long long>(v.grids), double(v.bytes) / 1048576.0,
                        double(v.deviceBytes) / 1048576.0);
        }
        if (auto written = io::writeExr(o->output, width, height, image->rgba, image->depth); !written) {
            cli::fail(written.error());
        }
        out("wrote %s\n", o->output.c_str());
        writeMattes(o->output, image->depth);
    });
}

}   // namespace athenea::cli
