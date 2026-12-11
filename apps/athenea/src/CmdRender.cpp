// Copyright (c) 2026 jesus luque.
//
// `athenea render` and `athenea bench` for splat files, before scenes come from USD:
// a cloud, an eye, a target, a lens.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "Commands.h"
#include "athenea/core/Log.h"
#include "athenea/gpu/Device.h"
#include "athenea/gpu/ShaderLibrary.h"
#include "athenea/io/Exr.h"
#include "athenea/io/NeuralFile.h"
#include "athenea/render/NeuralAppearance.h"
#include "athenea/io/Readers.h"
#include "athenea/lod/Lod.h"
#include "athenea/lod/Athc.h"
#include "athenea/lod/Athz.h"
#include "athenea/render/Framing.h"
#include "athenea/render/GaussianRayTracer.h"
#include "athenea/render/PointRasterizer.h"
#include "athenea/render/ReferenceRenderer.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/scene/GpuClouds.h"

namespace athenea::cli {
namespace {

struct RenderOptions {
    std::vector<std::string> splats;
    std::vector<std::string> points;
    float                    lod = 0.0F;   ///< px a merged cell may span; 0 draws the splats
    float                    lodDissolve = 1.0F;   ///< the cut staggered: each cell at lod * this^(h - 1/2)
    float                    lodMorph = 0.0F;      ///< the cut morphed: toward the parent within this many thresholds
    float                    lodThin = 0.0F;       ///< the splats thinned within this many thresholds (a budgeted cut's)
    uint32_t                 lodBudget = 0;        ///< the most gaussians a frame's cut draws (0: no limit)
    uint64_t                 streamBudget = 0;   ///< .athc: splats on the device at once; 0 reads it whole
    std::string              technique = "raster";    ///< raster | rt | rt-hw | rt-bvh | reference | reference-rt
    std::string              pointRoute = "raster";   ///< raster | discs
    float                    pointSize = 0.01F;
    bool                     pointPixels = false;
    float                    edl = 0.0F;
    float                    surface = 0.0F;
    std::string              output = "out.exr";
    std::vector<double>      eye;
    std::vector<double>      target;
    std::vector<double>      up{0.0, 1.0, 0.0};
    std::vector<double>      rotateX;   ///< degrees applied to every cloud (COLMAP: 180)
    std::vector<double>      scale;     ///< per-axis scale applied to every cloud
    double                   focal = 35.0;
    double                   nearZ = 0.01;
    std::string              size = "1920x1080";
    unsigned                 degree = 3;
    bool                     noAntialias = false;
    bool                     trace = false;
    std::string              neural;   ///< a .athn: the one cloud's colours from its latents
    unsigned                 features = 0;   ///< bench: decode once a pixel from this many blended channels
    int                      repeat = 1;
    bool                     stages = false;
};

bool parseSize(const std::string& text, uint32_t& w, uint32_t& h) {
    return std::sscanf(text.c_str(), "%ux%u", &w, &h) == 2 && w > 0 && h > 0;
}

render::Vec3 vec(const std::vector<double>& v, render::Vec3 fallback) {
    return v.size() == 3 ? render::Vec3{v[0], v[1], v[2]} : fallback;
}

int run(const RenderOptions& options, bool bench) {
    uint32_t width = 0;
    uint32_t height = 0;
    if (!parseSize(options.size, width, height)) {
        std::fprintf(stderr, "--size wants WIDTHxHEIGHT\n");
        return 1;
    }
    auto device = gpu::Device::create();
    if (!device) {
        return cli::report(device.error());
    }
    gpu::ShaderLibrary library(*device);
    auto loader = scene::CloudLoader::create(library);
    if (!loader) {
        return cli::report(loader.error());
    }
    std::vector<std::unique_ptr<scene::GpuSplats>> clouds;
    scene::Bounds all;
    bool first = true;
    const auto grow = [&](const scene::Bounds& b) {
        for (size_t k = 0; k < 3; ++k) {
            all.min[k] = first ? b.min[k] : std::min(all.min[k], b.min[k]);
            all.max[k] = first ? b.max[k] : std::max(all.max[k], b.max[k]);
        }
        first = false;
    };
    // .athc files carry their levels of detail: read whole, or streamed.
    std::vector<std::unique_ptr<lod::LodCloud>> athcClouds;
    std::vector<std::unique_ptr<lod::StreamingPool>> pools;
    for (const std::string& path : options.splats) {
        if (lod::isAthc(path) || lod::isAthz(path)) {
            const bool coded = lod::isAthz(path);
            if (options.lod <= 0.0F) {
                std::fprintf(stderr, "%s: a %s is drawn through its levels of detail: give --lod\n", path.c_str(),
                             coded ? ".athz" : ".athc");
                return 1;
            }
            if (options.streamBudget > 0) {
                Result<std::unique_ptr<lod::StreamingPool>> pool = Error(ErrorCode::Unknown, "");
                if (coded) {
                    auto source = lod::AthzSource::open(library, path);
                    if (!source) {
                        return cli::report(source.error());
                    }
                    pool = lod::StreamingPool::open(**device, std::unique_ptr<lod::ChunkSource>(std::move(*source)),
                                                    {options.streamBudget, 2});
                } else {
                    pool = lod::StreamingPool::open(**device, path, {options.streamBudget, 2});
                }
                if (!pool) {
                    return cli::report(pool.error());
                }
                grow((*pool)->cloud().splats.bounds);
                pools.push_back(std::move(*pool));
            } else {
                auto read = coded ? lod::readAthz(library, path) : lod::readAthc(**device, path);
                if (!read) {
                    return cli::report(read.error());
                }
                grow(read->splats.bounds);
                athcClouds.push_back(std::make_unique<lod::LodCloud>(std::move(*read)));
            }
            continue;
        }
        auto splats = scene::loadSplatFile(*loader, path, options.degree);
        if (!splats) {
            return cli::report(splats.error());
        }
        grow(splats->bounds);
        clouds.push_back(std::make_unique<scene::GpuSplats>(std::move(*splats)));
    }
    std::vector<std::unique_ptr<scene::GpuPoints>> pointClouds;
    for (const std::string& path : options.points) {
        auto raw = io::readPoints(path);
        if (!raw) {
            return cli::report(raw.error());
        }
        auto uploaded = loader->upload(*raw);
        if (!uploaded) {
            return cli::report(uploaded.error());
        }
        grow(uploaded->bounds);
        pointClouds.push_back(std::make_unique<scene::GpuPoints>(std::move(*uploaded)));
    }
    if (clouds.empty() && pointClouds.empty() && athcClouds.empty() && pools.empty()) {
        std::fprintf(stderr, "nothing to render: give --splats or --points\n");
        return 1;
    }

    render::Mat4 model = render::Mat4::identity();
    if (options.rotateX.size() == 1) {
        model = aofx::xform::rotationX(options.rotateX[0]);
    }
    if (options.scale.size() == 3) {
        model = model * aofx::xform::scaling({options.scale[0], options.scale[1], options.scale[2]});
    }
    std::vector<render::SplatInstance> instances;
    for (const auto& cloud : clouds) {
        instances.push_back({cloud.get(), model, {}});
    }
    // A neural appearance in place of the cloud's harmonics: of one cloud,
    // gaussian for gaussian.
    std::optional<render::NeuralCloud> neural;
    if (!options.neural.empty()) {
        if (clouds.size() != 1 || options.lod > 0.0F) {
            std::fprintf(stderr, "--neural is one cloud's appearance: give one --splats file, and no --lod\n");
            return 1;
        }
        auto file = io::readNeural(options.neural);
        if (!file) {
            return cli::report(file.error());
        }
        if (file->count != clouds[0]->count || file->stride != render::kNeuralStride ||
            file->wordsEach != render::kNeuralWords) {
            std::fprintf(stderr, "%s is of a cloud of %u gaussians, %u numbers each; this cloud has %u, and the engine %u\n",
                         options.neural.c_str(), file->count, file->stride, clouds[0]->count, render::kNeuralStride);
            return 1;
        }
        if (file->lit) {
            std::fprintf(stderr, "%s is a lit appearance; athenea render has no light to give it\n",
                         options.neural.c_str());
            return 1;
        }
        auto made = render::neuralCloudFrom(library, file->count, file->latent, file->weights, file->lit);
        if (!made) {
            return cli::report(made.error());
        }
        neural.emplace(std::move(*made));
        instances[0].neural = &*neural;
    }
    std::vector<render::PointInstance> pointInstances;
    for (const auto& cloud : pointClouds) {
        render::PointInstance instance{cloud.get(), model, {}};
        instance.style.size = options.pointSize;
        instance.style.sizeMode =
            options.pointPixels ? render::PointStyle::Size::Pixels : render::PointStyle::Size::World;
        instance.style.edlStrength = options.edl;
        instance.style.surfaceDepthOffset = options.surface;
        pointInstances.push_back(instance);
    }

    const auto d = [](float v) { return static_cast<double>(v); };
    // FRAMED BY THE CLOUDS' CORE WHERE OUTLIERS RULE THE BOX: the box of
    // their central 96% on each axis (render::coreBounds, on the device),
    // where the whole box is over four times its size -- a capture's few
    // splats thousands of units out made the scene a dot (botanics.sog).
    // Otherwise the whole box, as before: the core of a garden crops it. A
    // .athc and points frame by their whole box.
    scene::Bounds framed = all;
    if (!clouds.empty() && athcClouds.empty() && pools.empty() && pointClouds.empty()) {
        scene::Bounds core;
        bool first = true;
        for (const auto& cloud : clouds) {
            auto one = render::coreBounds(library, *cloud);
            if (!one) {
                return cli::report(one.error());
            }
            for (size_t k = 0; k < 3; ++k) {
                core.min[k] = first ? one->min[k] : std::min(core.min[k], one->min[k]);
                core.max[k] = first ? one->max[k] : std::max(core.max[k], one->max[k]);
            }
            first = false;
        }
        const auto largest = [&](const scene::Bounds& b) {
            return std::max({d(b.max[0]) - d(b.min[0]), d(b.max[1]) - d(b.min[1]), d(b.max[2]) - d(b.min[2])});
        };
        if (largest(all) > 4.0 * largest(core)) {
            framed = core;
        }
    }
    const render::Vec3 centre{(d(framed.min[0]) + d(framed.max[0])) * 0.5, (d(framed.min[1]) + d(framed.max[1])) * 0.5,
                              (d(framed.min[2]) + d(framed.max[2])) * 0.5};
    const double extent = std::max({d(framed.max[0]) - d(framed.min[0]), d(framed.max[1]) - d(framed.min[1]),
                                    d(framed.max[2]) - d(framed.min[2])});
    const render::Vec3 target = vec(options.target, model.point(centre));
    const render::Vec3 eye =
        vec(options.eye, target + render::Vec3{0.0, 0.0, std::max(extent, 1e-3) * 1.2});
    render::Camera camera = render::Camera::lookingAt(eye, target, vec(options.up, {0, 1, 0}));
    camera.lens.focal = options.focal;
    camera.lens.nearZ = options.nearZ;
    // The far plane past the whole cloud from wherever the eye is: a capture
    // with a few splats thousands of units out (a .sog's sky) put the framed
    // eye beyond the fixed 10000 and drew nothing at all.
    {
        const render::Vec3 lo = model.point({d(all.min[0]), d(all.min[1]), d(all.min[2])});
        const render::Vec3 hi = model.point({d(all.max[0]), d(all.max[1]), d(all.max[2])});
        const double across = std::sqrt((hi.x - lo.x) * (hi.x - lo.x) + (hi.y - lo.y) * (hi.y - lo.y) +
                                        (hi.z - lo.z) * (hi.z - lo.z));
        const render::Vec3 middle = model.point({(d(all.min[0]) + d(all.max[0])) * 0.5,
                                                 (d(all.min[1]) + d(all.max[1])) * 0.5,
                                                 (d(all.min[2]) + d(all.max[2])) * 0.5});
        const double toMiddle = std::sqrt((eye.x - middle.x) * (eye.x - middle.x) +
                                          (eye.y - middle.y) * (eye.y - middle.y) +
                                          (eye.z - middle.z) * (eye.z - middle.z));
        camera.lens.farZ = std::max(camera.lens.farZ, toMiddle + across);
    }

    auto rasterizer = render::TileRasterizer::create(library);
    if (!rasterizer) {
        return cli::report(rasterizer.error());
    }
    render::RenderSettings settings;
    settings.width = width;
    settings.height = height;
    if (options.noAntialias) {
        settings.antialiasOverride = false;   // over what any file says
    }
    settings.timeStages = options.stages;
    settings.trace = options.trace;
    settings.neuralFeatures = options.features;
    render::RenderTargets targets;
    std::optional<render::PointRasterizer> pointRaster;
    render::RenderTargets pointLayer;
    const bool rasterPoints = !pointInstances.empty() && options.pointRoute == "raster";
    if (rasterPoints) {
        auto made = render::PointRasterizer::create(library);
        if (!made) {
            return cli::report(made.error());
        }
        pointRaster.emplace(std::move(*made));
    }

    const int rounds = std::max(options.repeat, 1);
    if (options.technique != "raster") {
        if (!pointInstances.empty()) {
            std::fprintf(stderr, "--technique %s draws splats only; points need raster\n",
                         options.technique.c_str());
            return 1;
        }
        std::optional<render::GaussianRayTracer> tracer;
        std::optional<render::ReferenceRenderer> reference;
        if (options.technique == "rt" || options.technique == "rt-bvh" || options.technique == "rt-hw") {
            render::RayTracerSettings rtSettings;
            rtSettings.route = options.technique == "rt" ? render::RayTracingRoute::Auto
                               : options.technique == "rt-hw" ? render::RayTracingRoute::Hardware
                                                              : render::RayTracingRoute::ComputeBvh;
            auto made = render::GaussianRayTracer::create(library, rtSettings);
            if (!made) {
                return cli::report(made.error());
            }
            tracer.emplace(std::move(*made));
        } else if (options.technique == "reference" || options.technique == "reference-rt") {
            auto made = render::ReferenceRenderer::create(library);
            if (!made) {
                return cli::report(made.error());
            }
            reference.emplace(std::move(*made));
        } else {
            std::fprintf(stderr, "--technique wants raster, rt, rt-hw, rt-bvh, reference or reference-rt\n");
            return 1;
        }
        double bestMs = 1e30;
        for (int round = 0; round < rounds; ++round) {
            double ms = 0.0;
            if (tracer) {
                auto stats = tracer->render(camera, instances, settings, targets);
                if (!stats) {
                    return cli::report(stats.error());
                }
                ms = stats->totalMs;
                if (bench) {
                    std::printf("frame %d: %.2f ms (structures and colours %.2f%s, trace %.2f)\n", round, ms,
                                stats->buildMs, stats->rebuilt ? " with per-cloud build" : "",
                                stats->renderMs);
                }
            } else {
                const auto start = std::chrono::steady_clock::now();
                auto over = options.technique == "reference"
                                ? reference->render(camera, instances, settings, targets)
                                : reference->renderPeaks(camera, instances, settings, targets);
                if (!over) {
                    return cli::report(over.error());
                }
                if (*over != 0) {
                    athenea::log::warn("{} pixels had more contributors than the reference holds", *over);
                }
                ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                if (bench) {
                    std::printf("frame %d: %.2f ms\n", round, ms);
                }
            }
            bestMs = std::min(bestMs, ms);
        }
        std::printf("%s, %ux%u: best %.2f ms\n", options.technique.c_str(), width, height, bestMs);
    }
    // Levels of detail: built once, cut every frame.
    std::optional<lod::CutSelector> cutter;
    std::vector<lod::LodCloud> lodClouds;
    std::vector<lod::LodInstance> lodInstances;
    std::vector<lod::StreamingPool*> poolOf;   // per LOD instance: its pool, if streamed
    if (options.lod > 0.0F) {
        if (options.technique != "raster" || !pointInstances.empty()) {
            std::fprintf(stderr, "--lod draws splats through the rasteriser\n");
            return 1;
        }
        auto builder = lod::LodBuilder::create(library);
        auto made = lod::CutSelector::create(library);
        if (!builder || !made) {
            std::fprintf(stderr, "%s\n", (!builder ? builder.error() : made.error()).toString().c_str());
            return 1;
        }
        cutter.emplace(std::move(*made));
        const auto start = std::chrono::steady_clock::now();
        for (const auto& cloud : clouds) {
            auto built = builder->build(*cloud);
            if (!built) {
                return cli::report(built.error());
            }
            lodClouds.push_back(std::move(*built));
        }
        std::printf("levels of detail built in %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        for (size_t k = 0; k < lodClouds.size(); ++k) {
            lodInstances.push_back({&lodClouds[k], model, {}, std::nullopt, options.lodDissolve, options.lodMorph, options.lodThin});
        }
        for (const auto& cloud : athcClouds) {
            lodInstances.push_back({cloud.get(), model, {}, std::nullopt, options.lodDissolve, options.lodMorph, options.lodThin});
        }
        poolOf.assign(lodInstances.size(), nullptr);
        for (const auto& pool : pools) {
            lodInstances.push_back({&pool->cloud(), model, {}, std::nullopt, options.lodDissolve, options.lodMorph, options.lodThin});
            poolOf.push_back(pool.get());
        }
    }
    // A stream tells its pool what each cut wants; the pool loads it and
    // places it at the next update. An image waits for that; a bench does not.
    const auto feed = [&](const std::vector<lod::CutStats>& cutStats, bool wait) -> Result<uint32_t> {
        for (size_t k = 0; k < poolOf.size() && k < cutStats.size(); ++k) {
            if (poolOf[k] != nullptr) {
                poolOf[k]->want(cutStats[k].needs);
            }
        }
        uint32_t placed = 0;
        for (const auto& pool : pools) {
            auto n = pool->update(wait);
            if (!n) return std::move(n).error();
            placed += *n;
        }
        return placed;
    };
    if (cutter && !pools.empty() && !bench) {
        const auto start = std::chrono::steady_clock::now();
        for (int round = 0;; ++round) {
            std::vector<lod::CutStats> cutStats;
            cutter->setBudget(options.lodBudget);
            auto selected = cutter->select(render::projectionFor(camera, width, height), lodInstances, options.lod,
                                           &cutStats);
            auto placed = selected ? feed(cutStats, true) : Result<uint32_t>(selected.error());
            if (!placed) {
                return cli::report(placed.error());
            }
            if (*placed == 0) {
                for (const auto& pool : pools) {
                    const auto status = pool->status();
                    std::printf("stream settled after %d cuts in %.1f ms: %u of %u slots used, %u wanted chunks "
                                "left out\n",
                                round + 1,
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                                    .count(),
                                status.resident, status.slots, status.missing);
                }
                break;
            }
        }
    }
    render::FrameStats best;
    best.totalMs = 1e30;
    double bestCutMs = 0.0;
    lod::CutStats bestCut;
    for (int round = 0; round < rounds && options.technique == "raster"; ++round) {
        std::vector<render::SplatInstance> drawn = instances;
        double cutMs = 0.0;
        std::vector<lod::CutStats> cutStats;
        if (cutter) {
            const auto start = std::chrono::steady_clock::now();
            cutter->setBudget(options.lodBudget);
            auto selected = cutter->select(render::projectionFor(camera, width, height), lodInstances, options.lod,
                                           &cutStats);
            if (!selected) {
                return cli::report(selected.error());
            }
            drawn = std::move(*selected);
            cutMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (auto fed = feed(cutStats, false); !fed) {
                return cli::report(fed.error());
            }
        }
        if (rasterPoints) {
            if (auto layered = pointRaster->render(camera, pointInstances, settings, pointLayer); !layered) {
                return cli::report(layered.error());
            }
        }
        auto stats = rasterPoints
                         ? rasterizer->render(camera, drawn, settings, targets, {}, &pointLayer)
                         : rasterizer->render(camera, drawn, settings, targets, pointInstances);
        if (!stats) {
            return cli::report(stats.error());
        }
        if (stats->totalMs + cutMs < best.totalMs + bestCutMs) {
            best = *stats;
            bestCutMs = cutMs;
            if (!cutStats.empty()) {
                bestCut = cutStats.front();
            }
        }
        if (bench) {
            if (cutter) {
                std::printf("frame %d: %.2f ms (cut %.2f + render %.2f)\n", round, stats->totalMs + cutMs, cutMs,
                            stats->totalMs);
            } else {
                std::printf("frame %d: %.2f ms\n", round, stats->totalMs);
            }
        }
    }
    if (options.technique == "raster") {
        if (cutter) {
            std::printf("cut: %u splats + %u merged of %u, %.2f ms; ", bestCut.splats, bestCut.merged,
                        bestCut.available, bestCutMs);
        }
        std::printf("%u splats (%u visible), %u pairs, %ux%u: best %.2f ms", best.splats,
                    best.visible, best.pairs, width, height, best.totalMs);
        if (options.stages) {
            std::printf(" (project %.2f, depth sort %.2f, counts %.2f, emit %.2f, tile sort+ranges %.2f, blend %.2f)",
                        best.projectMs, best.depthSortMs, best.countsMs, best.emitMs, best.tileSortMs,
                        best.blendMs);
        }
        std::printf("\n");
    }

    if (!bench) {
        auto colour = targets.colour.readAll<float>(**device);
        auto depth = targets.depth.readAll<float>(**device);
        if (!colour) {
            return cli::report(colour.error());
        }
        if (!depth) {
            return cli::report(depth.error());
        }
        if (auto written = io::writeExr(options.output, width, height, *colour, *depth); !written) {
            return cli::report(written.error());
        }
        std::printf("wrote %s\n", options.output.c_str());
    }
    return 0;
}

void addOptions(CLI::App* cmd, RenderOptions& o) {
    cmd->add_option("--splats", o.splats, ".ply / .splat / .spz / .sog files");
    cmd->add_option("--technique", o.technique,
                    "raster | rt (ray traced, the device's faster route) | rt-hw (hardware "
                    "BVH) | rt-bvh (compute BVH) | reference (raster's GPU ground truth) | "
                    "reference-rt (the ray tracer's)");
    cmd->add_option("--points", o.points, "point files: .ply .xyz .txt .pts .csv points3D.txt/.bin");
    cmd->add_option("--point-route", o.pointRoute, "raster | discs");
    cmd->add_option("--point-size", o.pointSize, "point diameter (world units, or pixels with --point-pixels)");
    cmd->add_flag("--point-pixels", o.pointPixels, "point size in pixels");
    cmd->add_option("--edl", o.edl, "eye-dome lighting strength (raster route)");
    cmd->add_option("--surface", o.surface, "surface splatting depth slack (raster route)");
    cmd->add_option("--eye", o.eye, "camera position x y z")->expected(3);
    cmd->add_option("--target", o.target, "look-at point x y z")->expected(3);
    cmd->add_option("--up", o.up, "up vector")->expected(3);
    cmd->add_option("--rotate-x", o.rotateX, "turn every cloud about x (COLMAP clouds: 180)")->expected(1);
    cmd->add_option("--scale", o.scale, "scale every cloud x y z")->expected(3);
    cmd->add_option("--focal", o.focal, "focal length, mm (35mm-style 24.576 aperture)");
    cmd->add_option("--size", o.size, "WIDTHxHEIGHT");
    cmd->add_option("--near", o.nearZ, "near clipping distance");
    cmd->add_option("--degree", o.degree, "harmonic degree cap 0..3");
    cmd->add_option("--lod", o.lod, "levels of detail: pixels a merged cell may span (0: off)");
    cmd->add_option("--lod-dissolve", o.lodDissolve,
                    "levels of detail: each merged cell switches at --lod times this to the power h - 1/2, h hashed from the cell, spreading the cut's edge over a band (1: one threshold)")
        ->check(CLI::Range(1.0F, 16.0F));
    cmd->add_option("--lod-morph", o.lodMorph,
                    "levels of detail: a gaussian drawn toward its parent as the parent's cell nears its threshold, fully at it, from this many thresholds (0: no morph)")
        ->check(CLI::Range(0.0F, 16.0F));
    cmd->add_option("--lod-thin", o.lodThin,
                    "levels of detail, with --lod-budget: a finest cell's splats drawn in part while it spans under this many thresholds, down to a thirty-second where it is drawn merged (0: every splat)")
        ->check(CLI::Range(0.0F, 64.0F));
    cmd->add_option("--lod-budget", o.lodBudget,
                    "levels of detail: the most gaussians a frame draws; over it the cut goes coarser until it fits (0: no limit)");
    cmd->add_option("--stream-budget", o.streamBudget,
                    ".athc: splats kept on the device, loaded as the view wants them (0: read whole)");
    cmd->add_flag("--no-antialias", o.noAntialias, "no Mip-Splatting 2D filter compensation");
    cmd->add_option("--neural", o.neural, "a .athn: the cloud's colours from its latents (athenea neural-fit --save)");
}

}   // namespace

void addRender(CLI::App& app) {
    auto options = std::make_shared<RenderOptions>();
    auto* cmd = app.add_subcommand("render", "render splat files to an EXR");
    addOptions(cmd, *options);
    cmd->add_option("-o,--output", options->output, "EXR path");
    cmd->callback([options] {
        if (int code = run(*options, false); code != 0) {
            throw CLI::RuntimeError(code);
        }
    });
}

void addBench(CLI::App& app) {
    auto options = std::make_shared<RenderOptions>();
    options->repeat = 20;
    auto* cmd = app.add_subcommand("bench", "time repeated frames");
    addOptions(cmd, *options);
    cmd->add_option("--repeat", options->repeat, "frames");
    cmd->add_flag("--stages", options->stages, "wait after each stage to time it");
    cmd->add_flag("--trace", options->trace, "keep which gaussians each pixel is made of (raster)");
    cmd->add_option("--features", options->features, "with --neural: decode once a pixel from 8, 16 or 32 blended feature channels, to time it (the network is untrained)");
    cmd->callback([options] {
        if (int code = run(*options, true); code != 0) {
            throw CLI::RuntimeError(code);
        }
    });
}

}   // namespace athenea::cli
