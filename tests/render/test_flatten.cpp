// Copyright (c) 2026 jesus luque.
//
// `athenea flatten` (render/Flatten.h, docs/decisions.md task TXF), checked
// in the two places a wrong sign or order would hide:
//
// - the fit: degree 3 harmonics known in a file's frame, seen from a
//   gaussian's random frame and fitted through the matrix the device solved,
//   come back as they went in -- for a surface's weighting and a thin wall's;
// - the files: the same flattened gaussians written as PLY, as SPZ
//   (versions 3 and 4) and as glTF by this engine's packers, read back by its
//   readers (the SPZ one is Niantic's decompression), render alike -- one
//   frame in every format. SPZ is right-up-back and the engine reads it as
//   right-down-front, so its frame is drawn turned half about x -- which is
//   what puts it where the PLY is. And a file written in centimetres is the
//   one in metres a hundred times as large;
// - `--facing`: what a camera turning about one point sees from there is
//   what it saw before the cull -- a slat standing on a dark backer, its far
//   side facing away from the point, must not leave the backer showing
//   between it and the panel beside it.
//
// Everything compared on the device; only counters and the image metrics
// come back.
#include "../gpu/GpuTest.h"

#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "athenea/io/Readers.h"
#include "athenea/io/SplatWriters.h"
#include "athenea/render/Flatten.h"
#include "athenea/render/ReferenceRenderer.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/scene/GpuClouds.h"
#include "SplatFixtures.h"

using namespace athenea;
namespace fs = std::filesystem;

TEST_CASE("flatten's fit gives back degree 3 harmonics in any frame", "[render][flatten][gpu]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const uint32_t directions = GENERATE(64u, 256u);
    auto fit = render::FlattenFit::create(*gpu->library);
    REQUIRE(fit);
    render::FlattenSettings settings;
    settings.directions = directions;
    // Unregularised: data in the span of the basis is fitted exactly
    // whatever the weights, so what comes back is what went in.
    settings.lambda = 0.0F;
    REQUIRE(fit->prepare(settings));
    auto check = gpu::ComputeKernel::create(*gpu->library, "athenea/test/flatten_check", "flattenCheckFit");
    REQUIRE(check);
    for (uint32_t cls = 0; cls < 2; ++cls) {
        const std::array<uint32_t, 2> zero{0, 0};
        auto stats = gpu::Buffer::fromSpan<uint32_t>(*gpu->device, zero, "test.flatten.stats");
        REQUIRE(stats);
        constexpr uint32_t kCases = 4096;
        gpu::CommandBatch batch(*gpu->device);
        check->dispatch(batch, {kCases, 1, 1}, [&](rhi::ShaderCursor c) {
            c["basisRows"].setBinding(fit->basis().rhi());
            c["stats"].setBinding(stats->rhi());
            c["records"].setBinding(stats->rhi());
            c["params"]["cases"].setData(kCases);
            c["params"]["directions"].setData(directions);
            c["params"]["cls"].setData(cls);
            c["params"]["tolerance"].setData(2.0e-3F);
            c["params"]["count"].setData(0u);
        });
        REQUIRE(batch.submit(true));
        std::array<uint32_t, 2> got{};
        REQUIRE(stats->read(*gpu->device, 0, sizeof(got), got.data()));
        std::printf("  %u directions, %s: %u of %u cases off, worst %.6f\n", directions,
                    cls == 0 ? "surface" : "thin wall", got[0], kCases, static_cast<double>(got[1]) * 1.0e-6);
        CHECK(got[0] == 0);
    }
    // And the roughness floor was found among the candidates.
    auto floor = fit->floorRoughness();
    REQUIRE(floor);
    std::printf("  roughness floor %.4f\n", static_cast<double>(*floor));
    CHECK(*floor > 0.0F);
    CHECK(*floor < 1.0F);
}

TEST_CASE("a flattened cloud written as PLY, SPZ and glTF renders alike", "[render][flatten][io][gpu]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const std::string format = GENERATE("spz3", "spz4", "glb", "ply-cm");
    if (format == "spz4" && !io::writesSpzVersion4()) {
        SKIP("this build writes no SPZ version 4 (no ZSTD)");
    }
    const uint32_t version = format == "spz4" ? 4u : 3u;
    constexpr uint32_t kCount = 1500;
    gpu::BufferDesc desc;
    desc.bytes = uint64_t{kCount} * render::kFlatStride * 4;
    desc.elementBytes = 4;
    desc.label = "test.flatten.records";
    auto records = gpu::Buffer::create(*gpu->device, desc);
    REQUIRE(records);
    auto make = gpu::ComputeKernel::create(*gpu->library, "athenea/test/flatten_check", "flattenCheckRecords");
    REQUIRE(make);
    {
        gpu::CommandBatch batch(*gpu->device);
        make->dispatch(batch, {kCount, 1, 1}, [&](rhi::ShaderCursor c) {
            c["basisRows"].setBinding(records->rhi());
            c["stats"].setBinding(records->rhi());
            c["records"].setBinding(records->rhi());
            c["params"]["count"].setData(kCount);
        });
        REQUIRE(batch.submit(true));
    }
    render::FlatCloud cloud;
    cloud.count = kCount;
    cloud.records = *records;
    const std::vector<render::FlatCloud> clouds{cloud};
    auto pack = render::FlattenPack::create(*gpu->library);
    REQUIRE(pack);
    auto stats = pack->stats(clouds, -12.0F);
    REQUIRE(stats);
    CHECK(stats->spzSaturated == 0);
    CHECK(stats->min[0] >= -1.0F);
    CHECK(stats->max[0] <= 1.0F);

    const fs::path dir = fs::temp_directory_path() / "athenea-tests";
    fs::create_directories(dir);
    const fs::path plyPath = dir / "flattened.ply";
    auto ply = pack->ply(cloud, -12.0F);
    REQUIRE(ply);
    const std::vector<std::vector<float>> chunks{*ply};
    REQUIRE(io::writePly3dgs(plyPath, chunks, std::vector<std::string>{"test"}));
    // The other file: what the case is about.
    const bool spz = format.rfind("spz", 0) == 0;
    const float unit = format == "ply-cm" ? 100.0F : 1.0F;
    fs::path spzPath;
    if (spz) {
        spzPath = dir / ("flattened-v" + std::to_string(version) + ".spz");
        auto streams = pack->spz(clouds, stats->fractionalBits, 8, 8);
        REQUIRE(streams);
        io::SpzHeader header;
        header.version = version;
        header.count = kCount;
        header.fractionalBits = stats->fractionalBits;
        REQUIRE(io::writeSpz(spzPath, header, streams->streams));
    } else if (format == "glb") {
        spzPath = dir / "flattened.glb";
        auto blocks = pack->glb(cloud, -12.0F);
        REQUIRE(blocks);
        io::GlbGaussians glb;
        glb.counts.push_back(kCount);
        glb.chunks.push_back(*blocks);
        glb.min = stats->min;
        glb.max = stats->max;
        glb.extras = "{\"test\": true}";
        REQUIRE(io::writeGlbGaussians(spzPath, glb));
    } else {
        spzPath = dir / "flattened-cm.ply";
        auto cm = pack->ply(cloud, -12.0F - std::log(unit), unit);
        REQUIRE(cm);
        const std::vector<std::vector<float>> cmChunks{*cm};
        REQUIRE(io::writePly3dgs(spzPath, cmChunks, std::vector<std::string>{"test cm"}));
    }

    auto loader = scene::CloudLoader::create(*gpu->library);
    REQUIRE(loader);
    auto plyRaw = io::readSplats(plyPath);
    if (!plyRaw) {
        FAIL(plyRaw.error().toString());
    }
    auto spzRaw = io::readSplats(spzPath);
    if (!spzRaw) {
        FAIL(spzRaw.error().toString());
    }
    CHECK(plyRaw->count == kCount);
    CHECK(spzRaw->count == kCount);
    auto fromPly = loader->upload(*plyRaw, 3);
    REQUIRE(fromPly);
    auto fromSpz = loader->upload(*spzRaw, 3);
    REQUIRE(fromSpz);
    CHECK(fromPly->degree() == 3);
    CHECK(fromSpz->degree() == 3);
    // The flattened SPZ says it was drawn antialiased, as the engine draws a
    // cloud that says nothing (the PLY): re-read, it looks as it was made.
    if (spz) {
        REQUIRE(spzRaw->antialiased.has_value());
        CHECK(*spzRaw->antialiased == render::RenderSettings{}.antialias);
    }
    CHECK(!fromPly->antialiased.has_value());

    auto raster = render::TileRasterizer::create(*gpu->library);
    REQUIRE(raster);
    render::RenderSettings settings;
    settings.width = 250;
    settings.height = 190;
    render::Camera camera = render::Camera::lookingAt({1.5, 1.0, 4.5}, {0.0, 0.0, 0.0});
    camera.lens.focal = 30.0;
    // SPZ read as right-down-front: half a turn about x puts it back; a file
    // in centimetres is scaled back to metres.
    render::Mat4 turned = render::Mat4::identity();
    if (spz) {
        turned.m[5] = -1.0;
        turned.m[10] = -1.0;
    }
    for (int k : {0, 5, 10}) {
        turned.m[k] /= static_cast<double>(unit);
    }
    for (uint32_t degree : {0u, 3u}) {
        settings.maxShDegree = degree;
        render::RenderTargets a, b;
        std::vector<render::SplatInstance> plyInstance(1), spzInstance(1);
        plyInstance[0].splats = &*fromPly;
        spzInstance[0].splats = &*fromSpz;
        spzInstance[0].objectToWorld = turned;
        REQUIRE(raster->render(camera, plyInstance, settings, a));
        REQUIRE(raster->render(camera, spzInstance, settings, b));
        auto diff = render::compareImages(*gpu->library, a.colour, b.colour, settings.width, settings.height);
        REQUIRE(diff);
        std::printf("  %s vs PLY, degree %u: p99 %u, max %u, %llu of %llu pixels over 2\n", format.c_str(), degree,
                    diff->p99, diff->max, static_cast<unsigned long long>(diff->over2),
                    static_cast<unsigned long long>(diff->pixels));
        // 8-bit colour, 1/16-stop sizes and 8-bit harmonics: a few code
        // values; a wrong axis or sign is tens. Measured (13 Nov, Metal,
        // versions 3 and 4 alike): p99 5 at degree 0 and 7 at degree 3, every
        // stream rounded to its nearest step. The degree 0 bound was 4, never
        // met by the base branch either. glTF and PLY hold the same floats,
        // so they draw the same to rounding.
        CHECK(diff->p99 <= (spz ? (degree == 0 ? 6u : 8u) : 1u));
        if (!spz) {
            continue;
        }
        // And as its flag says it is the way a cloud that says nothing is
        // drawn: the SPZ drawn by default is the SPZ drawn with the filter
        // the stage drew it with.
        render::RenderSettings asMade = settings;
        asMade.antialiasOverride = render::RenderSettings{}.antialias;
        render::RenderTargets c;
        REQUIRE(raster->render(camera, spzInstance, asMade, c));
        auto same = render::compareImages(*gpu->library, b.colour, c.colour, settings.width, settings.height);
        REQUIRE(same);
        CHECK(same->max == 0);
    }
}

namespace {

/// A wall seen at a slant from the origin, as a set's side wall is from its
/// camera: a slat 5 cm proud of it, a dark backer under the slat and a white
/// panel beside it, gaussians a centimetre apart with their surface's normal
/// (what `athenea mesh2splat` writes). From the origin the slat's far side
/// faces away and the backer between the slat and the panel is behind the
/// slat's body.
test::CloudBuilder slatOnAWall() {
    test::CloudBuilder b;
    std::vector<float> normals;
    constexpr float kStep = 0.01F;
    constexpr float kSide = 0.007F;
    constexpr float kThin = 0.0005F;
    const std::array<float, 3> wood{0.45F, 0.28F, 0.15F};
    const std::array<float, 3> black{0.03F, 0.03F, 0.03F};
    const std::array<float, 3> white{0.8F, 0.8F, 0.8F};
    const auto sheet = [&](int count, auto place, std::array<float, 3> scale, std::array<float, 3> normal,
                           std::array<float, 3> colour) {
        for (int row = 0; row < 30; ++row) {
            const float y = -0.145F + kStep * static_cast<float>(row);
            for (int k = 0; k < count; ++k) {
                const std::array<float, 2> xz = place(k);
                b.add(xz[0], y, xz[1], 0.95F, scale[0], scale[1], scale[2], {1, 0, 0, 0}, colour);
                normals.insert(normals.end(), normal.begin(), normal.end());
            }
        }
    };
    const auto step = [](int k) { return 0.005F + kStep * static_cast<float>(k); };
    // The slat's face, towards the room: x = -0.95, z from -1.25 to -1.30.
    sheet(5, [&](int k) { return std::array<float, 2>{-0.95F, -1.25F - step(k)}; }, {kThin, kSide, kSide},
          {1, 0, 0}, wood);
    // Its near side (z = -1.25, towards the origin) and its far side (z =
    // -1.30, away from it), from the wall at x = -1 to the face.
    sheet(5, [&](int k) { return std::array<float, 2>{-1.0F + step(k), -1.25F}; }, {kSide, kSide, kThin},
          {0, 0, 1}, wood);
    sheet(5, [&](int k) { return std::array<float, 2>{-1.0F + step(k), -1.30F}; }, {kSide, kSide, kThin},
          {0, 0, -1}, wood);
    // The backer on the wall, under the slat and 6 cm past it, then the panel.
    sheet(11, [&](int k) { return std::array<float, 2>{-1.0F, -1.25F - step(k)}; }, {kThin, kSide, kSide},
          {1, 0, 0}, black);
    sheet(54, [&](int k) { return std::array<float, 2>{-1.0F, -1.36F - step(k)}; }, {kThin, kSide, kSide},
          {1, 0, 0}, white);
    test::giveNormals(b, normals);
    return b;
}

}   // namespace

TEST_CASE("flatten --facing keeps what the point sees at a body's edge", "[render][flatten][gpu]") {
    ATHENEA_REQUIRE_GPU(gpu);
    auto loader = scene::CloudLoader::create(*gpu->library);
    REQUIRE(loader);
    const test::CloudBuilder built = slatOnAWall();
    auto source = loader->upload(built.raw, 0);
    REQUIRE(source);
    REQUIRE(source->hasNormals());
    auto fit = render::FlattenFit::create(*gpu->library);
    REQUIRE(fit);
    auto raster = render::TileRasterizer::create(*gpu->library);
    REQUIRE(raster);
    auto pack = render::FlattenPack::create(*gpu->library);
    REQUIRE(pack);

    // Seen from the point itself, towards the slat's far edge.
    render::RenderSettings view;
    view.width = 256;
    view.height = 256;
    view.maxShDegree = 0;
    render::Camera camera = render::Camera::lookingAt({0.0, 0.0, 0.0}, {-0.97, 0.0, -1.33});
    camera.lens.focal = 100.0;
    camera.lens.vaperture = camera.lens.haperture;
    std::vector<render::SplatInstance> sourceInstance(1);
    sourceInstance[0].splats = &*source;
    render::RenderTargets truth;
    REQUIRE(raster->render(camera, sourceInstance, view, truth));

    const fs::path dir = fs::temp_directory_path() / "athenea-tests";
    fs::create_directories(dir);
    for (const bool facing : {false, true}) {
        render::SplatFlatten request;
        request.settings.directions = 64;
        // The source's colours are what a viewer shows, and so are the
        // file's (display-referred, the default): drawn alike they match.
        request.settings.everyCloud = true;
        request.settings.facingCull = facing;
        REQUIRE(fit->prepare(request.settings));
        request.basis = &fit->basis();
        request.floor = &fit->floor();
        render::RenderSettings flat;
        flat.width = 64;
        flat.height = 64;
        flat.flatten = &request;
        render::RenderTargets unused;
        REQUIRE(raster->render(camera, sourceInstance, flat, unused));
        REQUIRE(request.clouds.size() == 1);
        auto floats = pack->ply(request.clouds[0], -12.0F);
        REQUIRE(floats);
        const fs::path path = dir / (facing ? "flattened-facing.ply" : "flattened-plain.ply");
        const std::vector<std::vector<float>> chunks{*floats};
        REQUIRE(io::writePly3dgs(path, chunks, std::vector<std::string>{"slat"}));
        auto raw = io::readSplats(path);
        if (!raw) {
            FAIL(raw.error().toString());
        }
        auto cloud = loader->upload(*raw, 0);
        REQUIRE(cloud);
        std::vector<render::SplatInstance> instance(1);
        instance[0].splats = &*cloud;
        render::RenderTargets drawn;
        REQUIRE(raster->render(camera, instance, view, drawn));
        auto diff = render::compareImages(*gpu->library, drawn.colour, truth.colour, view.width, view.height);
        REQUIRE(diff);
        std::printf("  flattened%s vs the cloud, from the point: p99 %u, max %u, %llu of %llu pixels over 2\n",
                    facing ? " --facing" : "", diff->p99, diff->max, static_cast<unsigned long long>(diff->over2),
                    static_cast<unsigned long long>(diff->pixels));
        // What the point sees is what it saw: the cull takes only what it
        // never sees, so no edge opens onto the backer. Cut by orientation
        // alone, the slat's edge showed it the slat's height: p99 35, 4% of
        // the pixels over 2. Kept where the point sees a footprint, what is
        // left is a few code values along the edge and at the slat's open
        // ends: p99 1, 0.6%.
        CHECK(diff->p99 <= 2u);
        CHECK(diff->over2 <= diff->pixels / 100);
    }
}
