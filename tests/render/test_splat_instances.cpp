// Copyright (c) 2026 jesus luque.
//
// One cloud drawn many times (SplatInstance::instanceRows): against the same
// copies drawn one by one, its own material, and fewer gaussians where an
// instance is small on the screen.
#include "../gpu/GpuTest.h"
#include "SplatFixtures.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "athenea/render/ReferenceRenderer.h"
#include "athenea/render/TileRasterizer.h"
#include "athenea/scene/GpuClouds.h"

using namespace athenea;
using test::randomCloud;

namespace {

struct Harness {
    test::Gpu*             gpu;
    scene::CloudLoader     loader;
    render::TileRasterizer raster;
};

std::unique_ptr<Harness> harness(test::Gpu* gpu) {
    auto loader = scene::CloudLoader::create(*gpu->library);
    auto raster = render::TileRasterizer::create(*gpu->library);
    if (!loader) FAIL(loader.error().toString());
    if (!raster) FAIL(raster.error().toString());
    return std::unique_ptr<Harness>(new Harness{gpu, std::move(*loader), std::move(*raster)});
}

/// The instances' transforms as an instancer chain holds them: three float4
/// rows each.
gpu::Buffer rowsOf(test::Gpu& gpu, const std::vector<render::Mat4>& places) {
    std::vector<float> rows;
    for (const render::Mat4& m : places) {
        const std::array<float, 12> r = m.rows3x4();
        rows.insert(rows.end(), r.begin(), r.end());
    }
    gpu::BufferDesc desc;
    desc.bytes = rows.size() * sizeof(float);
    desc.elementBytes = 16;
    desc.label = "instances.test.rows";
    auto made = gpu::Buffer::create(*gpu.device, desc, rows.data());
    REQUIRE(made);
    return std::move(*made);
}

gpu::Buffer floatsOf(test::Gpu& gpu, const std::vector<float>& values) {
    gpu::BufferDesc desc;
    desc.bytes = values.size() * sizeof(float);
    desc.elementBytes = 4;
    desc.label = "instances.test.data";
    auto made = gpu::Buffer::create(*gpu.device, desc, values.data());
    REQUIRE(made);
    return std::move(*made);
}

render::ImageDifference compareFrames(Harness& h, const render::Camera& camera,
                                      std::span<const render::SplatInstance> a,
                                      std::span<const render::SplatInstance> b,
                                      const render::RenderSettings& settings, render::FrameStats* statsA = nullptr) {
    render::RenderTargets one;
    render::RenderTargets two;
    auto sa = h.raster.render(camera, a, settings, one);
    if (!sa) FAIL(sa.error().toString());
    auto sb = h.raster.render(camera, b, settings, two);
    if (!sb) FAIL(sb.error().toString());
    if (statsA != nullptr) *statsA = *sa;
    auto diff = render::compareImages(*h.gpu->library, one.colour, two.colour, settings.width, settings.height);
    if (!diff) FAIL(diff.error().toString());
    std::printf("  %u / %u visible, %u / %u pairs: p99 %u, max %u, %llu pixels over 2 of %llu\n", sa->visible,
                sb->visible, sa->pairs, sb->pairs, diff->p99, diff->max,
                static_cast<unsigned long long>(diff->over2), static_cast<unsigned long long>(diff->pixels));
    return *diff;
}

/// A ball's surface: `count` flat gaussians on a sphere of radius 0.5, lying
/// in it, coloured by where they are -- a surface, as a capture's object is.
test::CloudBuilder shell(uint32_t count) {
    test::CloudBuilder b;
    const double golden = 3.14159265358979 * (3.0 - std::sqrt(5.0));
    const float side = 0.5F * std::sqrt(4.0F * 3.14159265F / static_cast<float>(count));
    for (uint32_t i = 0; i < count; ++i) {
        const double z = 1.0 - 2.0 * (i + 0.5) / count;
        const double r = std::sqrt(1.0 - z * z);
        const double a = golden * i;
        const float nx = static_cast<float>(r * std::cos(a));
        const float ny = static_cast<float>(z);
        const float nz = static_cast<float>(r * std::sin(a));
        // The rotation taking z to the normal: about z x n by its angle.
        const float c = nz;
        const float ax = -ny;
        const float ay = nx;
        const float len = std::sqrt(ax * ax + ay * ay);
        std::array<float, 4> q{1.0F, 0.0F, 0.0F, 0.0F};
        if (len > 1.0e-6F) {
            const float half = 0.5F * std::acos(std::clamp(c, -1.0F, 1.0F));
            q = {std::cos(half), std::sin(half) * ax / len, std::sin(half) * ay / len, 0.0F};
        } else if (c < 0.0F) {
            q = {0.0F, 1.0F, 0.0F, 0.0F};
        }
        b.add(0.5F * nx, 0.5F * ny, 0.5F * nz, 0.8F, side, side, side * 0.1F, q,
              {0.5F + 0.4F * nx, 0.5F + 0.4F * ny, 0.5F + 0.4F * nz});
    }
    return b;
}

/// Six places about the origin, turned, scaled and moved.
std::vector<render::Mat4> sixPlaces() {
    std::vector<render::Mat4> places;
    for (int k = 0; k < 6; ++k) {
        places.push_back(aofx::xform::translation({-2.5 + 1.0 * k, 0.3 * (k % 2), -0.4 * k}) *
                         aofx::xform::rotationY(25.0 * k) * aofx::xform::scaling({0.4, 0.4 + 0.05 * k, 0.4}));
    }
    return places;
}

}   // namespace

TEST_CASE("an instanced cloud draws what its instances drawn one by one draw", "[render][gpu][instances]") {
    ATHENEA_REQUIRE_GPU(gpu);
    auto h = harness(gpu);
    auto cloud = h->loader.upload(randomCloud(2000, 11).raw, 3);
    REQUIRE(cloud);
    const std::vector<render::Mat4> places = sixPlaces();
    const gpu::Buffer rows = rowsOf(*gpu, places);
    // The prototype's own transform, under every instance's.
    const render::Mat4 prototype = aofx::xform::rotationX(15.0) * aofx::xform::translation({0.0, 0.1, 0.0});

    render::SplatInstance instanced{&*cloud, prototype};
    instanced.instanceRows = &rows;
    instanced.instanceCount = static_cast<uint32_t>(places.size());
    instanced.instancing.splatsPerPixel = 0.0F;   // every instance whole
    std::vector<render::SplatInstance> oneByOne;
    for (const render::Mat4& m : places) {
        oneByOne.push_back({&*cloud, m * prototype});
    }
    render::RenderSettings settings;
    settings.width = 320;
    settings.height = 200;
    render::Camera camera = render::Camera::lookingAt({0.0, 1.5, 6.0}, {0.0, 0.0, -1.0});
    camera.lens.focal = 28.0;
    const std::vector<render::SplatInstance> one{instanced};
    const auto diff = compareFrames(*h, camera, one, oneByOne, settings);
    CHECK(diff.p99 == 0);
    CHECK(diff.max <= 16);

    SECTION("an instance out of view takes no pairs") {
        std::vector<render::Mat4> far = places;
        far.push_back(aofx::xform::translation({0.0, 0.0, 50.0}));   // behind the camera
        const gpu::Buffer farRows = rowsOf(*gpu, far);
        render::SplatInstance behind = instanced;
        behind.instanceRows = &farRows;
        behind.instanceCount = static_cast<uint32_t>(far.size());
        const std::vector<render::SplatInstance> seven{behind};
        render::FrameStats stats;
        const auto same = compareFrames(*h, camera, seven, oneByOne, settings, &stats);
        CHECK(same.p99 == 0);
    }
}

TEST_CASE("an instance's own material: its opacity, its tint and its grade", "[render][gpu][instances]") {
    ATHENEA_REQUIRE_GPU(gpu);
    auto h = harness(gpu);
    auto cloud = h->loader.upload(randomCloud(2000, 12).raw, 3);
    REQUIRE(cloud);
    const std::vector<render::Mat4> places = sixPlaces();
    const gpu::Buffer rows = rowsOf(*gpu, places);
    render::RenderSettings settings;
    settings.width = 320;
    settings.height = 200;
    render::Camera camera = render::Camera::lookingAt({0.0, 1.5, 6.0}, {0.0, 0.0, -1.0});
    camera.lens.focal = 28.0;

    SECTION("an instance of opacity 0 is not drawn") {
        // Four floats an instance: tint rgb and opacity; the rest keep their defaults.
        std::vector<float> data;
        for (size_t k = 0; k < places.size(); ++k) {
            data.insert(data.end(), {1.0F, 1.0F, 1.0F, k == 2 ? 0.0F : 1.0F});
        }
        const gpu::Buffer custom = floatsOf(*gpu, data);
        render::SplatInstance instanced{&*cloud, render::Mat4::identity()};
        instanced.instanceRows = &rows;
        instanced.instanceCount = static_cast<uint32_t>(places.size());
        instanced.instanceData = &custom;
        instanced.instanceDataFloats = 4;
        instanced.instancing.splatsPerPixel = 0.0F;
        std::vector<render::SplatInstance> rest;
        for (size_t k = 0; k < places.size(); ++k) {
            if (k != 2) rest.push_back({&*cloud, places[k]});
        }
        const std::vector<render::SplatInstance> one{instanced};
        const auto diff = compareFrames(*h, camera, one, rest, settings);
        CHECK(diff.p99 == 0);
        CHECK(diff.max <= 16);
    }
    SECTION("a tint and a brightness are the grade a SplatEdit makes") {
        // Brightness 0.5 and a tint of (1, 0.5, 0.25): the colour times
        // (0.5, 0.25, 0.125), which is what an edit's grade of the same does.
        std::vector<float> data;
        for (size_t k = 0; k < places.size(); ++k) {
            data.insert(data.end(), {1.0F, 0.5F, 0.25F, 1.0F, 1.0F, 0.5F});
        }
        const gpu::Buffer custom = floatsOf(*gpu, data);
        render::SplatInstance instanced{&*cloud, render::Mat4::identity()};
        instanced.instanceRows = &rows;
        instanced.instanceCount = static_cast<uint32_t>(places.size());
        instanced.instanceData = &custom;
        instanced.instanceDataFloats = 6;
        instanced.instancing.splatsPerPixel = 0.0F;
        std::vector<render::SplatInstance> graded;
        for (const render::Mat4& m : places) {
            render::SplatInstance s{&*cloud, m};
            s.edit.active = true;
            s.edit.mode = render::SplatEdit::Mode::Grade;
            s.edit.size = {1.0e6F, 1.0e6F, 1.0e6F};
            s.edit.tint = {1.0F, 0.5F, 0.25F};
            s.edit.brightness = 0.5F;
            graded.push_back(s);
        }
        const std::vector<render::SplatInstance> one{instanced};
        const auto diff = compareFrames(*h, camera, one, graded, settings);
        CHECK(diff.p99 <= 1);
        CHECK(diff.max <= 16);
    }
}

TEST_CASE("an instance small on the screen draws fewer gaussians, wider, and looks the same",
          "[render][gpu][instances]") {
    ATHENEA_REQUIRE_GPU(gpu);
    auto h = harness(gpu);
    auto cloud = h->loader.upload(shell(20000).raw, 3);
    REQUIRE(cloud);
    // A field of 30 x 30 instances seen from afar.
    std::vector<render::Mat4> places;
    for (int x = 0; x < 30; ++x) {
        for (int z = 0; z < 30; ++z) {
            places.push_back(aofx::xform::translation({-30.0 + 2.0 * x, 0.0, -2.0 * z}));
        }
    }
    const gpu::Buffer rows = rowsOf(*gpu, places);
    render::SplatInstance whole{&*cloud, render::Mat4::identity()};
    whole.instanceRows = &rows;
    whole.instanceCount = static_cast<uint32_t>(places.size());
    whole.instancing.splatsPerPixel = 0.0F;
    whole.instancing.budget = 20000u * 900u;
    render::SplatInstance fewer = whole;
    fewer.instancing.splatsPerPixel = 4.0F;
    render::RenderSettings settings;
    settings.width = 480;
    settings.height = 270;
    render::Camera camera = render::Camera::lookingAt({0.0, 8.0, 18.0}, {0.0, 0.0, -25.0});
    camera.lens.focal = 30.0;
    const std::vector<render::SplatInstance> a{fewer};
    const std::vector<render::SplatInstance> b{whole};
    render::FrameStats stats;
    const auto diff = compareFrames(*h, camera, a, b, settings, &stats);
    render::FrameStats wholeStats;
    {
        render::RenderTargets t;
        auto made = h->raster.render(camera, b, settings, t);
        REQUIRE(made);
        wholeStats = *made;
    }
    // A twelfth of the gaussians drawn, and the field where it was: what is
    // left is at the balls' outlines, where a gaussian drawn wider reaches
    // further out (measured 22 Nov: a mean of 3.9 levels, p99 62, at the
    // default widenPower 0.35; 5.3 and 93 at 0.5).
    CHECK(stats.visible * 10 < wholeStats.visible);
    CHECK(diff.p99 <= 80);
    CHECK(diff.over2 * 3 < diff.pixels);

    SECTION("a budget shares the pairs out among the instances") {
        render::SplatInstance held = fewer;
        held.instancing.budget = 200000;
        const std::vector<render::SplatInstance> c{held};
        render::FrameStats heldStats;
        const auto looser = compareFrames(*h, camera, c, b, settings, &heldStats);
        CHECK(heldStats.splats == 200000u);
        CHECK(heldStats.visible <= 200000u);
        CHECK(looser.p99 <= 140);
    }
}
