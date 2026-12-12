// Copyright (c) 2026 jesus luque.
//
// WHAT THE PATH TRACER CHOOSES ITS LIGHT BY (docs/decisions.md, 4 Dec, "A
// light chosen by what it lays at the point"). A path asks one light a
// vertex. Chosen by the frame's power, a lamp in a room under a dome and a
// sun -- which count the whole scene's cross section, and of which the room
// sees a sliver -- was asked for twice in a hundred samples and brought most
// of the picture's light: unbiased, and speckled at any count a frame takes.
// Held here on that room: by power, by what each light lays at the point
// (`reach`) and by that and what the image's own paths have seen get through
// (`seen`), the same light arrives, each quieter than the one before, and
// the last -- which learns as it draws -- draws the same picture twice.
#include "../gpu/GpuTest.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_approx.hpp>
#include <pxr/base/plug/registry.h>

#include "athenea/render/ReferenceRenderer.h"
#include "athenea/usd/StageRenderer.h"

using namespace athenea;
namespace fs = std::filesystem;

namespace {

[[maybe_unused]] const bool kPluginsRegistered = [] {
    pxr::PlugRegistry::GetInstance().RegisterPlugins(fs::path(ATHENEA_HYDRA_PLUGIN_DIR).string());
    return true;
}();

void quad(std::ofstream& out, const char* name, const char* points) {
    out << "def Mesh \"" << name << "\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
        << "    rel material:binding = </Grey>\n"
        << "    uniform token subdivisionScheme = \"none\"\n    uniform bool doubleSided = 1\n"
        << "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
        << "    point3f[] points = [" << points << "]\n}\n";
}

/// A floor, a roof over all of it and a wall behind, matte grey, on a land
/// of a hundred and twenty metres; a lamp under the roof, a spot beside it
/// that lights one end of the floor, and a sky and a sun outside that reach
/// the floor only along its open edges.
fs::path room() {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "light_choice";
    fs::create_directories(dir);
    const fs::path path = dir / "room.usda";
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n"
           "def DomeLight \"Sky\"\n{\n    float inputs:intensity = 0.6\n}\n"
           "def DistantLight \"Sun\"\n{\n    float inputs:intensity = 2.5\n    float inputs:angle = 2\n"
           "    bool inputs:normalize = 1\n    float xformOp:rotateX = -55\n    float xformOp:rotateY = 30\n"
           "    uniform token[] xformOpOrder = [\"xformOp:rotateY\", \"xformOp:rotateX\"]\n}\n"
           "def SphereLight \"Lamp\"\n{\n    float inputs:radius = 0.12\n    float inputs:intensity = 250\n"
           "    color3f inputs:color = (1, 0.72, 0.42)\n    double3 xformOp:translate = (-1, 2.2, 0)\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
           "def SphereLight \"Spot\" (\n    prepend apiSchemas = [\"ShapingAPI\"]\n)\n{\n"
           "    float inputs:radius = 0.08\n    float inputs:intensity = 900\n"
           "    color3f inputs:color = (0.45, 0.65, 1)\n    float inputs:shaping:cone:angle = 28\n"
           "    float xformOp:rotateX = -90\n    double3 xformOp:translate = (2.5, 2.6, 0.5)\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n}\n"
           "def Camera \"Camera\"\n{\n    float focalLength = 20\n"
           "    float horizontalAperture = 36\n    float verticalAperture = 20.25\n"
           "    float2 clippingRange = (0.05, 100)\n"
           "    double3 xformOp:translate = (0, 1.6, 5.5)\n    float xformOp:rotateX = -16\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n}\n"
           "def Material \"Grey\"\n{\n    token outputs:surface.connect = </Grey/Surface.outputs:surface>\n"
           "    def Shader \"Surface\"\n    {\n        uniform token info:id = \"UsdPreviewSurface\"\n"
           "        color3f inputs:diffuseColor = (0.5, 0.5, 0.5)\n        float inputs:roughness = 0.7\n"
           "        token outputs:surface\n    }\n}\n";
    // The land the room stands on: what makes the scene large, and a dome's
    // and a sun's power with it.
    quad(out, "Land", "(-60, -0.02, -60), (-60, -0.02, 60), (60, -0.02, 60), (60, -0.02, -60)");
    quad(out, "Floor", "(-5, 0, -4), (-5, 0, 4), (5, 0, 4), (5, 0, -4)");
    quad(out, "Roof", "(-6, 3, -5), (6, 3, -5), (6, 3, 5), (-6, 3, 5)");
    quad(out, "Wall", "(-5, 0, -4), (5, 0, -4), (5, 3, -4), (-5, 3, -4)");
    return path;
}

constexpr uint32_t kWidth = 480;
constexpr uint32_t kHeight = 270;

/// The room's direct light by one choice: `total` paths a pixel in passes of
/// `samples`, from a renderer of its own.
gpu::Buffer drawn(test::Gpu* gpu, const fs::path& path, const char* choice, uint32_t total, uint32_t samples) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setLightChoice(choice);
    (*renderer)->setPathSamples(samples);
    (*renderer)->setPathTotal(total);
    (*renderer)->setPathBounces(0);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "rt");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    if (!made) FAIL(made.error().toString());
    return std::move(*made);
}

}   // namespace

TEST_CASE("a lamp in a room under a sky is the same light by any choice of light, and quieter by what it lays "
          "and by what was seen of it",
          "[usd][gpu][mesh][path][lights][choice]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path path = room();
    // What the three are held to: the choice by reach at 2048 paths, whose
    // own error is a hundredth of what is measured below.
    const gpu::Buffer reference = drawn(gpu, path, "reach", 2048, 64);
    auto lit = render::imageStats(*gpu->library, reference, kWidth, kHeight);
    REQUIRE(lit);
    CHECK(lit->mean[1] > 0.02);
    double error[3] = {};
    uint64_t off[3] = {};
    const char* const kChoices[3] = {"power", "reach", "seen"};
    for (int k = 0; k < 3; ++k) {
        const gpu::Buffer image = drawn(gpu, path, kChoices[k], 16, 4);
        auto stats = render::imageStats(*gpu->library, image, kWidth, kHeight);
        REQUIRE(stats);
        auto difference = render::compareHdr(*gpu->library, image, reference, kWidth, kHeight);
        REQUIRE(difference);
        error[k] = difference->relMse;
        auto shown = render::compareImages(*gpu->library, image, reference, kWidth, kHeight);
        REQUIRE(shown);
        off[k] = shown->over2;
        std::printf("  by %-5s 16 paths: mean (%.4f, %.4f, %.4f) against (%.4f, %.4f, %.4f), relMSE %.4f, %llu of %llu "
                    "pixels over two codes\n",
                    kChoices[k], stats->mean[0], stats->mean[1], stats->mean[2], lit->mean[0], lit->mean[1], lit->mean[2],
                    difference->relMse, static_cast<unsigned long long>(shown->over2),
                    static_cast<unsigned long long>(shown->pixels));
        // The same light: a choice changes a picture's noise and not its mean.
        for (int c = 0; c < 3; ++c) {
            CHECK(stats->mean[c] == Catch::Approx(lit->mean[c]).epsilon(0.03));
        }
    }
    // By power the lamp is asked for a few times in a hundred; by reach as
    // often as it lights. By what was seen the sky and the sun the roof stops
    // are let go as well, and more of the picture is right -- while where a
    // cell's count is wrong for a corner of it a sample is rarer and heavier,
    // which a squared error weighs: held to no more than twice reach's.
    CHECK(error[1] < 0.5 * error[0]);
    CHECK(error[2] < 2.0 * error[1]);
    CHECK(off[1] < off[0]);
    CHECK(off[2] < off[1]);
    // What was seen is the image's own, and counted by atomics: the picture
    // is one picture.
    const gpu::Buffer first = drawn(gpu, path, "seen", 16, 4);
    const gpu::Buffer second = drawn(gpu, path, "seen", 16, 4);
    auto words = render::countDifferent(*gpu->library, first, second, kWidth * kHeight * 4);
    REQUIRE(words);
    std::printf("  by seen, twice: %llu floats differ\n", static_cast<unsigned long long>(*words));
    CHECK(*words == 0);
}

TEST_CASE("a path traced image tells each of its passes to whoever listens, up to the total it is drawn until",
          "[usd][gpu][mesh][path][progress]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    auto renderer = usd::StageRenderer::open(room());
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setPathSamples(4);
    (*renderer)->setPathTotal(16);
    (*renderer)->setPathBounces(0);
    std::vector<usd::RenderProgress> told;
    (*renderer)->setProgress([&told](const usd::RenderProgress& at) { told.push_back(at); });
    auto image = (*renderer)->render("/Camera", 0.0, 96, 54, "rt");
    if (!image) FAIL(image.error().toString());
    REQUIRE(!told.empty());
    for (size_t k = 0; k < told.size(); ++k) {
        CHECK(told[k].pass == k + 1);
        CHECK(told[k].total == 16);
        CHECK(told[k].paths <= 16);
        if (k > 0) CHECK(told[k].paths >= told[k - 1].paths);
    }
    CHECK(told.back().paths == 16);
    // Nobody listening, nothing told; and an image of one pass has no progress to tell.
    const size_t before = told.size();
    (*renderer)->setProgress({});
    REQUIRE((*renderer)->render("/Camera", 0.0, 96, 54, "rt"));
    CHECK(told.size() == before);
    (*renderer)->setProgress([&told](const usd::RenderProgress& at) { told.push_back(at); });
    (*renderer)->setPathTotal(1);
    REQUIRE((*renderer)->render("/Camera", 0.0, 96, 54, "rt"));
    CHECK(told.size() == before);
}
