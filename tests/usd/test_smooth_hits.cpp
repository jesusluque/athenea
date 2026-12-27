// Copyright (c) 2026 jesus luque.
//
// A SMOOTH VERTEX'S LIGHTS, COUNTED WHOLE (docs/decisions.md, "The lamp a
// glass shows"): a lamp seen in a smooth glass was a reflection the path drew
// as often as the glass reflects -- four times in a hundred head on -- at
// that many times its value, and sixteen paths caught it zero, one or two
// times. Each delta direction a vertex can leave by is now followed to the
// first surface and the lights it meets added whole, at the lobe's weight
// times the chance of drawing it, and the drawn ray leaves them out. Checked
// through Hydra on a ball of smooth solid glass on a floor under a small
// bright lamp, a sun with an angle and a sky: the same light as the drawn
// rays alone, deep.
#include "../gpu/GpuTest.h"

#include <catch2/catch_approx.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <pxr/base/plug/registry.h>

#include "athenea/core/Platform.h"
#include "athenea/render/ReferenceRenderer.h"
#include "athenea/usd/StageRenderer.h"

using namespace athenea;
namespace fs = std::filesystem;

namespace {

[[maybe_unused]] const bool kPluginsRegistered = [] {
    pxr::PlugRegistry::GetInstance().RegisterPlugins(fs::path(ATHENEA_HYDRA_PLUGIN_DIR).string());
    return true;
}();

/// A grey floor at y 0, a ball of smooth solid glass of radius 0.5 standing on
/// it (a UV sphere fine enough for its reflections to be the lamp's), a
/// sphere lamp of 4 cm above and behind the camera's shoulder, a sun of two
/// degrees and a dim sky. The camera looks at the ball from 2.2 m.
fs::path stage() {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "smooth_hits";
    fs::create_directories(dir);
    const fs::path path = dir / "ball.usda";
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n"
           "def DomeLight \"Sky\"\n{\n    float inputs:intensity = 0.3\n}\n"
           "def DistantLight \"Sun\"\n{\n    float inputs:intensity = 2.5\n    float inputs:angle = 2\n"
           "    bool inputs:normalize = 1\n    float xformOp:rotateX = -40\n    float xformOp:rotateY = 25\n"
           "    uniform token[] xformOpOrder = [\"xformOp:rotateY\", \"xformOp:rotateX\"]\n}\n"
           "def SphereLight \"Lamp\"\n{\n    float inputs:radius = 0.04\n    float inputs:intensity = 3000\n"
           "    color3f inputs:color = (0.45, 0.65, 1)\n    double3 xformOp:translate = (0.6, 1.8, 1.2)\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
           "def Mesh \"Floor\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    rel material:binding = </Materials/Grey>\n"
           "    uniform token subdivisionScheme = \"none\"\n    uniform bool doubleSided = 1\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8)]\n}\n"
           "def Sphere \"Ball\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    double radius = 0.5\n"
           "    rel material:binding = </Materials/Glass>\n"
           "    double3 xformOp:translate = (0, 0.5, 0)\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
           "def Scope \"Materials\"\n{\n"
           "    def Material \"Grey\"\n    {\n"
           "        token outputs:surface.connect = </Materials/Grey/S.outputs:surface>\n"
           "        def Shader \"S\"\n        {\n"
           "            uniform token info:id = \"UsdPreviewSurface\"\n"
           "            color3f inputs:diffuseColor = (0.5, 0.5, 0.5)\n"
           "            float inputs:roughness = 0.5\n"
           "            token outputs:surface\n        }\n    }\n"
           "    def Material \"Glass\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glass/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
           "            color3f inputs:base_color = (1, 1, 1)\n"
           "            float inputs:transmission_weight = 1\n"
           "            color3f inputs:transmission_color = (0.93, 0.98, 1.0)\n"
           "            float inputs:specular_roughness = 0\n"
           "            float inputs:specular_ior = 1.5\n"
           "            token outputs:out\n        }\n    }\n}\n"
           "def Camera \"Camera\"\n{\n"
           "    float focalLength = 35\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.05, 1000)\n"
           "    double3 xformOp:translate = (0, 0.75, 2.2)\n"
           "    double xformOp:rotateX = -6\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n}\n";
    return path;
}

constexpr uint32_t kWidth = 96;
constexpr uint32_t kHeight = 72;

/// A frame of the ball, `total` paths in passes of `pass`, three bounces;
/// `whole`: a smooth vertex's lights counted whole (ATHENEA_SMOOTH_HITS).
gpu::Buffer drawn(test::Gpu* gpu, const fs::path& path, bool whole, uint32_t total, uint32_t pass) {
    platform::setEnv("ATHENEA_SMOOTH_HITS", whole ? "" : "0");
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setPathSamples(pass);
    (*renderer)->setPathTotal(total);
    (*renderer)->setPathBounces(3);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "rt");
    platform::setEnv("ATHENEA_SMOOTH_HITS", "");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    if (!made) FAIL(made.error().toString());
    return std::move(*made);
}

}   // namespace

TEST_CASE("a lamp a smooth glass shows is the same light counted whole",
          "[usd][gpu][mesh][path][glass][smooth]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path path = stage();
    // Held to the drawn rays alone, deep: what the engine did before.
    const gpu::Buffer reference = drawn(gpu, path, false, 2048, 16);
    auto lit = render::imageStats(*gpu->library, reference, kWidth, kHeight);
    REQUIRE(lit);
    CHECK(lit->mean[2] > 0.02);
    for (int k = 0; k < 2; ++k) {
        const gpu::Buffer image = drawn(gpu, path, k == 1, 16, 4);
        auto difference = render::compareHdr(*gpu->library, image, reference, kWidth, kHeight);
        REQUIRE(difference);
        std::printf("  %s, 16 paths: relMSE %.4f against the drawn rays' 2048\n", k == 1 ? "whole" : "drawn",
                    difference->relMse);
    }
    // Deep, counted whole, the same light: a percent and a half a channel.
    const gpu::Buffer deep = drawn(gpu, path, true, 1024, 16);
    auto deepStats = render::imageStats(*gpu->library, deep, kWidth, kHeight);
    REQUIRE(deepStats);
    std::printf("  whole, 1024 paths: mean (%.4f, %.4f, %.4f) against (%.4f, %.4f, %.4f)\n", deepStats->mean[0],
                deepStats->mean[1], deepStats->mean[2], lit->mean[0], lit->mean[1], lit->mean[2]);
    for (int c = 0; c < 3; ++c) {
        CHECK(deepStats->mean[c] == Catch::Approx(lit->mean[c]).epsilon(0.015));
    }
}

namespace {

/// A floor under a plate of solid glass 10 cm thick (OpenPBR, smooth, index
/// 1.5, not thin) 1 m up and 4 m across, a sphere lamp 1 m over the plate,
/// and a camera under the plate looking down at the floor it shades: every
/// pixel is floor lit through the glass. `glass` false: no plate.
fs::path plate(bool glass) {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "smooth_hits";
    fs::create_directories(dir);
    const fs::path path = dir / (glass ? "plate.usda" : "open.usda");
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n"
           "def SphereLight \"Lamp\"\n{\n    float inputs:radius = 0.05\n    float inputs:intensity = 400\n"
           "    double3 xformOp:translate = (0, 2.1, 0)\n    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n"
           "def Mesh \"Floor\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    rel material:binding = </Materials/Grey>\n"
           "    uniform token subdivisionScheme = \"none\"\n    uniform bool doubleSided = 1\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-8, 0, 8), (8, 0, 8), (8, 0, -8), (-8, 0, -8)]\n}\n";
    if (glass) {
        out << "def Cube \"Plate\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    double size = 1\n"
               "    rel material:binding = </Materials/Glass>\n"
               "    double3 xformOp:translate = (0, 1.05, 0)\n    float3 xformOp:scale = (4, 0.1, 4)\n"
               "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"]\n}\n";
    }
    out << "def Scope \"Materials\"\n{\n"
           "    def Material \"Grey\"\n    {\n"
           "        token outputs:surface.connect = </Materials/Grey/S.outputs:surface>\n"
           "        def Shader \"S\"\n        {\n"
           "            uniform token info:id = \"UsdPreviewSurface\"\n"
           "            color3f inputs:diffuseColor = (0.5, 0.5, 0.5)\n"
           "            float inputs:roughness = 0.5\n"
           "            token outputs:surface\n        }\n    }\n"
           "    def Material \"Glass\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glass/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
           "            color3f inputs:base_color = (1, 1, 1)\n"
           "            float inputs:transmission_weight = 1\n"
           "            float inputs:specular_roughness = 0\n"
           "            float inputs:specular_ior = 1.5\n"
           "            token outputs:out\n        }\n    }\n}\n"
           "def Camera \"Camera\"\n{\n"
           "    float focalLength = 35\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.05, 1000)\n"
           "    double3 xformOp:translate = (0, 0.8, 0.3)\n"
           "    double xformOp:rotateX = -80\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n}\n";
    return path;
}

/// A frame of `path` with the light through solid glass counted once or,
/// `once` false, as before (ATHENEA_SOLID_GLASS_ONCE=0).
gpu::Buffer plateFrame(test::Gpu* gpu, const fs::path& path, bool once, uint32_t total, uint32_t pass) {
    platform::setEnv("ATHENEA_SOLID_GLASS_ONCE", once ? "" : "0");
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setPathSamples(pass);
    (*renderer)->setPathTotal(total);
    (*renderer)->setPathBounces(2);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "rt");
    platform::setEnv("ATHENEA_SOLID_GLASS_ONCE", "");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    if (!made) FAIL(made.error().toString());
    return std::move(*made);
}

}   // namespace

// LIGHT THROUGH A SOLID GLASS, COUNTED ONCE (PathTracer.cpp, glassOnceOn):
// the shadow ray reaches the lamp straight through the plate at a weight of
// one, and the material's rays that cross it add nothing. A flat plate bends
// a ray back to where it was going, so what the floor under it receives is
// the open floor's light times what the plate's two faces pass -- (1 - R)^2,
// 0.92 for an index of 1.5 near the normal -- and the frame counted once must
// read that, neither less (a share lost between the two strategies) nor more
// (counted twice). What counting both ways reads is printed beside it.
TEST_CASE("a lamp through a plate of solid glass lights the floor by its shadow rays alone, the open floor times "
          "what the faces pass",
          "[usd][gpu][mesh][path][glass][smooth]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const gpu::Buffer open = plateFrame(gpu, plate(false), true, 256, 16);
    const gpu::Buffer once = plateFrame(gpu, plate(true), true, 256, 16);
    const gpu::Buffer twice = plateFrame(gpu, plate(true), false, 1024, 16);
    auto openStats = render::imageStats(*gpu->library, open, kWidth, kHeight);
    auto onceStats = render::imageStats(*gpu->library, once, kWidth, kHeight);
    auto twiceStats = render::imageStats(*gpu->library, twice, kWidth, kHeight);
    REQUIRE(openStats);
    REQUIRE(onceStats);
    REQUIRE(twiceStats);
    std::printf("  open %.4f, through the plate once %.4f (%.3f of open), as before %.4f (%.3f)\n", openStats->mean[1],
                onceStats->mean[1], onceStats->mean[1] / openStats->mean[1], twiceStats->mean[1],
                twiceStats->mean[1] / openStats->mean[1]);
    CHECK(openStats->mean[1] > 0.02);
    for (int c = 0; c < 3; ++c) {
        CHECK(onceStats->mean[c] == Catch::Approx(0.92 * openStats->mean[c]).epsilon(0.04));
    }
}
