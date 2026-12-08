// Copyright (c) 2026 jesus luque.
//
// THE SKY A MESH DOES NOT SEE (`athenea:skyOcclusion`, docs/decisions.md,
// "The sky a mesh does not see, on the raster route"): a floor under an even
// white dome, drawn by the rasteriser with the dome prefiltered. A roof 24
// across one unit above it, out of the camera's view, covers every direction
// whose tangent from the normal is under 12: 144/145 of the cosine-weighted
// sky (the rays have no limit of length). Those rays meet a surface the frame
// does not hold, so each brings 0.35 of the dome's radiance, and the floor
// reads 1/145 + 144/145 x 0.35 = 0.354 of what it reads in the open. Without
// the setting the roof changes nothing, and with it an open floor keeps its
// level.
//
// The same floor a mirror (a metal of no roughness) takes the sky along one
// ray, the eye's reflected: under the roof that ray meets the roof, which
// the frame does not hold, and the floor reads 0.35 of the open mirror.
//
// A roof of clear glass, one face of index 1.5, lets 0.96 of a ray through:
// the floor reads 1/145 + 144/145 x 0.96 = 0.960 of the open floor.
#include "../gpu/GpuTest.h"

#include <catch2/catch_approx.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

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

constexpr uint32_t kWidth = 192;
constexpr uint32_t kHeight = 144;

fs::path floorStage(const std::string& name, bool roof, bool mirror = false, bool glass = false) {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "sky_occlusion";
    fs::create_directories(dir);
    const fs::path path = dir / name;
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
           "def DomeLight \"Sky\"\n{\n    float inputs:intensity = 1\n}\n"
           "def Mesh \"Floor\"\n{\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-20, 0, 20), (20, 0, 20), (20, 0, -20), (-20, 0, -20)]\n"
           "    uniform token subdivisionScheme = \"none\"\n"
        << (mirror ? "    rel material:binding = </Mirror>\n" : "") << "    uniform bool doubleSided = 1\n}\n";
    if (mirror) {
        out << "def Material \"Mirror\"\n{\n"
               "    token outputs:surface.connect = </Mirror/Surface.outputs:surface>\n"
               "    def Shader \"Surface\"\n    {\n"
               "        uniform token info:id = \"UsdPreviewSurface\"\n"
               "        color3f inputs:diffuseColor = (1, 1, 1)\n"
               "        float inputs:metallic = 1\n        float inputs:roughness = 0\n"
               "        token outputs:surface\n    }\n}\n";
    }
    if (roof) {
        out << "def Mesh \"Roof\"\n{\n"
               "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
               "    point3f[] points = [(-12, 1, 12), (12, 1, 12), (12, 1, -12), (-12, 1, -12)]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
            << (glass ? "    rel material:binding = </Glass>\n" : "") << "    uniform bool doubleSided = 1\n}\n";
    }
    if (glass) {
        out << "def Material \"Glass\"\n{\n"
               "    token outputs:mtlx:surface.connect = </Glass/Surface.outputs:out>\n"
               "    def Shader \"Surface\"\n    {\n"
               "        uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
               "        float inputs:transmission_weight = 1\n"
               "        color3f inputs:transmission_color = (1, 1, 1)\n"
               "        float inputs:specular_roughness = 0\n        float inputs:specular_ior = 1.5\n"
               "        token outputs:out\n    }\n}\n";
    }
    out << "def Camera \"Camera\"\n{\n"
           "    double3 xformOp:translate = (0, 0.6, 0)\n"
           "    float xformOp:rotateX = -35\n"
           "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\"]\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.05, 1000)\n}\n";
    return path;
}

/// The middle third of the frame, drawn by the rasteriser.
double floorLevel(test::Gpu* gpu, const fs::path& path, bool occluded) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setSkyOcclusion(occluded);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "raster");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    auto stats = render::imageStats(*gpu->library, *made, kWidth, kHeight, kWidth / 3, kHeight / 3,
                                    2 * kWidth / 3, 2 * kHeight / 3);
    REQUIRE(stats);
    return stats->mean[1];
}

/// A wall across the view, four units from the eye, and before it, on the
/// view's axis, a box a unit deep: its back and its sides the eye does not
/// see, and all of them lie behind the front face the frame holds.
fs::path wallStage(const std::string& name, bool box, float albedo) {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "sky_occlusion";
    fs::create_directories(dir);
    const fs::path path = dir / name;
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
           "def DomeLight \"Sky\"\n{\n    float inputs:intensity = 1\n}\n"
           "def Mesh \"Wall\"\n{\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-20, -20, -4), (20, -20, -4), (20, 20, -4), (-20, 20, -4)]\n"
           "    uniform token subdivisionScheme = \"none\"\n    uniform bool doubleSided = 1\n}\n";
    if (box) {
        out << "def Cube \"Box\"\n{\n    double size = 1\n"
               "    double3 xformOp:translate = (0, 0, -3)\n    float3 xformOp:scale = (0.6, 0.8, 1)\n"
               "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"]\n"
               "    rel material:binding = </Paint>\n}\n"
               "def Material \"Paint\"\n{\n"
               "    token outputs:surface.connect = </Paint/Surface.outputs:surface>\n"
               "    def Shader \"Surface\"\n    {\n"
               "        uniform token info:id = \"UsdPreviewSurface\"\n"
               "        color3f inputs:diffuseColor = (" << albedo << ", " << albedo << ", " << albedo << ")\n"
               "        float inputs:roughness = 1\n"
               "        token outputs:surface\n    }\n}\n";
    }
    out << "def Camera \"Camera\"\n{\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.05, 1000)\n}\n";
    return path;
}

/// The wall beside the box: the frame's right edge, the middle third of its
/// height.
double wallLevel(test::Gpu* gpu, const fs::path& path, bool occluded) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setSkyOcclusion(occluded);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "raster");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    auto stats = render::imageStats(*gpu->library, *made, kWidth, kHeight, 16 * kWidth / 20, kHeight / 3,
                                    19 * kWidth / 20, 2 * kHeight / 3);
    REQUIRE(stats);
    return stats->mean[1];
}

}   // namespace

TEST_CASE("a roof takes from a floor the sky it covers, on the raster route", "[usd][gpu][mesh][raster][dome][sky]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path open = floorStage("open.usda", false);
    const fs::path roofed = floorStage("roofed.usda", true);
    const double openPlain = floorLevel(gpu, open, false);
    const double openOccluded = floorLevel(gpu, open, true);
    const double roofedPlain = floorLevel(gpu, roofed, false);
    const double roofedOccluded = floorLevel(gpu, roofed, true);
    std::printf("  the floor in the open %.4f, with the setting %.4f; under the roof %.4f, with the setting %.4f (%.3f)\n",
                openPlain, openOccluded, roofedPlain, roofedOccluded, roofedOccluded / openPlain);
    REQUIRE(openPlain > 0.05);
    CHECK(openOccluded == Catch::Approx(openPlain).epsilon(0.01));
    CHECK(roofedPlain == Catch::Approx(openPlain).epsilon(0.01));
    CHECK(roofedOccluded / openPlain == Catch::Approx(1.0 / 145.0 + 144.0 / 145.0 * 0.35).epsilon(0.03));
}

TEST_CASE("a roof takes from a mirror floor the sky its reflection meets, on the raster route",
          "[usd][gpu][mesh][raster][dome][sky]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path open = floorStage("mirror_open.usda", false, true);
    const fs::path roofed = floorStage("mirror_roofed.usda", true, true);
    const double openPlain = floorLevel(gpu, open, false);
    const double openOccluded = floorLevel(gpu, open, true);
    const double roofedPlain = floorLevel(gpu, roofed, false);
    const double roofedOccluded = floorLevel(gpu, roofed, true);
    std::printf("  the mirror in the open %.4f, with the setting %.4f; under the roof %.4f, with the setting %.4f (%.3f)\n",
                openPlain, openOccluded, roofedPlain, roofedOccluded, roofedOccluded / openPlain);
    REQUIRE(openPlain > 0.05);
    CHECK(openOccluded == Catch::Approx(openPlain).epsilon(0.01));
    CHECK(roofedPlain == Catch::Approx(openPlain).epsilon(0.01));
    CHECK(roofedOccluded / openPlain == Catch::Approx(0.35).epsilon(0.03));
}

TEST_CASE("a roof of glass takes from a floor what its face reflects, on the raster route",
          "[usd][gpu][mesh][raster][dome][sky]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const double open = floorLevel(gpu, floorStage("open.usda", false), false);
    const double glazed = floorLevel(gpu, floorStage("glazed.usda", true, false, true), true);
    std::printf("  the floor in the open %.4f; under a roof of glass, with the setting %.4f (%.3f)\n", open, glazed,
                glazed / open);
    REQUIRE(open > 0.05);
    CHECK(glazed / open == Catch::Approx(1.0 / 145.0 + 144.0 / 145.0 * 0.96).epsilon(0.02));
}

// A RAY THAT ENDS BEHIND WHAT THE FRAME HOLDS takes that pixel's albedo under
// the sky, not the grey of a surface unseen: the wall beside a box sees the
// box's back face, which the eye does not. Under an even dome a white box
// gives the wall back all it covers, a black one none of it, and one of
// half albedo half; the grey alone would give the three the same wall.
TEST_CASE("a face the eye does not see gives the sky back by its albedo, on the raster route",
          "[usd][gpu][mesh][raster][dome][sky]") {
    ATHENEA_REQUIRE_GPU(gpu);
    const gpu::Caps& caps = gpu->device->caps();
    if (!caps.rasterization || !caps.rayQuery || !caps.accelerationStructure) {
        SKIP("needs rasterisation and ray queries");
    }
    const double open = wallLevel(gpu, wallStage("wall_open.usda", false, 1.0F), true);
    const double white = wallLevel(gpu, wallStage("wall_white.usda", true, 1.0F), true);
    const double half = wallLevel(gpu, wallStage("wall_half.usda", true, 0.5F), true);
    const double black = wallLevel(gpu, wallStage("wall_black.usda", true, 0.0F), true);
    std::printf("  the wall in the open %.4f; beside a box white %.4f, of half albedo %.4f, black %.4f\n", open, white,
                half, black);
    REQUIRE(open > 0.05);
    // Every face the eye does not see lies behind the front face in the
    // frame (the box is on the view's axis), so the white box gives back all
    // it covers; the grey of a surface unseen would give 0.35 whatever the
    // box's colour, and the three walls would be one.
    CHECK(white == Catch::Approx(open).epsilon(0.01));
    CHECK(black < 0.9 * open);
    CHECK(half == Catch::Approx(0.5 * (white + black)).epsilon(0.02));
}
