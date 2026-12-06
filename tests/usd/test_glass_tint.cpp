// Copyright (c) 2026 jesus luque.
//
// A THIN LENS IS TWO FACES (docs/decisions.md, "A ray leaves a surface by a
// hair"): the Corvette's tail lamps are white emitters behind a red lens, a
// closed solid 1.1 mm thick of OpenPBR glass whose transmission colour is
// sqrt(base_color) = (0.8319, 0, 0.1049), so that the two faces give the base
// colour between them. The path tracer started a ray that went into the lens
// some 7 mm past its entry point -- 1e-3 of the position's magnitude along the
// normal, along the ray and again as TMin, three metres from the origin --
// so it never met the far face: one tint and one Fresnel, blue 12.6% of red
// where Cycles reads 1.6%, and the lamps came out magenta. Checked through
// Hydra on an emitting quad behind a slab of glass three metres from the
// origin, the camera at the origin looking straight through: what reaches
// the camera is the slab's transmittance, channel by channel.
#include "../gpu/GpuTest.h"

#include <catch2/catch_approx.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <pxr/base/plug/registry.h>

#include "athenea/io/RawSplats.h"
#include "athenea/render/ReferenceRenderer.h"
#include "athenea/usd/Export.h"
#include "athenea/usd/StageRenderer.h"

using namespace athenea;
namespace fs = std::filesystem;

namespace {

[[maybe_unused]] const bool kPluginsRegistered = [] {
    pxr::PlugRegistry::GetInstance().RegisterPlugins(fs::path(ATHENEA_HYDRA_PLUGIN_DIR).string());
    return true;
}();

fs::path scratch(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "glass_tint";
    fs::create_directories(dir);
    return dir / name;
}

/// What the stage holds: a white emitting 2 x 2 quad at z -3.2, emission 1;
/// in front of it, a 1 x 1 slab of OpenPBR glass whose near face is at z -3
/// and which is `thickness` deep (a closed box), or with `sheet` a single
/// quad at z -3 that is a thin wall; smooth, index 1.6, transmission colour
/// `tint`. The camera at the origin looks down -z, so the middle of the frame
/// sees the emitter through the glass, nearly at normal incidence.
struct SlabScene {
    float       thickness = 0.001F;
    bool        sheet = false;
    bool        standard = false;   ///< standard_surface, `thin_walled` = `thin`
    bool        thin = false;
    const char* tint = "0.8319, 0, 0.1049";
    const char* base = "0.692, 0, 0.011";
};

fs::path stage(const std::string& name, const SlabScene& scene) {
    const fs::path path = scratch(name);
    const float zNear = -3.0F;
    const float zFar = zNear - scene.thickness;
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
           "def Mesh \"Lamp\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-1, -1, -3.2), (1, -1, -3.2), (1, 1, -3.2), (-1, 1, -3.2)]\n"
           "    uniform token subdivisionScheme = \"none\"\n"
           "    uniform bool doubleSided = 1\n"
           "    rel material:binding = </Materials/Glow>\n}\n";
    if (scene.sheet) {
        out << "def Mesh \"Lens\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
               "    point3f[] points = [(-0.5, -0.5, "
            << zNear << "), (0.5, -0.5, " << zNear << "), (0.5, 0.5, " << zNear << "), (-0.5, 0.5, " << zNear
            << ")]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
               "    uniform bool doubleSided = 1\n"
               "    rel material:binding = </Materials/Glass>\n}\n";
    } else {
        // Outward faces, counter-clockwise from outside: far, near, -x, +x,
        // bottom, top.
        out << "def Mesh \"Lens\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n"
               "    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 4, 7, 3, 1, 2, 6, 5, 0, 1, 5, 4, 3, 7, 6, 2]\n"
               "    point3f[] points = [(-0.5, -0.5, "
            << zFar << "), (0.5, -0.5, " << zFar << "), (0.5, 0.5, " << zFar << "), (-0.5, 0.5, " << zFar
            << "),\n"
               "                        (-0.5, -0.5, "
            << zNear << "), (0.5, -0.5, " << zNear << "), (0.5, 0.5, " << zNear << "), (-0.5, 0.5, " << zNear
            << ")]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
               "    uniform bool doubleSided = 1\n"
               "    rel material:binding = </Materials/Glass>\n}\n";
    }
    out << "def Scope \"Materials\"\n{\n"
           "    def Material \"Glow\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glow/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_surface_unlit\"\n"
           "            float inputs:emission = 1\n"
           "            color3f inputs:emission_color = (1, 1, 1)\n"
           "            token outputs:out\n        }\n    }\n"
           "    def Material \"Glass\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glass/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n";
    if (scene.standard) {
        out << "            uniform token info:id = \"ND_standard_surface_surfaceshader\"\n"
               "            float inputs:base = 0\n"
               "            float inputs:transmission = 1\n"
               "            color3f inputs:transmission_color = ("
            << scene.tint
            << ")\n"
               "            float inputs:specular_roughness = 0\n"
               "            float inputs:specular_IOR = 1.6\n"
               "            bool inputs:thin_walled = "
            << (scene.thin ? 1 : 0) << "\n";
    } else {
        out << "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
               "            color3f inputs:base_color = ("
            << scene.base
            << ")\n"
               "            float inputs:transmission_weight = 1\n"
               "            color3f inputs:transmission_color = ("
            << scene.tint
            << ")\n"
               "            float inputs:specular_roughness = 0\n"
               "            float inputs:specular_ior = 1.6\n"
               "            bool inputs:geometry_thin_walled = "
            << (scene.sheet ? 1 : 0) << "\n";
    }
    out << "            token outputs:out\n        }\n    }\n}\n"
           "def Camera \"Camera\"\n{\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.1, 1000)\n}\n";
    return path;
}

constexpr uint32_t kWidth = 48;
constexpr uint32_t kHeight = 36;

/// The middle third of a path traced frame of `path`, 256 paths a pixel:
/// the emitter through the glass, within a few degrees of normal incidence.
render::ImageStats middle(test::Gpu* gpu, const fs::path& path) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setPathSamples(256);
    (*renderer)->setPathTotal(256);
    (*renderer)->setPathBounces(1);
    auto image = (*renderer)->render("/Camera", 0.0, kWidth, kHeight, "rt");
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    auto stats = render::imageStats(*gpu->library, *made, kWidth, kHeight, kWidth / 3, kHeight / 3,
                                    2 * kWidth / 3, 2 * kHeight / 3);
    REQUIRE(stats);
    return *stats;
}

bool tracesRays(test::Gpu* gpu) {
    const gpu::Caps& caps = gpu->device->caps();
    return caps.rasterization && caps.rayQuery && caps.accelerationStructure;
}

void report(const char* what, const render::ImageStats& s) {
    std::printf("  %s: (%.4f, %.5f, %.5f), green and blue over red %.5f and %.5f\n", what, s.mean[0], s.mean[1],
                s.mean[2], s.mean[1] / s.mean[0], s.mean[2] / s.mean[0]);
}

}   // namespace

/// What a smooth dielectric of index 1.6 lets through at normal incidence,
/// one face: 1 - R, R = ((n - 1) / (n + 1))^2.
constexpr double kReflect = (0.6 / 2.6) * (0.6 / 2.6);
constexpr double kFace = 1.0 - kReflect;

// Before f6688cc: B/R 0.1261 -- one face of the 1 mm slab, the ray into it
// started past the other. After: both faces, each tinting and each taking its
// Fresnel once, as OpenPBR's transmission tint (transmission_depth 0) and
// Cycles have it: B/R (0.1049 / 0.8319)^2 = 0.0159 (measured 0.01590) and R
// 0.8319^2 (1 - R)^2 = 0.620. Until the transmission paid its Fresnel once
// (kFlagOwnFresnel) the specular layer over it charged it a second time:
// 0.5556 = 0.692 x 0.9467^4 at both thicknesses, 0.5135 the pure red, 0.7066
// the thin wall. Held as well to the same slab 10 cm thick, which no margin
// ever stepped through.
TEST_CASE("a red lens 1 mm thick tints the lamp behind it at both its faces",
          "[usd][gpu][mesh][path][emissive][glass]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const double tR = 0.8319;
    const double tB = 0.1049;
    SlabScene thick;
    thick.thickness = 0.1F;
    SlabScene red;
    red.tint = "0.8, 0, 0";
    red.base = "0.64, 0, 0";
    SlabScene redThick = red;
    redThick.thickness = 0.1F;
    SlabScene sheet;
    sheet.sheet = true;
    const render::ImageStats thin = middle(gpu, stage("slab_1mm.usda", SlabScene{}));
    const render::ImageStats deep = middle(gpu, stage("slab_10cm.usda", thick));
    const render::ImageStats redThin = middle(gpu, stage("slab_1mm_red.usda", red));
    const render::ImageStats redDeep = middle(gpu, stage("slab_10cm_red.usda", redThick));
    const render::ImageStats wall = middle(gpu, stage("sheet.usda", sheet));
    report("a 1 mm red slab three metres out", thin);
    report("the same 10 cm thick", deep);
    report("a 1 mm pure red slab", redThin);
    report("the same 10 cm thick", redDeep);
    report("a thin red wall", wall);
    for (const render::ImageStats* s : {&thin, &deep, &redThin, &redDeep, &wall}) {
        REQUIRE(s->mean[0] > 0.1);
        CHECK(s->mean[1] / s->mean[0] < 1.0e-3);   // the tint has no green
    }
    // Two faces, two tints: blue over red the tint's ratio squared.
    CHECK(thin.mean[2] / thin.mean[0] == Catch::Approx((tB / tR) * (tB / tR)).epsilon(0.02));
    CHECK(deep.mean[2] / deep.mean[0] == Catch::Approx((tB / tR) * (tB / tR)).epsilon(0.02));
    // And the light of two faces: what the thick slab passes (one face of the
    // thin one let a third more through).
    CHECK(thin.mean[0] == Catch::Approx(deep.mean[0]).epsilon(0.01));
    CHECK(thin.mean[2] == Catch::Approx(deep.mean[2]).epsilon(0.02));
    // A pure red passes no blue at all, at either thickness.
    CHECK(redThin.mean[2] / redThin.mean[0] < 1.0e-3);
    CHECK(redThin.mean[0] == Catch::Approx(redDeep.mean[0]).epsilon(0.01));
    // A thin wall is one face: one tint.
    CHECK(wall.mean[2] / wall.mean[0] == Catch::Approx(tB / tR).epsilon(0.02));
    // The levels, one Fresnel a face (the light bouncing inside a solid adds
    // R^2 of it, 0.3%): a face's 1 - R, and a thin wall's 1 - 2R / (1 + R).
    CHECK(thin.mean[0] == Catch::Approx(tR * tR * kFace * kFace).epsilon(0.03));
    CHECK(redThin.mean[0] == Catch::Approx(0.8 * 0.8 * kFace * kFace).epsilon(0.03));
    CHECK(wall.mean[0] == Catch::Approx(tR * (1.0 - 2.0 * kReflect / (1.0 + kReflect))).epsilon(0.03));
}

// standard_surface's own graph spends `thin_walled` only on translucent over
// subsurface and leaves the `surface` constructor's input unwired, so until
// the compiler took the graph's input a thin-walled standard_surface glass
// was a solid (splat2mesh's wine glass rendered the same either way). A
// sheet reads as OpenPBR's thin wall, and a closed 10 cm box as two of them:
// (tR (1 - 2R / (1 + R)))^2, some 10% under the solid's (tR (1 - R))^2.
TEST_CASE("a thin-walled standard_surface glass is a thin wall, as OpenPBR's",
          "[usd][gpu][mesh][path][emissive][glass]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const double tR = 0.8319;
    const double tB = 0.1049;
    const double wallPass = 1.0 - 2.0 * kReflect / (1.0 + kReflect);
    SlabScene openPbr;
    openPbr.sheet = true;
    SlabScene sheet = openPbr;
    sheet.standard = true;
    sheet.thin = true;
    SlabScene box;
    box.thickness = 0.1F;
    box.standard = true;
    box.thin = true;
    SlabScene solid = box;
    solid.thin = false;
    const render::ImageStats wall = middle(gpu, stage("sheet_openpbr.usda", openPbr));
    const render::ImageStats standardWall = middle(gpu, stage("sheet_standard.usda", sheet));
    const render::ImageStats walls = middle(gpu, stage("box_standard_thin.usda", box));
    const render::ImageStats solidBox = middle(gpu, stage("box_standard_solid.usda", solid));
    report("an OpenPBR thin wall", wall);
    report("a standard_surface thin wall", standardWall);
    report("a 10 cm standard_surface box, thin-walled", walls);
    report("the same box solid", solidBox);
    CHECK(standardWall.mean[0] == Catch::Approx(wall.mean[0]).epsilon(0.01));
    CHECK(standardWall.mean[2] / standardWall.mean[0] == Catch::Approx(tB / tR).epsilon(0.02));
    CHECK(walls.mean[0] == Catch::Approx(tR * tR * wallPass * wallPass).epsilon(0.03));
    CHECK(walls.mean[2] / walls.mean[0] == Catch::Approx((tB / tR) * (tB / tR)).epsilon(0.02));
    CHECK(solidBox.mean[0] == Catch::Approx(tR * tR * kFace * kFace).epsilon(0.03));
}

// THE RASTER ROUTE'S SCREEN-SPACE REFRACTION (`athenea:screenSpaceRefraction`,
// docs/decisions.md, "Glass that bends what stands behind it, on the raster
// route"): the same slabs drawn by the rasteriser, the emitter read from the
// frame drawn without the glass, through the solid's two faces found by the
// exit layer, or the thin wall's one. At normal incidence what comes through
// is what the path tracer passes: each face's Fresnel and tint once.
render::ImageStats middleRaster(test::Gpu* gpu, const fs::path& path, bool refract) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    (*renderer)->setScreenSpaceRefraction(refract);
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
    return *stats;
}

TEST_CASE("the raster route's refraction passes what the path tracer does through a slab and a wall",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) {
        SKIP("needs rasterisation");
    }
    const double tR = 0.8319;
    const double tB = 0.1049;
    SlabScene thick;
    thick.thickness = 0.1F;
    SlabScene sheet;
    sheet.sheet = true;
    const fs::path slabPath = stage("raster_slab_10cm.usda", thick);
    const fs::path sheetPath = stage("raster_sheet.usda", sheet);
    const render::ImageStats slab = middleRaster(gpu, slabPath, true);
    const render::ImageStats wall = middleRaster(gpu, sheetPath, true);
    const render::ImageStats without = middleRaster(gpu, slabPath, false);
    report("raster, refracted, a 10 cm red slab", slab);
    report("raster, refracted, a thin red wall", wall);
    report("raster, the slab without the refraction", without);
    CHECK(slab.mean[0] == Catch::Approx(tR * tR * kFace * kFace).epsilon(0.03));
    CHECK(slab.mean[1] / slab.mean[0] < 1.0e-3);
    CHECK(slab.mean[2] / slab.mean[0] == Catch::Approx((tB / tR) * (tB / tR)).epsilon(0.03));
    CHECK(wall.mean[0] == Catch::Approx(tR * (1.0 - 2.0 * kReflect / (1.0 + kReflect))).epsilon(0.03));
    CHECK(wall.mean[2] / wall.mean[0] == Catch::Approx(tB / tR).epsilon(0.03));
    if (tracesRays(gpu)) {
        const render::ImageStats traced = middle(gpu, slabPath);
        report("path traced, the same slab", traced);
        CHECK(slab.mean[0] == Catch::Approx(traced.mean[0]).epsilon(0.03));
        CHECK(slab.mean[2] == Catch::Approx(traced.mean[2]).epsilon(0.05));
    }
}

// And where the bent ray lands: a lamp's left half-plane seen through a slab
// 0.5 deep turned 30 degrees about y, which shifts its edge sideways by
// t sin(a) (1 - cos(a) / sqrt(n^2 - sin^2(a))), some 0.11 at index 1.6. The
// edge's column is read from a band's mean over the level of light inside it.
namespace {

fs::path tiltedStage(const std::string& name, bool glass) {
    const fs::path path = scratch(name);
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
           "def Mesh \"Lamp\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-3, -2, -4.5), (0, -2, -4.5), (0, 2, -4.5), (-3, 2, -4.5)]\n"
           "    uniform token subdivisionScheme = \"none\"\n"
           "    uniform bool doubleSided = 1\n"
           "    rel material:binding = </Materials/Glow>\n}\n";
    if (glass) {
        out << "def Mesh \"Slab\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    double3 xformOp:translate = (0, 0, -3)\n"
               "    float xformOp:rotateY = 30\n"
               "    uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateY\"]\n"
               "    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n"
               "    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 4, 7, 3, 1, 2, 6, 5, 0, 1, 5, 4, 3, 7, 6, 2]\n"
               "    point3f[] points = [(-1, -1, -0.25), (1, -1, -0.25), (1, 1, -0.25), (-1, 1, -0.25),\n"
               "                        (-1, -1, 0.25), (1, -1, 0.25), (1, 1, 0.25), (-1, 1, 0.25)]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
               "    uniform bool doubleSided = 1\n"
               "    rel material:binding = </Materials/Glass>\n}\n";
    }
    out << "def Scope \"Materials\"\n{\n"
           "    def Material \"Glow\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glow/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_surface_unlit\"\n"
           "            float inputs:emission = 1\n"
           "            color3f inputs:emission_color = (1, 1, 1)\n"
           "            token outputs:out\n        }\n    }\n"
           "    def Material \"Glass\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glass/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
           "            float inputs:transmission_weight = 1\n"
           "            float inputs:specular_roughness = 0\n"
           "            float inputs:specular_ior = 1.6\n"
           "            token outputs:out\n        }\n    }\n}\n"
           "def Camera \"Camera\"\n{\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.1, 1000)\n}\n";
    return path;
}

constexpr uint32_t kEdgeWidth = 192;
constexpr uint32_t kEdgeHeight = 144;

/// The lamp's edge, in pixels from the frame's left: a band of rows across
/// the middle, its mean over a band wholly lit at its left.
double edgeColumn(test::Gpu* gpu, const fs::path& path, const char* technique, bool refract) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    renderer.value()->setScreenSpaceRefraction(refract);
    (*renderer)->setPathSamples(64);
    (*renderer)->setPathTotal(64);
    (*renderer)->setPathBounces(4);
    auto image = (*renderer)->render("/Camera", 0.0, kEdgeWidth, kEdgeHeight, technique);
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    const uint32_t top = kEdgeHeight / 2 - 8;
    const uint32_t bottom = kEdgeHeight / 2 + 8;
    const uint32_t litFrom = kEdgeWidth / 2 - 40;
    const uint32_t litTo = kEdgeWidth / 2 - 24;
    const uint32_t bandFrom = kEdgeWidth / 2 - 24;
    const uint32_t bandTo = kEdgeWidth / 2 + 24;
    auto lit = render::imageStats(*gpu->library, *made, kEdgeWidth, kEdgeHeight, litFrom, top, litTo, bottom);
    auto band = render::imageStats(*gpu->library, *made, kEdgeWidth, kEdgeHeight, bandFrom, top, bandTo, bottom);
    REQUIRE(lit);
    REQUIRE(band);
    REQUIRE(lit->mean[0] > 0.1);
    return double(bandFrom) + double(bandTo - bandFrom) * band->mean[0] / lit->mean[0];
}

}   // namespace

TEST_CASE("the raster route's refraction shifts what a tilted slab shows where the path tracer does",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path bare = tiltedStage("tilted_bare.usda", false);
    const fs::path slab = tiltedStage("tilted_slab.usda", true);
    const double open = edgeColumn(gpu, bare, "raster", false);
    const double traced = edgeColumn(gpu, slab, "rt", false);
    const double raster = edgeColumn(gpu, slab, "raster", true);
    std::printf("  the lamp's edge: bare %.2f px, through the tilted slab path traced %.2f, raster refracted %.2f\n",
                open, traced, raster);
    CHECK(std::abs(open - double(kEdgeWidth) / 2.0) < 0.75);
    CHECK(std::abs(traced - open) > 4.0);   // the slab moves it: the test means something
    CHECK(raster == Catch::Approx(traced).margin(1.0));
}

// A GLASS BALL TURNS THE VIEW OVER, and its rim looks far to the side: a
// ball 0.5 across at 3 in front of two lamp corners at 6, the lamps
// reaching well past the frame's edges. What the ball shows of a corner
// comes from the opposite one, much of it from beyond the screen, which
// the refraction reads from its guard band (the same frame without the
// glass, three times as wide). Each quarter of the ball's middle is
// compared with the path tracer's: without the guard band the two lit ones
// read 0.45 where the path tracer has 0.86; with it and the bent ray's way
// out followed until it settles, 0.87 and 0.85 for 0.87 and 0.85.
namespace {

/// The ball: a sphere of radius 0.5 at z -3, bound to </Materials/Glass>.
void ballMesh(std::ofstream& out) {
    constexpr int kU = 64;
    constexpr int kV = 32;
    out << "def Mesh \"Ball\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    int[] faceVertexCounts = [";
    for (int k = 0; k < kU * kV; ++k) out << (k ? ", 4" : "4");
    out << "]\n    int[] faceVertexIndices = [";
    for (int j = 0; j < kV; ++j) {
        for (int i = 0; i < kU; ++i) {
            const int a = j * (kU + 1) + i;
            const int b = a + kU + 1;
            out << (j || i ? ", " : "") << a << ", " << a + 1 << ", " << b + 1 << ", " << b;
        }
    }
    out << "]\n    point3f[] points = [";
    for (int j = 0; j <= kV; ++j) {
        const double th = M_PI * j / kV;
        for (int i = 0; i <= kU; ++i) {
            const double ph = 2.0 * M_PI * i / kU;
            out << (j || i ? ", " : "") << "(" << 0.5 * std::sin(th) * std::cos(ph) << ", " << 0.5 * std::cos(th)
                << ", " << -3.0 + 0.5 * std::sin(th) * std::sin(ph) << ")";
        }
    }
    out << "]\n    uniform token subdivisionScheme = \"none\"\n"
           "    rel material:binding = </Materials/Glass>\n}\n";
}

/// `cloud`, when given, is a stage of gaussians standing where the lamp's
/// two corners do, and the lamp is left out.
fs::path ballStage(const fs::path& cloud = {}) {
    const fs::path path = scratch(cloud.empty() ? "raster_ball_lens.usda" : "raster_ball_lens_splats.usda");
    std::ofstream out(path);
    if (!cloud.empty()) {
        out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    subLayers = [@./" << cloud.filename().string() << "@]\n)\n";
    } else {
        out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
               "def Mesh \"Lamp\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    int[] faceVertexCounts = [4, 4]\n    int[] faceVertexIndices = [0, 1, 2, 3, 4, 5, 6, 7]\n"
               "    point3f[] points = [(-4, -0.3, -6), (0, -0.3, -6), (0, 4, -6), (-4, 4, -6),\n"
               "                        (0.3, -4, -6), (4, -4, -6), (4, -0.6, -6), (0.3, -0.6, -6)]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
               "    uniform bool doubleSided = 1\n"
               "    rel material:binding = </Materials/Glow>\n}\n";
    }
    ballMesh(out);
    out << "def Scope \"Materials\"\n{\n"
           "    def Material \"Glow\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glow/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_surface_unlit\"\n"
           "            float inputs:emission = 1\n"
           "            color3f inputs:emission_color = (1, 1, 1)\n"
           "            token outputs:out\n        }\n    }\n"
           "    def Material \"Glass\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glass/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
           "            float inputs:transmission_weight = 1\n"
           "            float inputs:specular_roughness = 0\n"
           "            float inputs:specular_ior = 1.5\n"
           "            token outputs:out\n        }\n    }\n}\n"
           "def Camera \"Camera\"\n{\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.1, 1000)\n}\n";
    return path;
}

constexpr uint32_t kBallWidth = 256;
constexpr uint32_t kBallHeight = 192;

/// The mean of each quarter of the ball out towards its rim, 35 to 60
/// pixels from its centre each way (its radius is some 88): there the bent
/// rays land past the screen's edge.
std::array<double, 4> ballQuarters(test::Gpu* gpu, const fs::path& path, const char* technique) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    renderer.value()->setScreenSpaceRefraction(true);
    (*renderer)->setPathSamples(64);
    (*renderer)->setPathTotal(64);
    (*renderer)->setPathBounces(6);
    auto image = (*renderer)->render("/Camera", 0.0, kBallWidth, kBallHeight, technique);
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    std::array<double, 4> means{};
    const uint32_t cx = kBallWidth / 2;
    const uint32_t cy = kBallHeight / 2;
    for (uint32_t q = 0; q < 4; ++q) {
        const uint32_t x0 = (q & 1) ? cx + 35 : cx - 60;
        const uint32_t y0 = (q & 2) ? cy + 35 : cy - 60;
        auto stats = render::imageStats(*gpu->library, *made, kBallWidth, kBallHeight, x0, y0, x0 + 25, y0 + 25);
        REQUIRE(stats);
        means[q] = stats->mean[0];
    }
    return means;
}

}   // namespace

TEST_CASE("the raster route's refraction turns a glass ball's view over as the path tracer does",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path ball = ballStage();
    const std::array<double, 4> traced = ballQuarters(gpu, ball, "rt");
    const std::array<double, 4> raster = ballQuarters(gpu, ball, "raster");
    double lit = 0.0;
    for (uint32_t q = 0; q < 4; ++q) {
        std::printf("  the ball's quarter %u: path traced %.3f, raster refracted %.3f\n", q, traced[q], raster[q]);
        lit = std::max(lit, traced[q]);
        CHECK(raster[q] == Catch::Approx(traced[q]).margin(0.04));
    }
    CHECK(lit > 0.4);   // some quarter is lit: the test means something
}

// GLASS THAT SEES GLASS: the same ball in front of a lamp that fills the
// view at z -9.5, with a slab of red glass 0.1 deep at z -9 over the right of
// it, from x 1.6 out -- clear of the ball's own outline there (1.52), so the
// eye sees the slab beside the ball and the ball's left shows it turned
// over. The path tracer has the band of the ball 44 to 52 pixels left of its
// centre red (the slab's edge shows at 38); the raster showed the lamp bare there, since the frame behind
// the glass has no glass in it. The refraction's second dispatch stops at the
// slab's near face and reads it as the first drew it.
namespace {

/// `behind` puts the slab across the whole lamp, the ball's own outline
/// included: a glass behind another on the eye's line.
fs::path ballSeesSlabStage(bool behind = false) {
    const fs::path path = scratch(behind ? "raster_ball_before_slab.usda" : "raster_ball_sees_slab.usda");
    const char* x0 = behind ? "-7" : "1.6";
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
           "def Mesh \"Lamp\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
           "    point3f[] points = [(-8, -8, -9.5), (8, -8, -9.5), (8, 8, -9.5), (-8, 8, -9.5)]\n"
           "    uniform token subdivisionScheme = \"none\"\n"
           "    uniform bool doubleSided = 1\n"
           "    rel material:binding = </Materials/Glow>\n}\n"
           "def Mesh \"Slab\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
           "    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n"
           "    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 4, 7, 3, 1, 2, 6, 5, 0, 1, 5, 4, 3, 7, 6, 2]\n"
           "    point3f[] points = [(" << x0 << ", -6, -9.1), (7, -6, -9.1), (7, 6, -9.1), (" << x0 << ", 6, -9.1),\n"
           "                        (" << x0 << ", -6, -9), (7, -6, -9), (7, 6, -9), (" << x0 << ", 6, -9)]\n"
           "    uniform token subdivisionScheme = \"none\"\n"
           "    uniform bool doubleSided = 1\n"
           "    rel material:binding = </Materials/Red>\n}\n";
    ballMesh(out);
    out << "def Scope \"Materials\"\n{\n"
           "    def Material \"Glow\"\n    {\n"
           "        token outputs:mtlx:surface.connect = </Materials/Glow/Surface.outputs:out>\n"
           "        def Shader \"Surface\"\n        {\n"
           "            uniform token info:id = \"ND_surface_unlit\"\n"
           "            float inputs:emission = 1\n"
           "            color3f inputs:emission_color = (1, 1, 1)\n"
           "            token outputs:out\n        }\n    }\n";
    for (const char* name : {"Glass", "Red"}) {
        out << "    def Material \"" << name << "\"\n    {\n"
            << "        token outputs:mtlx:surface.connect = </Materials/" << name << "/Surface.outputs:out>\n"
            << "        def Shader \"Surface\"\n        {\n"
               "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
               "            float inputs:transmission_weight = 1\n"
            << (name[0] == 'R' ? "            color3f inputs:transmission_color = (0.9, 0.1, 0.1)\n" : "")
            << "            float inputs:specular_roughness = 0\n"
               "            float inputs:specular_ior = 1.5\n"
               "            token outputs:out\n        }\n    }\n";
    }
    out << "}\ndef Camera \"Camera\"\n{\n"
           "    float focalLength = 20\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.1, 1000)\n}\n";
    return path;
}

/// The mean of the ball's band 44 to 52 pixels left of its centre, 512 x 384,
/// of the 24 pixels square at its centre (1), or of the band 56 to 60 pixels
/// left of it (2), which reads past the screen's edge.
render::ImageStats ballLeft(test::Gpu* gpu, const fs::path& path, const char* technique, int where = 0) {
    auto renderer = usd::StageRenderer::open(path);
    if (!renderer) FAIL(renderer.error().toString());
    renderer.value()->setScreenSpaceRefraction(true);
    (*renderer)->setPathSamples(64);
    (*renderer)->setPathTotal(64);
    (*renderer)->setPathBounces(8);
    auto image = (*renderer)->render("/Camera", 0.0, 512, 384, technique);
    if (!image) FAIL(image.error().toString());
    gpu::BufferDesc desc;
    desc.bytes = image->rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto made = gpu::Buffer::create(*gpu->device, desc, image->rgba.data());
    REQUIRE(made);
    auto stats = where == 1 ? render::imageStats(*gpu->library, *made, 512, 384, 256 - 12, 192 - 12, 256 + 12, 192 + 12)
                 : where == 2 ? render::imageStats(*gpu->library, *made, 512, 384, 256 - 60, 192 - 8, 256 - 56, 192 + 8)
                        : render::imageStats(*gpu->library, *made, 512, 384, 256 - 52, 192 - 12, 256 - 44, 192 + 12);
    REQUIRE(stats);
    return *stats;
}

}   // namespace

TEST_CASE("the raster route's refraction shows a glass through another as the path tracer does",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path path = ballSeesSlabStage();
    const render::ImageStats traced = ballLeft(gpu, path, "rt");
    const render::ImageStats raster = ballLeft(gpu, path, "raster");
    report("path traced, the ball's left over the red slab", traced);
    report("raster, refracted, the same", raster);
    REQUIRE(traced.mean[0] > 0.2);
    CHECK(traced.mean[1] / traced.mean[0] < 0.1);   // the slab is what the ball shows there
    CHECK(raster.mean[1] / raster.mean[0] < 0.1);
    CHECK(raster.mean[0] == Catch::Approx(traced.mean[0]).margin(0.05));
}

// A GLASS BEHIND ANOTHER: the slab across the whole lamp, so the ball stands
// in front of it on the eye's line and the frame's own ids hold no slab
// under the ball. The path tracer has the ball's middle red; the raster
// showed the lamp bare there, white. The farthest glass at each pixel is
// drawn and shaded apart, and the ball's bent ray stops at it.
TEST_CASE("the raster route's refraction shows a glass behind another as the path tracer does",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path path = ballSeesSlabStage(true);
    const render::ImageStats traced = ballLeft(gpu, path, "rt", 1);
    const render::ImageStats raster = ballLeft(gpu, path, "raster", 1);
    report("path traced, the ball's middle before the red slab", traced);
    report("raster, refracted, the same", raster);
    REQUIRE(traced.mean[0] > 0.2);
    CHECK(traced.mean[1] / traced.mean[0] < 0.1);
    CHECK(raster.mean[1] / raster.mean[0] < 0.1);
    CHECK(raster.mean[0] == Catch::Approx(traced.mean[0]).margin(0.05));
}

// GLASS IN THE GUARD BAND: the same stage, the ball's band 56 to 60 pixels
// left of its centre, whose bent rays land on the lamp past the screen's
// right edge, where the slab still covers it. The band is the frame without
// glass and showed the lamp bare, white; the band's glass is now weighed in
// as a pane.
TEST_CASE("the raster route's refraction meets glass past the screen's edge",
          "[usd][gpu][mesh][raster][emissive][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!tracesRays(gpu)) {
        SKIP("needs rasterisation and ray queries");
    }
    const fs::path path = ballSeesSlabStage(true);
    const render::ImageStats traced = ballLeft(gpu, path, "rt", 2);
    const render::ImageStats raster = ballLeft(gpu, path, "raster", 2);
    report("path traced, the ball's rim before the red slab", traced);
    report("raster, refracted, the same", raster);
    REQUIRE(traced.mean[0] > 0.2);
    CHECK(traced.mean[1] / traced.mean[0] < 0.1);
    CHECK(raster.mean[1] / raster.mean[0] < 0.1);
    CHECK(raster.mean[0] == Catch::Approx(traced.mean[0]).margin(0.08));
}

// SPLATS BEHIND THE GLASS: a wall of gaussians at z -4.5, grey 0.6 and
// linear, behind a colourless slab 0.1 deep of index 1.5 at z -3. The bent
// ray meets the splats drawn alone (Engine's glassSplatLayer_) as it meets
// meshes, so the middle of the frame passes the two faces' Fresnel,
// (1 - 0.04)^2, of what the wall shows bare. Before, the splats were not in
// what the refraction read, and the glass showed the domes alone (none).
namespace {

fs::path splatWallStage(test::Gpu* gpu, bool glass) {
    const fs::path cloudPath = scratch("splat_wall.usda");
    if (!fs::exists(cloudPath)) {
        io::RawSplats raw;
        raw.source = "glass tint synthetic";
        raw.linear = true;
        io::SplatEncoding& e = raw.encoding;
        e.floatsPerRecord = 14;
        e.x = 0; e.y = 1; e.z = 2; e.opacity = 3; e.scale0 = 4; e.scale1 = 5; e.scale2 = 6;
        e.rotW = 7; e.rotX = 8; e.rotY = 9; e.rotZ = 10; e.dc0 = 11; e.dc1 = 12; e.dc2 = 13;
        const float dc = (0.6F - 0.5F) / 0.28209479F;
        for (int j = -48; j <= 48; ++j) {
            for (int i = -60; i <= 60; ++i) {
                const float r[14] = {0.025F * float(i), 0.025F * float(j), -4.5F, 5.0F, std::log(0.02F),
                                     std::log(0.02F), std::log(0.002F), 1.0F, 0.0F, 0.0F, 0.0F, dc, dc, dc};
                raw.records.insert(raw.records.end(), r, r + 14);
                raw.count += 1;
            }
        }
        usd::ExportOptions options;
        options.addCamera = false;
        options.metersPerUnit = 1.0;
        REQUIRE(usd::writeParticleFieldStage(*gpu->library, raw, cloudPath, options));
    }
    const fs::path path = scratch(glass ? "splat_wall_glass.usda" : "splat_wall_bare.usda");
    std::ofstream out(path);
    out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    subLayers = [@./splat_wall.usda@]\n)\n";
    if (glass) {
        out << "def Mesh \"Lens\" (\n    prepend apiSchemas = [\"MaterialBindingAPI\"]\n)\n{\n"
               "    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n"
               "    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 4, 7, 3, 1, 2, 6, 5, 0, 1, 5, 4, 3, 7, 6, 2]\n"
               "    point3f[] points = [(-1, -1, -3.1), (1, -1, -3.1), (1, 1, -3.1), (-1, 1, -3.1),\n"
               "                        (-1, -1, -3), (1, -1, -3), (1, 1, -3), (-1, 1, -3)]\n"
               "    uniform token subdivisionScheme = \"none\"\n"
               "    uniform bool doubleSided = 1\n"
               "    rel material:binding = </Materials/Clear>\n}\n"
               "def Scope \"Materials\"\n{\n"
               "    def Material \"Clear\"\n    {\n"
               "        token outputs:mtlx:surface.connect = </Materials/Clear/Surface.outputs:out>\n"
               "        def Shader \"Surface\"\n        {\n"
               "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
               "            float inputs:transmission_weight = 1\n"
               "            float inputs:specular_roughness = 0\n"
               "            float inputs:specular_ior = 1.5\n"
               "            token outputs:out\n        }\n    }\n}\n";
    }
    out << "def Camera \"Camera\"\n{\n"
           "    float focalLength = 50\n"
           "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
           "    float2 clippingRange = (0.1, 1000)\n}\n";
    return path;
}

}   // namespace

TEST_CASE("the raster route's refraction bends splats behind the glass as it bends meshes",
          "[usd][gpu][mesh][raster][splat][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) {
        SKIP("needs rasterisation");
    }
    const render::ImageStats bare = middleRaster(gpu, splatWallStage(gpu, false), true);
    const render::ImageStats through = middleRaster(gpu, splatWallStage(gpu, true), true);
    const render::ImageStats unbent = middleRaster(gpu, splatWallStage(gpu, true), false);
    report("raster, the splat wall bare", bare);
    report("raster, refracted, through a clear slab", through);
    report("raster, the slab without the refraction", unbent);
    REQUIRE(bare.mean[0] > 0.2);
    CHECK(through.mean[0] / bare.mean[0] == Catch::Approx(0.96 * 0.96).epsilon(0.03));
    CHECK(through.mean[2] / through.mean[0] == Catch::Approx(1.0).epsilon(0.02));
    CHECK(unbent.mean[0] < 0.1 * bare.mean[0]);
}

// AND IN THE GUARD BAND: the ball of the test above in front of the same two
// corners made of gaussians, white and linear, at z -6. Most of what the
// ball's outer quarters show lies past the screen's edge, where the bent
// ray reads the guard band: the splats are drawn into it over its meshes
// (Engine's glassSplatWideLayer_), so the quarters read what they do in
// front of the lamp. Before, the band held meshes alone and the two lit
// quarters read what the screen's own splats gave them.
namespace {

fs::path splatCornersStage(test::Gpu* gpu) {
    const fs::path cloudPath = scratch("splat_corners.usda");
    if (!fs::exists(cloudPath)) {
        io::RawSplats raw;
        raw.source = "glass tint synthetic";
        raw.linear = true;
        io::SplatEncoding& e = raw.encoding;
        e.floatsPerRecord = 14;
        e.x = 0; e.y = 1; e.z = 2; e.opacity = 3; e.scale0 = 4; e.scale1 = 5; e.scale2 = 6;
        e.rotW = 7; e.rotX = 8; e.rotY = 9; e.rotZ = 10; e.dc0 = 11; e.dc1 = 12; e.dc2 = 13;
        const float dc = (1.0F - 0.5F) / 0.28209479F;
        const float step = 0.05F;
        const auto fill = [&](float x0, float x1, float y0, float y1) {
            for (float y = y0 + 0.5F * step; y < y1; y += step) {
                for (float x = x0 + 0.5F * step; x < x1; x += step) {
                    const float r[14] = {x, y, -6.0F, 5.0F, std::log(0.04F), std::log(0.04F), std::log(0.004F),
                                         1.0F, 0.0F, 0.0F, 0.0F, dc, dc, dc};
                    raw.records.insert(raw.records.end(), r, r + 14);
                    raw.count += 1;
                }
            }
        };
        fill(-4.0F, 0.0F, -0.3F, 4.0F);
        fill(0.3F, 4.0F, -4.0F, -0.6F);
        usd::ExportOptions options;
        options.addCamera = false;
        options.metersPerUnit = 1.0;
        REQUIRE(usd::writeParticleFieldStage(*gpu->library, raw, cloudPath, options));
    }
    return ballStage(cloudPath);
}

}   // namespace

TEST_CASE("the raster route's refraction meets splats past the screen's edge as it meets meshes there",
          "[usd][gpu][mesh][raster][splat][glass][refraction]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) {
        SKIP("needs rasterisation");
    }
    const std::array<double, 4> lamp = ballQuarters(gpu, ballStage(), "raster");
    const std::array<double, 4> cloud = ballQuarters(gpu, splatCornersStage(gpu), "raster");
    double lit = 0.0;
    for (uint32_t q = 0; q < 4; ++q) {
        std::printf("  the ball's quarter %u: in front of the lamp %.3f, of the splats %.3f\n", q, lamp[q], cloud[q]);
        lit = std::max(lit, lamp[q]);
        CHECK(cloud[q] == Catch::Approx(lamp[q]).margin(0.08));
    }
    CHECK(lit > 0.4);
}
