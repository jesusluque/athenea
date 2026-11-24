// Copyright (c) 2026 jesus luque.
//
// A ParticleField under a PointInstancer: drawn once an instance by the
// rasteriser, as the same clouds authored one by one, each instance with its
// own material (`primvars:athenea:instanceData`).
#include "../gpu/GpuTest.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

fs::path scratch(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / "athenea-tests" / "splat-instancing";
    fs::create_directories(dir);
    return dir / name;
}

/// A cloud of 1500 gaussians in a unit box, the same every time; `indent`
/// before each line and `extra` lines inside the prim.
std::string cloud(const std::string& name, const std::string& indent, const std::string& extra) {
    uint64_t state = 7;
    const auto next = [&] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((state >> 40) & 0xFFFFFF) / 16777216.0;
    };
    const int count = 1500;
    std::ostringstream positions, scales, opacities, colours;
    for (int k = 0; k < count; ++k) {
        const char* sep = k ? ", " : "";
        positions << sep << "(" << next() - 0.5 << ", " << next() - 0.5 << ", " << next() - 0.5 << ")";
        const double s = 0.01 + 0.04 * next();
        scales << sep << "(" << s << ", " << s * (0.3 + next()) << ", " << s << ")";
        opacities << sep << 0.3 + 0.6 * next();
        colours << sep << "(" << next() << ", " << next() << ", " << next() << ")";
    }
    std::ostringstream out;
    out << indent << "def ParticleField3DGaussianSplat \"" << name << "\"\n" << indent << "{\n"
        << indent << "    point3f[] positions = [" << positions.str() << "]\n"
        << indent << "    float3[] scales = [" << scales.str() << "]\n"
        << indent << "    float[] opacities = [" << opacities.str() << "]\n"
        << indent << "    int radiance:sphericalHarmonicsDegree = 0\n"
        << indent << "    float3[] radiance:sphericalHarmonicsCoefficients = [" << colours.str() << "]\n"
        << extra << indent << "}\n";
    return out.str();
}

const char* kCamera = "def Camera \"Camera\"\n{\n"
                      "    float focalLength = 35\n"
                      "    float horizontalAperture = 24.576\n    float verticalAperture = 18.432\n"
                      "    double3 xformOp:translate = (0.5, 1, 9)\n"
                      "    uniform token[] xformOpOrder = [\"xformOp:translate\"]\n}\n";

/// relMSE of two frames and of the first against black.
std::pair<double, double> compare(test::Gpu& gpu, const usd::StageImage& a, const usd::StageImage& b, uint32_t w,
                                  uint32_t h) {
    gpu::BufferDesc desc;
    desc.bytes = a.rgba.size() * sizeof(float);
    desc.elementBytes = 16;
    auto bufferA = gpu::Buffer::create(*gpu.device, desc, a.rgba.data());
    auto bufferB = gpu::Buffer::create(*gpu.device, desc, b.rgba.data());
    const std::vector<float> zeros(a.rgba.size(), 0.0F);
    auto blank = gpu::Buffer::create(*gpu.device, desc, zeros.data());
    REQUIRE(bufferA);
    REQUIRE(bufferB);
    REQUIRE(blank);
    auto diff = render::compareHdr(*gpu.library, *bufferA, *bufferB, w, h);
    auto drawn = render::compareHdr(*gpu.library, *bufferA, *blank, w, h);
    REQUIRE(diff);
    REQUIRE(drawn);
    return {diff->relMse, drawn->relMse};
}

}   // namespace

TEST_CASE("a PointInstancer of a cloud draws as its instances authored one by one",
          "[usd][gpu][splat][instancing]") {
    ATHENEA_REQUIRE_GPU(gpu);
    // The instancer: three places, the second one's own material taking it out
    // (opacity 0), the field drawing every instance whole.
    const fs::path instanced = scratch("instanced.usda");
    {
        std::ofstream out(instanced);
        out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
               "def PointInstancer \"Many\"\n{\n"
               "    rel prototypes = [</Many/Prototypes/Cloud>]\n"
               "    int[] protoIndices = [0, 0, 0, 0]\n"
               "    point3f[] positions = [(-2, 0, 0), (0, 1, -1), (2, -0.5, 0.5), (0, -1, 0)]\n"
               "    quath[] orientations = [(1, 0, 0, 0), (0.7071068, 0, 0.7071068, 0), (0.9238795, 0.3826834, 0, 0),"
               " (1, 0, 0, 0)]\n"
               "    float3[] scales = [(1, 1, 1), (2, 1, 1), (1, 1.5, 1), (1, 1, 1)]\n"
               "    float[] primvars:athenea:instanceData = [1, 1, 1, 1,  1, 1, 1, 1,  1, 1, 1, 1,  1, 1, 1, 0]\n"
               "    double3 xformOp:rotateXYZ = (0, 10, 0)\n"
               "    uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n"
               "    def Scope \"Prototypes\"\n    {\n"
            << cloud("Cloud", "        ", "            float primvars:athenea:instancing:splatsPerPixel = 0\n")
            << "    }\n}\n"
            << kCamera;
    }
    // The same three clouds authored where the instancer puts them; the
    // fourth, which its data took out, left out.
    const fs::path authored = scratch("authored.usda");
    {
        std::ofstream out(authored);
        out << "#usda 1.0\n(\n    upAxis = \"Y\"\n)\n"
               "def Xform \"Many\"\n{\n"
               "    double3 xformOp:rotateXYZ = (0, 10, 0)\n"
               "    uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n";
        const char* ops[3] = {
            "        double3 xformOp:translate = (-2, 0, 0)\n"
            "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n",
            "        double3 xformOp:translate = (0, 1, -1)\n        double xformOp:rotateY = 90\n"
            "        float3 xformOp:scale = (2, 1, 1)\n"
            "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateY\", \"xformOp:scale\"]\n",
            "        double3 xformOp:translate = (2, -0.5, 0.5)\n        double xformOp:rotateX = 45\n"
            "        float3 xformOp:scale = (1, 1.5, 1)\n"
            "        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateX\", \"xformOp:scale\"]\n"};
        for (int k = 0; k < 3; ++k) {
            out << cloud("Cloud" + std::to_string(k), "    ", ops[k]);
        }
        out << "}\n" << kCamera;
    }
    const uint32_t w = 240;
    const uint32_t h = 180;
    auto a = usd::StageRenderer::open(instanced);
    auto b = usd::StageRenderer::open(authored);
    if (!a) FAIL(a.error().toString());
    if (!b) FAIL(b.error().toString());
    auto imageA = (*a)->render("/Camera", 0.0, w, h);
    auto imageB = (*b)->render("/Camera", 0.0, w, h);
    if (!imageA) FAIL(imageA.error().toString());
    if (!imageB) FAIL(imageB.error().toString());
    const auto [relMse, drawn] = compare(*gpu, *imageA, *imageB, w, h);
    std::printf("  a PointInstancer of a cloud against the clouds authored: relMSE %.2e (against black %.2e)\n", relMse,
                drawn);
    CHECK(drawn > 1.0);      // something was drawn
    CHECK(relMse < 1e-3);    // half-precision orientations, and the depth sort's ties in another order
}
