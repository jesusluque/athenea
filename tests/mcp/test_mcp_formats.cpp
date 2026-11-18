// Copyright (c) 2026 jesus luque.
//
// What athenea-mcp draws besides USD: a capture, a .athc and a neural scene,
// each through the stage (or the command) the server makes of it, and each
// compared on the device (`athenea compare`, the Measure effect) with the
// frame the same data gives by the long way round.
#include <catch2/catch_test_macros.hpp>

#include "../gpu/GpuTest.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "RunCommand.h"
#include "athenea/io/SplatWriters.h"
#include "athenea/mcp/Server.h"

using namespace athenea;
using nlohmann::json;
namespace fs = std::filesystem;

namespace {

json call(mcp::Server& server, const std::string& tool, const json& arguments) {
    const std::optional<std::string> reply =
        server.handle(json{{"jsonrpc", "2.0"},
                           {"id", 9},
                           {"method", "tools/call"},
                           {"params", {{"name", tool}, {"arguments", arguments}}}}
                          .dump());
    REQUIRE(reply.has_value());
    return json::parse(*reply);
}

std::string textOf(const json& answer) {
    std::string text;
    for (const json& block : answer["result"]["content"]) {
        if (block.value("type", std::string{}) == "text") text += block.value("text", std::string{});
    }
    return text;
}

fs::path scratch(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / "athenea-mcp-formats";
    fs::create_directories(dir);
    return dir / name;
}

/// A capture of the test's own: a grid of gaussians in front of the camera,
/// each its own colour, as INRIA's PLY lays one out; `shift` moves it in x.
fs::path writeCapture(const std::string& name = "grid.ply", float shift = 0.0F) {
    const fs::path path = scratch(name);
    std::vector<float> records;
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 16; ++x) {
            float g[62] = {};
            g[0] = -0.75F + 0.1F * static_cast<float>(x) + shift;
            g[1] = -0.55F + 0.1F * static_cast<float>(y);
            g[2] = -3.0F;
            g[6] = 1.5F * static_cast<float>(x) / 15.0F - 0.5F;   // f_dc: SH DC
            g[7] = 1.5F * static_cast<float>(y) / 11.0F - 0.5F;
            g[8] = 0.3F;
            g[54] = 3.0F;                                           // opacity logit
            g[55] = g[56] = g[57] = std::log(0.03F);               // scales
            g[58] = 1.0F;                                           // rotation w
            records.insert(records.end(), g, g + 62);
        }
    }
    const std::vector<std::vector<float>> chunks{records};
    REQUIRE(io::writePly3dgs(path, chunks, {}));
    return path;
}

/// `athenea compare A B` through the server's own command: the 8-bit p99 and
/// the largest difference, from the device's Measure.
std::pair<int, int> compared(mcp::Server& server, const fs::path& a, const fs::path& b) {
    const json answer = call(server, "athenea", json{{"args", {"compare", a.string(), b.string()}}});
    const std::string text = textOf(answer);
    INFO(text);
    REQUIRE_FALSE(answer["result"].value("isError", false));
    std::smatch found;
    REQUIRE(std::regex_search(text, found, std::regex(R"(8-bit\s+p99 (\d+)\s+max (\d+))")));
    return {std::stoi(found[1]), std::stoi(found[2])};
}

/// A server as athenea-mcp makes one: with the commands.
void withCommands(mcp::Server& server) { server.setCommandRunner(athenea::cli::runEmbedded); }

const json kIdentity = json::array({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});

}   // namespace

TEST_CASE("a capture is drawn as the stage athenea convert makes of it, made once", "[mcp][gpu][formats]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) SKIP("no rasterisation on this device");
    mcp::Server server;
    withCommands(server);
    const fs::path capture = writeCapture();
    const fs::path direct = scratch("capture.exr");
    const json drawn = call(server, "render", json{{"stage", capture.string()}, {"width", 160}, {"height", 120},
                                                   {"xform", kIdentity}, {"output", direct.string()}});
    INFO(textOf(drawn));
    REQUIRE_FALSE(drawn["result"].value("isError", false));
    // The long way round: convert, then the stage.
    const fs::path converted = scratch("grid_converted.usdc");
    REQUIRE_FALSE(call(server, "athenea", json{{"args", {"convert", capture.string(), converted.string()}}})["result"]
                      .value("isError", false));
    const fs::path staged = scratch("converted.exr");
    REQUIRE_FALSE(call(server, "render", json{{"stage", converted.string()}, {"width", 160}, {"height", 120},
                                             {"xform", kIdentity}, {"output", staged.string()}})["result"]
                      .value("isError", false));
    const auto [p99, max] = compared(server, direct, staged);
    CHECK(p99 == 0);
    CHECK(max == 0);
    // Asked for again, the capture is not converted again: the stage made of
    // it is kept by its path, size and time.
    const fs::path made = fs::temp_directory_path() / "athenea-mcp-stages";
    size_t before = 0;
    for ([[maybe_unused]] const auto& entry : fs::directory_iterator(made)) ++before;
    mcp::Server again;
    withCommands(again);
    REQUIRE_FALSE(call(again, "open_stage", json{{"stage", capture.string()}})["result"].value("isError", false));
    size_t after = 0;
    for ([[maybe_unused]] const auto& entry : fs::directory_iterator(made)) ++after;
    CHECK(after == before);
}

TEST_CASE("a .athc and a .athz are drawn as a stage that streams them", "[mcp][gpu][formats]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) SKIP("no rasterisation on this device");
    mcp::Server server;
    withCommands(server);
    const fs::path capture = writeCapture();
    const fs::path athc = scratch("grid.athc");
    const json made = call(server, "athenea", json{{"args", {"convert", capture.string(), athc.string()}}});
    INFO(textOf(made));
    REQUIRE_FALSE(made["result"].value("isError", false));
    const fs::path streamed = scratch("athc.exr");
    const json drawn = call(server, "render", json{{"stage", athc.string()}, {"width", 160}, {"height", 120},
                                                   {"xform", kIdentity}, {"output", streamed.string()}});
    INFO(textOf(drawn));
    REQUIRE_FALSE(drawn["result"].value("isError", false));
    const fs::path direct = scratch("capture_for_athc.exr");
    REQUIRE_FALSE(call(server, "render", json{{"stage", capture.string()}, {"width", 160}, {"height", 120},
                                             {"xform", kIdentity}, {"output", direct.string()}})["result"]
                      .value("isError", false));
    // The finest level of a .athc is the capture's gaussians (re-encoded):
    // from close up the cut draws them.
    const auto [p99, max] = compared(server, streamed, direct);
    CHECK(p99 <= 2);
    // The same cloud coded in pages the device decodes: drawn as the .athc.
    const fs::path athz = scratch("grid.athz");
    const json coded = call(server, "athenea", json{{"args", {"convert", capture.string(), athz.string()}}});
    INFO(textOf(coded));
    REQUIRE_FALSE(coded["result"].value("isError", false));
    const fs::path decoded = scratch("athz.exr");
    const json fromPages = call(server, "render", json{{"stage", athz.string()}, {"width", 160}, {"height", 120},
                                                       {"xform", kIdentity}, {"output", decoded.string()}});
    INFO(textOf(fromPages));
    REQUIRE_FALSE(fromPages["result"].value("isError", false));
    const auto [p99z, maxz] = compared(server, decoded, streamed);
    CHECK(p99z == 0);
}

TEST_CASE("a neural scene is shot through the server and drawn as neural-scene render draws it",
          "[mcp][gpu][formats][neural]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) SKIP("no rasterisation on this device");
    const fs::path stage = scratch("square_lit.usda");
    {
        std::ofstream out(stage);
        out << "#usda 1.0\n(\n    upAxis = \"Y\"\n    metersPerUnit = 1\n)\n"
               "def Mesh \"Square\"\n{\n"
               "    int[] faceVertexCounts = [4]\n    int[] faceVertexIndices = [0, 1, 2, 3]\n"
               "    point3f[] points = [(-1, -1, -4), (1, -1, -4), (1, 1, -4), (-1, 1, -4)]\n"
               "    uniform token subdivisionScheme = \"none\"\n}\n"
               "def DomeLight \"Sky\"\n{\n    float inputs:intensity = 1\n}\n";
    }
    const fs::path scene = scratch("square.aths");
    fs::remove_all(scene);
    mcp::Server server;
    withCommands(server);
    const json shot = call(server, "athenea", json{{"args", {"neural-scene", "shoot", stage.string(), scene.string(),
                                                             "--camera", "front", "--eye", "0", "0", "0", "--target",
                                                             "0", "0", "-1", "--size", "96x64", "--samples", "4",
                                                             "--bounces", "1"}}});
    INFO(textOf(shot));
    REQUIRE_FALSE(shot["result"].value("isError", false));
    REQUIRE(fs::exists(scene / "scene.json"));
    // Through the server, as a compositor asks: its camera as a matrix.
    const fs::path served = scratch("scene_served.exr");
    const json drawn = call(server, "render", json{{"stage", scene.string()}, {"width", 96}, {"height", 64},
                                                   {"xform", kIdentity}, {"focal", 35.0}, {"haperture", 24.576},
                                                   {"output", served.string()}});
    INFO(textOf(drawn));
    REQUIRE_FALSE(drawn["result"].value("isError", false));
    // And by the command itself, the same view by eye and target.
    const fs::path direct = scratch("scene_direct.exr");
    REQUIRE_FALSE(call(server, "athenea",
                       json{{"args", {"neural-scene", "render", scene.string(), "--eye", "0", "0", "0", "--target",
                                      "0", "0", "-1", "--up", "0", "1", "0", "--focal", "35", "--size", "96x64",
                                      "-o", direct.string()}}})["result"]
                      .value("isError", false));
    const auto [p99, max] = compared(server, served, direct);
    CHECK(p99 == 0);
    CHECK(max == 0);
    // The stage tools are a stage's: a scene is refused by them, by name.
    const json tree = call(server, "stage_tree", json{{"stage", scene.string()}});
    CHECK(tree["result"].value("isError", false));
}

TEST_CASE("a .athv is drawn at its frame, a frame a variant of one stage", "[mcp][gpu][formats][video]") {
    ATHENEA_REQUIRE_GPU(gpu);
    if (!gpu->device->caps().rasterization) SKIP("no rasterisation on this device");
    mcp::Server server;
    withCommands(server);
    // Three frames of the grid, moving right, as a video.
    const fs::path video = scratch("grid.athv");
    fs::remove(video);
    json encode = json{{"args", {"video-encode", writeCapture("grid0.ply", 0.0F).string(),
                                 writeCapture("grid1.ply", 0.2F).string(), writeCapture("grid2.ply", 0.4F).string(),
                                 "--each-a-frame", "-o", video.string()}}};
    const json encoded = call(server, "athenea", encode);
    if (encoded["result"].value("isError", false) || !fs::exists(video)) {
        SKIP("no hardware HEVC encoder here: " + textOf(encoded));
    }
    const auto frame = [&](int k, const char* name) {
        const fs::path out = scratch(name);
        const json drawn = call(server, "render", json{{"stage", video.string()}, {"time", k}, {"width", 160},
                                                       {"height", 120}, {"xform", kIdentity},
                                                       {"output", out.string()}});
        INFO(textOf(drawn));
        REQUIRE_FALSE(drawn["result"].value("isError", false));
        return out;
    };
    const fs::path first = frame(0, "video_f0.exr");
    const fs::path last = frame(2, "video_f2.exr");
    const fs::path again = frame(0, "video_f0_again.exr");
    // The grid moved between the frames; frame 0 asked again is frame 0.
    CHECK(compared(server, first, last).first > 0);
    const auto [p99, max] = compared(server, first, again);
    CHECK(p99 == 0);
    CHECK(max == 0);
}
