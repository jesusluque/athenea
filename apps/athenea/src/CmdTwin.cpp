// Copyright (c) 2026 jesus luque.
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <chrono>
#include <cstdint>
#include <cstdlib>

#include <nlohmann/json.hpp>

#include "Commands.h"
#include "athenea/io/Exr.h"
#include "athenea/twin/Apply.h"
#include "athenea/usd/StageRenderer.h"
#include "athenea/twin/Host.h"
#include "athenea/twin/Session.h"
#include "athenea/twin/Twin.h"

namespace athenea::cli {

namespace {

/// A twin opened in a player of its own.
struct OpenTwin {
    twin::Player      player;
    const twin::Twin* twin = nullptr;
    twin::Host*       host = nullptr;
    std::string       frame;   ///< its first frame, JSON
};

Result<std::unique_ptr<OpenTwin>> openTwin(const std::string& file, const std::string& physics) {
    auto open = std::make_unique<OpenTwin>();
    auto frame = open->player.open(file, physics);
    if (!frame) return frame.error();
    open->frame = std::move(*frame);
    const twin::Player::Object& object = open->player.objects.at(open->player.last);
    open->twin = &object.twin;
    open->host = open->player.host.get();
    if (object.physics && std::getenv("ATHENEA_TWIN_VERBOSE") != nullptr) {
        err("twin: %s: physics: %s\n", object.twin.id.c_str(), object.physics->description().c_str());
    }
    return open;
}

}   // namespace

/// `athenea twin`: flexo's digital twins. `info` prints what a package's USD
/// declares of its logic.
void addTwin(CLI::App& app) {
    auto* cmd = app.add_subcommand("twin", "flexo digital twins: what a package's USD declares");
    cmd->require_subcommand(1);
    auto* info = cmd->add_subcommand("info", "a twin's controls, states, effects, joints and ports");
    auto file = std::make_shared<std::string>();
    info->add_option("file", *file, "the package's root layer (<id>.usda)")->required();
    info->callback([file] {
        auto twin = twin::readTwin(*file);
        if (!twin) {
            cli::fail(twin.error());
        }
        std::printf("twin      %s (%s), twin:api %d\n", twin->id.c_str(), twin->root.c_str(), twin->api);
        std::printf("clock     %g fps, %d substeps\n", twin->fps, twin->substeps);
        std::printf("script    js %zu bytes, python %zu bytes, sha256 %s\n", twin->scriptJs.size(),
                    twin->scriptPython.size(),
                    twin->scriptSha256.empty() ? "not declared" : twin->scriptMatches ? "matches" : "DOES NOT MATCH");
        std::printf("manifest  %s; compat %s; physics %s\n", twin->manifest.empty() ? "none" : "embedded",
                    twin->compat.empty() ? "none" : "declared", twin->physics.empty() ? "not embedded" : "embedded");
        std::printf("controls  %zu\n", twin->controls.size());
        for (const twin::Control& c : twin->controls) {
            std::printf("  %-24s %-8s [%g, %g] rest %g  %s\n", c.id.c_str(), c.kind.c_str(), c.range[0], c.range[1],
                        c.rest, c.label.c_str());
        }
        std::printf("states    %zu\n", twin->states.size());
        std::printf("effects   %zu:", twin->effects.size());
        std::map<std::string, size_t> byKind;
        for (const twin::Effect& e : twin->effects) {
            ++byKind[e.kind];
        }
        for (const auto& [kind, count] : byKind) {
            std::printf(" %s %zu", kind.c_str(), count);
        }
        std::printf("\njoints    %zu; bodies that move %zu\n", twin->joints.size(), twin->bodies.size());
        std::printf("ports     %zu", twin->ports.size());
        for (const auto& [name, json] : twin->ports) {
            std::printf(" %s", name.c_str());
        }
        std::printf("\ndoc      ");
        for (const auto& [key, value] : twin->doc) {
            std::printf(" %s", key.c_str());
        }
        std::printf("\n");
    });

    // `run`: the twin's own logic over a script of actions, and the state it ends in.
    auto* run = cmd->add_subcommand("run", "run a script of actions on a twin and print the state it ends in (JSON)");
    auto runFile = std::make_shared<std::string>();
    auto script = std::make_shared<std::string>();
    auto settle = std::make_shared<double>(1.0);
    auto advance = std::make_shared<double>(0.0);
    run->add_option("file", *runFile, "the package's root layer (<id>.usda)")->required();
    run->add_option("--script", *script, "actions, one a line or separated by ';' (press, set, toggle, type, wait...)");
    run->add_option("--settle", *settle, "seconds the clock runs past the script's end")->capture_default_str();
    run->add_option("--advance", *advance, "seconds to run after that");
    auto full = std::make_shared<bool>(false);
    run->add_flag("--state", *full, "print get_state (every state, control, effect) instead of the last call's result");
    auto runPhysics = std::make_shared<std::string>("auto");
    run->add_option("--physics", *runPhysics, "auto | dynamic | kinematic")->capture_default_str();
    run->callback([runFile, script, settle, advance, full, runPhysics] {
        auto open = openTwin(*runFile, *runPhysics);
        if (!open) cli::fail(open.error());
        twin::Host* host = (*open)->host;
        Result<std::string> state = (*open)->frame;
        if (!script->empty()) {
            std::string quoted = "\"";
            for (const char c : *script) {
                if (c == '"' || c == '\\') quoted += '\\';
                if (c == '\n') { quoted += "\\n"; continue; }
                quoted += c;
            }
            quoted += "\"";
            state = host->call("tool", "{\"name\":\"run_script\",\"arguments\":{\"script\":" + quoted +
                                           ",\"settle\":" + std::to_string(*settle) + "}}");
            if (!state) cli::fail(state.error());
        }
        if (*advance > 0.0) {
            state = host->call("tool", "{\"name\":\"advance\",\"arguments\":{\"seconds\":" +
                                           std::to_string(*advance) + "}}");
            if (!state) cli::fail(state.error());
        }
        if (*full) {
            state = host->call("tool", "{\"name\":\"get_state\"}");
            if (!state) cli::fail(state.error());
        }
        std::printf("%s\n", state->c_str());
    });

    // `check`: the examples a twin carries, run as flexo's twin_doc.py runs them.
    auto* check = cmd->add_subcommand("check", "run the examples each twin carries (twin:examples) and compare");
    auto checkFiles = std::make_shared<std::vector<std::string>>();
    check->add_option("files", *checkFiles, "packages' root layers (<id>.usda)")->required();
    check->callback([checkFiles] {
        size_t failed = 0;
        size_t examples = 0;
        for (const std::string& file : *checkFiles) {
            const auto refuse = [&](const Error& error) {
                std::printf("%-28s REFUSED  %s\n", std::filesystem::path(file).stem().string().c_str(),
                            error.toString().c_str());
                ++failed;
            };
            auto twin = twin::readTwin(file);
            if (!twin) { refuse(twin.error()); continue; }
            auto block = twin::blockOf(*twin);
            if (!block) { refuse(block.error()); continue; }
            auto host = twin::Host::create();
            if (!host) cli::fail(host.error());
            auto opened = (*host)->call("open", "{\"twin\":" + *block + "}");
            if (!opened) { refuse(opened.error()); continue; }
            auto result = (*host)->call("check_examples", "{}");
            if (!result) { refuse(result.error()); continue; }
            // Counted without a JSON library here: an example that passed has an empty list of failures.
            size_t total = 0;
            size_t passed = 0;
            for (size_t at = result->find("\"fails\":"); at != std::string::npos; at = result->find("\"fails\":", at + 1)) {
                ++total;
                passed += result->compare(at, 10, "\"fails\":[]") == 0 ? 1 : 0;
            }
            examples += total;
            failed += total - passed;
            std::printf("%-28s %zu of %zu examples%s\n", twin->id.c_str(), passed, total, passed == total ? "" : "  FAILED");
            std::fflush(stdout);
            if (passed != total) {
                std::printf("  %s\n", result->c_str());
            }
        }
        std::printf("%zu twins, %zu examples, %zu failed\n", checkFiles->size(), examples, failed);
        if (failed != 0) {
            throw CLI::RuntimeError(kExitFailure);
        }
    });

    // `render`: the twin after a script, drawn.
    auto* render = cmd->add_subcommand("render", "run a script of actions on a twin and draw the state it ends in");
    struct RenderOptions {
        std::string file;
        std::string script;
        std::string output;
        std::string camera;
        std::string technique = "raster";
        std::string size = "1280x960";
        double      settle = 1.0;
        std::string physics = "auto";
    };
    auto ro = std::make_shared<RenderOptions>();
    render->add_option("file", ro->file, "the package's root layer (<id>.usda)")->required();
    render->add_option("-o,--output", ro->output, "the image, .exr")->required();
    render->add_option("--script", ro->script, "actions, as `twin run`'s");
    render->add_option("--settle", ro->settle, "seconds the clock runs past the script's end")->capture_default_str();
    render->add_option("--physics", ro->physics, "auto | dynamic | kinematic")->capture_default_str();
    render->add_option("--camera", ro->camera, "a camera prim; without it, the package's own under Env");
    render->add_option("--size", ro->size, "WxH")->capture_default_str();
    render->add_option("--technique", ro->technique, "raster | rt")->capture_default_str();
    render->callback([ro] {
        uint32_t width = 0;
        uint32_t height = 0;
        if (std::sscanf(ro->size.c_str(), "%ux%u", &width, &height) != 2 || width == 0 || height == 0) {
            cli::fail(Error(ErrorCode::InvalidArgument, "twin render: --size is WxH"));
        }
        // ATHENEA_TWIN_VERBOSE: where the run's time goes.
        const bool timed = std::getenv("ATHENEA_TWIN_VERBOSE") != nullptr;
        auto clock = std::chrono::steady_clock::now();
        const auto lap = [&](const char* what) {
            const auto now = std::chrono::steady_clock::now();
            if (timed) err("twin: %-22s %8.1f ms\n", what, std::chrono::duration<double, std::milli>(now - clock).count());
            clock = now;
        };
        auto open = openTwin(ro->file, ro->physics);
        if (!open) cli::fail(open.error());
        lap("the twin opened");
        twin::Host* host = (*open)->host;
        const twin::Twin* twin = (*open)->twin;
        if (!ro->script.empty()) {
            const nlohmann::json arguments = {{"name", "run_script"},
                                              {"arguments", {{"script", ro->script}, {"settle", ro->settle}}}};
            auto ran = host->call("tool", arguments.dump());
            if (!ran) cli::fail(ran.error());
        }
        lap("the script run");
        auto frameText = host->call("frame", "{}");
        if (!frameText) cli::fail(frameText.error());
        const nlohmann::json frame = nlohmann::json::parse(*frameText, nullptr, false);
        if (frame.is_discarded()) {
            cli::fail(Error(ErrorCode::InternalError, "twin render: the frame is not JSON"));
        }
        auto renderer = usd::StageRenderer::open(ro->file);
        if (!renderer) cli::fail(renderer.error());
        lap("the stage opened");
        const twin::Applied applied = twin::applyFrame(*twin, frame.dump(), **renderer);
        lap("the frame on the stage");
        // The package's own camera: the first under its Env, else the stage's first.
        std::string camera = ro->camera;
        if (camera.empty()) {
            const std::vector<std::string> cameras = (*renderer)->cameras();
            for (const std::string& path : cameras) {
                if (path.rfind(twin->root + "/Env/", 0) == 0) {
                    camera = path;
                    break;
                }
            }
            if (camera.empty() && !cameras.empty()) camera = cameras.front();
        }
        auto image = (*renderer)->render(camera, 0.0, width, height, ro->technique);
        if (!image) cli::fail(image.error());
        lap("the render");
        if (auto written = io::writeExr(ro->output, width, height, image->rgba, image->depth); !written) {
            cli::fail(written.error());
        }
        std::printf("wrote %s: t %.3f s; %zu prims shown or hidden, %zu bodies posed; not applied: %zu effects (%s)\n",
                    ro->output.c_str(), frame.value("t", 0.0), applied.visibility, applied.bodies, applied.skipped,
                    applied.skippedKinds.c_str());
    });
}

}   // namespace athenea::cli
