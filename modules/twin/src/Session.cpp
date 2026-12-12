// Copyright (c) 2026 jesus luque.
#include "athenea/twin/Session.h"

#include <chrono>
#include <cstdlib>

#include <nlohmann/json.hpp>

#include "athenea/core/Log.h"

namespace athenea::twin {

Result<std::string> Player::open(const std::string& file, const std::string& physics) {
    if (physics != "auto" && physics != "dynamic" && physics != "kinematic") {
        return Error(ErrorCode::InvalidArgument, "twin: physics is auto, dynamic or kinematic");
    }
    // ATHENEA_TWIN_VERBOSE: where an opening's time goes.
    const bool timed = std::getenv("ATHENEA_TWIN_VERBOSE") != nullptr;
    auto clock = std::chrono::steady_clock::now();
    const auto lap = [&](const char* what) {
        const auto now = std::chrono::steady_clock::now();
        if (timed) {
            log::info("twin: opening: {:<22} {:8.1f} ms", what,
                      std::chrono::duration<double, std::milli>(now - clock).count());
        }
        clock = now;
    };
    auto read = readTwin(file);
    if (!read) return read.error();
    Object object;
    object.twin = std::move(*read);
    const std::string id = object.twin.id;
    if (objects.count(id) != 0) {
        return Error::make(ErrorCode::InvalidArgument, "twin: {} is already open", id);
    }
    lap("the package read");
    auto block = blockOf(object.twin);
    if (!block) return block.error();
    lap("its block");
    if (!host) {
        auto made = Host::create();
        if (!made) return made.error();
        host = std::move(*made);
        // One door for every twin's physics: by the twin's id.
        host->setPhysics([this](const std::string& which, const std::string& method, const std::string& arguments) {
            const auto found = objects.find(which);
            return found != objects.end() && found->second.physics ? found->second.physics->call(method, arguments)
                                                                   : std::string("{}");
        });
    }
    nlohmann::json blockJson = nlohmann::json::parse(*block);
    if (physics == "kinematic") {
        blockJson["physicsNote"] = "physics off";
    } else {
        const std::string declaration = physicsDeclaration(object.twin);
        auto built = Physics::create(file, object.twin, declaration);
        lap("its physics");
        if (built) {
            object.physics = std::move(*built);
            const nlohmann::json decl = nlohmann::json::parse(declaration.empty() ? "{}" : declaration, nullptr, false);
            const bool is = decl.is_object();
            blockJson["physics"] = {{"when", is && decl.contains("servo_when") ? decl["servo_when"]
                                                                              : nlohmann::json::object()}};
            if (is && decl.contains("cables") && !decl["cables"].empty()) {
                blockJson["physicsNote"] = "cables are not simulated in athenea yet";
            }
        } else if (physics == "dynamic") {
            return Error(ErrorCode::Unsupported, "twin: " + id + ": no dynamic physics: " + built.error().message());
        } else {
            blockJson["physicsNote"] = "kinematic fallback: " + built.error().message();
        }
    }
    // In the map before the world's first frame: that frame already steps the physics.
    objects[id] = std::move(object);
    auto opened = host->call("open", nlohmann::json{{"twin", blockJson}}.dump());
    lap("its first frame");
    if (!opened) {
        objects.erase(id);
        return opened.error();
    }
    last = id;
    return opened;
}

Result<std::string> Player::close(const std::string& id) {
    if (!host) {
        return Error(ErrorCode::InvalidArgument, "twin: no twin is open");
    }
    nlohmann::json arguments = nlohmann::json::object();
    if (!id.empty()) arguments["object"] = id;
    auto closed = host->call("close_object", arguments.dump());
    if (!closed) return closed;
    const nlohmann::json answer = nlohmann::json::parse(*closed, nullptr, false);
    const std::string gone = answer.is_object() ? answer.value("closed", std::string{}) : std::string{};
    objects.erase(gone);
    if (last == gone) {
        last = answer.is_object() && answer.contains("selected") && answer["selected"].is_string()
                   ? answer["selected"].get<std::string>() : std::string{};
    }
    return closed;
}

}   // namespace athenea::twin
