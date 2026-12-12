// Copyright (c) 2026 jesus luque.
#include "athenea/twin/Host.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>
#include <quickjs.h>

#include "athenea/core/Log.h"
#include "athenea/core/Platform.h"

namespace athenea::twin {

namespace {

/// What one call may take of the wall clock (flexo SPEC 7, limits).
constexpr double kCallSeconds = 120.0;
constexpr size_t kMemoryBytes = size_t{1} << 30;

std::string slurp(const std::filesystem::path& file, bool& found) {
    std::ifstream in(file, std::ios::binary);
    found = bool(in);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

}   // namespace

struct Host::State {
    std::filesystem::path scripts;
    JSRuntime* runtime = nullptr;
    JSContext* context = nullptr;
    JSValue    entry = JS_UNDEFINED;   ///< globalThis.atheneaTwin
    std::chrono::steady_clock::time_point deadline{};
    Host::PhysicsDoor physics;

    /// atheneaPhysics(id, method, json) -> json, for the JavaScript side.
    static JSValue callPhysics(JSContext* ctx, JSValueConst, int argc, JSValueConst* argv) {
        auto* self = static_cast<State*>(JS_GetContextOpaque(ctx));
        if (self == nullptr || !self->physics || argc < 3) {
            return JS_ThrowTypeError(ctx, "no physics here");
        }
        std::string parts[3];
        for (int i = 0; i < 3; ++i) {
            if (const char* text = JS_ToCString(ctx, argv[i])) {
                parts[i] = text;
                JS_FreeCString(ctx, text);
            }
        }
        const std::string out = self->physics(parts[0], parts[1], parts[2]);
        return JS_NewStringLen(ctx, out.data(), out.size());
    }

    /// The exception pending in the context, as text, and cleared.
    std::string exception() {
        const JSValue thrown = JS_GetException(context);
        std::string message;
        if (const char* text = JS_ToCString(context, thrown)) {
            message = text;
            JS_FreeCString(context, text);
        }
        if (JS_IsError(thrown)) {
            const JSValue stack = JS_GetPropertyStr(context, thrown, "stack");
            if (!JS_IsUndefined(stack)) {
                if (const char* text = JS_ToCString(context, stack)) {
                    message += "\n";
                    message += text;
                    JS_FreeCString(context, text);
                }
            }
            JS_FreeValue(context, stack);
        }
        JS_FreeValue(context, thrown);
        return message;
    }

    /// A module's name as the loader takes it: relative to the scripts'
    /// folder. kami's modules name flexo's by the address its server gives
    /// them (/flexo/...), and its pictures over ports are three.js's, which
    /// this engine's own stand in for.
    static char* nameModule(JSContext* ctx, const char* base, const char* name, void*) {
        std::string path = name;
        if (path.rfind("/flexo/", 0) == 0) {
            path = path.substr(1);
        } else if (!path.empty() && path[0] == '.') {
            path = (std::filesystem::path(base).parent_path() / path).lexically_normal().generic_string();
        }
        if (path == "kami/screens.js") {
            path = "athenea/screens.mjs";
        }
        return js_strdup(ctx, path.c_str());
    }

    /// A module by name, from under `scripts` and nowhere else.
    static JSModuleDef* loadModule(JSContext* ctx, const char* name, void* opaque) {
        auto* self = static_cast<State*>(opaque);
        const std::filesystem::path relative = std::filesystem::path(name).lexically_normal();
        if (relative.is_absolute() || (!relative.empty() && *relative.begin() == "..")) {
            JS_ThrowReferenceError(ctx, "module %s is outside the twin scripts", name);
            return nullptr;
        }
        bool found = false;
        const std::string source = slurp(self->scripts / relative, found);
        if (!found) {
            JS_ThrowReferenceError(ctx, "no module %s", name);
            return nullptr;
        }
        const JSValue compiled =
            JS_Eval(ctx, source.c_str(), source.size(), name, JS_EVAL_TYPE_MODULE | JS_EVAL_FLAG_COMPILE_ONLY);
        if (JS_IsException(compiled)) {
            return nullptr;
        }
        auto* module = static_cast<JSModuleDef*>(JS_VALUE_GET_PTR(compiled));
        JS_FreeValue(ctx, compiled);
        return module;
    }

    static int interrupted(JSContext*, void* opaque) {
        auto* self = static_cast<State*>(opaque);
        return std::chrono::steady_clock::now() > self->deadline ? 1 : 0;
    }

    static JSValue logLine(JSContext* ctx, JSValueConst, int argc, JSValueConst* argv) {
        std::string line;
        for (int i = 0; i < argc; ++i) {
            if (const char* text = JS_ToCString(ctx, argv[i])) {
                line += (i ? " " : "");
                line += text;
                JS_FreeCString(ctx, text);
            }
        }
        log::info("twin: {}", line);
        return JS_UNDEFINED;
    }

    /// Runs what the context has queued (a module's top level is a promise).
    Result<void> drain() {
        JSContext* at = nullptr;
        for (;;) {
            const int ran = JS_ExecutePendingJob(runtime, &at);
            if (ran == 0) {
                return ok();
            }
            if (ran < 0) {
                return Error(ErrorCode::PluginFailure, "twin: " + exception());
            }
        }
    }
};

Host::~Host() {
    if (state_ && state_->context != nullptr) {
        JS_FreeValue(state_->context, state_->entry);
        JS_FreeContext(state_->context);
    }
    if (state_ && state_->runtime != nullptr) {
        JS_FreeRuntime(state_->runtime);
    }
}

std::filesystem::path scriptDirectory() {
    if (const char* dir = std::getenv("ATHENEA_TWIN_DIR"); dir != nullptr && *dir != '\0') {
        return dir;
    }
    return platform::executableDir().parent_path() / "twin";
}

Result<std::unique_ptr<Host>> Host::create(const std::filesystem::path& scripts) {
    std::unique_ptr<Host> host(new Host());
    host->state_ = std::make_unique<State>();
    State& s = *host->state_;
    s.scripts = scripts.empty() ? scriptDirectory() : scripts;
    bool found = false;
    const std::string entry = slurp(s.scripts / "athenea_twin.mjs", found);
    if (!found) {
        return Error::make(ErrorCode::NotFound, "twin: no athenea_twin.mjs in {} (ATHENEA_TWIN_DIR names the folder)",
                           s.scripts.string());
    }
    s.runtime = JS_NewRuntime();
    if (s.runtime == nullptr) {
        return Error(ErrorCode::OutOfMemory, "twin: no JavaScript runtime");
    }
    JS_SetMemoryLimit(s.runtime, kMemoryBytes);
    JS_SetModuleLoaderFunc(s.runtime, &State::nameModule, &State::loadModule, &s);
    JS_SetInterruptHandler(s.runtime, &State::interrupted, &s);
    s.context = JS_NewContext(s.runtime);
    if (s.context == nullptr) {
        return Error(ErrorCode::OutOfMemory, "twin: no JavaScript context");
    }
    s.deadline = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                        std::chrono::duration<double>(kCallSeconds));
    // console.log / warn / error, which kami's modules call: the engine's log.
    const JSValue global = JS_GetGlobalObject(s.context);
    const JSValue console = JS_NewObject(s.context);
    for (const char* name : {"log", "warn", "error", "info"}) {
        JS_SetPropertyStr(s.context, console, name, JS_NewCFunction(s.context, &State::logLine, name, 1));
    }
    JS_SetPropertyStr(s.context, global, "console", console);
    JS_SetContextOpaque(s.context, &s);
    JS_SetPropertyStr(s.context, global, "atheneaPhysics",
                      JS_NewCFunction(s.context, &State::callPhysics, "atheneaPhysics", 3));
    const JSValue ran = JS_Eval(s.context, entry.c_str(), entry.size(), "athenea_twin.mjs", JS_EVAL_TYPE_MODULE);
    if (JS_IsException(ran)) {
        JS_FreeValue(s.context, global);
        return Error(ErrorCode::PluginFailure, "twin: " + s.exception());
    }
    const auto drained = s.drain();
    // A module's evaluation is a promise: rejected, its reason is the error.
    std::string failure;
    if (JS_IsPromise(ran) && JS_PromiseState(s.context, ran) == JS_PROMISE_REJECTED) {
        const JSValue reason = JS_PromiseResult(s.context, ran);
        JS_Throw(s.context, reason);
        failure = s.exception();
    }
    JS_FreeValue(s.context, ran);
    s.entry = JS_GetPropertyStr(s.context, global, "atheneaTwin");
    JS_FreeValue(s.context, global);
    if (!drained) return drained.error();
    if (!failure.empty()) {
        return Error(ErrorCode::PluginFailure, "twin: " + failure);
    }
    if (!JS_IsFunction(s.context, s.entry)) {
        return Error(ErrorCode::PluginFailure, "twin: athenea_twin.mjs did not set atheneaTwin");
    }
    return host;
}

void Host::setPhysics(PhysicsDoor door) { state_->physics = std::move(door); }

Result<std::string> Host::call(const std::string& method, const std::string& argumentsJson) {
    State& s = *state_;
    s.deadline = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                        std::chrono::duration<double>(kCallSeconds));
    JSValue arguments[2] = {JS_NewStringLen(s.context, method.data(), method.size()),
                            JS_NewStringLen(s.context, argumentsJson.data(), argumentsJson.size())};
    const JSValue returned = JS_Call(s.context, s.entry, JS_UNDEFINED, 2, arguments);
    JS_FreeValue(s.context, arguments[0]);
    JS_FreeValue(s.context, arguments[1]);
    if (JS_IsException(returned)) {
        return Error(ErrorCode::InvalidArgument, "twin: " + s.exception());
    }
    std::string out;
    if (const char* text = JS_ToCString(s.context, returned)) {
        out = text;
        JS_FreeCString(s.context, text);
    }
    JS_FreeValue(s.context, returned);
    return out;
}

Result<std::string> blockOf(const Twin& twin) {
    if (twin.scriptJs.empty()) {
        return Error::make(ErrorCode::InvalidArgument, "twin: {} carries no twin:script:js", twin.id);
    }
    if (!twin.scriptSha256.empty() && !twin.scriptMatches) {
        return Error::make(ErrorCode::InvalidArgument,
                           "twin: {}: its scripts are not the ones its twin:script:sha256 was made of; refused",
                           twin.id);
    }
    // What kami's readTwin gives its player, from the composed stage.
    nlohmann::json block;
    block["id"] = twin.id;
    block["root"] = twin.root;
    block["fps"] = twin.fps;
    block["substeps"] = twin.substeps;
    block["js"] = twin.scriptJs;
    nlohmann::json attrs = nlohmann::json::object();
    for (const auto& [key, value] : twin.doc) {
        attrs[key == "examples" ? "twin:examples" : "twin:doc:" + key] = value;
    }
    for (const auto& [name, value] : twin.ports) {
        attrs["twin:port:" + name] = value;
    }
    if (!twin.manifest.empty()) attrs["twin:mcp:manifest"] = twin.manifest;
    if (!twin.compat.empty()) attrs["twin:compat"] = twin.compat;
    if (!twin.sound.empty()) attrs["twin:sound"] = twin.sound;
    block["attrs"] = std::move(attrs);
    // The finishes as kami's readVariants gives them: the declared ones the
    // stage's variant set has, each kept to what a player shows.
    block["variants"] = nullptr;
    if (!twin.variants.empty() && !twin.variantNames.empty()) {
        const nlohmann::json declared = nlohmann::json::parse(twin.variants, nullptr, false);
        if (declared.is_object() && declared.contains("variants") && declared["variants"].is_array()) {
            static const char* kKept[] = {"slug", "name", "years", "official", "confidence", "colour_basis"};
            nlohmann::json kept = nlohmann::json::array();
            for (const nlohmann::json& v : declared["variants"]) {
                if (!v.is_object() || !v.contains("slug") || !v["slug"].is_string() ||
                    std::find(twin.variantNames.begin(), twin.variantNames.end(), v["slug"].get<std::string>()) ==
                        twin.variantNames.end()) {
                    continue;
                }
                nlohmann::json one = nlohmann::json::object();
                for (const char* key : kKept) {
                    if (v.contains(key)) one[key] = v[key];
                }
                kept.push_back(std::move(one));
            }
            if (!kept.empty()) {
                const std::string first = kept[0]["slug"].get<std::string>();
                const std::string standard = declared.value("default", first);
                block["variants"] = {{"set", twin.variantSet}, {"default", standard.empty() ? first : standard},
                                     {"variants", std::move(kept)}};
                block["variant"] = twin.variant.empty() ? (standard.empty() ? first : standard) : twin.variant;
            }
        }
    }
    block["controls"] = nlohmann::json::array();
    for (const Control& c : twin.controls) {
        block["controls"].push_back({{"id", c.id}, {"kind", c.kind}, {"label", c.label}, {"desc", c.description},
                                     {"range", {c.range[0], c.range[1]}}, {"default", c.rest},
                                     {"joint", c.joint}, {"part", c.part}});
    }
    block["states"] = nlohmann::json::array();
    for (const State& x : twin.states) {
        nlohmann::json state = {{"id", x.id}, {"prim", twin.root + "/Function/State/" + x.id}, {"unit", x.unit},
                                {"desc", x.description}, {"init", x.init}};
        state["min"] = x.hasMin ? nlohmann::json(x.min) : nlohmann::json(nullptr);
        state["max"] = x.hasMax ? nlohmann::json(x.max) : nlohmann::json(nullptr);
        block["states"].push_back(std::move(state));
    }
    block["effects"] = nlohmann::json::array();
    for (const Effect& e : twin.effects) {
        nlohmann::json effect = {{"name", e.name}, {"kind", e.kind}, {"targets", e.targets},
                                 {"target", e.targets.empty() ? nlohmann::json(nullptr) : nlohmann::json(e.targets[0])},
                                 {"statePrim", e.state}, {"param", e.parameter}, {"nits", e.nits},
                                 {"scaleBase", e.scaleBase}};
        effect["color"] = e.hasColour ? nlohmann::json({e.colour[0], e.colour[1], e.colour[2]}) : nlohmann::json(nullptr);
        if (e.kind == "cable" || e.kind == "polyline") {
            effect["arr"] = {{"key", e.arrayKey},
                             {"mesh", nlohmann::json::parse(e.arrayMesh, nullptr, false)}};
        }
        block["effects"].push_back(std::move(effect));
    }
    block["joints"] = nlohmann::json::array();
    for (const Joint& j : twin.joints) {
        if (j.type.empty() || j.type == "fixed" || j.body0.empty() || j.body1.empty()) {
            continue;
        }
        // The axis is the X of localRot0.
        const double w = j.rotation[0], x = j.rotation[1], y = j.rotation[2], z = j.rotation[3];
        std::array<double, 3> axis = {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)};
        const double length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        if (length > 0.0) {
            for (double& a : axis) a /= length;
        }
        const double scale = j.type == "prismatic" ? 1000.0 : 1.0;   // millimetres, as the logic speaks
        const auto leaf = [](const std::string& path) { return path.substr(path.rfind('/') + 1); };
        nlohmann::json joint = {{"id", j.name}, {"type", j.type}, {"parent", leaf(j.body0)}, {"child", leaf(j.body1)},
                                {"anchor", {j.position[0], j.position[1], j.position[2]}},
                                {"axis", {axis[0], axis[1], axis[2]}}, {"rest", j.rest}, {"pitch", j.pitch}};
        joint["range"] = j.limited ? nlohmann::json({j.lower * scale, j.upper * scale}) : nlohmann::json(nullptr);
        block["joints"].push_back(std::move(joint));
    }
    block["bodies"] = nlohmann::json::array();
    for (const std::string& body : twin.bodies) {
        block["bodies"].push_back(body.substr(body.rfind('/') + 1));
    }
    return block.dump();
}

}   // namespace athenea::twin
