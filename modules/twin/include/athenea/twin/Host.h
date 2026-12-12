// Copyright (c) 2026 jesus luque.
#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "athenea/core/Result.h"
#include "athenea/twin/Twin.h"

namespace athenea::twin {

/// WHERE THE TWINS RUN. A twin's logic is the JavaScript its USD carries
/// (`twin:script:js`), and it is run as written: by flexo's own
/// twin_runtime.mjs (the whitelist, the three functions, the control keys)
/// under kami's World and Session (the clock, the MCP tools, the ports, the
/// compatibility layer), all copied unchanged under this module's js/ and
/// loaded into one QuickJS context that has no file, no network and no
/// module but those. This engine's part is the door (js/athenea_twin.mjs):
/// `call` takes a method and its arguments as JSON and returns the result
/// as JSON.
///
/// Methods: `open` {twin} (a twin's block, as `blockOf` writes it) adds it
/// to the world and returns its frame; `tool` {object?, name, arguments}
/// is one of its MCP tools as kami answers it (advance, run_script,
/// type_keys, get_state, reset, describe, list_controls, a control's own, a
/// compat action); `operate` {control, action?, value?...}; `frame` {object?}
/// is what the engine shows (states, controls, effects by name, joint
/// values, cable and polyline arrays); `list_objects`, `select_object`,
/// `manifest`, `resource`, `twin_ports`, `twin_connect`, `twin_disconnect`,
/// `twin_links`, `check_examples`, `close_all`.
class Host {
public:
    /// `scripts` is the folder holding flexo/ and kami/ and athenea_twin.mjs;
    /// empty, `scriptDirectory()`.
    [[nodiscard]] static Result<std::unique_ptr<Host>> create(const std::filesystem::path& scripts = {});
    ~Host();
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;

    [[nodiscard]] Result<std::string> call(const std::string& method, const std::string& argumentsJson);

    /// What answers a twin's physics from the JavaScript side: (twin id,
    /// method, arguments as JSON) -> result as JSON. Set before the twin is
    /// opened with `physics` in its block.
    using PhysicsDoor = std::function<std::string(const std::string&, const std::string&, const std::string&)>;
    void setPhysics(PhysicsDoor door);

private:
    Host() = default;
    struct State;
    std::unique_ptr<State> state_;
};

/// ATHENEA_TWIN_DIR, else `<exe>/../twin`.
[[nodiscard]] std::filesystem::path scriptDirectory();

/// A twin as the JavaScript side takes it: JSON of its id, clock, script,
/// controls, states and effects. Refuses a twin whose script's hash is not
/// the one it declares (flexo SPEC 5.2).
[[nodiscard]] Result<std::string> blockOf(const Twin& twin);

}   // namespace athenea::twin
