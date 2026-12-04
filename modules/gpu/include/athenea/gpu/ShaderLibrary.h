// Copyright (c) 2026 jesus luque.
//
// Slang programs, compiled once per (module, entry points) and kept.
#pragma once

#include <array>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <slang-rhi.h>

#include "athenea/core/Result.h"

namespace athenea::gpu {

class Device;

/// A linked program and what reflection says about it.
struct Program {
    rhi::ComPtr<rhi::IShaderProgram>   program;
    rhi::ComPtr<slang::IComponentType> linked;
    /// [numthreads] of the first (compute) entry point. Read, not assumed:
    /// dispatch sizes are threads divided by this, rounded up.
    std::array<uint32_t, 3>            threadGroup{1, 1, 1};
};

/// A link-time constant: a module declares `extern static const uint kName;`
/// and the program is linked with `export static const uint kName = value;`.
/// One compiled program per distinct set of values.
struct LinkConstant {
    std::string type;    ///< "uint", "int", "float", "bool"
    std::string name;
    std::string value;   ///< as Slang source: "16", "1.5", "true"
};

class ShaderLibrary {
public:
    /// Modules found loaded twice in this session, once from a binary and
    /// once from a source (keepModules): 0 unless something names one module
    /// two ways.
    [[nodiscard]] uint32_t twiceLoadedModules() const noexcept { return twiceLoaded_; }

    explicit ShaderLibrary(std::shared_ptr<Device> device);

    /// `module` is a Slang module name as `import` would write it
    /// ("athenea/algo/prefixsum"); `entries` its entry points.
    [[nodiscard]] Result<std::shared_ptr<const Program>> load(
        const std::string& module, const std::vector<std::string>& entries,
        const std::vector<LinkConstant>& constants = {});

    /// A module that exists only as source -- generated code (materials) --
    /// under `name`, which other modules may then `import`. Loading the same
    /// name with different source is refused: generated modules are named
    /// after what they contain.
    [[nodiscard]] Result<std::shared_ptr<const Program>> loadSource(
        const std::string& name, const std::string& source, const std::vector<std::string>& entries,
        const std::vector<LinkConstant>& constants = {});

    [[nodiscard]] Device& device() noexcept { return *device_; }

private:
    [[nodiscard]] Result<std::shared_ptr<const Program>> link(const std::string& key, slang::IModule* module,
                                                              const std::string& name,
                                                              const std::vector<std::string>& entries,
                                                              const std::vector<LinkConstant>& constants);

    std::shared_ptr<Device>                                   device_;
    std::map<std::string, std::string>                        sources_;   ///< generated module name -> source
    /// The session's modules already kept as binaries (Device::moduleCache),
    /// by how many it had loaded when they were last gone through.
    SlangInt                                                  keptModules_ = 0;
    std::set<std::string>                                     loadedPlaces_;   ///< each loaded module's place in the shader tree
    uint32_t                                                  twiceLoaded_ = 0;
    void keepModules();
    slang::IModule* loadGenerated(const std::string& name, const std::string& source, slang::IBlob** diag);
    std::mutex                                                guard_;
    std::map<std::string, std::shared_ptr<const Program>>     programs_;
};

}   // namespace athenea::gpu
