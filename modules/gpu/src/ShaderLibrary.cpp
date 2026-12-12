// Copyright (c) 2026 jesus luque.
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <string_view>
#include <thread>
#include "athenea/core/PhaseTime.h"
#include "athenea/gpu/ShaderLibrary.h"

#include <filesystem>
#include <fstream>
#include <functional>
#include <string_view>

#include "athenea/core/Log.h"
#include "athenea/core/Platform.h"
#include "athenea/gpu/Device.h"

namespace athenea::gpu {
namespace {

std::string diagnostics(slang::IBlob* blob) {
    if (blob == nullptr || blob->getBufferSize() == 0) {
        return {};
    }
    return std::string(static_cast<const char*>(blob->getBufferPointer()),
                       blob->getBufferSize());
}

}   // namespace

ShaderLibrary::ShaderLibrary(std::shared_ptr<Device> device) : device_(std::move(device)) {}

namespace {

std::string keyOf(const std::string& module, const std::vector<std::string>& entries,
                  const std::vector<LinkConstant>& constants) {
    std::string key = module;
    for (const std::string& entry : entries) {
        key += "|" + entry;
    }
    for (const LinkConstant& c : constants) {
        key += "|" + c.type + " " + c.name + "=" + c.value;
    }
    return key;
}

}   // namespace

Result<std::shared_ptr<const Program>> ShaderLibrary::load(const std::string& module,
                                                            const std::vector<std::string>& entries,
                                                            const std::vector<LinkConstant>& constants) {
    const std::lock_guard<std::mutex> held(guard_);
    const std::string key = keyOf(module, entries, constants) + (allDefined_ ? "|locals" : "");
    if (auto found = programs_.find(key); found != programs_.end()) {
        return found->second;
    }
    rhi::ComPtr<slang::IBlob> diag;
    const PhaseTime phase("slang.loadModule");
    slang::IModule* loaded = device_->slangSession()->loadModule(module.c_str(), diag.writeRef());
    if (loaded == nullptr) {
        return Error::make(ErrorCode::ShaderFailure, "cannot load Slang module '{}':\n{}", module,
                           diagnostics(diag.get()));
    }
    keepModules();
    return link(key, loaded, module, entries, constants);
}

namespace {

uint64_t fnv1a(std::string_view text, uint64_t hash = 14695981039346656037ULL) {
    for (const char c : text) {
        hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
    }
    return hash;
}

/// A file written whole or not at all: beside its place first, then renamed,
/// since two processes (the tests) may write the same module at once.
bool writeWhole(const std::filesystem::path& path, const void* data, size_t bytes, std::string_view head = {}) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const std::filesystem::path partial =
        path.string() + "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "." +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".part";
    {
        std::ofstream out(partial, std::ios::binary);
        out.write(head.data(), static_cast<std::streamsize>(head.size()));
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!out) {
            std::filesystem::remove(partial, ec);
            return false;
        }
    }
    std::filesystem::rename(partial, path, ec);
    if (ec) {
        std::filesystem::remove(partial, ec);
        return false;
    }
    return true;
}

}   // namespace

/// THE MODULES LOADED FROM FILES, KEPT AS BINARIES for the next process
/// (Device::moduleCache, the session's first search path): each written
/// once, where its source is one of the shader folders' and no binary
/// newer than that source is there yet. Slang decides whether a binary is
/// still good when it loads one -- its sources' and its imports' digests,
/// the compiler's and the options' -- so a binary left stale here costs a
/// compile, never a wrong module.
void ShaderLibrary::keepModules() {
    const std::filesystem::path& cache = device_->moduleCache();
    if (cache.empty()) {
        return;
    }
    slang::ISession* session = device_->slangSession();
    const SlangInt count = session->getLoadedModuleCount();
    for (SlangInt i = keptModules_; i < count; ++i) {
        slang::IModule* module = session->getLoadedModule(i);
        const char* file = module != nullptr ? module->getFilePath() : nullptr;
        if (file == nullptr) {
            continue;
        }
        const std::filesystem::path source(file);
        // ONE MODULE, ONE FILE. A module that came once from its binary and
        // once from its source brings every name twice (the bare imports
        // this folder first met: docs/development.md). Each loaded module's
        // place in the shader tree -- its path under a search path or under
        // this folder, without its extension -- must be its alone; a second
        // is said once, loudly, and counted for the tests.
        {
            std::error_code where;
            std::string place;
            std::vector<std::string> roots = device_->shaderSearchPaths();
            roots.push_back(cache.string());
            for (const std::string& root : roots) {
                const std::filesystem::path relative = std::filesystem::relative(source, root, where);
                if (!where && !relative.empty() && *relative.begin() != "..") {
                    std::filesystem::path bare = relative;
                    bare.replace_extension();
                    place = bare.generic_string();
                    break;
                }
            }
            if (!place.empty() && !loadedPlaces_.insert(place).second) {
                ++twiceLoaded_;
                log::error("shaders: module '{}' is loaded twice in this session (the second from '{}'); every name "
                           "it brings will be ambiguous. Run with ATHENEA_MODULE_CACHE=0 and report it",
                           place, source.string());
            }
        }
        if (source.extension() != ".slang") {
            continue;   // loaded from its binary already, or generated
        }
        std::error_code ec;
        for (const std::string& root : device_->shaderSearchPaths()) {
            const std::filesystem::path relative = std::filesystem::relative(source, root, ec);
            if (ec || relative.empty() || *relative.begin() == "..") {
                continue;
            }
            std::filesystem::path kept = cache / relative;
            kept.replace_extension(".slang-module");
            // Written where none is there, or the one there is older than
            // its source. Not whenever Slang loaded from source: a binary
            // written again made the next process find others stale and
            // compile them, run after run (measured: the first frame back
            // at 4.6 s from 2.2 s).
            const auto sourceTime = std::filesystem::last_write_time(source, ec);
            if (ec) {
                break;
            }
            const auto keptTime = std::filesystem::last_write_time(kept, ec);
            if (!ec && keptTime >= sourceTime) {
                break;
            }
            rhi::ComPtr<slang::IBlob> blob;
            if (SLANG_SUCCEEDED(module->serialize(blob.writeRef())) && blob != nullptr) {
                writeWhole(kept, blob->getBufferPointer(), blob->getBufferSize());
            }
            break;
        }
    }
    keptModules_ = count;
}

/// A GENERATED MODULE (a material, a kernel's text), from its binary where
/// one was kept: a file named by a hash of its name and source, the source
/// whole at its head so a collision is a miss, and the binary after. What
/// it imports is found by name when it loads, from those modules' own
/// binaries or sources.
slang::IModule* ShaderLibrary::loadGenerated(const std::string& name, const std::string& source,
                                             slang::IBlob** diag) {
    slang::ISession* session = device_->slangSession();
    const std::string path = name + ".slang";
    const std::filesystem::path& cache = device_->moduleCache();
    std::filesystem::path kept;
    if (!cache.empty()) {
        const uint64_t key = fnv1a(source, fnv1a(name, fnv1a(session->getGlobalSession()->getBuildTagString())));
        kept = cache / "generated" / (std::format("{:016x}", key) + ".slang-module");
        std::ifstream in(kept, std::ios::binary | std::ios::ate);
        if (in) {
            const std::streamoff size = in.tellg();
            std::string bytes(static_cast<size_t>(size), '\0');
            in.seekg(0);
            in.read(bytes.data(), size);
            const std::string head = name + '\n' + std::to_string(source.size()) + '\n' + source;
            if (in && bytes.size() > head.size() && bytes.compare(0, head.size(), head) == 0) {
                rhi::ComPtr<slang::IBlob> blob;
                blob.attach(slang_createBlob(bytes.data() + head.size(), bytes.size() - head.size()));
                rhi::ComPtr<slang::IBlob> quiet;
                if (slang::IModule* loaded =
                        session->loadModuleFromIRBlob(name.c_str(), path.c_str(), blob.get(), quiet.writeRef());
                    loaded != nullptr) {
                    return loaded;
                }
            }
        }
    }
    slang::IModule* loaded = session->loadModuleFromSourceString(name.c_str(), path.c_str(), source.c_str(), diag);
    if (loaded != nullptr && !kept.empty()) {
        rhi::ComPtr<slang::IBlob> blob;
        if (SLANG_SUCCEEDED(loaded->serialize(blob.writeRef())) && blob != nullptr) {
            const std::string head = name + '\n' + std::to_string(source.size()) + '\n' + source;
            writeWhole(kept, blob->getBufferPointer(), blob->getBufferSize(), head);
        }
    }
    return loaded;
}

Result<std::shared_ptr<const Program>> ShaderLibrary::loadSource(const std::string& name, const std::string& source,
                                                                  const std::vector<std::string>& entries,
                                                                  const std::vector<LinkConstant>& constants,
                                                                  bool definedLocals) {
    const std::lock_guard<std::mutex> held(guard_);
    const std::string key = keyOf(name, entries, constants) + (allDefined_ ? "|locals" : "");
    if (auto known = sources_.find(name); known != sources_.end() && known->second != source) {
        return Error::make(ErrorCode::InvalidArgument, "generated module '{}' loaded again with other source", name);
    }
    if (auto found = programs_.find(key); found != programs_.end()) {
        return found->second;
    }
    rhi::ComPtr<slang::IBlob> diag;
    const PhaseTime phase("slang.loadSource");
    slang::IModule* loaded = loadGenerated(name, source, diag.writeRef());
    if (loaded == nullptr) {
        return Error::make(ErrorCode::ShaderFailure, "cannot load generated Slang module '{}':\n{}", name,
                           diagnostics(diag.get()));
    }
    sources_.emplace(name, source);
    keepModules();
    // ATHENEA_SHADER_DUMP=<dir>: every generated module's source, as a file a
    // slangc can compile alone -- for timing a kernel's compile outside the
    // process, or reading what a frame generated.
    if (const std::string dump = platform::env("ATHENEA_SHADER_DUMP"); !dump.empty()) {
        std::ofstream out(std::filesystem::path(dump) / (name + ".slang"));
        out << source;
    }
    return link(key, loaded, name, entries, constants, definedLocals);
}

Result<std::shared_ptr<const Program>> ShaderLibrary::link(const std::string& key, slang::IModule* loaded,
                                                            const std::string& module,
                                                            const std::vector<std::string>& entries,
                                                            const std::vector<LinkConstant>& constants,
                                                            bool definedLocals) {
    slang::ISession* session = device_->slangSession();
    rhi::ComPtr<slang::IBlob> diag;
    std::vector<rhi::ComPtr<slang::IEntryPoint>> entryPoints;
    std::vector<slang::IComponentType*> components{loaded};
    for (const std::string& entry : entries) {
        rhi::ComPtr<slang::IEntryPoint> found;
        if (SLANG_FAILED(loaded->findEntryPointByName(entry.c_str(), found.writeRef()))) {
            return Error::make(ErrorCode::ShaderFailure, "no entry point '{}' in '{}'", entry, module);
        }
        components.push_back(found.get());
        entryPoints.push_back(found);
    }
    // Link-time constants: a module of exports, named after its values so a
    // session holding several sets keeps them apart.
    if (!constants.empty()) {
        std::string source;
        for (const LinkConstant& c : constants) {
            source += "export static const " + c.type + " " + c.name + " = " + c.value + ";\n";
        }
        const std::string name = "athenea_constants_" + std::to_string(std::hash<std::string>{}(key));
        slang::IModule* exports =
            session->loadModuleFromSourceString(name.c_str(), (name + ".slang").c_str(), source.c_str(),
                                                diag.writeRef());
        if (exports == nullptr) {
            return Error::make(ErrorCode::ShaderFailure, "cannot make the link constants of '{}':\n{}", module,
                               diagnostics(diag.get()));
        }
        components.push_back(exports);
    }

    // A kernel that asks for defined locals -- its own asking, or the
    // library's for every kernel (defineLocals) -- is linked with Apple's
    // compiler told to zero each local before it is written. Not where
    // ATHENEA_METAL_LOCALS already says how every kernel's are filled: Slang
    // keeps one DownstreamArgs entry per downstream compiler. A module of
    // one export goes into the program with it, so the kernel is another
    // program to the shader cache than the one linked without.
    const bool zeroed = (definedLocals || allDefined_) && device_->backend() == Backend::Metal &&
                        platform::env("ATHENEA_METAL_LOCALS").empty();
    if (zeroed) {
        if (localsMark_ == nullptr) {
            localsMark_ = session->loadModuleFromSourceString(
                "athenea_locals_defined", "athenea_locals_defined.slang",
                "export static const uint kAtheneaLocalsDefined = 1;\n", diag.writeRef());
            if (localsMark_ == nullptr) {
                return Error::make(ErrorCode::ShaderFailure, "cannot make the mark of defined locals:\n{}",
                                   diagnostics(diag.get()));
            }
        }
        components.push_back(localsMark_);
    }

    rhi::ComPtr<slang::IComponentType> composed;
    if (SLANG_FAILED(session->createCompositeComponentType(
            components.data(), static_cast<SlangInt>(components.size()), composed.writeRef(),
            diag.writeRef()))) {
        return Error::make(ErrorCode::ShaderFailure, "cannot compose '{}':\n{}", module,
                           diagnostics(diag.get()));
    }
    auto program = std::make_shared<Program>();
    slang::CompilerOptionEntry locals{};
    locals.name = slang::CompilerOptionName::DownstreamArgs;
    locals.value.kind = slang::CompilerOptionValueKind::String;
    locals.value.stringValue0 = "metal";
    locals.value.stringValue1 = "-ftrivial-auto-var-init=zero";
    if (SLANG_FAILED(zeroed ? composed->linkWithOptions(program->linked.writeRef(), 1, &locals, diag.writeRef())
                            : composed->link(program->linked.writeRef(), diag.writeRef()))) {
        return Error::make(ErrorCode::ShaderFailure, "cannot link '{}':\n{}", module,
                           diagnostics(diag.get()));
    }

    if (slang::ProgramLayout* layout = program->linked->getLayout();
        layout != nullptr && layout->getEntryPointCount() > 0) {
        SlangUInt sizes[3] = {1, 1, 1};
        layout->getEntryPointByIndex(0)->getComputeThreadGroupSize(3, sizes);
        for (int i = 0; i < 3; ++i) {
            program->threadGroup[static_cast<size_t>(i)] =
                static_cast<uint32_t>(sizes[i] == 0 ? 1 : sizes[i]);
        }
    }

    rhi::ShaderProgramDesc desc;
    desc.slangGlobalScope = program->linked.get();
    if (SLANG_FAILED(device_->rhi()->createShaderProgram(desc, program->program.writeRef(),
                                                        diag.writeRef()))) {
        return Error::make(ErrorCode::ShaderFailure, "cannot compile '{}' for {}:\n{}", module,
                           toString(device_->backend()), diagnostics(diag.get()));
    }
    if (std::string warnings = diagnostics(diag.get()); !warnings.empty()) {
        log::warn("slang '{}': {}", module, warnings);
    }
    programs_.emplace(key, program);
    return std::shared_ptr<const Program>(program);
}

}   // namespace athenea::gpu
