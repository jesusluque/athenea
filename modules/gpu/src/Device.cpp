// Copyright (c) 2026 jesus luque.
#include "athenea/gpu/Device.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "athenea/core/Log.h"
#include "athenea/core/Platform.h"
#include "ShaderCache.h"

namespace athenea::gpu {
namespace {

/// What the shaders are told about the platform they are compiled for.
///
/// An iPad's GPU gives a thread less stack than a Mac's, and the kernels that
/// shade keep a material's lobes in thread memory: at the desktop's
/// capacities (eight kept, sixteen built -- lobes.slang, material_runtime.slang)
/// Metal refuses to make their pipelines ("Compute function exceeds available
/// stack space"). Fewer lobes is a material that keeps its heaviest four;
/// none is no frame at all.
#if defined(__APPLE__) && TARGET_OS_IPHONE
constexpr slang::PreprocessorMacroDesc kPlatformMacros[] = {{"ATHENEA_MAX_LOBES", "4"}, {"ATHENEA_BUILD_LOBES", "8"}};
constexpr const char* kPlatformGeneration = "-lobes4";
#else
[[maybe_unused]] constexpr const slang::PreprocessorMacroDesc* kPlatformMacros = nullptr;
constexpr const char* kPlatformGeneration = "";
#endif
/// The registers a thread a CUDA kernel gets by default (ATHENEA_CUDA_MAX_REGISTERS).
constexpr const char* kCudaMaxRegisters = "0";

rhi::DeviceType toRhi(Backend backend) {
    switch (backend) {
    case Backend::Metal: return rhi::DeviceType::Metal;
    case Backend::CUDA: return rhi::DeviceType::CUDA;
    case Backend::Vulkan: return rhi::DeviceType::Vulkan;
    case Backend::D3D12: return rhi::DeviceType::D3D12;
    case Backend::WebGPU: return rhi::DeviceType::WGPU;
    }
    return rhi::DeviceType::Default;
}

}   // namespace

std::vector<Backend> platformPreference(DevicePurpose purpose) {
#if defined(ATHENEA_GPE_VULKAN)
    // gpe built for Vulkan: the render device has to be the one gpe can
    // share, and on Vulkan a bake traces with compute and ray queries instead
    // of an OptiX pipeline. Metal stays a Mac's first answer.
    (void)purpose;
#if defined(__APPLE__)
    return {Backend::Metal, Backend::Vulkan};
#else
    return {Backend::Vulkan, Backend::CUDA};
#endif
#elif defined(__APPLE__)
    (void)purpose;
    return {Backend::Metal};
#elif defined(_WIN32)
    // To draw, Vulkan first: CUDA has no inline ray query (Slang has no
    // RayQuery for the CUDA target, and OptiX traces only from its own
    // programs), so on CUDA the path tracer takes the OptiX pipeline route,
    // twice Vulkan's time on the Cornell box for the same image
    // (docs/decisions.md, "Vulkan first on Windows"). CUDA stays a setting
    // (ATHENEA_BACKEND=cuda, athenea --backend cuda) and is first for a
    // device gpe or NVENC/NVDEC share, whose backend it is.
    if (purpose == DevicePurpose::Shared) {
        return {Backend::CUDA, Backend::Vulkan, Backend::D3D12};
    }
    return {Backend::Vulkan, Backend::CUDA, Backend::D3D12};
#else
    // CUDA first on Linux: the backend gpe shares, so the render device and
    // the compute engine are one device, and its ray tracing is OptiX. Vulkan
    // is the answer for a machine without an NVIDIA card.
    (void)purpose;
    return {Backend::CUDA, Backend::Vulkan};
#endif
}

namespace {
/// The limits a browser grants, for a native WebGPU device to be held to
/// ($ATHENEA_WEBGPU_WEB_LIMITS). Not set, or 0: the adapter's own, which on a
/// desktop GPU are far above any browser's.
struct WebLimits {
    const char* name = "";
    uint32_t    storageBuffers = 0;   // maxStorageBuffersPerShaderStage
    uint32_t    workgroupBytes = 0;   // maxComputeWorkgroupStorageSize
    uint64_t    bindingBytes = 0;     // maxStorageBufferBindingSize
    uint64_t    bufferBytes = 0;      // maxBufferSize
};

/// `1` or `default`: the WebGPU specification's defaults, which every browser
/// grants without being asked -- 8 storage buffers a stage, 16 KiB of
/// workgroup memory, 128 MiB a storage binding, 256 MiB a buffer.
/// `10` or `typical`: what 98-99% of adapters report (web3dsurvey,
/// proposal 071) -- 10 buffers, 32 KiB, 256 MiB a binding; the buffer size was
/// not surveyed and stays at the default.
/// `S,W,B,F`: storage buffers, workgroup bytes, binding MiB, buffer MiB.
std::optional<WebLimits> webLimitsFromEnv() {
    const std::string value = platform::env("ATHENEA_WEBGPU_WEB_LIMITS");
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    if (value.empty() || value == "0") {
        return std::nullopt;
    }
    if (value == "1" || value == "default") {
        return WebLimits{"default", 8, 16384, 128 * kMiB, 256 * kMiB};
    }
    if (value == "10" || value == "typical") {
        return WebLimits{"typical", 10, 32768, 256 * kMiB, 256 * kMiB};
    }
    unsigned long long field[4] = {};
    size_t start = 0;
    for (int i = 0; i < 4; ++i) {
        const size_t comma = value.find(',', start);
        if ((i < 3) == (comma == std::string::npos)) {
            log::warn("ATHENEA_WEBGPU_WEB_LIMITS: '{}' is not 1, 10, default, typical or S,W,B,F", value);
            return std::nullopt;
        }
        const std::string part = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        char* end = nullptr;
        field[i] = std::strtoull(part.c_str(), &end, 10);
        if (part.empty() || end == nullptr || *end != '\0' || field[i] == 0) {
            log::warn("ATHENEA_WEBGPU_WEB_LIMITS: '{}' is not 1, 10, default, typical or S,W,B,F", value);
            return std::nullopt;
        }
        start = comma + 1;
    }
    return WebLimits{"given", static_cast<uint32_t>(field[0]), static_cast<uint32_t>(field[1]), field[2] * kMiB,
                     field[3] * kMiB};
}

/// The errors slang-rhi reported on this thread (Device::recordingErrors).
thread_local uint64_t tRhiErrors = 0;

/// Messages from slang-rhi's validation and the drivers, into the engine log.
class DebugLog final : public rhi::IDebugCallback {
public:
    std::string lastError;

    SLANG_NO_THROW void SLANG_MCALL handleMessage(rhi::DebugMessageType type,
                                                  rhi::DebugMessageSource,
                                                  const char* message) override {
        switch (type) {
        case rhi::DebugMessageType::Error:
            log::error("rhi: {}", message);
            ++tRhiErrors;
            // Kept for the failure a caller is told about: a backend that
            // refuses to open says why through this callback and nowhere
            // else, and "no device" alone does not say which of its checks
            // a device failed.
            lastError = message;
            break;
        case rhi::DebugMessageType::Warning: log::warn("rhi: {}", message); break;
        default: log::debug("rhi: {}", message); break;
        }
    }
};

DebugLog gDebugLog;

/// A Slang global session whose CUDA prelude does not read through the
/// read-only data cache.
///
/// Slang emits every load of a constant buffer or a read-only buffer on CUDA
/// as `__ldg`, the load that goes through that cache. Inside a ray tracing
/// launch the cache is served lines that no launch invalidated:
/// `tests/gpu/test_uniforms.cpp` measures a ray generation entry reading the
/// value of the launch before it 31 times in 64, while a writable buffer over
/// the same address is right every time and a compute launch is right on all
/// three routes. That is a frame drawn with the parameters of the frame
/// before, and no image says so.
///
/// The prelude is where this can be said once: the macro is appended after
/// Slang's own declaration of `__ldg`, so the declaration still parses and
/// every call site that follows is an ordinary load. It costs that cache and
/// nothing else. nvrtc cannot be told this instead -- Slang keeps one
/// `DownstreamArgs` entry per downstream compiler, and that one is already
/// the OptiX include path.
slang::IGlobalSession* cudaGlobalSession() {
    static Slang::ComPtr<slang::IGlobalSession> session = [] {
        Slang::ComPtr<slang::IGlobalSession> made;
        if (SLANG_FAILED(slang::createGlobalSession(made.writeRef())) || made == nullptr) {
            log::warn("CUDA: no Slang session of our own; a ray tracing launch may read the launch before it");
            return Slang::ComPtr<slang::IGlobalSession>();
        }
        Slang::ComPtr<ISlangBlob> prelude;
        made->getLanguagePrelude(SLANG_SOURCE_LANGUAGE_CUDA, prelude.writeRef());
        std::string text;
        if (prelude != nullptr && prelude->getBufferPointer() != nullptr) {
            text.assign(static_cast<const char*>(prelude->getBufferPointer()), prelude->getBufferSize());
        }
        // ATHENEA_CUDA_LDG=1 leaves the cache in place, which is how the defect
        // is reproduced and how the cost of giving it up is measured.
        if (platform::env("ATHENEA_CUDA_LDG") != "1") {
            text += "\n#undef __ldg\n#define __ldg(p) (*(p))\n";
        }
        made->setLanguagePrelude(SLANG_SOURCE_LANGUAGE_CUDA, text.c_str());
        return made;
    }();
    return session.get();
}

}   // namespace

const char* toString(Backend backend) noexcept {
    switch (backend) {
    case Backend::Metal: return "Metal";
    case Backend::CUDA: return "CUDA";
    case Backend::Vulkan: return "Vulkan";
    case Backend::D3D12: return "D3D12";
    case Backend::WebGPU: return "WebGPU";
    }
    return "?";
}

std::filesystem::path findShaderDirectory(std::span<const std::filesystem::path> starts) {
    constexpr int kLevelsUp = 3;
    std::error_code ignored;
    for (const std::filesystem::path& start : starts) {
        if (start.empty()) {
            continue;
        }
        std::filesystem::path at = start;
        for (int level = 0; level <= kLevelsUp; ++level) {
            // A build tree's `shaders`, then an install's share/athenea/shaders.
            for (const std::filesystem::path& candidate : {at / "shaders", at / ATHENEA_INSTALL_SHADER_DIR}) {
                if (std::filesystem::is_directory(candidate / "athenea", ignored)) {
                    return std::filesystem::weakly_canonical(candidate, ignored);
                }
            }
            if (!at.has_parent_path() || at.parent_path() == at) {
                break;
            }
            at = at.parent_path();
        }
    }
    return {};
}

std::filesystem::path shaderDirectory() {
    if (std::string fromEnv = platform::env("ATHENEA_SHADER_DIR"); !fromEnv.empty()) {
        return fromEnv;
    }
    const std::filesystem::path starts[] = {platform::moduleDir(), platform::executableDir()};
    if (auto found = findShaderDirectory(starts); !found.empty()) {
        return found;
    }
    return ATHENEA_BUILD_SHADER_DIR;
}

Result<std::shared_ptr<Device>> Device::create(const DeviceDesc& desc) {
    std::vector<Backend> order = desc.backends.empty() ? platformPreference(desc.purpose) : desc.backends;
    // ATHENEA_BACKEND=cuda|vulkan|metal|d3d12 (a comma-separated order) chooses
    // for a whole run what a caller left to the platform: how one suite is
    // run once a backend at a time.
    if (desc.backends.empty()) {
        const std::string fromEnv = platform::env("ATHENEA_BACKEND");
        std::vector<Backend> named;
        size_t start = 0;
        while (start <= fromEnv.size() && !fromEnv.empty()) {
            const size_t comma = fromEnv.find(',', start);
            const std::string word = fromEnv.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
            if (word == "metal") named.push_back(Backend::Metal);
            else if (word == "cuda") named.push_back(Backend::CUDA);
            else if (word == "vulkan") named.push_back(Backend::Vulkan);
            else if (word == "d3d12") named.push_back(Backend::D3D12);
            else if (word == "webgpu") named.push_back(Backend::WebGPU);
            else if (!word.empty()) log::warn("ATHENEA_BACKEND: '{}' is not a backend (metal, cuda, vulkan, d3d12, webgpu)", word);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (!named.empty()) {
            order = named;
        }
    }

    // A package that carries CUDA's runtime (NVRTC and its builtins, nvJitLink,
    // cudart in bin on Windows and lib on Linux, the headers NVRTC compiles
    // against in include) is where
    // slang-rhi looks for it: it searches CUDA_PATH and the toolkit's install
    // folder only, so on a machine without the toolkit the package's own copy
    // would not be found, and on one with another toolkit that one's NVRTC
    // would be paired with this package's builtins. The package's runtime is
    // the one it was tested with, so it wins.
    std::filesystem::path packageRoot;
    if (std::find(order.begin(), order.end(), Backend::CUDA) != order.end()) {
        for (const std::filesystem::path& start : {platform::moduleDir(), platform::executableDir()}) {
            if (start.empty()) continue;
            const std::filesystem::path root = start.parent_path();
            std::error_code ec;
            // slang-rhi wants NVRTC by one name: nvrtc64_*.dll in CUDA_PATH's
            // bin on Windows, a file called libnvrtc.so in its lib on Linux.
#if defined(_WIN32)
            const std::filesystem::path nvrtc = root / "bin" / "nvrtc64_120_0.dll";
#else
            const std::filesystem::path nvrtc = root / "lib" / "libnvrtc.so";
#endif
            if (std::filesystem::exists(root / "include" / "cuda_runtime.h", ec) &&
                std::filesystem::exists(nvrtc, ec)) {
                if (platform::env("CUDA_PATH") != root.string()) {
                    platform::setEnv("CUDA_PATH", root.string());
                }
#if defined(_WIN32)
                // NVRTC loads its builtins by name, and Windows looks for a DLL
                // beside the program and on PATH, not beside the DLL asking:
                // athenea.exe has them in its own bin, but a host such as
                // Blender does not, and there NVRTC failed every kernel and CUDA
                // opened no device. The package's bin goes first on PATH.
                const std::string bin = (root / "bin").string();
                const std::string path = platform::env("PATH");
                if (path.rfind(bin + ";", 0) != 0 && path != bin) {
                    platform::setEnv("PATH", path.empty() ? bin : bin + ";" + path);
                }
#endif
                packageRoot = root;
                break;
            }
        }
    }

    auto device = std::shared_ptr<Device>(new Device());
    device->traceSyncs_ = !platform::env("ATHENEA_SYNC_TRACE").empty();
    device->searchPaths_.push_back(shaderDirectory().string());
    for (const auto& extra : desc.shaderPaths) {
        device->searchPaths_.push_back(extra.string());
    }
    std::vector<const char*> searchPaths;
    for (const std::string& path : device->searchPaths_) {
        searchPaths.push_back(path.c_str());
    }

    // ATHENEA_GPU_VALIDATION: the API's own validation and debug layers, where
    // a driver says only that a pipeline failed (D3D12 creating one) and the
    // layer says why. Slow; for finding such a failure, not for running.
    const bool validate = desc.validation || !platform::env("ATHENEA_GPU_VALIDATION").empty();
    if (validate) {
        rhi::getRHI()->enableDebugLayers();
    }
    if (desc.useShaderCache) {
        std::filesystem::path directory = desc.shaderCache;
        if (directory.empty()) {
            const std::string fromEnv = platform::env("ATHENEA_SHADER_CACHE");
            directory = !fromEnv.empty() ? std::filesystem::path(fromEnv)
                                         : platform::cacheDirectory() / "athenea" / "shaders";
        }
        // The cache is keyed by slang-rhi, which knows nothing of the prelude
        // this process hands Slang (cudaGlobalSession below). A cache written
        // before that prelude existed holds CUDA code that reads through the
        // read-only data cache, and serving it back would put the defect
        // quietly under a fixed build. The generation is part of the path, so
        // a changed prelude simply looks elsewhere.
        // The platform's macros change the code a kernel compiles to, so a
        // cache written without them is not this one.
        directory /= std::string(platform::env("ATHENEA_CUDA_LDG") == "1" ? "gen1-ldg" : "gen1") + kPlatformGeneration;
        device->shaderCache_.attach(new DiskShaderCache(directory));
        // THE MODULES' FRONT END, KEPT TOO. That cache holds a linked
        // program's target code; every process still parsed and checked each
        // module it loads, seconds of a short run. Slang's binary modules
        // are kept beside it (a folder a backend, below), read back while
        // they are up to date with their sources, which Slang checks.
        // A FOLDER A SET OF SOURCES. A binary whose source changed is found
        // stale by Slang and compiled again, but a process that then holds
        // some modules from binaries and others from their sources was seen
        // to fail -- "ambiguous reference" to a type two of them brought, and
        // a crash drawing a mesh -- once shaders had been edited under a
        // folder of binaries. So the folder is named by a digest of every
        // shader file's path and text: a changed file anywhere starts an
        // empty folder, the binaries in one folder were all made from the
        // sources that are there, and another set's folder is removed once it
        // has gone unwritten for three days.
        // ON BY DEFAULT ON METAL ON A MAC, off with ATHENEA_MODULE_CACHE=0, and
        // on anywhere with ATHENEA_MODULE_CACHE=1 (the backend's loop below:
        // CUDA and Vulkan have not been run with them). The night they were first
        // run under the whole suites they failed them -- a module loaded
        // twice, once from its binary and once from its source, wherever the
        // shader tree named it two ways -- and were turned off; with every
        // import naming its module whole (docs/development.md, the
        // shader_imports_whole test) the suites pass with them on, the
        // folder written and then read, and frames are the same to the bit.
        // ShaderLibrary says so if a module is ever loaded twice again.
        if (platform::env("ATHENEA_MODULE_CACHE") != "0") {
            uint64_t digest = 14695981039346656037ULL;
            const auto mix = [&](const char* bytes, size_t count) {
                for (size_t k = 0; k < count; ++k) {
                    digest = (digest ^ static_cast<unsigned char>(bytes[k])) * 1099511628211ULL;
                }
            };
            std::error_code ec;
            for (const std::string& root : device->searchPaths_) {
                std::vector<std::filesystem::path> files;
                for (std::filesystem::recursive_directory_iterator it(root, ec), end; !ec && it != end;
                     it.increment(ec)) {
                    if (it->is_regular_file(ec) && it->path().extension() == ".slang") {
                        files.push_back(it->path());
                    }
                }
                std::sort(files.begin(), files.end());
                for (const std::filesystem::path& file : files) {
                    const std::string relative = std::filesystem::relative(file, root, ec).generic_string();
                    mix(relative.data(), relative.size());
                    std::ifstream in(file, std::ios::binary);
                    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    mix(text.data(), text.size());
                    mix("\0", 1);
                }
            }
            const std::filesystem::path all = directory / "modules";
            const std::string own = std::format("{:016x}", digest);
            std::filesystem::create_directories(all / own, ec);
            for (std::filesystem::directory_iterator it(all, ec), end; !ec && it != end; it.increment(ec)) {
                // Another set's folder goes once nothing has written to it
                // for three days: two builds of the engine on one machine
                // keep theirs side by side meanwhile.
                const std::string name = it->path().filename().string();
                if (name == own) {
                    continue;
                }
                std::error_code when;
                const auto written = std::filesystem::last_write_time(it->path(), when);
                const bool ours = name.size() == 16 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
                if (!ours || when ||
                    std::filesystem::file_time_type::clock::now() - written > std::chrono::hours(72)) {
                    std::error_code gone;
                    std::filesystem::remove_all(it->path(), gone);
                }
            }
            device->moduleCache_ = all / own;
        }
    }
    const std::filesystem::path moduleCacheRoot = device->moduleCache_;

    std::string failures;
    for (Backend backend : order) {
        if (!rhi::getRHI()->isDeviceTypeSupported(toRhi(backend))) {
            failures += std::format(" {} (not built in)", toString(backend));
            continue;
        }
        rhi::DeviceDesc rhiDesc;
        rhiDesc.deviceType = toRhi(backend);
        rhiDesc.enableValidation = validate;
        rhiDesc.debugCallback = &gDebugLog;
        // The binary modules' folder first, so a module is found there
        // before its source; the sources stay on the path, which is what
        // lets Slang tell a stale binary.
        std::string backendModules;
        std::vector<const char*> backendPaths;
        // By default on Metal on a Mac alone, which is where the suites
        // were run with them; ATHENEA_MODULE_CACHE=1 asks for them anywhere.
        bool keepsModules = !moduleCacheRoot.empty() && platform::env("ATHENEA_MODULE_CACHE") == "1";
#if defined(__APPLE__) && !TARGET_OS_IPHONE
        keepsModules = keepsModules || (!moduleCacheRoot.empty() && backend == Backend::Metal);
#endif
        device->moduleCache_.clear();
        if (keepsModules) {
            device->moduleCache_ = moduleCacheRoot / toString(backend);
            std::error_code made;
            std::filesystem::create_directories(device->moduleCache_, made);
            backendModules = device->moduleCache_.string();
            backendPaths.push_back(backendModules.c_str());
        }
        backendPaths.insert(backendPaths.end(), searchPaths.begin(), searchPaths.end());
        rhiDesc.slang.searchPaths = backendPaths.data();
        rhiDesc.slang.searchPathCount = static_cast<uint32_t>(backendPaths.size());
        rhiDesc.slang.optimizationLevel = SLANG_OPTIMIZATION_LEVEL_HIGH;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        rhiDesc.slang.preprocessorMacros = kPlatformMacros;
        rhiDesc.slang.preprocessorMacroCount = static_cast<uint32_t>(std::size(kPlatformMacros));
#endif
        // CUDA compiles through nvrtc at run time, and a kernel that traces
        // includes <optix.h>. Slang looks for an installed OptiX SDK and
        // there is none here, so nvrtc is handed the headers slang-rhi
        // fetched at build time (ATHENEA_OPTIX_INCLUDE_DIR), or whatever
        // ATHENEA_OPTIX_INCLUDE says, or those an installer put in the
        // package's include folder (NVIDIA's licence does not let a package
        // carry them, so a machine fetches them itself). Without them every
        // ray tracing pipeline on CUDA fails with "Failed to locate OptiX
        // headers".
        std::vector<std::string> cudaArgs;
        std::vector<slang::CompilerOptionEntry> cudaEntries;
        if (backend == Backend::CUDA) {
            std::string include = platform::env("ATHENEA_OPTIX_INCLUDE");
            std::error_code ec;
            if (include.empty() && !packageRoot.empty() &&
                std::filesystem::exists(packageRoot / "include" / "optix.h", ec)) {
                include = (packageRoot / "include").string();
            }
#if defined(ATHENEA_OPTIX_INCLUDE_DIR)
            if (include.empty()) {
                include = ATHENEA_OPTIX_INCLUDE_DIR;
            }
#endif
            if (!include.empty()) {
                cudaArgs.push_back("-I" + include);
            }
            // THE REGISTERS A THREAD GETS on CUDA, given to the driver's JIT
            // (slang-rhi-cuda-jit-max-registers.patch reads it): the path
            // tracer's kernel takes all 255 a thread can have when let, which
            // leaves room for 8 warps an SM; at 128 it spills almost nothing
            // more, and a bake gains by it where a frame does not (docs/
            // decisions.md, 30 Nov), so mesh2splat asks for 128 and the rest
            // leave the JIT what it wants. ATHENEA_CUDA_MAX_REGISTERS says.
            // Set before the device exists, which reads it once.
            {
                std::string regs = platform::env("ATHENEA_CUDA_MAX_REGISTERS");
                if (regs.empty()) {
                    regs = kCudaMaxRegisters;
                }
                platform::setEnv("SLANG_RHI_CUDA_MAX_REGISTERS", regs);
            }
            for (const std::string& arg : cudaArgs) {
                slang::CompilerOptionEntry entry{};
                entry.name = slang::CompilerOptionName::DownstreamArgs;
                entry.value.kind = slang::CompilerOptionValueKind::String;
                entry.value.stringValue0 = "nvrtc";
                entry.value.stringValue1 = arg.c_str();
                cudaEntries.push_back(entry);
            }
            rhiDesc.slang.compilerOptionEntries = cudaEntries.data();
            rhiDesc.slang.compilerOptionEntryCount = static_cast<uint32_t>(cudaEntries.size());
            rhiDesc.slang.slangGlobalSession = cudaGlobalSession();
        }
        // ATHENEA_METAL_LOCALS=zero|pattern: a developer's discriminator, off
        // unless asked for. Apple's compiler is then told to initialise every
        // local of every kernel (-ftrivial-auto-var-init), with zeroes or
        // with a pattern. A kernel whose pictures change between two loads,
        // or with an edit that should change nothing, and that is right and
        // the same twice under `zero` reads a local nobody wrote: the value
        // is undefined, and the optimiser is free to make something else of
        // every arrangement of the text. It is not a mend to ship -- it cost
        // the materials stage 8 % a view and a cold compile of the flat
        // Sponza with glass five minutes where 50 s -- and Vulkan and CUDA
        // have no such net, so the kernel has to be right without it. The
        // cache knows nothing of it either: point ATHENEA_SHADER_CACHE at an
        // empty directory with it.
        std::string metalLocals;
        slang::CompilerOptionEntry metalEntry{};
        if (backend == Backend::Metal) {
            const std::string locals = platform::env("ATHENEA_METAL_LOCALS");
            if (locals == "zero" || locals == "pattern") {
                metalLocals = "-ftrivial-auto-var-init=" + locals;
                metalEntry.name = slang::CompilerOptionName::DownstreamArgs;
                metalEntry.value.kind = slang::CompilerOptionValueKind::String;
                metalEntry.value.stringValue0 = "metal";
                metalEntry.value.stringValue1 = metalLocals.c_str();
                rhiDesc.slang.compilerOptionEntries = &metalEntry;
                rhiDesc.slang.compilerOptionEntryCount = 1;
                log::warn("Metal: every kernel's locals initialised ({}): a discriminator, not a way to run", locals);
            } else if (!locals.empty()) {
                log::warn("ATHENEA_METAL_LOCALS is 'zero' or 'pattern', not '{}': ignored", locals);
            }
        }
        // One list of options for the session: the backend's own above, and
        // the switch that lets a module load from its binary.
        std::vector<slang::CompilerOptionEntry> sessionEntries(
            rhiDesc.slang.compilerOptionEntries,
            rhiDesc.slang.compilerOptionEntries + rhiDesc.slang.compilerOptionEntryCount);
        if (keepsModules) {
            slang::CompilerOptionEntry binary{};
            binary.name = slang::CompilerOptionName::UseUpToDateBinaryModule;
            binary.value.kind = slang::CompilerOptionValueKind::Int;
            binary.value.intValue0 = 1;
            sessionEntries.push_back(binary);
        }
        rhiDesc.slang.compilerOptionEntries = sessionEntries.data();
        rhiDesc.slang.compilerOptionEntryCount = static_cast<uint32_t>(sessionEntries.size());
        rhiDesc.persistentShaderCache = device->shaderCache_.get();
        rhi::WGPUDeviceExtendedDesc webLimits;
        if (backend == Backend::WebGPU) {
            if (auto limits = webLimitsFromEnv()) {
                webLimits.maxStorageBuffersPerShaderStage = limits->storageBuffers;
                webLimits.maxComputeWorkgroupStorageSize = limits->workgroupBytes;
                webLimits.maxStorageBufferBindingSize = limits->bindingBytes;
                webLimits.maxBufferSize = limits->bufferBytes;
                rhiDesc.next = &webLimits;
                log::info("WebGPU held to a browser's limits ({}): {} storage buffers a stage, {} bytes of "
                          "workgroup memory, {} MiB a storage binding, {} MiB a buffer",
                          limits->name, limits->storageBuffers, limits->workgroupBytes, limits->bindingBytes >> 20,
                          limits->bufferBytes >> 20);
            }
        }

        rhi::ComPtr<rhi::IDevice> made;
        gDebugLog.lastError.clear();
        if (SLANG_FAILED(rhi::getRHI()->createDevice(rhiDesc, made.writeRef())) ||
            made == nullptr) {
            failures += gDebugLog.lastError.empty()
                            ? std::format(" {} (no device)", toString(backend))
                            : std::format(" {} ({})", toString(backend), gDebugLog.lastError);
            continue;
        }
        device->backend_ = backend;
        device->device_ = made;
        break;
    }
    if (device->device_ == nullptr) {
        return Error::make(ErrorCode::DeviceFailure, "no GPU device could be opened:{}",
                           failures);
    }

    rhi::IDevice* rhiDevice = device->device_.get();
    if (SLANG_FAILED(rhiDevice->getQueue(rhi::QueueType::Graphics,
                                         device->queue_.writeRef()))) {
        return Error(ErrorCode::DeviceFailure, "the device has no queue");
    }
    if (SLANG_FAILED(rhiDevice->getSlangSession(device->session_.writeRef()))) {
        return Error(ErrorCode::ShaderFailure, "the device has no Slang session");
    }

    const rhi::DeviceInfo& info = rhiDevice->getInfo();
    Caps& caps = device->caps_;
    caps.apiName = info.apiName != nullptr ? info.apiName : "";
    caps.adapterName = info.adapterName != nullptr ? info.adapterName : "";
    caps.optixVersion = info.optixVersion;
    caps.rasterization = rhiDevice->hasFeature(rhi::Feature::Rasterization);
    caps.rayTracing = rhiDevice->hasFeature(rhi::Feature::RayTracing);
    caps.rayQuery = rhiDevice->hasFeature(rhi::Feature::RayQuery);
    caps.accelerationStructure = rhiDevice->hasFeature(rhi::Feature::AccelerationStructure);
    caps.timestampQuery = rhiDevice->hasFeature(rhi::Feature::TimestampQuery);
    caps.half = rhiDevice->hasFeature(rhi::Feature::Half);
    // Apple silicon is unified; every discrete CUDA card is not. A Vulkan
    // integrated GPU would be, but nothing here depends on it being told.
    caps.unifiedMemory = device->backend_ == Backend::Metal;
    caps.drawIdsIncludeStart = device->backend_ == Backend::Metal;   // tests/gpu/test_textures.cpp measures it
    caps.convertingStores = device->backend_ != Backend::CUDA;       // and this
    caps.samplersInViews = device->backend_ == Backend::CUDA;         // and this (test_environment)

    log::info("GPU: {} on {}", caps.apiName, caps.adapterName);

    // The memory budget: what Metal recommends, unless the environment says
    // otherwise -- which is how a run is held below what other jobs on the
    // same GPU leave it, and how a test runs out on purpose.
    uint64_t budget = 0;
    std::string budgetFrom = "none: the backend does not say";
    if (device->backend_ == Backend::Metal) {
        budget = platform::metalRecommendedWorkingSet(device->native().device.value != 0
                                                          ? reinterpret_cast<void*>(device->native().device.value)
                                                          : nullptr);
        budgetFrom = "Metal's recommended working set";
    }
    // Vulkan's device-local heaps as the driver budgets them for this
    // process. Without it nothing here knew the device had a size: a
    // streamed asset was read whole and splat shadows were always built, and
    // a scene past the card's memory failed where CUDA, which pages to the
    // host on Windows, went on (QA17: the 3070's 8 GiB).
    if (device->backend_ == Backend::Vulkan) {
        const NativeHandles handles = device->native();
        uint64_t usage = 0;
        if (platform::vulkanDeviceLocalMemory(reinterpret_cast<void*>(handles.instance.value),
                                              reinterpret_cast<void*>(handles.physical.value), budget, usage)) {
            budgetFrom = "VK_EXT_memory_budget";
        } else {
            budget = 0;
        }
    }
    if (const std::string fromEnv = platform::env("ATHENEA_GPU_BUDGET"); !fromEnv.empty()) {
        char* end = nullptr;
        const unsigned long long mib = std::strtoull(fromEnv.c_str(), &end, 10);
        if (end != nullptr && *end == '\0' && mib > 0) {
            budget = uint64_t{mib} << 20;
            budgetFrom = "ATHENEA_GPU_BUDGET";
        } else {
            log::warn("ATHENEA_GPU_BUDGET: '{}' is not a size in MiB", fromEnv);
        }
    }
    device->memoryBudget_.store(budget);
    const uint64_t headroom = device->systemHeadroom();
    const std::string system = headroom == ~uint64_t{0}
                                   ? std::string()
                                   : std::format("; the system has {} MiB free past its reserve", headroom >> 20);
    if (budget != 0) {
        log::info("GPU memory budget: {} MiB ({}){}", budget >> 20, budgetFrom, system);
    } else {
        log::info("GPU memory budget: {}{}", budgetFrom, system);
    }
    return device;
}

void Device::releaseFreed() {
    waitIdle();
    if (queue_ != nullptr) {
        beforeSubmit();
        if (auto submitted = queueResult(queue_->submit(rhi::SubmitDesc{}), "the work submitted"); !submitted) {
            const std::lock_guard<std::mutex> held(queueErrorGuard_);
            if (!queueError_.has_value()) {
                queueError_ = std::move(submitted).error();
            }
        }
    }
    waitIdle();
}

uint64_t Device::memoryInUse() const {
    if (backend_ == Backend::Vulkan) {
        const NativeHandles handles = native();
        uint64_t budget = 0;
        uint64_t usage = 0;
        return platform::vulkanDeviceLocalMemory(reinterpret_cast<void*>(handles.instance.value),
                                                 reinterpret_cast<void*>(handles.physical.value), budget, usage)
                   ? usage
                   : 0;
    }
    if (backend_ != Backend::Metal) {
        return 0;
    }
    const NativeHandles handles = native();
    return handles.device.value != 0 ? platform::metalAllocatedSize(reinterpret_cast<void*>(handles.device.value)) : 0;
}

namespace {

/// What a unified-memory device leaves the rest of the machine: the window
/// server, the other processes. A machine that swapped its GPU's working set
/// stopped drawing its windows, and the watchdog restarted it.
constexpr uint64_t kSystemReserve = uint64_t{1536} << 20;

}   // namespace

uint64_t Device::systemHeadroom() const {
    if (!caps_.unifiedMemory) {
        return ~uint64_t{0};
    }
    const uint64_t physical = platform::availablePhysicalMemory();
    if (physical == 0) {
        return ~uint64_t{0};
    }
    return physical > kSystemReserve ? physical - kSystemReserve : 0;
}

uint64_t Device::memoryAvailable() const {
    const uint64_t budget = memoryBudget();
    uint64_t available = ~uint64_t{0};
    if (budget != 0) {
        const uint64_t used = memoryInUse();
        available = used < budget ? budget - used : 0;
    }
    return std::min(available, systemHeadroom());
}

Result<void> Device::admit(uint64_t bytes, std::string_view what) const {
    const uint64_t budget = memoryBudget();
    if (budget != 0) {
        const uint64_t used = memoryInUse();
        if (bytes > budget || used > budget - bytes) {
            return Error::make(ErrorCode::OutOfMemory,
                               "{} ({} MiB) does not fit in the GPU's memory budget: {} of {} MiB in use",
                               what, (bytes + (1u << 20) - 1) >> 20, used >> 20, budget >> 20);
        }
    }
    // Unified memory is the machine's: past what it has free the system
    // swaps, and a machine swapping the GPU's memory stops drawing windows.
    if (const uint64_t headroom = systemHeadroom(); bytes > headroom) {
        return Error::make(ErrorCode::OutOfMemory,
                           "{} ({} MiB) does not fit in the memory the system has free: {} MiB, less {} MiB kept "
                           "for the rest of the machine",
                           what, (bytes + (1u << 20) - 1) >> 20, (headroom + kSystemReserve) >> 20,
                           kSystemReserve >> 20);
    }
    return ok();
}

Result<void> Device::queueResult(SlangResult result, std::string_view what) {
    if (SLANG_SUCCEEDED(result)) {
        return ok();
    }
    if (result == SLANG_E_OUT_OF_MEMORY) {
        return Error::make(ErrorCode::OutOfMemory, "the GPU ran out of memory running {}", what);
    }
    return Error::make(ErrorCode::DeviceFailure, "the GPU failed running {}", what);
}

Result<void> Device::takeQueueError() {
    const std::lock_guard<std::mutex> held(queueErrorGuard_);
    if (!queueError_.has_value()) {
        return ok();
    }
    Error error = std::move(*queueError_);
    queueError_.reset();
    return error;
}

uint64_t Device::recordingErrors() noexcept {
    return tRhiErrors;
}

void Device::failRecording(std::string_view what) {
    const std::lock_guard<std::mutex> held(queueErrorGuard_);
    if (!queueError_.has_value()) {
        queueError_ = Error::make(ErrorCode::DeviceFailure, "the GPU could not record {} ({})", what,
                                  gDebugLog.lastError);
    }
}

Device::~Device() {
    if (queue_ != nullptr) {
        queue_->waitOnHost();
    }
}

NativeHandles Device::native() const {
    NativeHandles handles;
    rhi::DeviceNativeHandles deviceHandles;
    if (SLANG_SUCCEEDED(device_->getNativeDeviceHandles(&deviceHandles))) {
        // Metal: [0] is the MTLDevice. CUDA: [0] device, [1] context.
        // Vulkan: [0] instance, [1] physical device, [2] device.
        switch (backend_) {
        case Backend::CUDA:
            for (const rhi::NativeHandle& handle : deviceHandles.handles) {
                if (handle.type == rhi::NativeHandleType::CUcontext) {
                    handles.device = handle;
                }
            }
            break;
        case Backend::Vulkan:
            handles.instance = deviceHandles.handles[0];
            handles.physical = deviceHandles.handles[1];
            handles.device = deviceHandles.handles[2];
            break;
        default: handles.device = deviceHandles.handles[0]; break;
        }
    }
    rhi::NativeHandle queueHandle;
    if (SLANG_SUCCEEDED(queue_->getNativeHandle(&queueHandle))) {
        handles.queue = queueHandle;
    }
    return handles;
}

ShaderCacheStats Device::shaderCacheStats() const {
    return shaderCache_ != nullptr ? static_cast<const DiskShaderCache*>(shaderCache_.get())->stats()
                                   : ShaderCacheStats{};
}

void Device::noteSync(std::string_view what, const std::source_location& where) {
    syncs_.fetch_add(1);
    if (traceSyncs_) {
        log::info("sync {}: {}:{}", what, std::filesystem::path(where.file_name()).filename().string(), where.line());
    }
}

void Device::waitIdle(std::source_location where) {
    noteSync("wait", where);
    if (queue_ != nullptr) {
        if (auto waited = queueResult(queue_->waitOnHost(), "the work submitted"); !waited) {
            const std::lock_guard<std::mutex> held(queueErrorGuard_);
            if (!queueError_.has_value()) {
                queueError_ = std::move(waited).error();
            }
        }
    }
}

}   // namespace athenea::gpu
