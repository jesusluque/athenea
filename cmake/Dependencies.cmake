# Copyright (c) 2026 jesus luque.
# Third-party dependencies, fetched at configure time and pinned.
#
# Two are not fetched, on purpose:
#   - Slang itself: one version for the whole process, the one gpe's slangc
#     compiles blobs with (~/tools/slang, 2026.14.1) -- slang-rhi links that
#     same install. Two Slang runtimes in one process is not a thing to debug.
#   - OpenUSD: tens of minutes to build and its own oneTBB, so it is built once
#     per machine by scripts/build-usd.sh and found here (cmake/Usd.cmake).

include(FetchContent)
include(CMakeDependentOption)
set(FETCHCONTENT_QUIET ON)

# --- Slang --------------------------------------------------------------------

set(SLANG_ROOT "$ENV{SLANG_ROOT}" CACHE PATH "Slang release install (bin/, lib/, include/)")
if(NOT SLANG_ROOT)
    if(ATHENEA_IOS)
        # Slang is not a tool here but a library the app carries: the phone
        # compiles the shaders it opens. Built static, for one signed binary,
        # by IOLucabRTrender/scripts/build-slang-ios.sh.
        set(SLANG_ROOT "$ENV{HOME}/tools/ios/slang-2026.14.1" CACHE PATH "" FORCE)
    else()
        set(SLANG_ROOT "$ENV{HOME}/tools/slang" CACHE PATH "" FORCE)
    endif()
endif()
if(NOT EXISTS "${SLANG_ROOT}/include/slang.h")
    message(FATAL_ERROR
        "Slang not found at ${SLANG_ROOT}. Unpack the 2026.14.1 release from "
        "github.com/shader-slang/slang there, or set SLANG_ROOT.")
endif()
# gpe searches for slangc itself; pointing its search at the same install keeps
# build-time blobs and run-time compilation on one compiler.
set(ENV{SLANG_ROOT} "${SLANG_ROOT}")
if(ATHENEA_IOS)
    list(APPEND CMAKE_FIND_ROOT_PATH "${SLANG_ROOT}")
endif()
if(NOT ATHENEA_IOS)
    # gpe, which compiles blobs at build time. The iOS build has no gpe and no
    # blobs: every shader it runs is compiled on the device.
    find_program(GPE_SLANGC slangc HINTS "${SLANG_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
endif()

# --- OpenUSD ------------------------------------------------------------------
#
# Declared here, beside Slang, so a build outside the presets can be told
# where it is; found in cmake/Usd.cmake once the submodules are in.
set(ATHENEA_USD_ROOT "$ENV{HOME}/tools/usd-26.08-mx"
    CACHE PATH "OpenUSD built with MaterialX's Slang generator (scripts/build-usd.sh)")
if(NOT ATHENEA_BLENDER_LIB AND NOT EXISTS "${ATHENEA_USD_ROOT}/pxrConfig.cmake")
    message(FATAL_ERROR
        "OpenUSD not found at ${ATHENEA_USD_ROOT} (no pxrConfig.cmake). Build it with "
        "scripts/build-usd.sh, or set ATHENEA_USD_ROOT.")
endif()

# --- slang-rhi -----------------------------------------------------------------
#
# Pinned to a commit rather than a tag: slang-rhi does not cut releases, and
# its API moves. e17f6d7 is 2026-09-03 ("Add opacity micromap support").

set(SLANG_RHI_FETCH_SLANG OFF CACHE BOOL "" FORCE)
set(SLANG_RHI_SLANG_INCLUDE_DIR "${SLANG_ROOT}/include" CACHE STRING "" FORCE)
set(SLANG_RHI_SLANG_BINARY_DIR "${SLANG_ROOT}" CACHE STRING "" FORCE)
set(SLANG_RHI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SLANG_RHI_BUILD_TESTS_WITH_GLFW OFF CACHE BOOL "" FORCE)
set(SLANG_RHI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SLANG_RHI_INSTALL OFF CACHE BOOL "" FORCE)
# No CPU backend: nothing in this engine may run its numbers on the CPU, and a
# backend that exists gets used as a fallback by someone.
set(SLANG_RHI_ENABLE_CPU OFF CACHE BOOL "" FORCE)
# WebGPU only when asked (ATHENEA_WEBGPU, the *-webgpu presets): the backend the
# browser build will have, run natively on Dawn to find what the web's limits
# and WGSL refuse before there is a browser in the loop. Dawn comes prebuilt
# from scripts/build-dawn.sh, and slang-rhi's FetchPackage(dawn) is pointed at
# it, so the configure step downloads nothing.
option(ATHENEA_WEBGPU "The WebGPU backend (Dawn), beside the platform's own" OFF)
set(ATHENEA_DAWN_ROOT "$ENV{HOME}/tools/dawn-138.0.7204.168" CACHE PATH
    "Dawn as scripts/build-dawn.sh installs it (include/dawn/webgpu.h, lib/)")
if(ATHENEA_WEBGPU)
    if(NOT EXISTS "${ATHENEA_DAWN_ROOT}/include/dawn/webgpu.h")
        message(FATAL_ERROR "ATHENEA_WEBGPU: no Dawn at ${ATHENEA_DAWN_ROOT}. Run scripts/build-dawn.sh, "
                            "or set ATHENEA_DAWN_ROOT.")
    endif()
    set(SLANG_RHI_ENABLE_WGPU ON CACHE BOOL "" FORCE)
    set(FETCHCONTENT_SOURCE_DIR_DAWN "${ATHENEA_DAWN_ROOT}" CACHE PATH "" FORCE)
else()
    set(SLANG_RHI_ENABLE_WGPU OFF CACHE BOOL "" FORCE)
endif()
set(SLANG_RHI_ENABLE_D3D11 OFF CACHE BOOL "" FORCE)
if(APPLE AND NOT GPE_BACKEND_WANTED STREQUAL "Vulkan")
    # Metal only. Vulkan on macOS is MoltenVK over Metal, which is the device
    # we already have minus a translation layer -- wanted only to test gpe's
    # Vulkan backend on a Mac (-DGPE_BACKEND_WANTED=Vulkan).
    set(SLANG_RHI_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
endif()
if(ATHENEA_IOS)
    # CUDA's headers are fetched by slang-rhi whenever its CUDA backend is on,
    # and a phone has no such device to fetch them for.
    set(SLANG_RHI_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
    set(SLANG_RHI_ENABLE_OPTIX OFF CACHE BOOL "" FORCE)
    set(SLANG_RHI_ENABLE_D3D12 OFF CACHE BOOL "" FORCE)
endif()

# Patched: see cmake/patches/. Each patch is a bug found here, small, and
# worth sending upstream; the list should shrink when the pin moves.
#   - slang-rhi-metal-render-target-array-length.patch: every Metal render
#     pass with more than one colour target was invalid.
#   - slang-rhi-metal-texture-view-format.patch: a view of a whole texture in
#     another format (sRGB over linear) came back as the texture itself, in
#     the texture's format.
#   - slang-rhi-cuda-driver-symbols.patch: slang-rhi loads the CUDA driver by
#     dlopen and holds its entry points in variables carrying the driver's own
#     names. At global scope those are the definitions the rest of the program
#     binds to, so gpe and OIDN called through slang-rhi's pointers instead of
#     libcuda and crashed on a null one. A namespace keeps them to slang-rhi.
#   - slang-rhi-metal-acceleration-structures.patch: once any
#     acceleration structure had been freed, the next build threw inside
#     Metal (a nil in the device's structure array) and aborted the process;
#     and an indexed triangle build took max(vertices, indices) / 3 triangles,
#     reading past its index window.
#   - slang-rhi-vulkan-triangle-count.patch: the same triangle count in the
#     Vulkan backend (upstream PR #910, with the Metal one).
#   - slang-rhi-metal-command-buffer-errors.patch: a command buffer that
#     failed on the device (out of memory, under another job's load) hit an
#     assertion in its completion handler and aborted the process. The error
#     is now kept on the queue and returned by the next submit() or
#     waitOnHost() -- SLANG_E_OUT_OF_MEMORY for MTLCommandBufferErrorOutOfMemory
#     -- and waitOnHost no longer waits on a tracking event a failed buffer
#     never signals. A buffer or acceleration structure Metal will not make
#     is SLANG_E_OUT_OF_MEMORY rather than SLANG_FAIL.
#   - slang-rhi-cuda-async-copy.patch: a buffer copy on CUDA -- every upload
#     goes through one, from the staging heap -- was a synchronous cuMemcpy
#     on the queue's stream, which blocked the host until the device had run
#     everything submitted before it: a frame waited at each instance upload.
#     It is cuMemcpyAsync on the same stream.
#   - slang-rhi-cuda-fence-on-the-stream.patch: a CUDA fence was the host's
#     own value, set when a submit returned, so it said a copy had finished
#     that the stream had not started: an AsyncReadback read a frame's totals
#     before the device wrote them. A submit now records an event on its
#     stream after its commands, and the fence takes the value when the event
#     has completed (getCurrentValue asks, never waits); a submit that waits
#     for a value another stream signals makes its stream wait for the event.
#   - slang-rhi-wgpu-limits.patch: a WebGPU device asked for every limit
#     its adapter has and nothing could hold it lower. A WGPUDeviceExtendedDesc
#     in DeviceDesc's chain now lowers four of them (storage buffers per stage,
#     workgroup memory, storage binding size, buffer size), which is how a
#     native run is held to a browser's (ATHENEA_WEBGPU_WEB_LIMITS).
#   - slang-rhi-ios.patch (iOS only): two things the backend assumes a Mac
#     for. Slang is linked statically, as everything in an app bundle is, and
#     the imported target had no iOS branch to say so. And the Metal target
#     was a metallib, which Xcode's `metal` compiler makes -- a downstream
#     tool no phone carries; on iOS the target is Metal source and Metal
#     compiles it itself.
#   - slang-rhi-d3d12-nested-cbv.patch: a constant buffer nested in the
#     implicit one that holds a module's loose global uniforms got the CBV
#     register of the element rather than its own, so D3D12's root signature
#     left out b1 and up and every kernel with loose uniforms and constant
#     buffers failed to make a pipeline.
#   - slang-rhi-cuda-jit-max-registers.patch: a CUDA module is loaded with
#     CU_JIT_MAX_REGISTERS when SLANG_RHI_CUDA_MAX_REGISTERS says how many
#     (athenea's Device sets it): the path tracer's kernel took 255 a thread
#     and ran 8 warps an SM. Not a bug; a knob slang-rhi does not have.
#   - slang-rhi-cuda-track-bound-buffers.patch: a CUDA command buffer held
#     every resource its shader objects bind except device-local buffers,
#     which it left to the stream's order. That order covers only what is on
#     the stream, and a command buffer gets there at submit: a buffer released
#     while a batch that binds it was still being recorded was freed as soon as
#     the stream was found idle, and its memory given to the next buffer made.
#     The first mesh a process built read its points from a buffer already
#     cleared for another. It holds them now, as every other backend does.
#   - slang-rhi-cuda-heap-frees-its-pages.patch: a CUDA heap freed the
#     memory of the pages it had cached and deleted the pages it still listed
#     without freeing theirs, and a page leaves the list only when an
#     allocation runs out of memory. The primary context outlives a device
#     while another device of the process holds it, so every device a process
#     opened and closed left its pages behind, 256 MiB of the card and 256 MiB
#     of pinned host memory at the least: a test that opens 36 renderers one
#     after another ran the laptop's 8 GB card and its host out of memory.
#   - slang-rhi-cuda-constant-pool-failed-page.patch: the CUDA constant
#     buffer pool put a page in its list before allocating it, and left it
#     there when the allocation failed. The next allocation took the empty
#     page for the current one and returned a null pointer with SLANG_OK, and
#     the shader object's data was copied to address zero: the segmentation
#     fault that followed CUDA_ERROR_OUT_OF_MEMORY. A page joins the list
#     once it has its memory.
set(ATHENEA_RHI_PATCHES
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-metal-render-target-array-length.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-metal-acceleration-structures.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-vulkan-triangle-count.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-track-bound-buffers.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-metal-texture-view-format.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-driver-symbols.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-metal-command-buffer-errors.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-async-copy.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-fence-on-the-stream.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-d3d12-nested-cbv.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-jit-max-registers.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-heap-frees-its-pages.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-cuda-constant-pool-failed-page.patch"
    "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-wgpu-limits.patch")
if(ATHENEA_IOS)
    list(APPEND ATHENEA_RHI_PATCHES "${CMAKE_CURRENT_LIST_DIR}/patches/slang-rhi-ios.patch")
endif()
string(JOIN "$<SEMICOLON>" ATHENEA_RHI_PATCHES ${ATHENEA_RHI_PATCHES})

if(NOT TARGET slang-rhi)
FetchContent_Declare(slang_rhi
    GIT_REPOSITORY https://github.com/shader-slang/slang-rhi.git
    GIT_TAG        e17f6d75f858f9b7cb91bc102a7b8c6fda0435dc
    GIT_SHALLOW    FALSE
    GIT_SUBMODULES ""
    PATCH_COMMAND  ${CMAKE_COMMAND}
                   "-DPATCHES=${ATHENEA_RHI_PATCHES}"
                   -P "${CMAKE_CURRENT_LIST_DIR}/patches/apply.cmake"
    UPDATE_DISCONNECTED TRUE
    SYSTEM)
FetchContent_MakeAvailable(slang_rhi)
endif()

# Slang's compiler is built with a static C runtime on Windows, so it reads
# its own copy of the environment, taken when the DLL is loaded. A package
# that carries CUDA's headers points CUDA_PATH at itself before the device
# opens (gpu/Device.cpp), and Slang finds NVRTC's headers through CUDA_PATH:
# loaded with the program, it would never see that. Delay-loaded, it is loaded
# by the first call into it, which comes after.
if(WIN32 AND TARGET slang)
    set_property(TARGET slang APPEND PROPERTY INTERFACE_LINK_OPTIONS "/DELAYLOAD:slang-compiler.dll")
    set_property(TARGET slang APPEND PROPERTY INTERFACE_LINK_LIBRARIES delayimp)
endif()

# slang-rhi opens libdawn by name from the directory of the binary that links
# it (src/wgpu/wgpu-api.cpp), and every binary here lands in bin/.
if(ATHENEA_WEBGPU AND TARGET slang-rhi)
    if(APPLE)
        set(ATHENEA_DAWN_LIBRARY "${ATHENEA_DAWN_ROOT}/lib/libdawn.dylib")
    elseif(WIN32)
        set(ATHENEA_DAWN_LIBRARY "${ATHENEA_DAWN_ROOT}/bin/dawn.dll")
    else()
        set(ATHENEA_DAWN_LIBRARY "${ATHENEA_DAWN_ROOT}/lib64/libdawn.so")
    endif()
    if(CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        file(COPY "${ATHENEA_DAWN_LIBRARY}" DESTINATION "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    else()
        message(WARNING "ATHENEA_WEBGPU: copy ${ATHENEA_DAWN_LIBRARY} beside the binaries that link slang-rhi")
    endif()
    message(STATUS "gpu: WebGPU through Dawn at ${ATHENEA_DAWN_ROOT}")
endif()

if(ATHENEA_IOS AND TARGET slang-rhi)
    # Xcode compiles every iOS target with -Wshorten-64-to-32, and slang-rhi
    # compiles its own sources with -Werror: `size()` into a uint32_t count is
    # how its headers are written, and it is not this build's warning to fix.
    target_compile_options(slang-rhi PRIVATE -Wno-shorten-64-to-32)
endif()

# Where slang-rhi put the OptiX headers it fetches itself. Slang's CUDA path
# compiles through nvrtc at run time and includes <optix.h> for any kernel that
# traces, and it looks for an installed SDK -- which there is none of here, so
# the build tells the engine where the fetched headers are and the device hands
# nvrtc the include path (modules/gpu/src/Device.cpp).
# slang-rhi fetches them into its own scope, so the directory is what says
# where they landed rather than a variable of ours.
foreach(version 9_0 8_1 8_0)
    set(candidate "${CMAKE_BINARY_DIR}/_deps/optix_${version}-src/include")
    if(EXISTS "${candidate}/optix.h")
        set(ATHENEA_OPTIX_INCLUDE_DIR "${candidate}" CACHE PATH "OptiX headers for nvrtc" FORCE)
        break()
    endif()
endforeach()
if(ATHENEA_OPTIX_INCLUDE_DIR)
    message(STATUS "gpu: OptiX headers for nvrtc at ${ATHENEA_OPTIX_INCLUDE_DIR}")
endif()

# --- small libraries ------------------------------------------------------------

if(ATHENEA_BUILD_APPS)
    FetchContent_Declare(cli11
        GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
        GIT_TAG        v2.5.0
        GIT_SHALLOW    TRUE
        SYSTEM)
    set(CLI11_PRECOMPILED OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cli11)
endif()

# A parent that found nlohmann_json already has the imported target; one copy.
if(NOT TARGET nlohmann_json::nlohmann_json)
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        SYSTEM)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# zstd (SPZ, third_party/spz) and libwebp (SOG, modules/io): the system's
# where it has them, Homebrew's on a Mac and the distribution's on Linux.
# Where it has neither -- Windows, where the 0.5.0 package was built without
# them and refused every .spz and .sog -- they are fetched and built here as
# static libraries, so a package carries nothing more. The lookups below are
# the ones third_party/spz and modules/io make; their cached results are what
# those read.
option(ATHENEA_FETCH_CODECS "build zstd and libwebp from source when the system has none" ON)
# What the system has is looked for in variables of its own: the fetched
# library's target name used to be written into the one find_library caches,
# and the next configure took that name for a found library, skipped the
# fetch, and linked against a file nobody built (LNK1104 on Windows).
find_path(ATHENEA_ZSTD_SYSTEM_INCLUDE zstd.h HINTS /opt/homebrew/opt/zstd/include /usr/local/opt/zstd/include)
find_library(ATHENEA_ZSTD_SYSTEM_LIB zstd HINTS /opt/homebrew/opt/zstd/lib /usr/local/opt/zstd/lib)
unset(ATHENEA_ZSTD_INCLUDE CACHE)
unset(ATHENEA_ZSTD_LIB CACHE)
if(ATHENEA_ZSTD_SYSTEM_INCLUDE AND ATHENEA_ZSTD_SYSTEM_LIB)
    set(ATHENEA_ZSTD_INCLUDE "${ATHENEA_ZSTD_SYSTEM_INCLUDE}")
    set(ATHENEA_ZSTD_LIB "${ATHENEA_ZSTD_SYSTEM_LIB}")
elseif(ATHENEA_FETCH_CODECS)
    FetchContent_Declare(zstd
        URL https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz
        SOURCE_SUBDIR build/cmake
        SYSTEM)
    set(ZSTD_BUILD_PROGRAMS OFF CACHE INTERNAL "")
    set(ZSTD_BUILD_TESTS OFF CACHE INTERNAL "")
    set(ZSTD_BUILD_SHARED OFF CACHE INTERNAL "")
    set(ZSTD_BUILD_STATIC ON CACHE INTERNAL "")
    set(ZSTD_LEGACY_SUPPORT OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(zstd)
    set_target_properties(libzstd_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set(ATHENEA_ZSTD_INCLUDE "${zstd_SOURCE_DIR}/lib")
    set(ATHENEA_ZSTD_LIB libzstd_static)
    message(STATUS "zstd: built from source (1.5.7)")
endif()
find_path(ATHENEA_WEBP_SYSTEM_INCLUDE webp/decode.h HINTS /opt/homebrew/opt/webp/include /usr/local/opt/webp/include)
find_library(ATHENEA_WEBP_SYSTEM_LIB webp HINTS /opt/homebrew/opt/webp/lib /usr/local/opt/webp/lib)
unset(ATHENEA_WEBP_INCLUDE CACHE)
unset(ATHENEA_WEBP_LIB CACHE)
if(ATHENEA_WEBP_SYSTEM_INCLUDE AND ATHENEA_WEBP_SYSTEM_LIB)
    set(ATHENEA_WEBP_INCLUDE "${ATHENEA_WEBP_SYSTEM_INCLUDE}")
    set(ATHENEA_WEBP_LIB "${ATHENEA_WEBP_SYSTEM_LIB}")
elseif(ATHENEA_FETCH_CODECS)
    FetchContent_Declare(libwebp
        URL https://github.com/webmproject/libwebp/archive/refs/tags/v1.5.0.tar.gz
        SYSTEM)
    foreach(tool ANIM_UTILS CWEBP DWEBP GIF2WEBP IMG2WEBP VWEBP WEBPINFO WEBPMUX EXTRAS LIBWEBPMUX)
        set(WEBP_BUILD_${tool} OFF CACHE INTERNAL "")
    endforeach()
    FetchContent_MakeAvailable(libwebp)
    foreach(target webp sharpyuv webpdecoder)
        if(TARGET ${target})
            set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        endif()
    endforeach()
    set(ATHENEA_WEBP_INCLUDE "${libwebp_SOURCE_DIR}/src")
    set(ATHENEA_WEBP_LIB webp)
    message(STATUS "libwebp: built from source (1.5.0)")
endif()

# QuickJS runs the logic a flexo digital twin carries in its USD (modules/twin).
# Only its library: the interpreter's own programs and tests are left unbuilt.
FetchContent_Declare(quickjs
    GIT_REPOSITORY https://github.com/quickjs-ng/quickjs.git
    GIT_TAG        v0.18.0
    GIT_SHALLOW    TRUE
    EXCLUDE_FROM_ALL
    SYSTEM)
set(QJS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(quickjs)

# tinyexr writes the renders. Its own miniz, compiled here, so EXR's zip
# compression needs nothing from the system.
FetchContent_Declare(tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG        v1.0.12
    GIT_SHALLOW    TRUE
    SYSTEM)
FetchContent_GetProperties(tinyexr)
if(NOT tinyexr_POPULATED)
    FetchContent_Populate(tinyexr)
endif()
add_library(athenea_tinyexr STATIC
    ${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c)
target_include_directories(athenea_tinyexr SYSTEM PUBLIC
    ${tinyexr_SOURCE_DIR} ${tinyexr_SOURCE_DIR}/deps/miniz)
set_target_properties(athenea_tinyexr PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- GLFW and Dear ImGui: athenea view ---------------------------------------------
#
# The viewer's window and its panels. GLFW with no client API: slang-rhi makes
# the surface. Dear ImGui tessellates its panels on the CPU -- chrome, not
# scene data -- and draws through the engine's own slang-rhi backend
# (modules/view/src/ImGuiRenderer.cpp); only its GLFW input backend is used.

# GLFW opens a desktop window; on the phone the window is the app's own, and
# the panels are its native controls.
cmake_dependent_option(ATHENEA_BUILD_VIEW "athenea view: a window onto a stage (GLFW, Dear ImGui)" ON
                       "NOT ATHENEA_IOS" OFF)
if(ATHENEA_BUILD_VIEW)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG        3.4
        GIT_SHALLOW    TRUE
        SYSTEM)
    FetchContent_MakeAvailable(glfw)

    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.92.9
        GIT_SHALLOW    TRUE
        SYSTEM)
    FetchContent_GetProperties(imgui)
    if(NOT imgui_POPULATED)
        FetchContent_Populate(imgui)
    endif()
    add_library(athenea_imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp)
    target_include_directories(athenea_imgui SYSTEM PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
    # 32-bit indices: the renderer pulls vertices through them from a buffer.
    target_compile_definitions(athenea_imgui PUBLIC "ImDrawIdx=unsigned int" IMGUI_DISABLE_OBSOLETE_FUNCTIONS)
    target_link_libraries(athenea_imgui PUBLIC glfw)
    set_target_properties(athenea_imgui PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(BUILD_TESTING AND NOT TARGET Catch2::Catch2WithMain)
    FetchContent_Declare(catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.8.1
        GIT_SHALLOW    TRUE
        SYSTEM)
    FetchContent_MakeAvailable(catch2)
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
endif()
