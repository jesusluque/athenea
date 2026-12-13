# Copyright (c) 2026 jesus luque.
# The commands as a library: the `athenea` program is its main.cpp over it,
# and `athenea-mcp` runs a command of it in its own process (the `athenea`
# tool, and the .aths frames its `render` draws) with no second program.
add_library(athenea_commands STATIC
    src/RunCommand.cpp
    src/CommandTable.cpp
    src/CommandGpu.cpp
    src/CmdInfo.cpp
    src/CmdCompare.cpp
    src/CmdRender.cpp
    src/CmdLift.cpp
    src/CmdNeuralFit.cpp
    src/CmdWallFit.cpp
    src/CmdPanoramaFrames.cpp
    src/CmdNeuralScene.cpp
    src/CmdStage.cpp
    src/CmdAthz.cpp
    src/CmdDecimate.cpp
    src/CmdSolidify.cpp
    src/CmdMigrate.cpp
    src/CmdAofx.cpp
    src/CmdMesh2Splat.cpp
    src/CmdVdb2Splat.cpp
    src/Mesh2SplatValidate.cpp
    src/CmdFlatten.cpp src/CmdLightmap.cpp src/CmdStream.cpp src/CmdVideo.cpp
    src/CmdVisibility.cpp
    src/CmdSplatTransfer.cpp
    src/CmdLights.cpp
    src/CmdTwin.cpp
    src/Output.cpp)
target_link_libraries(athenea_commands PUBLIC athenea::twin athenea::usd athenea::lod athenea::video athenea::technique athenea::aofx_host CLI11::CLI11
                      nlohmann_json::nlohmann_json)
# zlib: the census's gzip baselines (CmdAthz.cpp).
if(APPLE)
    target_link_libraries(athenea_commands PUBLIC z)
else()
    find_package(ZLIB REQUIRED)
    target_link_libraries(athenea_commands PUBLIC ZLIB::ZLIB)
endif()
target_include_directories(athenea_commands PUBLIC src)
# Bundles built in this tree, or installed beside it, are found without a
# --path: <exe>/../${AOFX_BUNDLE_INSTALL_DIR} first, else the build's own.
target_compile_definitions(athenea_commands PRIVATE ATHENEA_AOFX_BUNDLE_DIR="${AOFX_BUNDLE_DIR}"
                           ATHENEA_AOFX_INSTALL_DIR="${AOFX_BUNDLE_INSTALL_DIR}"
                           ATHENEA_VERSION="${athenea_VERSION}")
if(TARGET MaterialXCore)
    target_link_libraries(athenea_commands PUBLIC MaterialXCore)
    target_compile_definitions(athenea_commands PUBLIC ATHENEA_HAVE_MATERIALX=1)
endif()
athenea_set_target_defaults(athenea_commands)
add_library(athenea::commands ALIAS athenea_commands)

add_executable(athenea src/main.cpp)
target_link_libraries(athenea PRIVATE athenea::commands)
if(ATHENEA_WITH_GENLOCK)
    target_sources(athenea PRIVATE src/CmdLive.cpp)
    target_link_libraries(athenea PRIVATE athenea::sched)
    target_compile_definitions(athenea PRIVATE ATHENEA_HAVE_LIVE=1)
else()
    target_compile_definitions(athenea PRIVATE ATHENEA_HAVE_LIVE=0)
endif()
if(ATHENEA_BUILD_VIEW)
    target_sources(athenea PRIVATE src/CmdView.cpp)
    target_link_libraries(athenea PRIVATE athenea::view)
    target_compile_definitions(athenea PRIVATE ATHENEA_HAVE_VIEW=1)
else()
    target_compile_definitions(athenea PRIVATE ATHENEA_HAVE_VIEW=0)
endif()
# The one version, the project's (the top-level project() line): what
# `athenea --version` and `athenea info` print and what a release is tagged.
target_compile_definitions(athenea PRIVATE ATHENEA_VERSION="${athenea_VERSION}")
if(TARGET athenea_aofx_invert)
    add_dependencies(athenea athenea_aofx_invert athenea_aofx_mesh2splat athenea_aofx_vdb2splat athenea_aofx_measure
                     athenea_aofx_splatbakefilter)
endif()
target_include_directories(athenea PRIVATE src)
# The commit a build is of (cmake/WriteCommit.cmake), which `athenea flatten`
# records in what it writes: generated at every build, rewritten only when it
# changed.
set(ATHENEA_COMMIT_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/athenea/Commit.h)
add_custom_target(athenea_commit
    COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_SOURCE_DIR} -DOUT=${ATHENEA_COMMIT_HEADER}
            -P ${CMAKE_SOURCE_DIR}/cmake/WriteCommit.cmake
    BYPRODUCTS ${ATHENEA_COMMIT_HEADER}
    COMMENT "athenea: the commit this build is of")
add_dependencies(athenea athenea_commit)
target_include_directories(athenea PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
# The commands are a library (flatten writes its provenance from there).
add_dependencies(athenea_commands athenea_commit)
target_include_directories(athenea_commands PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
athenea_set_target_defaults(athenea)
set_target_properties(athenea PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF)
athenea_copy_shaders(athenea)

# slang-rhi loads libslang-compiler at run time from beside the binary on some
# platforms and through the rpath on others; both are pointed at SLANG_ROOT.
# Installed, the prefix's lib/ comes first (a package that carries the
# libraries), then SLANG_ROOT, then -- CMAKE_INSTALL_RPATH_USE_LINK_PATH --
# the toolchain directories it was linked against (USD, OIDN, OCIO). The
# build rpath starts the same way: on macOS the install rewrites only the
# entries that differ, and appends what is new at the end.
set_target_properties(athenea PROPERTIES
    BUILD_RPATH "${ATHENEA_ORIGIN}/../${CMAKE_INSTALL_LIBDIR};${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib"
    INSTALL_RPATH "${ATHENEA_ORIGIN}/../${CMAKE_INSTALL_LIBDIR};${SLANG_ROOT}/lib")

# `athenea mesh2splat`, `flatten` and `compare` inside hdAthenea, as C entry
# points (src/Embedded.cpp), for a host that cannot load a second USD and
# would convert with the one it has: Blender's add-on calls them through
# ctypes. On for the Blender build.
if(ATHENEA_BLENDER_LIB)
    set(_hydra_commands_default ON)
else()
    set(_hydra_commands_default OFF)
endif()
option(ATHENEA_HYDRA_COMMANDS "athenea mesh2splat, flatten, compare, neural-scene and aofx built into hdAthenea, called by a host in process"
       ${_hydra_commands_default})
if(ATHENEA_HYDRA_COMMANDS AND TARGET hdAthenea)
    # The stage reading and writing the command uses, which athenea_usd has
    # beside the delegate's sources and hdAthenea compiles itself.
    set(_usd_src "${ATHENEA_ROOT}/modules/usd/src")
    target_sources(hdAthenea PRIVATE
        src/Embedded.cpp src/RunCommand.cpp src/CommandGpu.cpp src/Output.cpp src/CmdMesh2Splat.cpp src/CmdNeuralScene.cpp src/CmdAofx.cpp src/CmdStage.cpp src/CmdAthz.cpp src/Mesh2SplatValidate.cpp src/CmdFlatten.cpp src/CmdLightmap.cpp src/CmdCompare.cpp
        ${_usd_src}/StageRenderer.cpp ${_usd_src}/Equirect.cpp ${_usd_src}/BindingPurposes.cpp ${_usd_src}/Export.cpp
        ${_usd_src}/MeshStage.cpp ${_usd_src}/ShadowCatcher.cpp ${_usd_src}/LightGroups.cpp)
    # flatten's provenance inside a host: the same commit header and version.
    target_include_directories(hdAthenea PRIVATE src ${CMAKE_CURRENT_BINARY_DIR}/generated)
    add_dependencies(hdAthenea athenea_commit)
    target_link_libraries(hdAthenea PRIVATE athenea::aofx_host CLI11::CLI11 nlohmann_json::nlohmann_json)
    # zlib: convert's .athz writer (CmdAthz.cpp) and its census.
    if(APPLE)
        target_link_libraries(hdAthenea PRIVATE z)
    else()
        find_package(ZLIB REQUIRED)
        target_link_libraries(hdAthenea PRIVATE ZLIB::ZLIB)
    endif()
    target_compile_definitions(hdAthenea PRIVATE ATHENEA_AOFX_BUNDLE_DIR="${AOFX_BUNDLE_DIR}"
                               ATHENEA_VERSION="${athenea_VERSION}")
    if(TARGET athenea_aofx_mesh2splat)
        add_dependencies(hdAthenea athenea_aofx_mesh2splat athenea_aofx_splatbakefilter athenea_aofx_measure
                         athenea_aofx_splattransferzonal)
    endif()
endif()
if(NOT ATHENEA_BLENDER_NO_PROGRAMS)
    install(TARGETS athenea RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
