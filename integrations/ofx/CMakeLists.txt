# Copyright (c) 2026 jesus luque.
#
# Athenea.ofx.bundle: athenea's gaussian rasteriser as an OpenFX generator for
# a compositor (Nuke). The plugin links nothing of the engine -- only the
# OpenFX support library (Natron's) and a JSON parser -- and drives athenea-mcp in a
# process of its own, which the bundle carries in Contents/Resources/bin.

set(ATHENEA_OPENFX_DIR "${ATHENEA_ROOT}/third_party/openfx" CACHE PATH "OpenFX (headers and support library)")
if(NOT EXISTS "${ATHENEA_OPENFX_DIR}/include/ofxImageEffect.h")
    message(WARNING "ofx: no OpenFX at ${ATHENEA_OPENFX_DIR}; git submodule update --init third_party/openfx")
    return()
endif()

file(GLOB _ofx_support_sources "${ATHENEA_OPENFX_DIR}/Support/Library/*.cpp")
# The node draws no interact, so the Windows interact wrapper (which needs an
# extension header this OpenFX does not carry) is left out everywhere.
list(FILTER _ofx_support_sources EXCLUDE REGEX "ofxsHWNDInteract")
add_library(athenea_ofx_support STATIC ${_ofx_support_sources})
target_include_directories(athenea_ofx_support PUBLIC "${ATHENEA_OPENFX_DIR}/include"
                                                     "${ATHENEA_OPENFX_DIR}/Support/include")
# Natron's OpenFX (the one openfx-misc and openfx-io build on): its support
# library carries the multi-plane extension -- Foundry's planes for Nuke,
# Natron's custom ones -- which is how a node hands a compositor its layers.
target_compile_definitions(athenea_ofx_support PUBLIC OFX_EXTENSIONS_NUKE OFX_EXTENSIONS_NATRON)
# The support library's headers name std::auto_ptr under MSVC, which C++17
# removed; MSVC's library keeps it behind this switch.
if(MSVC)
    target_compile_definitions(athenea_ofx_support PUBLIC _HAS_AUTO_PTR_ETC=1)
endif()
set_target_properties(athenea_ofx_support PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
# The support library is OpenFX's, not this project's: its warnings are not ours to fix.
target_compile_options(athenea_ofx_support PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)

add_library(athenea_ofx MODULE src/AtheneaOfx.cpp src/AofxEffect.cpp src/RenderServer.cpp)
target_link_libraries(athenea_ofx PRIVATE athenea_ofx_support nlohmann_json::nlohmann_json athenea_tinyexr)
target_compile_features(athenea_ofx PRIVATE cxx_std_20)
# Only OfxGetNumberOfPlugins and OfxGetPlugin are the host's business.
set_target_properties(athenea_ofx PROPERTIES
    OUTPUT_NAME "Athenea"
    PREFIX ""
    SUFFIX ".ofx"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# THE BUNDLE, as OpenFX lays one out: <name>.ofx.bundle/Contents/<arch>/<name>.ofx.
if(APPLE)
    set(_ofx_arch "MacOS")
elseif(WIN32)
    set(_ofx_arch "Win64")
else()
    set(_ofx_arch "Linux-x86-64")
endif()
set(ATHENEA_OFX_BUNDLE "${ATHENEA_BUILD}/ofx/Athenea.ofx.bundle" CACHE INTERNAL "")
set_target_properties(athenea_ofx PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${ATHENEA_OFX_BUNDLE}/Contents/${_ofx_arch}")
if(APPLE)
    configure_file(Info.plist.in "${ATHENEA_OFX_BUNDLE}/Contents/Info.plist" @ONLY)
endif()
# What the plugin carries beside it, copied by a target of its own that runs at
# every build (copy_if_different), not after the plugin links: a server, a
# shader or an effect rebuilt alone reaches the bundle too.
#   - the server, so a bundle copied into a host's plugin directory works as it is;
#   - the shaders it compiles at run time, where the server looks for them first:
#     a `shaders` folder within three levels above its executable
#     (gpu::shaderDirectory), here Contents/Resources/shaders. The check kernels
#     under athenea/test stay behind;
#   - the AOFX effects the server runs for the "Athenea Effect" node, where
#     `athenea aofx` looks beside its executable (../aofx): Contents/Resources/aofx.
# (Against Blender's OpenUSD on Linux there is no server to carry:
# cmake/BlenderUsd.cmake.)
set(_carry_commands "")
if(TARGET athenea-mcp AND NOT ATHENEA_BLENDER_NO_PROGRAMS)
    list(APPEND _carry_commands
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ATHENEA_OFX_BUNDLE}/Contents/Resources/bin"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:athenea-mcp>
                "${ATHENEA_OFX_BUNDLE}/Contents/Resources/bin/$<TARGET_FILE_NAME:athenea-mcp>")
endif()
if(TARGET athenea_shaders_copy)
    list(APPEND _carry_commands
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${ATHENEA_SHADER_OUTPUT_DIR}"
                "${ATHENEA_OFX_BUNDLE}/Contents/Resources/shaders"
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${ATHENEA_OFX_BUNDLE}/Contents/Resources/shaders/athenea/test")
endif()
if(AOFX_BUNDLE_DIR)
    list(APPEND _carry_commands
        COMMAND ${CMAKE_COMMAND} -E make_directory "${AOFX_BUNDLE_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${AOFX_BUNDLE_DIR}" "${ATHENEA_OFX_BUNDLE}/Contents/Resources/aofx")
endif()
add_custom_target(athenea_ofx_carry ALL ${_carry_commands} VERBATIM)
foreach(_needed athenea-mcp athenea_shaders_copy athenea_aofx_invert athenea_aofx_measure athenea_aofx_splatbakefilter
                athenea_aofx_mesh2splat athenea_aofx_vdb2splat athenea_aofx_splattransferzonal)
    if(TARGET ${_needed} AND NOT (ATHENEA_BLENDER_NO_PROGRAMS AND _needed STREQUAL "athenea-mcp"))
        add_dependencies(athenea_ofx_carry ${_needed})
    endif()
endforeach()
add_dependencies(athenea_ofx athenea_ofx_carry)

# Installed under ATHENEA_OFX_INSTALL_DIR (ofx/), the folder a host's
# OFX_PLUGIN_PATH names. The installed bundle holds the plugin and its licence
# files; the server is the prefix's bin/athenea-mcp, which finds its DLLs and
# shaders beside it (ATHENEA_MCP, or the PATH, as the per-user install sets
# them), so its copy, the shaders' and the effects' stay with the build tree's
# bundle.
set(ATHENEA_OFX_INSTALL_DIR "ofx" CACHE STRING "Install destination of Athenea.ofx.bundle, relative to the prefix")
install(TARGETS athenea_ofx LIBRARY DESTINATION "${ATHENEA_OFX_INSTALL_DIR}/Athenea.ofx.bundle/Contents/${_ofx_arch}")
install(FILES ${ATHENEA_LEGAL_FILES} DESTINATION "${ATHENEA_OFX_INSTALL_DIR}/Athenea.ofx.bundle/Contents/Resources")
if(APPLE)
    install(FILES "${ATHENEA_OFX_BUNDLE}/Contents/Info.plist" DESTINATION "${ATHENEA_OFX_INSTALL_DIR}/Athenea.ofx.bundle/Contents")
endif()
