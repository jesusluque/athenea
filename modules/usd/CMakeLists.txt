# Copyright (c) 2026 jesus luque.
set(ATHENEA_USD_SOURCES
    src/HydraCamera.cpp
    src/Camera.cpp
    src/PrimData.cpp
    src/Engine.cpp
    src/RenderBuffer.cpp
    src/ParticleField.cpp
    src/Mesh.cpp
    src/Instancer.cpp
    src/Light.cpp
    src/Material.cpp
    src/Points.cpp
    src/Volume.cpp
    src/Curves.cpp
    src/RenderPass.cpp
    src/Resample.cpp
    src/SkelSplat.cpp
    src/SplatMaterial.cpp
    src/RenderDelegate.cpp)
set(ATHENEA_USD_LIBS usd usdGeom usdVol usdShade usdLux usdRender usdHydra usdSkel usdImaging usdSkelImaging usdUtils
    hd hdx hdsi hdMtlx hio cameraUtil gf tf vt sdf plug athenea::gpu)
if(TARGET usd_m)
    # A monolithic OpenUSD -- what the iOS build is -- exports every library
    # above as an INTERFACE target carrying its include directories and its
    # dependencies, and puts the code in one usd_m. Named alone, they link
    # nothing.
    list(APPEND ATHENEA_USD_LIBS usd_m)
endif()

# The engine side of Hydra, linked into the CLI and tests.
athenea_add_module(usd
    SOURCES ${ATHENEA_USD_SOURCES} src/StageRenderer.cpp src/Equirect.cpp src/BindingPurposes.cpp src/Export.cpp src/ShadowCatcher.cpp src/LightGroups.cpp src/Decimate.cpp src/SolidifyStage.cpp src/Occlusion.cpp src/MeshStage.cpp src/Migrate.cpp
    PUBLIC_LIBS athenea::ui athenea::render athenea::io athenea::scene athenea::lod athenea::geom athenea::world athenea::technique ${ATHENEA_USD_LIBS})
# USD's headers predate the warnings this engine asks for.
target_compile_options(athenea_usd PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-cast-align;-Wno-deprecated-declarations;-Wno-double-promotion>")
# PXR_STATIC=0 only where OpenUSD is not DLLs: its headers test whether the
# name is defined, and on Windows that took away every dllimport.
target_compile_definitions(athenea_usd PUBLIC "$<$<NOT:$<PLATFORM_ID:Windows>>:PXR_STATIC=0>"
                           TBB_SUPPRESS_DEPRECATED_MESSAGES=1)
# Default visibility, unlike every other engine module. USD identifies value
# types by std::type_info (TfType), and a VtArray<GfVec3f> instantiated here
# with hidden visibility has its own type_info the USD libraries do not
# recognise: saving a stage failed with "Attempted to pack unsupported type
# 'GfVec3f'" on an array of GfVec3f.
set_target_properties(athenea_usd PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF)

# The same, as a Hydra renderer plugin any USD application can load
# (usdview, Houdini, Nuke): PXR_PLUGINPATH_NAME=<build>/plugin/usd.
set(ATHENEA_HYDRA_PLUGIN_DIR "${ATHENEA_BUILD}/plugin/usd" CACHE INTERNAL "Where hdAthenea and its plugInfo land")
# RendererPlugin.cpp only here: it registers a TfType, and a process holding
# both the static library and the loaded plugin must not register it twice.
#
# Not on iOS: an app may not load a plugin bundle of its own, and it has no
# need to -- StageRenderer makes the delegate itself, and the only USD
# application on the phone is this one. The codeless schemas below are built
# all the same: they are data, and the stages name them.
if(NOT ATHENEA_IOS)
add_library(hdAthenea MODULE ${ATHENEA_USD_SOURCES} src/RendererPlugin.cpp)
target_include_directories(hdAthenea PRIVATE include src)
target_link_libraries(hdAthenea PRIVATE athenea::ui athenea::render athenea::io athenea::scene athenea::lod athenea::geom athenea::world athenea::technique
                      ${ATHENEA_USD_LIBS})
target_compile_options(hdAthenea PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-deprecated-declarations>")
# The plugin's own directory first: a plugin shipped with its libraries
# beside it (libslang, in a package another program loads) finds them
# there, wherever the package was unpacked.
set_target_properties(hdAthenea PROPERTIES
    PREFIX "" OUTPUT_NAME "hdAthenea"
    CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
    LIBRARY_OUTPUT_DIRECTORY "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea"
    BUILD_RPATH "${ATHENEA_ORIGIN};${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib"
    INSTALL_RPATH "${ATHENEA_ORIGIN};${SLANG_ROOT}/lib")
file(MAKE_DIRECTORY "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea/resources")
if(WIN32)
    # Windows finds a plugin's DLLs beside it: Slang's, and zlib's from the
    # toolchain prefix. A host's own libraries (Blender's USD, TBB, MaterialX)
    # are loaded already and are not copied.
    file(GLOB _athenea_plugin_dlls "${SLANG_ROOT}/bin/*.dll")
    if(ZLIB_LIBRARY)
        get_filename_component(_athenea_zlib_dir "${ZLIB_LIBRARY}" DIRECTORY)
        file(GLOB _athenea_zlib_dlls "${_athenea_zlib_dir}/../bin/z*.dll")
        list(APPEND _athenea_plugin_dlls ${_athenea_zlib_dlls})
    endif()
    if(_athenea_plugin_dlls)
        add_custom_command(TARGET hdAthenea POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_athenea_plugin_dlls} "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea"
            VERBATIM)
    endif()
endif()
if(ATHENEA_BLENDER_LIB)
    # Inside Blender: its libraries, which it has loaded already, through
    # the executable's own path to them -- and not the header build's
    # prefix, whose libtbb and libMaterialX* would be second copies.
    if(APPLE)
        set(_athenea_blender_rpath "@executable_path/../Resources/lib")
    else()
        # Linux: Blender has its libraries loaded by SONAME before the plugin
        # opens; the folder is named for a load outside Blender (ldd, tests).
        set(_athenea_blender_rpath "${ATHENEA_BLENDER_LIB}")
    endif()
    set_target_properties(hdAthenea PROPERTIES
        BUILD_RPATH "${ATHENEA_PLUGIN_ORIGIN};${_athenea_blender_rpath};${SLANG_ROOT}/lib"
        INSTALL_RPATH "${ATHENEA_PLUGIN_ORIGIN}")
    if(APPLE)
        set_target_properties(hdAthenea PROPERTIES INSTALL_RPATH "${ATHENEA_PLUGIN_ORIGIN};${_athenea_blender_rpath}")
    endif()
endif()
configure_file(plugin/plugInfo.json.in "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea/resources/plugInfo.json" @ONLY)
# The plugin is what a package of it carries, so it carries what it owes.
foreach(legal IN LISTS ATHENEA_LEGAL_FILES)
    get_filename_component(legal_name "${legal}" NAME)
    configure_file("${legal}" "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea/resources/${legal_name}" COPYONLY)
endforeach()
else()
    # A tree configured for the desktop and then for the phone would leave
    # hdAthenea's plugInfo behind, and USD would go looking for a library that is
    # not there.
    file(REMOVE_RECURSE "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea")
endif()
file(WRITE "${ATHENEA_HYDRA_PLUGIN_DIR}/plugInfo.json" "{ \"Includes\": [ \"*/resources/\" ] }\n")

# The codeless schemas (AtheneaSplatEditAPI, AtheneaPointStyleAPI), beside hdAthenea so
# the same PXR_PLUGINPATH_NAME finds both.
file(MAKE_DIRECTORY "${ATHENEA_HYDRA_PLUGIN_DIR}/atheneaSchemas/resources")
configure_file(schemas/plugInfo.json "${ATHENEA_HYDRA_PLUGIN_DIR}/atheneaSchemas/resources/plugInfo.json" COPYONLY)
configure_file(schemas/generatedSchema.usda "${ATHENEA_HYDRA_PLUGIN_DIR}/atheneaSchemas/resources/generatedSchema.usda" COPYONLY)

# Installed in the build's own layout under ATHENEA_PLUGIN_INSTALL_DIR
# (plugin/usd): `athenea` registers <exe>/../plugin/usd, a host is pointed at
# it with PXR_PLUGINPATH_NAME, and hdAthenea finds the shaders three levels
# up, in share/athenea/shaders.
if(NOT ATHENEA_IOS)
    install(FILES "${ATHENEA_HYDRA_PLUGIN_DIR}/plugInfo.json" DESTINATION "${ATHENEA_PLUGIN_INSTALL_DIR}")
    install(TARGETS hdAthenea LIBRARY DESTINATION "${ATHENEA_PLUGIN_INSTALL_DIR}/hdAthenea")
    install(FILES "${ATHENEA_HYDRA_PLUGIN_DIR}/hdAthenea/resources/plugInfo.json" ${ATHENEA_LEGAL_FILES}
            DESTINATION "${ATHENEA_PLUGIN_INSTALL_DIR}/hdAthenea/resources")
    install(FILES schemas/plugInfo.json schemas/generatedSchema.usda
            DESTINATION "${ATHENEA_PLUGIN_INSTALL_DIR}/atheneaSchemas/resources")
endif()
