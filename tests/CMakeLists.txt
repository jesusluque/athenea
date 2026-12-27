# Copyright (c) 2026 jesus luque.
include(Catch)

# athenea_test(<name> SOURCES ... LIBS ... [LABELS ...] [FIXTURES ...])
#
# A Catch2 executable, registered with ctest case by case. GPU tests skip when
# the machine has no device; they never fall back to anything else. Every
# case carries one label: `display` for a binary that needs a window, `gpe`
# for one that needs gpe's device, `gpu` otherwise -- so a machine without
# a window or gpe excludes those by label (`ctest -LE display`) rather than
# reading their skips as passes. What a case skips for a capability the device lacks
# (rasterisation, ray queries) it says in its skip message, which
# scripts/remote-test.sh tabulates.
function(athenea_test name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS;ENVIRONMENT_MODIFICATION;LABELS;FIXTURES" ${ARGN})
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE Catch2::Catch2WithMain ${ARG_LIBS})
    athenea_set_target_defaults(${name})
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${SLANG_ROOT}/lib")
    add_dependencies(${name} athenea_shaders_copy)
    # One label a binary: the most specific it needs (a window, gpe's
    # device), `gpu` otherwise -- a list of labels does not survive the
    # discovery script's quoting.
    set(label gpu)
    if(ARG_LABELS)
        list(GET ARG_LABELS 0 label)
    endif()
    set(properties ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}" LABELS "${label}")
    if(ARG_ENVIRONMENT_MODIFICATION)
        list(APPEND properties ENVIRONMENT_MODIFICATION "${ARG_ENVIRONMENT_MODIFICATION}")
    endif()
    # What ctest runs first: a command whose output the cases read (one
    # fixture a binary, for the same quoting reason as the label).
    if(ARG_FIXTURES)
        list(GET ARG_FIXTURES 0 fixture)
        list(APPEND properties FIXTURES_REQUIRED "${fixture}")
    endif()
    catch_discover_tests(${name}
        PROPERTIES ${properties}
        DISCOVERY_MODE PRE_TEST)
endfunction()

athenea_test(athenea_core_tests
    SOURCES core/test_hash.cpp core/test_platform.cpp
    LIBS athenea::core)

# The panels' description: bookkeeping, checked on the CPU.
athenea_test(athenea_ui_tests
    SOURCES ui/test_panels.cpp
    LIBS athenea::ui)

athenea_test(athenea_gpu_tests
    SOURCES gpu/test_algo.cpp gpu/test_textures.cpp gpu/test_uniforms.cpp gpu/test_paths.cpp gpu/test_memory.cpp
            gpu/test_thread_memory.cpp
    LIBS athenea::gpu athenea::render)

athenea_test(athenea_colour_tests
    SOURCES colour/test_colour.cpp
    LIBS athenea::colour)

athenea_test(athenea_scene_tests
    SOURCES scene/test_loading.cpp
    LIBS athenea::scene)
if(ATHENEA_HAVE_SPZ)
    # The SPZ test writes its fixtures with zlib.
    target_compile_definitions(athenea_scene_tests PRIVATE ATHENEA_TEST_SPZ=1)
    target_link_libraries(athenea_scene_tests PRIVATE $<IF:$<BOOL:${APPLE}>,z,ZLIB::ZLIB>)
endif()

athenea_test(athenea_render_tests
    SOURCES render/test_splat_render.cpp render/test_points.cpp render/test_ray_tracing.cpp
            render/test_splat_motion.cpp render/test_splat_lens.cpp render/test_ply_qa.cpp
            render/test_splat_trace.cpp render/test_neural_mlp.cpp render/test_splat_instances.cpp
            $<$<BOOL:${ATHENEA_HAVE_SPZ}>:render/test_spz.cpp>
            $<$<BOOL:${ATHENEA_HAVE_SPZ}>:render/test_flatten.cpp>
            $<$<BOOL:${ATHENEA_HAVE_WEBP}>:render/test_sog.cpp>
    LIBS athenea::render athenea::io athenea::light)
target_compile_definitions(athenea_render_tests PRIVATE ATHENEA_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
if(ATHENEA_HAVE_SPZ)
    # Niantic's packer writes the fixture the SPZ reader is checked against.
    target_link_libraries(athenea_render_tests PRIVATE athenea_spz)
endif()

athenea_test(athenea_geom_tests
    SOURCES geom/test_mesh.cpp geom/test_skinning.cpp geom/test_curves.cpp geom/test_subdivision.cpp
    LIBS athenea::geom)

athenea_test(athenea_material_tests
    SOURCES material/test_texture_store.cpp material/test_lobes.cpp material/test_material_compiler.cpp
    LIBS athenea::material hio MaterialXCore MaterialXFormat)
target_compile_options(athenea_material_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion;-Wno-cast-align>")
target_compile_definitions(athenea_material_tests PRIVATE ATHENEA_MATERIALX_ROOT="${ATHENEA_USD_ROOT}")
set_target_properties(athenea_material_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

athenea_test(athenea_technique_tests
    SOURCES technique/test_visibility.cpp technique/test_display.cpp technique/test_materials.cpp
            technique/test_lights.cpp technique/test_splat_shadows.cpp
            technique/test_splat_visibility.cpp technique/test_shadow_map.cpp
            technique/test_environment.cpp technique/test_mesh_lights.cpp
    LIBS athenea::technique athenea::scene hio)
target_compile_definitions(athenea_technique_tests PRIVATE ATHENEA_MATERIALX_ROOT="${ATHENEA_USD_ROOT}")

athenea_test(athenea_lod_tests
    SOURCES lod/test_lod.cpp lod/test_stream.cpp lod/test_athz.cpp lod/test_athc_solid.cpp lod/test_ssf_field.cpp lod/test_solidify.cpp $<$<BOOL:${ATHENEA_HAVE_SPZ}>:lod/test_stream_spz.cpp> $<$<BOOL:${ATHENEA_HAVE_SPZ}>:lod/test_stream_qa.cpp>
    LIBS athenea::lod)
if(ATHENEA_HAVE_SPZ)
    # Niantic's packer writes the SPZ pages a live stream is fed.
    target_link_libraries(athenea_lod_tests PRIVATE athenea_spz)
endif()

athenea_test(athenea_video_tests
    SOURCES video/test_video.cpp
    LIBS athenea::video athenea::scene athenea::render)

athenea_test(athenea_volume_tests
    SOURCES volume/test_volume.cpp
    LIBS athenea::world athenea::io)
set_target_properties(athenea_volume_tests PROPERTIES BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

athenea_test(athenea_usd_tests
    SOURCES usd/test_usd.cpp usd/test_migrate.cpp usd/test_cloud_shadow.cpp usd/test_lights.cpp usd/test_shadow_catcher.cpp usd/test_tree_leaves.cpp usd/test_glass_shadows.cpp usd/test_ray_margin.cpp usd/test_glass_tint.cpp usd/test_sky_occlusion.cpp usd/test_path_repeat.cpp usd/test_light_choice.cpp usd/test_smooth_hits.cpp usd/test_mesh_lights.cpp usd/test_mesh_lights_raster.cpp usd/test_mesh_lights_tx.cpp usd/test_mesh_lights_groups.cpp usd/test_mesh_lights_bake.cpp usd/test_volumes.cpp usd/test_volume_splats.cpp usd/test_splat_instancing.cpp
            usd/test_validate_frames.cpp usd/test_particlefield.cpp $<$<BOOL:${ATHENEA_HAVE_SPZ}>:usd/test_live.cpp> $<$<BOOL:${ATHENEA_HAVE_SPZ}>:usd/test_live_qa.cpp>
    LIBS athenea::usd)
add_dependencies(athenea_usd_tests hdAthenea)
if(ATHENEA_HAVE_SPZ)
    # Niantic's packer writes the SPZ pages the live stream's producer pushes.
    target_link_libraries(athenea_usd_tests PRIVATE athenea_spz)
endif()
# What a measure's frames leave out is the athenea app's (ValidateFrames.h).
target_include_directories(athenea_usd_tests PRIVATE ${ATHENEA_ROOT}/apps/athenea/src)
target_compile_definitions(athenea_usd_tests PRIVATE ATHENEA_HYDRA_PLUGIN_DIR="${ATHENEA_HYDRA_PLUGIN_DIR}"
                           ATHENEA_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
                           ATHENEA_EMISSIVE_DIR="${CMAKE_CURRENT_BINARY_DIR}/emissive"
                           ATHENEA_LOBES_DIR="${CMAKE_CURRENT_BINARY_DIR}/lobes"
                           ATHENEA_TX_DIR="${CMAKE_CURRENT_BINARY_DIR}/tx"
                           ATHENEA_TEST_MATERIALX_LIBRARIES="${ATHENEA_USD_ROOT}/libraries")
# $ATHENEA_MATERIALX_ROOT is read once a process, so the case that sets it is
# hidden from the discovery above and run here alone, with it set to a
# directory the case fills with an edited copy of the build's libraries.
# A MEDIUM'S STREAM FROM ITS BAKED LIGHT: the [ply] case bakes a stage of two
# media into two PLYs (ATHENEA_VOLUME_PLY), and `athenea video-encode` takes
# them as the two frames of a medium's stream, laid out by space (--cells,
# a stable order) and decoded again (--check). The bake is a frame of a stage
# with media, which a device without rasterisation (CUDA) does not draw: its
# case skips there, and so do the two that read the files it did not write.
set(ATHENEA_VOLUME_PLY_DIR ${CMAKE_CURRENT_BINARY_DIR}/volume_ply)
add_test(NAME volume_ply_bake COMMAND athenea_usd_tests "[ply]")
set_tests_properties(volume_ply_bake PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR};ATHENEA_TEST_VOLUME_PLY_DIR=${ATHENEA_VOLUME_PLY_DIR}"
    SKIP_RETURN_CODE 4
    FIXTURES_SETUP volume_plys
    LABELS gpu)
add_test(NAME volume_ply_encode
    COMMAND athenea video-encode ${ATHENEA_VOLUME_PLY_DIR}/b.ply ${ATHENEA_VOLUME_PLY_DIR}/b_1.ply --each-a-frame
            -o ${ATHENEA_VOLUME_PLY_DIR}/v.athv --order stable --cells 1 --range-group 2 --sh-degree 1 --geometry
            --geometry-key 2 --geometry-predict 3 --volume 4 --check)
set_tests_properties(volume_ply_encode PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED volume_plys
    PASS_REGULAR_EXPRESSION "--cells 1: [0-9]+ x [0-9]+ x [0-9]+ cells.*--check over 2 pictures"
    SKIP_REGULAR_EXPRESSION "cannot open '[^']*volume_ply[/\\\\]b\\.ply'"
    LABELS gpe)
# The same two frames as 400 slots each (`--slots`, a warm fit's pool not yet
# full): their 300 gaussians and 100 dead slots, decoded again.
add_test(NAME volume_ply_encode_slots
    COMMAND athenea video-encode ${ATHENEA_VOLUME_PLY_DIR}/b.ply ${ATHENEA_VOLUME_PLY_DIR}/b_1.ply --each-a-frame
            -o ${ATHENEA_VOLUME_PLY_DIR}/s.athv --order stable --slots 400 --range-group 2 --sh-degree 1 --geometry
            --geometry-key 2 --geometry-predict 3 --volume 4 --check)
set_tests_properties(volume_ply_encode_slots PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED volume_plys
    PASS_REGULAR_EXPRESSION "2 frames of 400 splats.*--check over 2 pictures"
    SKIP_REGULAR_EXPRESSION "cannot open '[^']*volume_ply[/\\\\]b\\.ply'"
    LABELS gpe)
add_test(NAME materialx_root COMMAND athenea_usd_tests "[materialx_root]")
set_tests_properties(materialx_root PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR};ATHENEA_MATERIALX_ROOT=${CMAKE_CURRENT_BINARY_DIR}/materialx_root"
    LABELS gpu)
target_compile_options(athenea_usd_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion;-Wno-cast-align>")
set_target_properties(athenea_usd_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

# Storm as the oracle for geometry: its own process, its own Metal device,
# single-sampled (OpenUSD reads the setting as its libraries load).
athenea_test(athenea_storm_oracle_tests
    SOURCES usd/test_storm_oracle.cpp
    LIBS athenea::usd hgi glf MaterialXCore MaterialXFormat
    ENVIRONMENT_MODIFICATION "HDX_MSAA_SAMPLE_COUNT=set:1")
add_dependencies(athenea_storm_oracle_tests hdAthenea)
target_compile_definitions(athenea_storm_oracle_tests PRIVATE ATHENEA_HYDRA_PLUGIN_DIR="${ATHENEA_HYDRA_PLUGIN_DIR}"
                           ATHENEA_USD_ROOT="${ATHENEA_USD_ROOT}")
target_compile_options(athenea_storm_oracle_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion;-Wno-cast-align>")
set_target_properties(athenea_storm_oracle_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

athenea_test(athenea_mcp_tests
    SOURCES mcp/test_mcp.cpp mcp/test_mcp_live_qa.cpp mcp/test_bridge.cpp mcp/test_mcp_formats.cpp
            $<$<BOOL:${ATHENEA_HAVE_SPZ}>:mcp/test_mcp_live.cpp>
    LIBS athenea::mcp athenea::bridge athenea::commands nlohmann_json::nlohmann_json)
# The bridge's end-to-end case starts athenea-mcp as a second process.
if(TARGET athenea-mcp)
    add_dependencies(athenea_mcp_tests athenea-mcp)
endif()
if(ATHENEA_HAVE_SPZ)
    target_link_libraries(athenea_mcp_tests PRIVATE athenea_spz)
    target_compile_definitions(athenea_mcp_tests PRIVATE ATHENEA_TEST_SPZ=1)
endif()
target_compile_options(athenea_mcp_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion;-Wno-cast-align>")
set_target_properties(athenea_mcp_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

# The plugin as a host loads it: UsdImagingGLEngine and HdAtheneaRendererPlugin
# by name, in an executable that does not link athenea::usd -- with the delegate's
# classes in the executable too, a template instantiated in both (make_shared
# of the render pass) binds to the executable's copy, and the pass then
# fails to recognise the plugin's own render buffers.
athenea_test(athenea_host_tests
    SOURCES usd/test_host.cpp
    LIBS athenea::render usd usdGeom usdImaging usdImagingGL hd hgi cameraUtil)
add_dependencies(athenea_host_tests hdAthenea)
target_compile_definitions(athenea_host_tests PRIVATE ATHENEA_HYDRA_PLUGIN_DIR="${ATHENEA_HYDRA_PLUGIN_DIR}")
target_include_directories(athenea_host_tests SYSTEM PRIVATE "${ATHENEA_USD_ROOT}/include")
target_link_directories(athenea_host_tests PRIVATE "${ATHENEA_USD_ROOT}/lib")
target_compile_options(athenea_host_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion;-Wno-cast-align>")
set_target_properties(athenea_host_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

if(ATHENEA_BUILD_VIEW)
    athenea_test(athenea_view_tests
        SOURCES view/test_view.cpp
        LIBS athenea::view
        LABELS display)
    add_dependencies(athenea_view_tests hdAthenea)
    target_compile_options(athenea_view_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations>")
    set_target_properties(athenea_view_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                          BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")
endif()

athenea_test(athenea_gpu_host_tests
    SOURCES gpu_host/test_shared_device.cpp
    LIBS athenea::gpu_host
    LABELS gpe)

# The OpenFX plugin, through a host of OpenFX's own making.
if(TARGET athenea_ofx)
    add_subdirectory(ofx)
endif()

add_subdirectory(aofx/bundles)
athenea_test(athenea_aofx_tests
    SOURCES aofx/test_aofx.cpp aofx/test_mesh2splat.cpp aofx/test_bake_filter.cpp aofx/test_measure.cpp
            aofx/test_transfer_zonal.cpp aofx/test_vdb2splat.cpp
    LIBS athenea::aofx_host athenea::render athenea::gpu athenea::world athenea::io
    LABELS gpe)
set_target_properties(athenea_aofx_tests PROPERTIES BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")
# The conversion's own bundle, checked through the host like any other.
add_dependencies(athenea_aofx_tests aofx_test_bundles athenea_aofx_mesh2splat athenea_aofx_vdb2splat athenea_aofx_measure
                 athenea_aofx_splatbakefilter athenea_aofx_splattransferzonal)
target_compile_definitions(athenea_aofx_tests PRIVATE
    ATHENEA_AOFX_TEST_BUNDLES="${ATHENEA_AOFX_TEST_BUNDLES}"
    ATHENEA_AOFX_TEST_RUN_BUNDLES="${ATHENEA_AOFX_TEST_RUN_BUNDLES}"
    ATHENEA_AOFX_BUNDLES="${AOFX_BUNDLE_DIR}")
# `athenea compare` runs the Measure effect now, and prints what it printed
# when it called render's comparison itself: two fixture renders (sh3.ply,
# 96x64, degree 3 against degree 0 without the 2D filter), both ways round,
# with a window, and one image alone.
foreach(case "pair;a.exr;b.exr" "swapped;b.exr;a.exr" "window;a.exr;b.exr;--window;10;5;70;50" "single;b.exr")
    list(GET case 0 expected)
    list(REMOVE_AT case 0)
    string(REPLACE ";" "\\;" arguments "${case}")
    add_test(NAME compare_cli_${expected}
        COMMAND ${CMAKE_COMMAND} -DATHENEA=$<TARGET_FILE:athenea> -DDATA=${CMAKE_CURRENT_SOURCE_DIR}/data/compare
                -DEXPECTED=${expected} -DARGS=${arguments} -P ${CMAKE_CURRENT_SOURCE_DIR}/aofx/CheckCompare.cmake)
    set_tests_properties(compare_cli_${expected} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        LABELS gpe)
endforeach()
# The raw strings kernels are generated from, against MSVC's limit on a
# literal piece: the Windows build is the only one that would notice.
file(GLOB_RECURSE athenea_generator_sources ${PROJECT_SOURCE_DIR}/modules/*.cpp ${PROJECT_SOURCE_DIR}/apps/*.cpp)
add_test(NAME literal_pieces_fit_msvc
    COMMAND ${CMAKE_COMMAND} "-DSOURCES=${athenea_generator_sources}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckLiteralPieces.cmake)
# The SDK headers against their recorded hashes: aofx compatibility is mandatory.
add_test(NAME aofx_sdk_manifest
    COMMAND ${CMAKE_COMMAND} -DSDK_DIR=${ATHENEA_AOFX_DIR}/sdk/include/aofx
            -DMANIFEST=${CMAKE_CURRENT_SOURCE_DIR}/aofx/sdk_manifest.txt
            -P ${CMAKE_CURRENT_SOURCE_DIR}/aofx/CheckSdkManifest.cmake)

if(ATHENEA_WITH_GENLOCK)
    athenea_test(athenea_sched_tests
        SOURCES sched/test_clock.cpp
        LIBS athenea::sched athenea::io)
endif()

# The density a mesh gets is the box it is measured over: two planes twenty
# times apart in size, converted with one grid over the pair and then each
# over its own box. The small one gets a handful of gaussians the first way
# and its share the second; the log lines say how many.
foreach(density per-model per-mesh)
    add_test(NAME mesh2splat_density_${density}
        COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/two_planes.usda --no-bake --no-camera
                --resolution 64 --density ${density} -o ${CMAKE_CURRENT_BINARY_DIR}/two_planes_${density}.usda)
    set_tests_properties(mesh2splat_density_${density} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        LABELS gpe)
endforeach()
set_tests_properties(mesh2splat_density_per-model PROPERTIES
    PASS_REGULAR_EXPRESSION "/World/Small -> [0-9][0-9]? splats of")
set_tests_properties(mesh2splat_density_per-mesh PROPERTIES
    PASS_REGULAR_EXPRESSION "/World/Small -> [1-9][0-9][0-9]+ splats of")

# FINER WHERE THE SURFACE ASKS (mesh2splat_cells): of a curved strip as chrome,
# as a rough metal, as a coated paint, as a clear and as a frosted glass, a flat
# chrome card and two textured cards, only the chrome and clear glass strips
# (for their curvature) and the fine checker (for its texture) walk a finer
# cell; the rest keep theirs to the bit. With the rules off, or none of them
# named (they are off unless asked for), nothing is refined. The log line of
# each piece says what it got.
set(ATHENEA_REFINE_STAGE ${CMAKE_CURRENT_SOURCE_DIR}/data/density/refine.usda)
foreach(rule chrome glass decal keeps)
    add_test(NAME mesh2splat_refine_${rule}
        COMMAND athenea mesh2splat ${ATHENEA_REFINE_STAGE} --no-bake --no-camera --resolution 64
                --refine-metal auto --refine-glass auto --refine-texture auto
                -o ${CMAKE_CURRENT_BINARY_DIR}/refine_${rule}.usda)
    set_tests_properties(mesh2splat_refine_${rule} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        LABELS gpe)
endforeach()
set_tests_properties(mesh2splat_refine_chrome PROPERTIES
    PASS_REGULAR_EXPRESSION "ChromeStrip -> [^)]*refined x[1-9][.][0-9]+ for its curvature")
set_tests_properties(mesh2splat_refine_glass PROPERTIES
    PASS_REGULAR_EXPRESSION "GlassStrip -> [^)]*refined x[1-9][.][0-9]+ for its curvature: a sharp glass")
set_tests_properties(mesh2splat_refine_decal PROPERTIES
    PASS_REGULAR_EXPRESSION "Decal -> [^)]*refined x[1-9][.][0-9]+ for its texture")
set_tests_properties(mesh2splat_refine_keeps PROPERTIES
    PASS_REGULAR_EXPRESSION "wrote .*refine_keeps.usda"
    FAIL_REGULAR_EXPRESSION "(RoughStrip|PaintPanel|FlatChrome|PlainDecal|FrostedStrip) -> [^)]*refined")
add_test(NAME mesh2splat_refine_off
    COMMAND athenea mesh2splat ${ATHENEA_REFINE_STAGE} --no-bake --no-camera --resolution 64
            --refine-metal off --refine-texture off --refine-glass off
            -o ${CMAKE_CURRENT_BINARY_DIR}/refine_off.usda)
set_tests_properties(mesh2splat_refine_off PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "wrote .*refine_off.usda"
    FAIL_REGULAR_EXPRESSION "refined x"
    LABELS gpe)
add_test(NAME mesh2splat_refine_default
    COMMAND athenea mesh2splat ${ATHENEA_REFINE_STAGE} --no-bake --no-camera --resolution 64
            -o ${CMAKE_CURRENT_BINARY_DIR}/refine_default.usda)
set_tests_properties(mesh2splat_refine_default PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "wrote .*refine_default.usda"
    FAIL_REGULAR_EXPRESSION "refined x"
    LABELS gpe)
# SUBSURFACE IN THE TRANSFER (mesh2splat_sss): a marble cube's transfer is
# redone by the diffusion solve. Its log line says what the solve let out of
# what the surface received, per channel, and the scale the hand-back took to
# keep that: neither may exceed one, nor the solve lose most of the light.
add_test(NAME mesh2splat_subsurface_energy
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/marble_cube.usda --transfer --bake-samples 16
            --bake-extra 0 --no-camera --resolution 64 --subsurface-grid 32 --subsurface-sweeps 600
            -o ${CMAKE_CURRENT_BINARY_DIR}/marble_cube.usdc)
set_tests_properties(mesh2splat_subsurface_energy PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "subsurface /World/Looks/Marble: [0-9]+ gaussians.* out of in 0[.][4-9][0-9]* 0[.][4-9][0-9]* 0[.][4-9][0-9]*, hand-back scaled by [0-9.]+ [0-9.]+ [0-9.]+"
    FAIL_REGULAR_EXPRESSION "out of in [^,]*[1-9][.][0-9]|nan|inf "
    LABELS gpe)
# The same marble with its colour and radius computed by a graph: the solve
# reads them back from the material on the device (StageMaterial::
# kSampleSubsurface) -- the cube's own 3 mm radius and colour, not the
# stage's defaults of 1 m and 0.8.
add_test(NAME mesh2splat_subsurface_graph
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/marble_cube_graph.usda --transfer --bake-samples 16
            --bake-extra 0 --no-camera --resolution 64 --subsurface-grid 32 --subsurface-sweeps 600
            -o ${CMAKE_CURRENT_BINARY_DIR}/marble_cube_graph.usdc)
set_tests_properties(mesh2splat_subsurface_graph PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "mean free path 0[.]00(3|29)[0-9]* 0[.]001[78][0-9]* 0[.]001[01][0-9]* and colour 0[.]8[0-9]* 0[.]7[78][0-9]* 0[.]7[34][0-9]* [(]read back from the material[)]"
    FAIL_REGULAR_EXPRESSION "[(]the stage's[)]|nan|inf "
    LABELS gpe)
# And with its weight computed by a graph: the solve runs on the part's mean
# share of the diffuse that scatters inside, read back (0.6), and the cloud's
# subsurface table says that weight.
add_test(NAME mesh2splat_subsurface_weight_graph
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/marble_cube_weight.usda --transfer --bake-samples 16
            --bake-extra 0 --no-camera --resolution 64 --subsurface-grid 32 --subsurface-sweeps 600
            -o ${CMAKE_CURRENT_BINARY_DIR}/marble_cube_weight.usdc)
set_tests_properties(mesh2splat_subsurface_weight_graph PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "subsurface /World/Looks/Marble: [0-9]+ gaussians, grid [0-9]+ [(]cell [0-9.e-]+[)], weight 0[.]5[5-9][0-9]* [(]read back[)]|weight 0[.]6[0-5]?[0-9]* [(]read back[)]"
    FAIL_REGULAR_EXPRESSION "nan|inf "
    LABELS gpe)
# The same cube under a sun, with its subsurface table and with it emptied:
# the raster's kept terms take the sun down by the table's weight too.
add_test(NAME stage_subsurface_sun_once
    COMMAND ${CMAKE_COMMAND} -DATHENEA=$<TARGET_FILE:athenea> -DCLOUD=${CMAKE_CURRENT_BINARY_DIR}/marble_cube.usdc
            -DSKY=${CMAKE_CURRENT_SOURCE_DIR}/data/sun_sky.exr -DOUT=${CMAKE_CURRENT_BINARY_DIR}/subsurface_sun
            -P ${CMAKE_CURRENT_SOURCE_DIR}/CheckSubsurfaceSun.cmake)
set_tests_properties(stage_subsurface_sun_once PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    DEPENDS mesh2splat_subsurface_energy
    LABELS gpe)
# Levels of detail from a camera: each level's cell is the camera's pixel
# 2^level wide (the resolution says nothing to a camera's cell, so every
# level used to be the first).
add_test(NAME mesh2splat_lod_from_camera
    COMMAND athenea mesh2splat ${ATHENEA_REFINE_STAGE} --no-bake --cell-from-camera /World/Camera
            --camera-pixels 64 --lod-levels 2 -o ${CMAKE_CURRENT_BINARY_DIR}/refine_lod.usda)
set_tests_properties(mesh2splat_lod_from_camera PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "2 pixels wide for this level of detail"
    LABELS gpe)

# FIBRES (mesh2splat --fibres): two linear curves of four segments each are
# sixteen gaussians at two a segment, counted apart from the card they stand
# on; and a transfer bakes them, the tracer turning each sample's normal about
# the strand.
add_test(NAME mesh2splat_fibres_count
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/fibres.usda --fibres --no-bake --no-camera
            --resolution 32 -o ${CMAKE_CURRENT_BINARY_DIR}/fibres_count.usda)
set_tests_properties(mesh2splat_fibres_count PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "the fibres want 16 gaussians.*Strands -> 16 splats of 16 wanted"
    LABELS gpe)
add_test(NAME mesh2splat_fibres_transfer
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/fibres.usda --fibres --transfer --bake-samples 16
            --bake-extra 0 --no-camera --resolution 32 -o ${CMAKE_CURRENT_BINARY_DIR}/fibres_transfer.usdc)
set_tests_properties(mesh2splat_fibres_transfer PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "wrote .*fibres_transfer.usdc"
    LABELS gpe)

# WHAT `athenea mesh2splat` WRITES, checked on the device. The conversions run
# first (the `mesh2splat_outputs` fixture) into one directory, and
# athenea_mesh2splat_tests reads them back and counts with kernels.
set(ATHENEA_M2S_OUTPUTS ${CMAKE_CURRENT_BINARY_DIR}/mesh2splat)
file(MAKE_DIRECTORY ${ATHENEA_M2S_OUTPUTS})
# An hour each: the first bake on a CUDA machine builds the path tracer's
# OptiX pipeline from the PTX, 750 s on the RTX 3070 under Windows, and a
# timeout that killed it left the cache unwritten for every bake after it.
function(athenea_m2s_output name)
    add_test(NAME mesh2splat_output_${name}
        COMMAND athenea mesh2splat ${ARGN})
    set_tests_properties(mesh2splat_output_${name} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        FIXTURES_SETUP mesh2splat_outputs
        TIMEOUT 3600
        LABELS gpe)
endfunction()
athenea_m2s_output(two_subsets ${CMAKE_CURRENT_SOURCE_DIR}/data/two_subsets.usda --no-bake --no-camera
    --resolution 32 -o ${ATHENEA_M2S_OUTPUTS}/two_subsets.usda)
# A budget below what the two cards want: shared, not spent on the first.
athenea_m2s_output(two_cards_budget ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --no-bake --no-camera
    --resolution 64 --max-splats 800 -o ${ATHENEA_M2S_OUTPUTS}/two_cards_budget.usda)
# Thin strips under a budget: shared, and no mesh's last triangles left out.
athenea_m2s_output(budget_strips ${CMAKE_CURRENT_SOURCE_DIR}/data/budget_strips.usda --no-bake --no-camera
    --resolution 64 --max-splats 400 -o ${ATHENEA_M2S_OUTPUTS}/budget_strips.usda)
# The same strips under a budget below their triangle count, where no cell
# fits: thinned across each card, or with --budget-in-order cut in mesh order.
athenea_m2s_output(budget_floor ${CMAKE_CURRENT_SOURCE_DIR}/data/budget_strips.usda --no-bake --no-camera
    --resolution 64 --max-splats 24 -o ${ATHENEA_M2S_OUTPUTS}/budget_floor.usda)
athenea_m2s_output(budget_floor_in_order ${CMAKE_CURRENT_SOURCE_DIR}/data/budget_strips.usda --no-bake --no-camera
    --resolution 64 --max-splats 24 --budget-in-order -o ${ATHENEA_M2S_OUTPUTS}/budget_floor_in_order.usda)
# The cell from the stage's camera, 64 pixels across.
athenea_m2s_output(two_cards_camera ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --no-bake --no-camera
    --cell-from-camera /World/Camera --camera-pixels 64 -o ${ATHENEA_M2S_OUTPUTS}/two_cards_camera.usda)
# The same cards as a .athc and as a stage, to be drawn side by side.
athenea_m2s_output(two_cards_athc ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --no-bake --no-camera
    --resolution 64 -o ${ATHENEA_M2S_OUTPUTS}/two_cards.athc)
athenea_m2s_output(two_cards_usd ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --no-bake --no-camera
    --resolution 64 -o ${ATHENEA_M2S_OUTPUTS}/two_cards.usda)
# A corner a joint turns, its transfer kept as zonal lobes in each gaussian's
# frame and baked at the bind pose (the stage's skeleton held there, whatever
# --time says, so the gaussians and the mesh are one shape); and the
# same corner still, its transfer fitted with two lobes, which says the fit's
# error against the nine harmonics.
athenea_m2s_output(skinned_transfer ${CMAKE_CURRENT_SOURCE_DIR}/data/skinned_corner.usda --skinned --transfer
    --time 1 --bake-samples 64 --bake-extra 0 --bake-bounces 1 --resolution 32 --no-camera
    -o ${ATHENEA_M2S_OUTPUTS}/skinned_transfer.usda)
set_tests_properties(mesh2splat_output_skinned_transfer PROPERTIES
    PASS_REGULAR_EXPRESSION "held at the bind pose.*transfer kept as 2 zonal lobes")
athenea_m2s_output(still_transfer_zonal ${CMAKE_CURRENT_SOURCE_DIR}/data/skinned_corner.usda --transfer
    --transfer-lobes 2 --bake-samples 64 --bake-extra 0 --bake-bounces 1 --resolution 32 --no-camera
    -o ${ATHENEA_M2S_OUTPUTS}/still_transfer_zonal.usda)
set_tests_properties(mesh2splat_output_still_transfer_zonal PROPERTIES
    PASS_REGULAR_EXPRESSION "relative error against the nine harmonics: median")
# WHERE ON ITS SOURCE A GAUSSIAN STANDS (tests/mesh2splat/test_source.cpp): a
# patch whose st is turned a quarter and a bare quad, converted twice at one
# density and once at half of it; its TX conversion flattened over three
# frames with the stage's order kept; the first decimated by pairs.
athenea_m2s_output(source_a ${CMAKE_CURRENT_SOURCE_DIR}/data/source_patch.usda --no-bake --no-camera
    --resolution 32 -o ${ATHENEA_M2S_OUTPUTS}/source_a.usda)
athenea_m2s_output(source_b ${CMAKE_CURRENT_SOURCE_DIR}/data/source_patch.usda --no-bake --no-camera
    --resolution 32 -o ${ATHENEA_M2S_OUTPUTS}/source_b.usda)
athenea_m2s_output(source_coarse ${CMAKE_CURRENT_SOURCE_DIR}/data/source_patch.usda --no-bake --no-camera
    --resolution 16 -o ${ATHENEA_M2S_OUTPUTS}/source_coarse.usda)
athenea_m2s_output(source_tx ${CMAKE_CURRENT_SOURCE_DIR}/data/source_patch.usda --transfer --bake-samples 16
    --bake-extra 0 --bake-bounces 1 --no-camera --resolution 32 -o ${ATHENEA_M2S_OUTPUTS}/source_tx.usdc)
set_tests_properties(mesh2splat_output_source_a mesh2splat_output_source_tx PROPERTIES
    FIXTURES_SETUP "mesh2splat_outputs;source_clouds")
foreach(step flatten decimate)
    if(step STREQUAL "flatten")
        set(command athenea flatten ${ATHENEA_M2S_OUTPUTS}/source_tx.usdc --sky white --range 0:2 --keep-order
            --chunk-splats 4096 -o ${ATHENEA_M2S_OUTPUTS}/source_pages)
    else()
        set(command athenea decimate ${ATHENEA_M2S_OUTPUTS}/source_a.usda ${ATHENEA_M2S_OUTPUTS}/source_decimated.usda
            --ratio 4 --no-camera)
    endif()
    add_test(NAME mesh2splat_output_source_${step} COMMAND ${command})
    set_tests_properties(mesh2splat_output_source_${step} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        FIXTURES_REQUIRED source_clouds
        FIXTURES_SETUP mesh2splat_outputs
        LABELS gpe)
endforeach()
athenea_test(athenea_mesh2splat_tests
    SOURCES mesh2splat/test_outputs.cpp mesh2splat/test_source.cpp
    LIBS athenea::usd athenea::lod athenea::render athenea::scene
    LABELS gpe
    FIXTURES mesh2splat_outputs)
add_dependencies(athenea_mesh2splat_tests athenea athenea_aofx_mesh2splat athenea_aofx_splattransferzonal)
target_compile_definitions(athenea_mesh2splat_tests PRIVATE ATHENEA_M2S_OUTPUTS="${ATHENEA_M2S_OUTPUTS}")
set_target_properties(athenea_mesh2splat_tests PROPERTIES BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")
# What a converted lamp gives off. Two emissive quads -- a constant OpenPBR
# luminance, and a glTF emissive map times its strength -- converted relit
# (--no-bake), transferred (--transfer) and baked; then a hidden case of the
# USD tests draws each against its mesh, raster and traced, and says whether
# the cloud gives off what the mesh does (and the baked one not twice).
set(ATHENEA_EMISSIVE_DIR ${CMAKE_CURRENT_BINARY_DIR}/emissive)
foreach(variant constant mapped)
    set(source ${CMAKE_CURRENT_SOURCE_DIR}/data/emissive_quad.usda)
    if(variant STREQUAL "mapped")
        set(source ${CMAKE_CURRENT_SOURCE_DIR}/data/emissive_quad_mapped.usda)
    endif()
    foreach(mode relit transfer baked)
        set(flags)
        if(mode STREQUAL "relit")
            set(flags --no-bake)
        elseif(mode STREQUAL "transfer")
            set(flags --transfer --bake-samples 16)
        else()
            set(flags --bake-samples 16 --bake-degree 0)
        endif()
        add_test(NAME mesh2splat_emissive_${variant}_${mode}
            COMMAND athenea mesh2splat ${source} ${flags} --no-camera --resolution 256
                    -o ${ATHENEA_EMISSIVE_DIR}/${variant}_${mode}.usda)
        set_tests_properties(mesh2splat_emissive_${variant}_${mode} PROPERTIES
            ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
            FIXTURES_SETUP emissive_clouds
            LABELS gpe)
    endforeach()
endforeach()
add_test(NAME emissive_conversions_render_like_the_mesh
    COMMAND athenea_usd_tests "[emissive_conversion]")
set_tests_properties(emissive_conversions_render_like_the_mesh PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED emissive_clouds
    LABELS gpe)

# WHAT A MATERIAL LAYERS OVER ITS BASE, MATERIAL BY MATERIAL (proposal 026).
# A ball of each -- a car's coated paint, chrome, rubber with a sheen, a
# plastic whose specular is weighed and tinted, glass -- converted relit
# (--no-bake) and baked; then a hidden case of the USD tests draws each
# cloud rasterised against the mesh path traced and holds it to a bound a
# material.
set(ATHENEA_LOBES_DIR ${CMAKE_CURRENT_BINARY_DIR}/lobes)
foreach(material paint chrome rubber plastic glass)
    foreach(mode relit baked)
        set(flags --bake-samples 64 --bake-degree 2)
        if(mode STREQUAL "relit")
            set(flags --no-bake)
        endif()
        add_test(NAME mesh2splat_lobes_${material}_${mode}
            COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/lobes/${material}.usda ${flags} --no-camera
                    --resolution 192 -o ${ATHENEA_LOBES_DIR}/${material}_${mode}.usda)
        set_tests_properties(mesh2splat_lobes_${material}_${mode} PROPERTIES
            ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
            FIXTURES_SETUP lobes_clouds
            LABELS gpe)
    endforeach()
endforeach()
# A MAP ON A LAYER (task TX): a card whose coat weight is half nothing and
# half whole, its gaussians' coat weights read back by a hidden case.
add_test(NAME mesh2splat_lobes_coat_map
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/lobes/coat_map.usda --no-bake --no-camera
            --resolution 64 -o ${ATHENEA_LOBES_DIR}/coat_map.usda)
set_tests_properties(mesh2splat_lobes_coat_map PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_SETUP coat_map_cloud
    LABELS gpe)
add_test(NAME a_map_on_a_layer_is_sampled_per_gaussian
    COMMAND athenea_usd_tests "[layer_maps]")
set_tests_properties(a_map_on_a_layer_is_sampled_per_gaussian PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED coat_map_cloud
    LABELS gpe)
add_test(NAME lobes_conversions_render_like_the_mesh
    COMMAND athenea_usd_tests "[lobes_conversion]")
set_tests_properties(lobes_conversions_render_like_the_mesh PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED lobes_clouds
    LABELS gpe)

# A TRANSFER RIGHT UNDER ANY SKY (task TX). The balls of tests/data/lobes on a
# ground (tests/data/tx), the ball alone converted with --transfer twice: as
# TX writes it and as the first transfer did (--transfer-cells 0); then a
# hidden case of the USD tests draws both under two skies against the mesh
# path traced, and holds TX to a bound and to doing better than the first.
set(ATHENEA_TX_DIR ${CMAKE_CURRENT_BINARY_DIR}/tx)
foreach(material paint chrome rubber glass)
    foreach(mode tx first)
        set(flags --transfer --bake-samples 256 --bake-extra 0 --prim /World/Ball)
        if(mode STREQUAL "first")
            list(APPEND flags --transfer-cells 0 --transfer-degree 2)
        endif()
        add_test(NAME mesh2splat_tx_${material}_${mode}
            COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/tx/${material}.usda ${flags} --no-camera
                    --resolution 192 -o ${ATHENEA_TX_DIR}/${material}_${mode}.usdc)
        set_tests_properties(mesh2splat_tx_${material}_${mode} PROPERTIES
            ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
            FIXTURES_SETUP tx_clouds
            LABELS gpe)
    endforeach()
endforeach()
# THE TX GATE: a TX transfer no worse than the first, material by material,
# on stages that are assets rather than tests (the pawn of the OpenChessSet
# under its workshop sky, the Corvette's measured materials), wherever this
# machine has them (ATHENEA_BENCH_DIR, ATHENEA_ASSETS_DIR); skipped where it
# does not. Each run leaves its GT|mesh|cloud pictures under tests/tx_gate.
set(ATHENEA_BENCH_DIR "$ENV{HOME}/luc/athenea-bench" CACHE PATH "scenes the TX gate measures (scenes/pawn_mesh.usda)")
set(ATHENEA_ASSETS_DIR "$ENV{HOME}/tools/assets" CACHE PATH "assets the TX gate measures (CorvetteC7)")
add_test(NAME tx_gate_pawn
    COMMAND ${CMAKE_COMMAND} -DATHENEA=$<TARGET_FILE:athenea>
            -DSTAGE=${ATHENEA_BENCH_DIR}/scenes/pawn_mesh.usda -DPRIM=/World/Subject -DCAMERA=/World/Cam
            -DOUT=${CMAKE_CURRENT_BINARY_DIR}/tx_gate/pawn -DSIZE=512 -DPATHS=512
            -P ${CMAKE_CURRENT_SOURCE_DIR}/regress/tx_against_first.cmake)
set_tests_properties(tx_gate_pawn PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    SKIP_RETURN_CODE 77
    SKIP_REGULAR_EXPRESSION "stage absent"
    LABELS "gpe;tx_gate")
add_test(NAME tx_gate_corvette
    COMMAND ${CMAKE_COMMAND} -DATHENEA=$<TARGET_FILE:athenea>
            -DSTAGE=${ATHENEA_ASSETS_DIR}/CorvetteC7/usd/corvette_scene.usda -DPRIM=/World/Corvette
            -DCAMERA=/World/Camera -DOUT=${CMAKE_CURRENT_BINARY_DIR}/tx_gate/corvette -DWIDTH=960 -DHEIGHT=540
            -DPATHS=256
            -P ${CMAKE_CURRENT_SOURCE_DIR}/regress/tx_against_first.cmake)
set_tests_properties(tx_gate_corvette PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    SKIP_RETURN_CODE 77
    SKIP_REGULAR_EXPRESSION "stage absent"
    TIMEOUT 36000
    LABELS "gpe;tx_gate;slow")
# THE CATCHER'S GATE: the Corvette's shadow caught by gaussians on its ground
# (mesh2splat --shadow-catcher), drawn on the raster route over the stage's
# meshes, against the path traced frame in four windows of the ground.
add_test(NAME catcher_gate_corvette
    COMMAND ${CMAKE_COMMAND} -DATHENEA=$<TARGET_FILE:athenea>
            -DSTAGE=${ATHENEA_ASSETS_DIR}/CorvetteC7/usd/corvette_scene.usda -DPRIM=/World/Corvette
            -DCAMERA=/World/Camera -DOUT=${CMAKE_CURRENT_BINARY_DIR}/catcher_gate/corvette -DWIDTH=960 -DHEIGHT=540
            -DPATHS=256
            -P ${CMAKE_CURRENT_SOURCE_DIR}/regress/catcher_against_gt.cmake)
set_tests_properties(catcher_gate_corvette PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    SKIP_RETURN_CODE 77
    SKIP_REGULAR_EXPRESSION "stage absent"
    TIMEOUT 7200
    LABELS "gpe;tx_gate;slow")
# THE MATERIAL GATE (bench/matx): six MaterialX materials on the shader
# ball, one a lobe class (diffuse, metal, coat, glass, sheen, subsurface),
# converted with --transfer and measured against the path traced frame under
# two skies, then held to bench/matx/baseline.csv: a TX relMSE more than 5%
# worse, or a mean ratio moved by more than 0.05, fails. The stages are built
# on the CPU under the build directory; a machine without MaterialX's
# resources or the autoshop sky, or a tree without a baseline, skips it.
find_program(ATHENEA_PYTHON3 python3)
if(ATHENEA_PYTHON3)
    add_test(NAME matx_gate
        COMMAND ${CMAKE_COMMAND} -E env MATX_BIN=$<TARGET_FILE:athenea>
                MATX_WORK=${CMAKE_CURRENT_BINARY_DIR}/matx/work MATX_OUT=${CMAKE_CURRENT_BINARY_DIR}/matx
                ${ATHENEA_PYTHON3} ${PROJECT_SOURCE_DIR}/bench/matx/compare_matx.py --gate)
    set_tests_properties(matx_gate PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        SKIP_RETURN_CODE 77
        TIMEOUT 3600
        LABELS "gpe;matx;slow")
    # WHAT ONLY THE MATERIAL CAN SAY (bench/matx/check_sampled.py): the
    # shader balls whose base colour a graph computes, a tiled map carries
    # or a coat colour tints -- brick, brass, wood, marble, onyx, copper -- keep
    # their colour against the path traced mesh, and the six above stay
    # where baseline.csv has them.
    add_test(NAME matx_sampled
        COMMAND ${CMAKE_COMMAND} -E env MATX_BIN=$<TARGET_FILE:athenea>
                MATX_WORK=${CMAKE_CURRENT_BINARY_DIR}/matx/work MATX_OUT=${CMAKE_CURRENT_BINARY_DIR}/matx
                ${ATHENEA_PYTHON3} ${PROJECT_SOURCE_DIR}/bench/matx/check_sampled.py)
    set_tests_properties(matx_sampled PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        SKIP_RETURN_CODE 77
        TIMEOUT 3600
        LABELS "gpe;matx;slow")
endif()

# A GLASS IS A SHEET BY ITS MESH: a pane modelled as one surface with a solid
# glass on it converts thin-walled, the closed glass ball solid
# (Converter::classifySheets), with nothing said per asset.
add_test(NAME mesh2splat_sheet_pane
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/tx/pane.usda --no-camera --resolution 64
            -o ${ATHENEA_TX_DIR}/pane_sheet.usdc)
set_tests_properties(mesh2splat_sheet_pane PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "Pane is sheet \\(thin-walled\\) glass"
    LABELS gpe)
add_test(NAME mesh2splat_sheet_pane_low
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/tx/pane_low.usda --no-camera --resolution 64
            -o ${ATHENEA_TX_DIR}/pane_low_sheet.usdc)
set_tests_properties(mesh2splat_sheet_pane_low PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_SETUP sheet_low
    PASS_REGULAR_EXPRESSION "wrote .*pane_low_sheet.usdc"
    LABELS gpe)
add_test(NAME sheet_glass_draws_whole
    COMMAND athenea_usd_tests "[sheet_draw]")
set_tests_properties(sheet_glass_draws_whole PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED sheet_low
    LABELS gpe)
# A path traced image's progress on the error stream: the line that says it holds its total, and none with --quiet.
add_test(NAME stage_progress
    COMMAND athenea stage ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --technique rt --size 96x54
            --path-samples 4 --path-total 8 -o ${ATHENEA_TX_DIR}/stage_progress.exr)
set_tests_properties(stage_progress PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "stage: 8 of 8 paths a pixel, pass [0-9]+"
    LABELS gpe)
add_test(NAME stage_progress_quiet
    COMMAND athenea stage ${CMAKE_CURRENT_SOURCE_DIR}/data/two_cards.usda --technique rt --size 96x54
            --path-samples 4 --path-total 8 --quiet -o ${ATHENEA_TX_DIR}/stage_progress_quiet.exr)
set_tests_properties(stage_progress_quiet PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FAIL_REGULAR_EXPRESSION "paths a pixel"
    LABELS gpe)
add_test(NAME mesh2splat_sheet_ball
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/lobes/glass.usda --no-camera --resolution 64
            -o ${ATHENEA_TX_DIR}/ball_sheet.usdc)
set_tests_properties(mesh2splat_sheet_ball PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "Ball is solid glass"
    LABELS gpe)

# A transfer baked in slices (--transfer-slice) finds the surface under every
# gaussian as one slice does: four slices of the paint ball, filtered. The
# count emitted moves with the device's arithmetic (96130 on Metal, 96078 on
# Vulkan), so the check is the baked share of it, not one total.
# THE EMISSION GROUPS' BAKED BOUNCE (mesh lights, stage E): a white ball beside
# a strip of mesh light on a red floor (tests/data/mesh_light_bleed.usda),
# converted with a TX transfer with and without the strip's layer, then drawn
# by a hidden case of the USD tests against the mesh path traced.
foreach(mode groups plain)
    set(flags --transfer --bake-samples 256 --bake-extra 0 --prim /World/Ball)
    if(mode STREQUAL "groups")
        list(APPEND flags --light-groups strip)
    endif()
    add_test(NAME mesh2splat_light_groups_${mode}
        COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/mesh_light_bleed.usda ${flags} --no-camera
                --resolution 192 -o ${ATHENEA_TX_DIR}/bleed_${mode}.usdc)
    set_tests_properties(mesh2splat_light_groups_${mode} PROPERTIES
        ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
        FIXTURES_SETUP bleed_clouds
        LABELS gpe)
endforeach()
add_test(NAME mesh_lights_baked_bounce
    COMMAND athenea_usd_tests "[.meshlights-bleed]")
set_tests_properties(mesh_lights_baked_bounce PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR};HDX_MSAA_SAMPLE_COUNT=1"
    FIXTURES_REQUIRED bleed_clouds
    LABELS gpe)
add_test(NAME mesh2splat_tx_sliced
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/tx/paint.usda --prim /World/Ball --transfer
            --bake-samples 16 --bake-extra 0 --transfer-slice 25000 --no-camera --resolution 192
            -o ${ATHENEA_TX_DIR}/paint_sliced.usdc)
set_tests_properties(mesh2splat_tx_sliced PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "transfer baked for 96[01][0-9][0-9] of 96[01][0-9][0-9] "
    LABELS gpe)
add_test(NAME tx_turned_transfer
    COMMAND athenea_usd_tests "[tx_turned]")
set_tests_properties(tx_turned_transfer PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED tx_clouds
    LABELS gpe)
# A TRANSFER BAKED OVER THE GAUSSIANS (athenea splat-transfer) against the one
# mesh2splat bakes over the meshes: the paint ball and its floor converted whole,
# baked again over the cloud, both drawn and compared by the hidden case.
add_test(NAME mesh2splat_whole_paint
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/tx/paint.usda --transfer --bake-samples 256
            --bake-extra 0 --no-camera --resolution 192 -o ${ATHENEA_TX_DIR}/paint_whole.usdc)
set_tests_properties(mesh2splat_whole_paint PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_SETUP splat_transfer_clouds
    LABELS gpe)
add_test(NAME splat_transfer_paint
    COMMAND athenea splat-transfer ${ATHENEA_TX_DIR}/paint_whole.usdc --prim /World/Splats
            -o ${ATHENEA_TX_DIR}/paint_whole_st.usdc)
set_tests_properties(splat_transfer_paint PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    DEPENDS mesh2splat_whole_paint
    FIXTURES_SETUP splat_transfer_clouds
    LABELS gpe)
add_test(NAME splat_transfer_renders_like_mesh2splat
    COMMAND athenea_usd_tests "[splat_transfer]")
set_tests_properties(splat_transfer_renders_like_mesh2splat PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED splat_transfer_clouds
    LABELS gpe)

add_test(NAME tx_conversions_render_like_the_mesh
    COMMAND athenea_usd_tests "[tx_conversion]")
set_tests_properties(tx_conversions_render_like_the_mesh PROPERTIES
    SKIP_RETURN_CODE 4
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_REQUIRED tx_clouds
    LABELS gpe)

# A CONVERSION MEASURED BY THE ENGINE ITSELF (task TX): two balls of two
# materials on a ground of a third (tests/data/validate), converted with a
# transfer one material at a time and each measured against the stage path
# traced over its own pixels.
add_test(NAME mesh2splat_validate
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/validate/two_balls.usda --transfer
            --bake-samples 64 --bake-extra 0 --resolution 96 --no-camera
            --validate ${CMAKE_CURRENT_BINARY_DIR}/validate --validate-size 192 108 --validate-paths 64)
set_tests_properties(mesh2splat_validate PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "validate: /World/Looks/Paint +[0-9]+ splats  relMSE.*validate: /World/Looks/Rubber +[0-9]+ splats  relMSE.*validate: wrote"
    LABELS gpe)

# WHAT A CONVERTED SURFACE COVERS: the planes of tests/data/coverage converted
# once (the fixture), then measured against the meshes they came from.
add_test(NAME mesh2splat_coverage
    COMMAND athenea mesh2splat ${CMAKE_CURRENT_SOURCE_DIR}/data/coverage/planes.usda --prim /Planes
            --no-bake --no-camera --resolution 512 -o ${CMAKE_CURRENT_BINARY_DIR}/coverage_planes.usdc)
set_tests_properties(mesh2splat_coverage PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    FIXTURES_SETUP coverage_planes
    LABELS gpe)
athenea_test(athenea_coverage_tests
    SOURCES usd/test_coverage.cpp
    LIBS athenea::usd
    LABELS gpe
    FIXTURES coverage_planes)
add_dependencies(athenea_coverage_tests hdAthenea athenea athenea_aofx_mesh2splat)
target_compile_definitions(athenea_coverage_tests PRIVATE
    ATHENEA_HYDRA_PLUGIN_DIR="${ATHENEA_HYDRA_PLUGIN_DIR}"
    ATHENEA_COVERAGE_STAGE="${CMAKE_CURRENT_SOURCE_DIR}/data/coverage/planes.usda"
    ATHENEA_COVERAGE_CLOUD="${CMAKE_CURRENT_BINARY_DIR}/coverage_planes.usdc")
target_compile_options(athenea_coverage_tests PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-deprecated-declarations;-Wno-double-promotion>")
set_target_properties(athenea_coverage_tests PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF
                      BUILD_RPATH "${SLANG_ROOT}/lib;${ATHENEA_USD_ROOT}/lib")

# One TBB in the process: OpenUSD's oneTBB, which OIDN (built without its CPU
# device) and everything else share.
add_test(NAME single_tbb COMMAND athenea info)
set_tests_properties(single_tbb PROPERTIES
    ENVIRONMENT "ATHENEA_SHADER_DIR=${ATHENEA_SHADER_OUTPUT_DIR}"
    PASS_REGULAR_EXPRESSION "tbb libraries  1 ")
# One name a module in the shader tree (cmake/CheckShaderImports.cmake says why).
add_test(NAME shader_imports_whole
    COMMAND ${CMAKE_COMMAND} -DSHADERS=${CMAKE_SOURCE_DIR}/shaders -P ${CMAKE_SOURCE_DIR}/cmake/CheckShaderImports.cmake)
# A DEVICE WITHOUT RAY TRACING skips what bakes: a bake is paths, the path
# tracer needs ray queries or a ray tracing pipeline (OptiX) over acceleration
# structures, and athenea refuses
# the bake on a device without them (CUDA without OptiX, as in WSL2) saying
# "has no ray tracing" -- which every test here reads as a skip, beside any
# skip it already reads. `athenea splat-transfer` bakes with ray queries
# alone and says "has no hardware ray tracing" where there are none.
get_directory_property(athenea_script_tests TESTS)
foreach(test IN LISTS athenea_script_tests)
    get_test_property(${test} SKIP_REGULAR_EXPRESSION skips)
    if(NOT skips)
        set(skips "")
    endif()
    list(APPEND skips "has no ray tracing" "has no hardware ray tracing")
    set_tests_properties(${test} PROPERTIES SKIP_REGULAR_EXPRESSION "${skips}")
endforeach()
