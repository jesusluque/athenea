# Copyright (c) 2026 jesus luque.
# Flexo digital twins (docs/SPEC.md of flexo, twin:api 1): a package's
# Function read from its USD. Links the engine's USD side for the stage.
athenea_add_module(twin
    SOURCES
        src/Reader.cpp
        src/Sha256.cpp
        src/Host.cpp
        src/Apply.cpp
        src/Physics.cpp
        src/Session.cpp
    PUBLIC_LIBS athenea::core athenea::usd
    PRIVATE_LIBS qjs nlohmann_json::nlohmann_json)

# MuJoCo, for a twin's bodies under real physics (the version kami and flexo
# run): its release's framework under ATHENEA_MUJOCO_ROOT. Without it the
# twins run kinematically and say so.
set(ATHENEA_MUJOCO_ROOT "$ENV{HOME}/tools/mujoco-4.1.0" CACHE PATH "Where mujoco.framework is")
if(APPLE AND EXISTS "${ATHENEA_MUJOCO_ROOT}/mujoco.framework")
    target_compile_options(athenea_twin PRIVATE "-F${ATHENEA_MUJOCO_ROOT}")
    target_link_options(athenea_twin PUBLIC "-F${ATHENEA_MUJOCO_ROOT}" "-Wl,-rpath,${ATHENEA_MUJOCO_ROOT}")
    target_link_libraries(athenea_twin PUBLIC "-framework mujoco")
    target_compile_definitions(athenea_twin PRIVATE ATHENEA_HAVE_MUJOCO=1)
    message(STATUS "twin: MuJoCo at ${ATHENEA_MUJOCO_ROOT}")
else()
    target_compile_definitions(athenea_twin PRIVATE ATHENEA_HAVE_MUJOCO=0)
    message(STATUS "twin: no MuJoCo (ATHENEA_MUJOCO_ROOT): twins run kinematically")
endif()

# The scripts the host loads travel beside the binaries, as the shaders do:
# <build>/twin, found through ATHENEA_TWIN_DIR or <exe>/../twin.
file(GLOB_RECURSE _twin_scripts CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/js/*.mjs"
     "${CMAKE_CURRENT_SOURCE_DIR}/js/*.js")
set(_twin_outputs)
foreach(_src IN LISTS _twin_scripts)
    file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}/js" "${_src}")
    set(_dst "${ATHENEA_BUILD}/twin/${_rel}")
    add_custom_command(OUTPUT "${_dst}" COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_src}" "${_dst}"
                       DEPENDS "${_src}" VERBATIM)
    list(APPEND _twin_outputs "${_dst}")
endforeach()
add_custom_target(athenea_twin_scripts ALL DEPENDS ${_twin_outputs})
add_dependencies(athenea_twin athenea_twin_scripts)
target_compile_options(athenea_twin PRIVATE "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-old-style-cast;-Wno-shadow;-Wno-cast-align;-Wno-deprecated-declarations;-Wno-double-promotion>")
set_target_properties(athenea_twin PROPERTIES CXX_VISIBILITY_PRESET default VISIBILITY_INLINES_HIDDEN OFF)
