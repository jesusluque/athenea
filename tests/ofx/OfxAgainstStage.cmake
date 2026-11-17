# Copyright (c) 2026 jesus luque.
#
# The OpenFX node's frame against `athenea stage`'s, through the same stage
# camera: the host without planes (athenea_ofx_host, as Nuke) renders the node,
# `athenea stage` renders the stage, and `athenea compare` (the device's
# Measure) says how far apart they are. Fails past MAX_P99 8-bit code values.
#
#   cmake -DHOST=... -DBUNDLE_DIR=... -DATHENEA=... -DSTAGE=... -DCAMERA=...
#         -DTECHNIQUE=raster|rt -DPATHS=n -DOUT=dir -DMAX_P99=n -P OfxAgainstStage.cmake
file(MAKE_DIRECTORY "${OUT}")
set(_node "${OUT}/node_${TECHNIQUE}.exr")
set(_stage "${OUT}/stage_${TECHNIQUE}.exr")
if(TECHNIQUE STREQUAL "rt")
    set(_index 1)
else()
    set(_index 0)
endif()
execute_process(
    COMMAND "${HOST}" --bundle-dir "${BUNDLE_DIR}" --width 320 --height 180 --frame 0 --out "${_node}"
            "cloud=${STAGE}" "stage_camera=${CAMERA}" "technique=${_index}" "render_paths=${PATHS}"
    RESULT_VARIABLE _code OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(NOT _code EQUAL 0 OR NOT EXISTS "${_node}")
    message(FATAL_ERROR "the node did not render (${_code}):\n${_out}\n${_err}")
endif()
execute_process(
    COMMAND "${ATHENEA}" stage "${STAGE}" --camera "${CAMERA}" --size 320x180 --technique "${TECHNIQUE}"
            --path-total "${PATHS}" -o "${_stage}"
    RESULT_VARIABLE _code OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(NOT _code EQUAL 0)
    message(FATAL_ERROR "athenea stage failed (${_code}):\n${_out}\n${_err}")
endif()
execute_process(COMMAND "${ATHENEA}" compare "${_node}" "${_stage}"
                RESULT_VARIABLE _code OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
string(REGEX MATCH "8-bit +p99 ([0-9]+) +max ([0-9]+)" _found "${_out}")
if(NOT _found)
    message(FATAL_ERROR "athenea compare said no p99:\n${_out}\n${_err}")
endif()
message(STATUS "node against stage, ${TECHNIQUE}: 8-bit p99 ${CMAKE_MATCH_1}, max ${CMAKE_MATCH_2}")
if(CMAKE_MATCH_1 GREATER MAX_P99)
    message(FATAL_ERROR "the node's frame is ${CMAKE_MATCH_1} code values off athenea stage's at the 99th percentile")
endif()
