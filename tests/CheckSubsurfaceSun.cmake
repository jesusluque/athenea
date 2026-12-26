# Copyright (c) 2026 jesus luque.
#
# A sun is counted once on a part that scatters inside, by the raster's kept
# terms too (splatTransferViewless): the marble cube mesh2splat_subsurface_energy
# baked, under a dark sky with a 5-degree sun (data/sun_sky.exr), drawn with
# its subsurface table and with the table's weight made 0. With the table the
# sun's direct diffuse is gone from the lit faces and only the transfer brings
# it, so the frame is darker; the same frame twice means the table was not read.
#
#   cmake -DATHENEA=<binary> -DCLOUD=<marble_cube.usdc> -DSKY=<sun_sky.exr>
#         -DOUT=<dir> -P CheckSubsurfaceSun.cmake
file(MAKE_DIRECTORY "${OUT}")
foreach(case "table;" "empty;over \"Splats\" { float[] primvars:athenea:splat:subsurfaceWeights = [0] }")
    list(GET case 0 name)
    list(LENGTH case n)
    set(override "")
    if(n GREATER 1)
        list(GET case 1 override)
    endif()
    file(WRITE "${OUT}/sun_${name}.usda" "#usda 1.0
(
    defaultPrim = \"World\"
    metersPerUnit = 1
    upAxis = \"Y\"
)
def Xform \"World\"
{
    def \"Cube\" (
        prepend references = @${CLOUD}@
    )
    {
        ${override}
    }
    def Camera \"Cam\"
    {
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = 36
        float2 clippingRange = (0.001, 10)
        matrix4d xformOp:transform = ( (0.624695, 0, -0.780869, 0), (-0.331295, 0.905539, -0.265036, 0), (0.707107, 0.424264, 0.565685, 0), (0.05, 0.03, 0.04, 1) )
        uniform token[] xformOpOrder = [\"xformOp:transform\"]
    }
    def DomeLight \"Dome\"
    {
        float inputs:intensity = 1
        asset inputs:texture:file = @${SKY}@
        token inputs:texture:format = \"latlong\"
    }
}
")
    execute_process(COMMAND "${ATHENEA}" stage "${OUT}/sun_${name}.usda" --camera /World/Cam --size 128x128 --frames 2
                            -o "${OUT}/sun_${name}.exr"
                    OUTPUT_VARIABLE printed ERROR_VARIABLE printed RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "athenea stage sun_${name}.usda failed (${status}):\n${printed}")
    endif()
    if(NOT printed MATCHES "a sun at")
        message(FATAL_ERROR "no sun found in data/sun_sky.exr:\n${printed}")
    endif()
endforeach()
execute_process(COMMAND "${ATHENEA}" compare "${OUT}/sun_table.exr" "${OUT}/sun_empty.exr"
                OUTPUT_VARIABLE printed RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "athenea compare failed (${status}):\n${printed}")
endif()
string(REGEX MATCH "image +mean ([0-9.]+) ([0-9.]+)" image "${printed}")
set(withTable "${CMAKE_MATCH_2}")
string(REGEX MATCH "reference +mean ([0-9.]+) ([0-9.]+)" reference "${printed}")
set(without "${CMAKE_MATCH_2}")
if(withTable STREQUAL "" OR without STREQUAL "")
    message(FATAL_ERROR "could not read the means:\n${printed}")
endif()
# CMake has no floating point arithmetic: each mean as an integer of
# nanounits, then with the table under 0.95 of without, as 20 a < 19 b.
function(nano value out)
    string(REGEX MATCH "^([0-9]*)\\.?([0-9]*)$" ignored "${value}")
    set(whole "${CMAKE_MATCH_1}")
    set(fraction "${CMAKE_MATCH_2}000000000")
    string(SUBSTRING "${fraction}" 0 9 fraction)
    string(REGEX REPLACE "^0+" "" fraction "${fraction}")
    if(whole STREQUAL "")
        set(whole 0)
    endif()
    if(fraction STREQUAL "")
        set(fraction 0)
    endif()
    math(EXPR n "${whole} * 1000000000 + ${fraction}")
    set(${out} ${n} PARENT_SCOPE)
endfunction()
nano("${withTable}" a)
nano("${without}" b)
math(EXPR lhs "${a} * 20")
math(EXPR rhs "${b} * 19")
if(NOT lhs LESS rhs)
    message(FATAL_ERROR "the subsurface table did not take the sun down: green mean ${withTable} with it, "
                        "${without} without (wanted under 0.95 of it)\n${printed}")
endif()
message(STATUS "green mean ${withTable} with the table, ${without} without")
