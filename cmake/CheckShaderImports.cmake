# Copyright (c) 2026 jesus luque.
# One name a module: every `import` in the shader tree names its module whole
# (`import athenea.rt.rt_common;`), never bare (`import rt_common;`). Slang
# tells two spellings of one module apart by name and makes them one only by
# the file they were found at, which Slang's binary modules, kept in a folder
# of their own, are not found at: a module then loads twice and every name it
# brings is ambiguous. Run as a test: cmake -DSHADERS=<dir> -P this file.
file(GLOB_RECURSE sources "${SHADERS}/*.slang")
set(bare "")
foreach(source IN LISTS sources)
    # Bare (no dot), or by a path in a string.
    file(STRINGS "${source}" lines
         REGEX "^[ \t]*(public[ \t]+|__exported[ \t]+)?import[ \t]+([A-Za-z0-9_]+[ \t]*;|\")")
    foreach(line IN LISTS lines)
        string(APPEND bare "\n  ${source}: ${line}")
    endforeach()
endforeach()
if(bare)
    message(FATAL_ERROR "imports that do not name their module whole:${bare}")
endif()
list(LENGTH sources count)
message(STATUS "${count} shader files, every import whole")
