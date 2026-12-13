# Copyright (c) 2026 jesus luque.
add_subdirectory(athenea)
add_subdirectory(athenea-mcp)
# Against Blender's OpenUSD on Linux neither program links, and neither would
# load if it did (cmake/BlenderUsd.cmake): they stay targets, outside `all`.
if(ATHENEA_BLENDER_NO_PROGRAMS)
    set_target_properties(athenea athenea-mcp PROPERTIES EXCLUDE_FROM_ALL ON)
endif()
