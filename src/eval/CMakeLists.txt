# eval: the self-play evaluation in C++ (spc_eval). See README.md for the map to the reference's Python evaluation.
# spc_eval_report and spc_eval_config need no GPU; spc_eval_runner runs the policy.
spc_add_library(spc_eval_report
    SOURCES
        eval_report.cpp
    LIBS spc_base spc_sim spc_io)
spc_add_library(spc_eval_config
    SOURCES
        eval_config.cpp
    LIBS spc_config spc_env spc_eval_report)
# The replay pages: the viewer's two HTML templates (viz_replay_page.html, viz_gallery.html: the reference's, byte for
# byte), embedded at build time as C++ literals (embed_viz_templates.cmake), and zlib for the replay stream.
set(SPC_VIZ_PAGE "${CMAKE_CURRENT_SOURCE_DIR}/viz_replay_page.html")
set(SPC_VIZ_GALLERY "${CMAKE_CURRENT_SOURCE_DIR}/viz_gallery.html")
set(SPC_VIZ_TEMPLATES "${CMAKE_BINARY_DIR}/generated/eval/eval_viz_templates.hpp")
add_custom_command(
    OUTPUT "${SPC_VIZ_TEMPLATES}"
    COMMAND "${CMAKE_COMMAND}" -DPAGE=${SPC_VIZ_PAGE} -DGALLERY=${SPC_VIZ_GALLERY} -DOUTPUT=${SPC_VIZ_TEMPLATES}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_viz_templates.cmake"
    DEPENDS "${SPC_VIZ_PAGE}" "${SPC_VIZ_GALLERY}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_viz_templates.cmake"
    COMMENT "Embedding the replay viewer's templates (src/eval/viz_*.html)"
    VERBATIM)
add_custom_target(spc_eval_viz_templates DEPENDS "${SPC_VIZ_TEMPLATES}")
find_package(ZLIB REQUIRED)
spc_add_library(spc_eval_replay
    SOURCES
        eval_replay.cpp
    LIBS spc_eval_report spc_env spc_io ZLIB::ZLIB)
add_dependencies(spc_eval_replay spc_eval_viz_templates)
target_include_directories(spc_eval_replay PUBLIC "${CMAKE_BINARY_DIR}/generated")
if(NOT TARGET spc_ppo)
    return()
endif()
spc_add_library(spc_eval_runner
    SOURCES
        eval_runner.cpp
    LIBS spc_eval_config spc_eval_report spc_eval_replay spc_ppo)
