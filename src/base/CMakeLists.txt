# base: small utilities shared by every module (fail-fast checks). Header-only so far.
add_library(spc_base INTERFACE)
target_link_libraries(spc_base INTERFACE spc_options)
