# Tests of src/io. Every test executable gets its own scratch directory in the build tree (SPC_TEST_OUTPUT_DIR),
# so the presets and parallel ctest runs never share files. Tests labelled parity read tests/golden/io/
# (regenerate with tools/make_io_golden.py, see src/io/README.md).
function(spc_add_io_test name)
    cmake_parse_arguments(ARG "" "" "LABELS" ${ARGN})
    spc_add_test(${name} SOURCES ${name}.cpp LIBS spc_io LABELS ${ARG_LABELS})
    target_compile_definitions(${name} PRIVATE SPC_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/${name}_output")
endfunction()

spc_add_io_test(test_json LABELS cpu)
spc_add_io_test(test_crc32c LABELS cpu)
spc_add_io_test(test_file_util LABELS cpu)
spc_add_io_test(test_safetensors LABELS cpu)
spc_add_io_test(test_safetensors_golden LABELS cpu parity)
spc_add_io_test(test_tensorboard_writer LABELS cpu)
spc_add_io_test(test_tensorboard_golden LABELS cpu parity)
spc_add_io_test(test_jsonl_writer LABELS cpu)
spc_add_io_test(test_python_text LABELS cpu)

# Command-line helper for the manual Python cross-checks (tools/check_io_with_python.py,
# tools/verify_checkpoint_roundtrip.sh); not a test.
spc_add_executable(spc_io_tool SOURCES io_tool.cpp LIBS spc_io)
