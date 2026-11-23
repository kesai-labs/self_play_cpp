# eval/: the evaluation code of the reference (a Python package with its launchers), copied and adapted for this
# trainer's models. Nothing is compiled here; the two tests check the copy.

# ---- eval/ is what its inventory says: verbatim files byte-identical to the reference commit, the simulator headers
# byte-identical to sim/drive (tools/check_eval_drift.sh, read-only git calls).
add_test(NAME eval_drift_check COMMAND "${CMAKE_SOURCE_DIR}/tools/check_eval_drift.sh" "${SPC_REFERENCE_ROOT}")
set_tests_properties(eval_drift_check PROPERTIES LABELS "cpu;parity" TIMEOUT 120)

# ---- The copy's own tests (pytest): the reference's tests of the copied modules and the tests of what was changed
# for this trainer (eval/tests/spc). They need a Python environment that can run the package: the reference's
# .venv, used as it is (tools/run_eval_tests.sh; exit code 77 = no such environment, the test is skipped). Not in
# sanitizer builds: no code of this build runs in them.
if(NOT SPC_SANITIZER)
    add_test(NAME eval_python_tests
             COMMAND "${CMAKE_SOURCE_DIR}/tools/run_eval_tests.sh" "${SPC_REFERENCE_ROOT}/.venv/bin/python")
    set_tests_properties(eval_python_tests PROPERTIES
        LABELS "gpu;parity" TIMEOUT 900 SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
