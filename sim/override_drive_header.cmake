# Writes the drive.h that sim.c compiles: sim/drive/drive.h with the definitions of the functions that
# sim/fast_observations.h replaces renamed to <name>_reference, and a prototype of <name> in front of each, on the
# same line (line numbers stay those of sim/drive/drive.h). Every caller inside the header then reaches the
# replacement, and the reference's own code stays available under the new name: the replacement falls back to it, and
# tests/env/test_fast_observations.cpp compares the two bit for bit.
#
#   cmake -DINPUT=<sim/drive/drive.h> -DOUTPUT=<build dir>/drive.h -P override_drive_header.cmake
#
# sim/drive/drive.h itself is not edited by this step. Each definition is found by its exact first line and must
# occur exactly once: when an edit of drive.h changes a signature, the build stops here instead of silently compiling
# the original function.
if(NOT INPUT OR NOT OUTPUT)
    message(FATAL_ERROR "usage: cmake -DINPUT=<drive.h> -DOUTPUT=<generated drive.h> -P override_drive_header.cmake")
endif()
file(READ "${INPUT}" content)

# Replaces the one occurrence of `definition_start` (a whole line start, given with its leading newline) by
# `prototype` and the renamed start.
function(override_definition definition_start prototype renamed_start)
    string(FIND "${content}" "${definition_start}" first)
    string(FIND "${content}" "${definition_start}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "override_drive_header: expected exactly one definition starting with\n"
                            "${definition_start}\nin ${INPUT}. The reference changed: re-check sim/fast_observations.h.")
    endif()
    string(REPLACE "${definition_start}" "\n${prototype} ${renamed_start}" content "${content}")
    set(content "${content}" PARENT_SCOPE)
endfunction()

override_definition(
    "\nstatic void compute_observations(Drive *env) {"
    "static void compute_observations(Drive *env);"
    "static void compute_observations_reference(Drive *env) {")
# sim/fast_step.h
override_definition(
    "\nstatic void update_agent_z(Drive *env, Agent *agent) {"
    "static void update_agent_z(Drive *env, Agent *agent);"
    "static void update_agent_z_reference(Drive *env, Agent *agent) {")
override_definition(
    "\nstatic int collision_check(Drive *env, int agent_idx) {"
    "static int collision_check(Drive *env, int agent_idx);"
    "static int collision_check_reference(Drive *env, int agent_idx) {")
override_definition(
    "\nstatic void find_lane_and_offroad(\n"
    "static void find_lane_and_offroad(Drive *env, Agent *agent, int cell_idx, bool *is_offroad_out, int *lane_idx_out, int *lane_seg_idx_out, float *signed_lane_distance_out, float *lane_heading_out);"
    "static void find_lane_and_offroad_reference(\n")
override_definition(
    "\nstatic bool check_red_light_violation(Drive *env, int agent_idx) {"
    "static bool check_red_light_violation(Drive *env, int agent_idx);"
    "static bool check_red_light_violation_reference(Drive *env, int agent_idx) {")
override_definition(
    "\nstatic bool update_stop_sign_state(Drive *env, int agent_idx) {"
    "static bool update_stop_sign_state(Drive *env, int agent_idx);"
    "static bool update_stop_sign_state_reference(Drive *env, int agent_idx) {")
# sim/fast_step.h: the latch's fresh mark of the red-light rule by lane (SimFastEnv.red_light_rule)
override_definition(
    "\nstatic void reset_agent_state(Agent *agent) {"
    "static void reset_agent_state(Agent *agent);"
    "static void reset_agent_state_reference(Agent *agent) {")
# sim/fast_step.h: retire_at_route_end and truncate_at_route_end of the tape environments
override_definition(
    "\nstatic bool generate_new_goals_from_route(Drive *env, Agent *agent) {"
    "static bool generate_new_goals_from_route(Drive *env, Agent *agent);"
    "static bool generate_new_goals_from_route_reference(Drive *env, Agent *agent) {")
override_definition(
    "\nstatic void compute_rewards(Drive *env, int i) {"
    "static void compute_rewards(Drive *env, int i);"
    "static void compute_rewards_reference(Drive *env, int i) {")
override_definition(
    "\nvoid c_step(Drive *env) {"
    "void c_step(Drive *env);"
    "static void c_step_reference(Drive *env) {")

file(WRITE "${OUTPUT}" "${content}")
