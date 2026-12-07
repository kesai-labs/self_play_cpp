/* A tape environment's replayed agents at one frame, read where the tape has them (not in the reference).
 *
 * Included by sim.c after sim/fast_map.h and before sim/fast_observations.h and sim/fast_step.h. sim/replay_tape.h
 * points a SimTapeFrame at the frame block (sim/replay_store_format.h) a sub-environment is reset at or stepped to.
 * With it, it either
 *   - makes Agent structs of all the frame's replayed agents (sim_tape_frame_agent) for a step that runs the
 *     simulator's functions on them, or
 *   - hands the frame to the fast paths through the thread's context (SimFastEnv.tape_frame), which then read the
 *     replayed agents from the block's arrays and make an Agent of one only where the reference's own function for a
 *     pair of agents runs (sim/replay_tape.h, "The lean step").
 * Why what a block holds is the reference's agent: sim/replay_tape.h, "Why the results are the reference's" (2).
 */
#include "sim/replay_store_format.h"

/* A broken invariant of the tape code or a store that did not pass sim_replay_store_check_tape: a step has no way to
 * report it, and going on would train on garbage. */
__attribute__((noreturn, format(printf, 1, 2))) static void sim_tape_abort(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    fprintf(stderr, "sim: tape environment: ");
    vfprintf(stderr, format, arguments);
    fprintf(stderr, "\n");
    va_end(arguments);
    abort();
}

/* Which seconds_stopped a replayed agent has (sim_tape_frame_seconds_stopped). */
typedef enum SimTapePhase {
    SIM_TAPE_AT_RESET = 0, /* frame 0, after a reset */
    SIM_TAPE_BEFORE_STEP,  /* stepped to the frame, c_step's update of seconds_stopped still to come */
    SIM_TAPE_STEPPED       /* stepped to the frame, after that update */
} SimTapePhase;

struct SimTapeFrame {
    uint32_t scenario; /* for messages */
    uint32_t index;    /* the frame */
    uint32_t count;    /* replayed agents in it */
    uint32_t before_count; /* in the frame before (0 at frame 0) */
    SimTapePhase phase;
    float dt;          /* Drive.dt */
    /* The block's arrays: count entries each, in ascending track order, which is the reference's agent order; the
     * entries up to the next multiple of 16 are zero (SIM_REPLAY_NO_SLOT in the index arrays). */
    const float *x, *y, *z, *heading, *cos_heading, *sin_heading, *vx, *vy, *speed_signed;
    const float *length, *width, *height, *radius;
    const float *disp;           /* the distance to the previous pose: collision_check's other_disp */
    const uint16_t *track;
    const uint16_t *previous;    /* the agent's entry in the frame before, or SIM_REPLAY_NO_SLOT */
    const uint16_t *stopped_steps;
    const float *before_x, *before_y, *before_cos, *before_sin; /* the frame before: [before_count] */
    const unsigned char *track_types; /* the tape's agent types by track */
    const float *seconds;        /* [k]: seconds_stopped after k stopped steps, dt added k times */
    /* Where replayed agent j is an Agent when something reads it as one: entries[j], which is
     * env->agents[first_entry + j]. */
    Agent *entries;
    int first_entry;
    /* The lean step (sim/replay_tape.h): what the fast paths otherwise gather from the Drive at every step.
     * traffic: the scenario's traffic lights and stop signs (sim/fast_step.h sim_take_traffic_snapshot with
     * red_any_state), or NULL. tc_*: the scenario's traffic controls as the observation's scan reads them, and the
     * constants of the partner rows and of the reward coefficients (sim/fast_observations.h). */
    const SimTrafficSnapshot *traffic;
    const float *tc_mid_x, *tc_mid_y, *tc_mid_z;
    const int *tc_considered;
    const float *partner_row_divisors;
    const uint16_t *partner_row_capped;
    const float *coef_lo, *coef_denom;
};

/* Points the view at the tape's `frame`: tape, frames and track_types as sim/replay_store_format.h lays a tape out.
 * The fields below `first_entry` are the caller's. */
static void sim_tape_frame_point(SimTapeFrame *view, const SimReplayTapeHeader *tape, const SimReplayTapeFrame *frames,
                                 const unsigned char *track_types, uint32_t frame, SimTapePhase phase) {
    const unsigned char *base = (const unsigned char *) tape;
    const uint32_t count = frames[frame].count;
    view->scenario = tape->scenario;
    view->index = frame;
    view->count = count;
    view->phase = phase;
    view->track_types = track_types;
    /* an empty frame has no block: its arrays are never read (every loop over them runs to count) */
    const void *block = base + frames[frame].block_offset;
    view->x = sim_replay_block_floats(block, count, SIM_REPLAY_X);
    view->y = sim_replay_block_floats(block, count, SIM_REPLAY_Y);
    view->z = sim_replay_block_floats(block, count, SIM_REPLAY_Z);
    view->heading = sim_replay_block_floats(block, count, SIM_REPLAY_HEADING);
    view->cos_heading = sim_replay_block_floats(block, count, SIM_REPLAY_COS);
    view->sin_heading = sim_replay_block_floats(block, count, SIM_REPLAY_SIN);
    view->vx = sim_replay_block_floats(block, count, SIM_REPLAY_VX);
    view->vy = sim_replay_block_floats(block, count, SIM_REPLAY_VY);
    view->speed_signed = sim_replay_block_floats(block, count, SIM_REPLAY_SPEED_SIGNED);
    view->length = sim_replay_block_floats(block, count, SIM_REPLAY_LENGTH);
    view->width = sim_replay_block_floats(block, count, SIM_REPLAY_WIDTH);
    view->height = sim_replay_block_floats(block, count, SIM_REPLAY_HEIGHT);
    view->radius = sim_replay_block_floats(block, count, SIM_REPLAY_RADIUS);
    view->disp = sim_replay_block_floats(block, count, SIM_REPLAY_DISP);
    view->track = sim_replay_block_indices(block, count, SIM_REPLAY_TRACK);
    view->previous = sim_replay_block_indices(block, count, SIM_REPLAY_PREVIOUS);
    view->stopped_steps = sim_replay_block_indices(block, count, SIM_REPLAY_STOPPED_STEPS);
    /* the frame before, where a replayed agent's previous pose is (move_expert takes it from the log's frame before) */
    const uint32_t before_count = frame > 0 ? frames[frame - 1].count : 0;
    const void *before = before_count > 0 ? base + frames[frame - 1].block_offset : block;
    view->before_count = before_count;
    view->before_x = sim_replay_block_floats(before, before_count, SIM_REPLAY_X);
    view->before_y = sim_replay_block_floats(before, before_count, SIM_REPLAY_Y);
    view->before_cos = sim_replay_block_floats(before, before_count, SIM_REPLAY_COS);
    view->before_sin = sim_replay_block_floats(before, before_count, SIM_REPLAY_SIN);
}

/* Replayed agent j's seconds_stopped. The reference's c_step adds dt at every step at which an agent's speed is
 * below AGENT_STOPPED_SPEED_THRESHOLD and clears it otherwise; the block counts those steps in a row up to and
 * including its frame (stopped_steps). Before the frame's own update the value is that of one step less, and the
 * update itself is c_step's statement on the frame's speed. */
static inline float sim_tape_frame_seconds_stopped(const SimTapeFrame *frame, uint32_t j) {
    const uint32_t stopped = frame->stopped_steps[j];
    if (stopped > frame->index) {
        sim_tape_abort("scenario %u frame %u entry %u stood for %u steps", frame->scenario, frame->index, j, stopped);
    }
    if (frame->phase == SIM_TAPE_AT_RESET) {
        return frame->seconds[stopped];
    }
    const float before = frame->seconds[stopped > 0 ? stopped - 1 : stopped];
    if (frame->phase == SIM_TAPE_BEFORE_STEP) {
        return before;
    }
    /* update_agent_speed: the speed is the absolute value of the signed speed */
    return fabsf(frame->speed_signed[j]) < AGENT_STOPPED_SPEED_THRESHOLD ? before + frame->dt : 0.0f;
}

/* Replayed agent j of the frame into `agent`, as the reference's agent is at that frame: what set_start_position
 * (frame 0) or move_expert leaves, and seconds_stopped by the view's phase. What a replayed agent holds besides its
 * frame's state (sim_valid, the controller: sim_vec_env_create_tape) is the entry's own and stays. */
static void sim_tape_frame_agent(const SimTapeFrame *frame, uint32_t j, Agent *agent) {
    agent->id = frame->track[j];
    agent->type = frame->track_types[frame->track[j]];
    agent->sim_x = frame->x[j];
    agent->sim_y = frame->y[j];
    agent->sim_z = frame->z[j];
    agent->sim_heading = frame->heading[j];
    agent->cos_heading = frame->cos_heading[j];
    agent->sin_heading = frame->sin_heading[j];
    agent->sim_vx = frame->vx[j];
    agent->sim_vy = frame->vy[j];
    agent->sim_speed = fabsf(frame->speed_signed[j]); /* update_agent_speed: the signed speed is copysignf(speed, ..) */
    agent->sim_speed_signed = frame->speed_signed[j];
    agent->sim_length = frame->length[j];
    agent->sim_width = frame->width[j];
    agent->sim_height = frame->height[j];
    agent->radius = frame->radius[j];
    const uint32_t from = frame->previous[j];
    if (from == SIM_REPLAY_NO_SLOT) {
        /* not valid one frame earlier (or frame 0): copy_pose_to_prev */
        agent->prev_x = frame->x[j];
        agent->prev_y = frame->y[j];
        agent->prev_cos_heading = frame->cos_heading[j];
        agent->prev_sin_heading = frame->sin_heading[j];
    } else {
        if (from >= frame->before_count) {
            sim_tape_abort("scenario %u frame %u entry %u names entry %u of a frame with %u", frame->scenario,
                           frame->index, j, from, frame->before_count);
        }
        agent->prev_x = frame->before_x[from];
        agent->prev_y = frame->before_y[from];
        agent->prev_cos_heading = frame->before_cos[from];
        agent->prev_sin_heading = frame->before_sin[from];
    }
    agent->seconds_stopped = sim_tape_frame_seconds_stopped(frame, j);
}
