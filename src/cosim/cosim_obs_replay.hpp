// The co-sims' observation replay: the port of PufferDrive opengigaflow/ocean/cosim/obs_replay.py (ObsReplayCapture)
// for a shadow env's one policy agent. Every planning step: the simulator's frame (before the step), the observation
// row the policy saw (clipped to +-100), the action the shadow env executes and the policy's outputs. Written once as
// <stem>.replay.zlib (and <stem>.html, the viewer page) with only the road elements within 250 m of the ego's path
// (whole-city bins), in the reference's bytes (src/eval/eval_replay.hpp writes them).
//
// Used by the CARLA shadow ego (cosim_shadow.hpp, no ghost) and the nuPlan planner (nuplan_planner.hpp, the logged
// ego as the ghost).
//
// Not in the reference: parts. A frame of a whole-city scenario is 71 KB in memory and in the browser (Town13: 150
// agent slots, 3,521 traffic controls), so a capture holds max_steps frames at most. The shadow ego keeps a longer
// route as consecutive files of max_steps frames each (cosim_obs_replay_restart, the `part` of cosim_obs_replay_write):
// part 1 is the reference's file with the reference's name, part k from 2 on is <stem>.replay.part<k>.zlib.
//
// Not in the reference: the compact capture (cosim_obs_replay_compact), which the CARLA job scripts ask for
// (COSIM_OBS_HTML_COMPACT=50) so that a route is one file. Of those 71 KB it keeps: of the agent slots the leading
// ones in use (the shadow ego has the ego in slot 0 and a tick's M partners in slots 1 to M, in the order the agent
// sends them, which is nearest first, and parks the others 1,000 km away, where the full capture writes them as
// agents too), the ego's and those of the first n partners at most (a Town13 tick has 15 partners on average
// without the parked cars and up to all 149 with them: jobs 14799 and 14956), and of the traffic controls those
// within 250 m of the route (150 and 264 of Town13's 3,521 on routes 13 and 0). The file is the viewer's format
// unchanged, with fewer slots: as many agent slots as the fullest frame keeps (a slot a frame does not use is all
// zero, which the viewer reads as no agent) and the kept controls as the scenario's. A tick is then 3 KB of the
// policy's outputs plus 312 bytes per agent slot and 6 per control. The observation rows are the policy's own in
// either capture: a partner the limit leaves out is missing in the page's view of the world, not in what the page
// shows of the policy's input.
#pragma once

#include "cosim/cosim_policy.hpp"
#include "eval/eval_replay.hpp"
#include "sim/sim_api.h"

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace spc {

// The frames of a compact capture: of frame k the rows of its agent_slots[k] leading agent slots, and of the kept
// traffic controls, one frame after the other.
struct CosimCompactFrames {
    std::vector<int> traffic_kept;     // the scenario's traffic controls a frame keeps: their indices, ascending
    int max_agent_slots = 0;           // the leading agent slots a frame keeps at most: the ego's and max_partners'
    std::vector<int32_t> agent_slots;  // [frames]: the leading agent slots frame k keeps, 1 at least (the ego's)
    std::vector<float> agent_f32, metrics_f32, goals_f32, rewards_f32, coefs_f32;  // [sum of agent_slots][fields]
    std::vector<int32_t> agent_i32;    // [sum of agent_slots][fields]
    std::vector<int16_t> traffic_i16;  // [frames][traffic_kept][fields]
    std::vector<int16_t> traffic_frame;  // scratch: one frame of all the scenario's controls
};

struct CosimObsReplay {
    // The scenario and, of a full capture, the simulator's frames of sub-environment 0. Of a compact capture only
    // frame_count counts here: the frames are in `compact` and the capacities are the scenario's, not the file's.
    EvalReplayCapture env;
    EvalReplayPolicy policy;   // the policy's per-frame outputs
    int max_steps = 0;         // frames kept at most (obs_html_max_steps)
    std::optional<CosimCompactFrames> compact;  // set: a compact capture
};

// ObsReplayCapture.__init__: the scenario of the shadow env's sub-environment 0 and the frame capacities.
CosimObsReplay cosim_obs_replay_begin(const SimVecEnv *vec, int num_goals, int max_steps);

// Makes a capture without frames compact: it keeps the traffic controls whose stop line has an end within margin_m
// of one of route_xy's points (the bin frame; the route the ego is to drive: what it leaves by 30 m ends the run),
// and of a frame's agent slots in use the ego's and those of its first max_partners partners (1 at least).
void cosim_obs_replay_compact(CosimObsReplay &replay, std::span<const std::array<float, 2>> route_xy, float margin_m,
                              int max_partners);

// capture: one frame; nothing once max_steps frames are held. agent_slots_in_use: the leading agent slots this
// frame uses (1 to the scenario's agents), of which a compact capture keeps its max_agent_slots at most; a full
// capture keeps every slot and ignores it.
void cosim_obs_replay_capture(CosimObsReplay &replay, const SimVecEnv *vec, std::span<const float> observation_row,
                              const std::array<float, 2> &action, const CosimPolicyStep &step,
                              int agent_slots_in_use = 0);

// The files of a route's part (1-based): <stem>.replay.zlib and <stem>.html for part 1, <stem>.replay.part<k>.zlib
// and <stem>_part<k>.html for part k from 2 on. The later parts' replays do not end in ".replay.zlib", so that what
// lists a route folder's attempts by that suffix (carla_run_layout.py raw_attempt_stems) sees one file per attempt.
std::string cosim_obs_replay_file(const std::string &stem, int part);
std::string cosim_obs_replay_page_file(const std::string &stem, int part);

// write: the part's replay file, and its page with render_html; returns the last path written. obs_dim: the
// observation row's float count. ghost: the logged trajectory, row k = frame k's [x, y, heading, length, width] in
// the bin frame (frames past its end stay zero); nullptr: no explicit ghost.
std::expected<std::string, std::string> cosim_obs_replay_write(const CosimObsReplay &replay,
                                                               const SimEnvConfig &env_config, int obs_dim,
                                                               const std::string &stem, bool render_html,
                                                               const std::vector<std::array<float, 5>> *ghost,
                                                               int part = 1);

// The next part of a long route: drops the frames (and frees their memory) and keeps the scenario, the capacities,
// max_steps and, of a compact capture, the kept traffic controls, so that the next capture is the next part's
// frame 0.
void cosim_obs_replay_restart(CosimObsReplay &replay);

}  // namespace spc
