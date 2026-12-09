#include "cosim/cosim_obs_replay.hpp"

#include "env/eval_worker.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>

namespace spc {

namespace {

constexpr float kObsClip = 100.0f;          // obs_replay.py OBS_CLIP: parked slots carry ~5e3 goal offsets
constexpr float kRoadCropMarginM = 250.0f;  // obs_replay.py ROAD_CROP_MARGIN_M

}  // namespace

CosimObsReplay cosim_obs_replay_begin(const SimVecEnv *vec, int num_goals, int max_steps) {
    CosimObsReplay replay;
    replay.env.scenario = eval_replay_scenario_of(vec, 0);
    replay.env.agent_capacity = replay.env.scenario.num_total_agents;
    replay.env.traffic_capacity = std::max(static_cast<int>(replay.env.scenario.traffic.size()), 1);
    replay.env.goal_slots = num_goals;
    replay.max_steps = max_steps;
    return replay;
}

void cosim_obs_replay_capture(CosimObsReplay &replay, const SimVecEnv *vec, std::span<const float> observation_row,
                              const std::array<float, 2> &action, const CosimPolicyStep &step) {
    if (replay.env.frame_count >= replay.max_steps) return;
    eval_replay_append_frame(vec, 0, replay.env);
    EvalReplayPolicy &policy = replay.policy;
    for (float value : observation_row) policy.observations_f32.push_back(std::clamp(value, -kObsClip, kObsClip));
    policy.raw_action.insert(policy.raw_action.end(), action.begin(), action.end());
    policy.action_index.push_back(step.action_index);
    policy.value.push_back(step.value);
    policy.entropy.push_back(step.entropy);
    policy.policy_probs.insert(policy.policy_probs.end(), step.probs.begin(), step.probs.end());
    policy.class_count = static_cast<int>(step.probs.size());
    for (const CosimPoolCounts &pool : step.pools) {
        auto existing = std::find_if(policy.pools.begin(), policy.pools.end(),
                                     [&](const EvalReplayPolicy::Pool &p) { return p.name == pool.name; });
        if (existing == policy.pools.end()) {
            existing = policy.pools.insert(policy.pools.end(), {pool.name, static_cast<int>(pool.counts.size()), {}});
        }
        existing->counts.insert(existing->counts.end(), pool.counts.begin(), pool.counts.end());
    }
    policy.frame_count += 1;
}

std::string cosim_obs_replay_file(const std::string &stem, int part) {
    return part <= 1 ? stem + ".replay.zlib" : std::format("{}.replay.part{}.zlib", stem, part);
}

std::string cosim_obs_replay_page_file(const std::string &stem, int part) {
    return part <= 1 ? stem + ".html" : std::format("{}_part{}.html", stem, part);
}

void cosim_obs_replay_restart(CosimObsReplay &replay) {
    CosimObsReplay next;
    next.env.scenario = std::move(replay.env.scenario);
    next.env.agent_capacity = replay.env.agent_capacity;
    next.env.traffic_capacity = replay.env.traffic_capacity;
    next.env.goal_slots = replay.env.goal_slots;
    next.env.active_agent_offset = replay.env.active_agent_offset;
    next.max_steps = replay.max_steps;
    replay = std::move(next);  // the frames' vectors are replaced, which frees them
}

std::expected<std::string, std::string> cosim_obs_replay_write(const CosimObsReplay &replay,
                                                               const SimEnvConfig &env_config, int obs_dim,
                                                               const std::string &stem, bool render_html,
                                                               const std::vector<std::array<float, 5>> *ghost,
                                                               int part) {
    EvalReplayPolicy policy = replay.policy;
    policy.agent_count = 1;
    policy.raw_action_width = 2;
    policy.clipped_action = policy.raw_action;  // replay["clipped_action"] = replay["raw_action"]
    policy.obs_dim = obs_dim;
    policy.action_type = "discrete";
    const int frames = replay.env.frame_count;
    if (ghost != nullptr) {
        // ghost[:min(frames, len(trajectory)), 0] = trajectory: one slot (the ego), [frames][1][5]
        std::vector<float> ghost_f32(static_cast<size_t>(frames) * 5, 0.0f);
        const size_t rows = std::min(static_cast<size_t>(frames), ghost->size());
        for (size_t frame = 0; frame < rows; ++frame) {
            std::copy((*ghost)[frame].begin(), (*ghost)[frame].end(), ghost_f32.begin() + static_cast<std::ptrdiff_t>(frame * 5));
        }
        policy.ghost_f32 = std::move(ghost_f32);
    }
    // _cropped_scenario: the road elements within 250 m of the ego's driven positions (agent 0's x, y per frame)
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    const size_t agent_stride = static_cast<size_t>(replay.env.agent_capacity * fields.agent_f32);
    float lo_x = replay.env.agent_f32[0], lo_y = replay.env.agent_f32[1], hi_x = lo_x, hi_y = lo_y;
    for (int frame = 0; frame < frames; ++frame) {
        const float fx = replay.env.agent_f32[static_cast<size_t>(frame) * agent_stride];
        const float fy = replay.env.agent_f32[static_cast<size_t>(frame) * agent_stride + 1];
        lo_x = std::min(lo_x, fx);
        lo_y = std::min(lo_y, fy);
        hi_x = std::max(hi_x, fx);
        hi_y = std::max(hi_y, fy);
    }
    lo_x -= kRoadCropMarginM;
    lo_y -= kRoadCropMarginM;
    hi_x += kRoadCropMarginM;
    hi_y += kRoadCropMarginM;
    EvalReplayCapture cropped = replay.env;
    cropped.scenario.roads.clear();
    for (const EvalReplayScenario::Road &road : replay.env.scenario.roads) {
        if (road.x.empty() || road.y.empty()) continue;
        const auto [min_x, max_x] = std::minmax_element(road.x.begin(), road.x.end());
        const auto [min_y, max_y] = std::minmax_element(road.y.begin(), road.y.end());
        if (*max_x >= lo_x && *min_x <= hi_x && *max_y >= lo_y && *min_y <= hi_y) cropped.scenario.roads.push_back(road);
    }
    SimEnvConfig header_config = env_config;
    header_config.init_step = 0;  // the co-sim's env_cfg has no init_step
    const std::vector<uint8_t> payload = eval_replay_compressed(cropped, policy, header_config);
    std::error_code error;
    std::filesystem::create_directories(std::filesystem::path(stem).parent_path(), error);
    const std::string replay_file = cosim_obs_replay_file(stem, part);
    {
        std::ofstream file(replay_file, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!file) return std::unexpected(std::format("{}: write failed", replay_file));
    }
    if (!render_html) return replay_file;
    const std::string page_file = cosim_obs_replay_page_file(stem, part);
    if (auto page = eval_write_replay_page(page_file, payload); !page) return std::unexpected(page.error());
    return page_file;
}

}  // namespace spc
