#include "cosim/cosim_obs_replay.hpp"

#include "env/eval_worker.hpp"

#include "base/check.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>

namespace spc {

namespace {

constexpr float kObsClip = 100.0f;          // obs_replay.py OBS_CLIP: parked slots carry ~5e3 goal offsets
constexpr float kRoadCropMarginM = 250.0f;  // obs_replay.py ROAD_CROP_MARGIN_M

// One frame of a compact capture: the rows of the leading agent slots (those in use, the capture's limit at most)
// and of the kept traffic controls.
void append_compact_frame(CosimObsReplay &replay, const SimVecEnv *vec, int agent_slots_in_use) {
    CosimCompactFrames &frames = *replay.compact;
    const EvalReplayCapture &env = replay.env;
    SPC_CHECK(agent_slots_in_use >= 1 && agent_slots_in_use <= env.agent_capacity,
              "compact replay: {} agent slots in use, the scenario has {}", agent_slots_in_use, env.agent_capacity);
    const int agent_slots = std::min(agent_slots_in_use, frames.max_agent_slots);
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    const auto slots = static_cast<size_t>(agent_slots);
    auto grow = [](auto &values, size_t count) {
        values.resize(values.size() + count);
        return values.data() + values.size() - count;
    };
    float *agent_f32 = grow(frames.agent_f32, slots * static_cast<size_t>(fields.agent_f32));
    int32_t *agent_i32 = grow(frames.agent_i32, slots * static_cast<size_t>(fields.agent_i32));
    float *metrics_f32 = grow(frames.metrics_f32, slots * static_cast<size_t>(fields.metrics_f32));
    float *goals_f32 = grow(frames.goals_f32, slots * static_cast<size_t>(env.goal_slots * fields.goal_xy));
    float *rewards_f32 = grow(frames.rewards_f32, slots * static_cast<size_t>(fields.reward_f32));
    float *coefs_f32 = grow(frames.coefs_f32, slots * static_cast<size_t>(fields.reward_coefs));
    const auto traffic_fields = static_cast<size_t>(fields.traffic_i16);
    frames.traffic_frame.resize(static_cast<size_t>(env.traffic_capacity) * traffic_fields);
    // the simulator leaves out the agents beyond the capacity it is given: the slots not in use
    sim_vec_env_replay_frame(vec, 0, agent_slots, env.traffic_capacity, env.goal_slots, agent_f32, agent_i32,
                             metrics_f32, frames.traffic_frame.data(), goals_f32, rewards_f32, coefs_f32);
    int16_t *traffic_i16 = grow(frames.traffic_i16, frames.traffic_kept.size() * traffic_fields);
    for (size_t k = 0; k < frames.traffic_kept.size(); ++k) {
        const auto from = static_cast<size_t>(frames.traffic_kept[k]) * traffic_fields;
        std::copy_n(frames.traffic_frame.data() + from, traffic_fields, traffic_i16 + k * traffic_fields);
    }
    frames.agent_slots.push_back(agent_slots);
    replay.env.frame_count += 1;
}

// The file's capture of a compact one: as many agent slots as its fullest frame has, a frame's unused ones zero
// (the simulator's own bytes of a slot without an agent), and the kept traffic controls as the scenario's.
EvalReplayCapture expanded(const CosimObsReplay &replay) {
    const CosimCompactFrames &frames = *replay.compact;
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    EvalReplayCapture file;
    file.scenario = replay.env.scenario;
    file.goal_slots = replay.env.goal_slots;
    file.active_agent_offset = replay.env.active_agent_offset;
    file.frame_count = replay.env.frame_count;
    file.agent_capacity = 1;
    for (int32_t slots : frames.agent_slots) file.agent_capacity = std::max(file.agent_capacity, static_cast<int>(slots));
    file.scenario.num_total_agents = file.agent_capacity;
    file.scenario.agents.resize(static_cast<size_t>(file.agent_capacity));
    file.scenario.traffic.clear();
    for (int index : frames.traffic_kept) {
        file.scenario.traffic.push_back(replay.env.scenario.traffic[static_cast<size_t>(index)]);
    }
    file.traffic_capacity = std::max(static_cast<int>(frames.traffic_kept.size()), 1);
    const auto frame_count = static_cast<size_t>(file.frame_count);
    const auto capacity = static_cast<size_t>(file.agent_capacity);
    auto spread = [&](const auto &rows, int field_count, auto &dense) {
        const auto width = static_cast<size_t>(field_count);
        dense.assign(frame_count * capacity * width, 0);
        size_t from = 0;
        for (size_t frame = 0; frame < frame_count; ++frame) {
            const size_t count = static_cast<size_t>(frames.agent_slots[frame]) * width;
            std::copy_n(rows.data() + from, count, dense.data() + frame * capacity * width);
            from += count;
        }
    };
    spread(frames.agent_f32, fields.agent_f32, file.agent_f32);
    spread(frames.agent_i32, fields.agent_i32, file.agent_i32);
    spread(frames.metrics_f32, fields.metrics_f32, file.metrics_f32);
    spread(frames.goals_f32, file.goal_slots * fields.goal_xy, file.goals_f32);
    spread(frames.rewards_f32, fields.reward_f32, file.rewards_f32);
    spread(frames.coefs_f32, fields.reward_coefs, file.coefs_f32);
    file.traffic_i16 = frames.traffic_i16;
    // without a kept control the file has the one all-zero row of a scenario without controls
    if (frames.traffic_kept.empty()) file.traffic_i16.assign(frame_count * static_cast<size_t>(fields.traffic_i16), 0);
    return file;
}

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

void cosim_obs_replay_compact(CosimObsReplay &replay, std::span<const std::array<float, 2>> route_xy, float margin_m,
                              int max_partners) {
    SPC_CHECK(replay.env.frame_count == 0, "a capture with {} frames cannot become compact", replay.env.frame_count);
    SPC_CHECK(max_partners >= 1, "a compact capture keeps one partner of a frame at least, not {}", max_partners);
    CosimCompactFrames frames;
    frames.max_agent_slots = 1 + max_partners;
    const std::vector<EvalReplayScenario::Traffic> &traffic = replay.env.scenario.traffic;
    for (size_t index = 0; index < traffic.size(); ++index) {
        const float *line = traffic[index].stop_line;  // x, y, z of its two ends
        bool near = false;
        for (size_t point = 0; point < route_xy.size() && !near; ++point) {
            near = std::hypot(line[0] - route_xy[point][0], line[1] - route_xy[point][1]) <= margin_m
                   || std::hypot(line[3] - route_xy[point][0], line[4] - route_xy[point][1]) <= margin_m;
        }
        if (near) frames.traffic_kept.push_back(static_cast<int>(index));
    }
    replay.compact = std::move(frames);
}

void cosim_obs_replay_capture(CosimObsReplay &replay, const SimVecEnv *vec, std::span<const float> observation_row,
                              const std::array<float, 2> &action, const CosimPolicyStep &step, int agent_slots_in_use) {
    if (replay.env.frame_count >= replay.max_steps) return;
    if (replay.compact) {
        append_compact_frame(replay, vec, agent_slots_in_use);
    } else {
        eval_replay_append_frame(vec, 0, replay.env);
    }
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
    if (replay.compact) {
        next.compact.emplace();
        next.compact->traffic_kept = std::move(replay.compact->traffic_kept);
        next.compact->max_agent_slots = replay.compact->max_agent_slots;
    }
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
    EvalReplayCapture cropped = replay.compact ? expanded(replay) : replay.env;
    const size_t agent_stride = static_cast<size_t>(cropped.agent_capacity * fields.agent_f32);
    float lo_x = cropped.agent_f32[0], lo_y = cropped.agent_f32[1], hi_x = lo_x, hi_y = lo_y;
    for (int frame = 0; frame < frames; ++frame) {
        const float fx = cropped.agent_f32[static_cast<size_t>(frame) * agent_stride];
        const float fy = cropped.agent_f32[static_cast<size_t>(frame) * agent_stride + 1];
        lo_x = std::min(lo_x, fx);
        lo_y = std::min(lo_y, fy);
        hi_x = std::max(hi_x, fx);
        hi_y = std::max(hi_y, fy);
    }
    lo_x -= kRoadCropMarginM;
    lo_y -= kRoadCropMarginM;
    hi_x += kRoadCropMarginM;
    hi_y += kRoadCropMarginM;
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
