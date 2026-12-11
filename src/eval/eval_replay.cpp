#include "eval/eval_replay.hpp"

#include "base/check.hpp"
#include "base/float_formats.hpp"
#include "eval/eval_report.hpp"
#include "eval/eval_viz_templates.hpp"  // generated from src/eval/viz_*.html (embed_viz_templates.cmake)
#include "io/file_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <zlib.h>

namespace spc {

namespace {

// viz.py METRIC_LABELS: the names of Agent.metrics_array's slots, in order (the page's __METRIC_LABELS__).
constexpr const char *kMetricLabels[] = {
    "collision",          "offroad",           "red_light",   "stop_sign",          "reached_goal",
    "lane_dist",          "lane_angle",        "comfort_violation", "velocity_progress", "speed_limit",
    "ADE",                "progression",       "at_fault_collision", "ttc",             "distance_to_collision",
    "progress_ratio",     "multi_lane_time",   "multi_lane_score",
};
// eval_replay.py INFRACTION_METRIC_INDICES: collision, offroad, red_light, stop_sign
constexpr int kInfractionMetrics[] = {0, 1, 2, 3};
// viz.py FAILURE_FILTERS: (filter key, summary metric, label)
struct FailureFilter {
    const char *key, *metric, *label;
};
constexpr FailureFilter kFailureFilters[] = {
    {"offroad", "offroad_rate", "Off-road"},
    {"collision", "collision_rate", "Collisions"},
    {"atfault", "at_fault_collision_rate", "At-fault collisions"},
    {"redlight", "red_light_violation_rate", "Red-light violations"},
    {"stopsign", "stop_sign_violation_rate", "Stop-sign violations"},
};
constexpr size_t kPayloadChunkRawBytes = 3 * 1024 * 1024;  // viz.py PAYLOAD_CHUNK_RAW_BYTES (a multiple of 3)
constexpr int kReplayCompressionLevel = 1;                 // viz.py REPLAY_COMPRESSION_LEVEL
constexpr size_t kObsQuantizeFrameChunk = 64;              // viz.py OBS_QUANTIZE_FRAME_CHUNK

// ---- json.dumps(..., separators=(",", ":")) pieces

void append_json_string(std::string &out, std::string_view text) {
    out += '"';
    for (unsigned char letter : text) {
        switch (letter) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (letter < 0x20 || letter >= 0x7f) {
                char escaped[8];
                std::snprintf(escaped, sizeof escaped, "\\u%04x", letter);  // ensure_ascii (ASCII paths in practice)
                out += escaped;
            } else {
                out += static_cast<char>(letter);
            }
        }
    }
    out += '"';
}

std::string json_text(std::string_view text) {
    std::string out;
    append_json_string(out, text);
    return out;
}

std::string json_optional_text(const std::optional<std::string> &text) {
    return text ? json_text(*text) : std::string("null");
}

template <class Integer>
std::string json_int_list(std::span<const Integer> values) {
    std::string out = "[";
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) out += ',';
        out += std::to_string(values[index]);
    }
    return out + "]";
}

// One chunk of the binary: its dtype name, shape and bytes (or, for the observations, bytes made on demand).
struct Chunk {
    std::string name;
    std::string dtype;  // float32, int32, int16
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <class Value>
Chunk make_chunk(std::string name, const char *dtype, std::vector<int64_t> shape, std::span<const Value> values) {
    int64_t count = 1;
    for (int64_t extent : shape) count *= extent;
    SPC_CHECK(count == static_cast<int64_t>(values.size()), "replay chunk {}: {} values for its shape ({})", name,
              values.size(), count);
    Chunk chunk{.name = std::move(name), .dtype = dtype, .shape = std::move(shape), .bytes = {}};
    chunk.bytes.resize(values.size_bytes());
    if (!values.empty()) std::memcpy(chunk.bytes.data(), values.data(), values.size_bytes());
    return chunk;
}

// compute_effective_road_obs_count: int(n * (1 - dropout)), in Python's double arithmetic.
int effective_count(int slots, double dropout) {
    return static_cast<int>(static_cast<double>(slots) * (1.0 - dropout));
}

// viz.py encode_interactive_replay: the observations as int16 with a scale per dimension (the largest |value| of the
// dimension over every frame and agent / 32767; 1 where it is 0), laid out [agent][dim][frame] with each value but a
// frame's first replaced by its difference to the frame before (wrapping int16), and the scales.
void quantize_observations(const EvalReplayPolicy &policy, std::vector<int16_t> &quantized, std::vector<float> &scale) {
    const size_t frames = static_cast<size_t>(policy.frame_count);
    const size_t agents = static_cast<size_t>(policy.agent_count);
    const size_t dims = static_cast<size_t>(policy.obs_dim);
    // the float16 rows of the self-play evaluation or the float32 rows of the co-sims
    const bool f32 = !policy.observations_f32.empty();
    auto observation = [&](size_t index) {
        return f32 ? policy.observations_f32[index] : f16_bits_to_f32(policy.observations[index]);
    };
    std::vector<float> abs_max(dims, 0.0f);
    // the reference takes the maximum over chunks of 64 frames; a maximum does not depend on the grouping
    (void) kObsQuantizeFrameChunk;
    for (size_t frame = 0; frame < frames; ++frame) {
        for (size_t agent = 0; agent < agents; ++agent) {
            const size_t row = (frame * agents + agent) * dims;
            for (size_t dim = 0; dim < dims; ++dim) abs_max[dim] = std::max(abs_max[dim], std::fabs(observation(row + dim)));
        }
    }
    scale.resize(dims);
    for (size_t dim = 0; dim < dims; ++dim) {
        scale[dim] = abs_max[dim] / 32767.0f;  // float32 / a weak Python float: float32 (NumPy 2)
        if (scale[dim] == 0.0f) scale[dim] = 1.0f;
    }
    quantized.assign(agents * dims * frames, 0);
    for (size_t agent = 0; agent < agents; ++agent) {
        for (size_t dim = 0; dim < dims; ++dim) {
            int16_t *series = quantized.data() + (agent * dims + dim) * frames;
            int16_t previous = 0;
            for (size_t frame = 0; frame < frames; ++frame) {
                const float value = observation((frame * agents + agent) * dims + dim);
                // np.round (half to even) of the float32 quotient, then astype(int16)
                const int16_t level = static_cast<int16_t>(std::nearbyint(value / scale[dim]));
                series[frame] = frame == 0 ? level : static_cast<int16_t>(static_cast<uint16_t>(level)
                                                                          - static_cast<uint16_t>(previous));
                previous = level;
            }
        }
    }
}

// The header and chunks of a replay (encode_interactive_replay), in the reference's order.
struct ReplayLayout {
    std::string header;  // the JSON text
    std::vector<Chunk> chunks;
};

ReplayLayout replay_layout(const EvalReplayCapture &env, const EvalReplayPolicy &policy, const SimEnvConfig &config) {
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    SimReplayFeatureCounts features;
    sim_replay_feature_counts(&features);
    const EvalReplayScenario &scenario = env.scenario;
    const int64_t frames = env.frame_count;
    SPC_CHECK(policy.frame_count == env.frame_count, "replay: {} policy frames, {} simulator frames",
              policy.frame_count, env.frame_count);
    const int64_t agent_cap = env.agent_capacity;
    const int64_t active = policy.agent_count;

    // roads: lane-like types 1-3 drawn as 0, 11-18 as 1, 21-23 as 2, others left out
    std::vector<float> road_points;
    std::vector<int32_t> road_lengths, road_ids;
    std::vector<int16_t> road_types;
    for (size_t road_idx = 0; road_idx < scenario.roads.size(); ++road_idx) {
        const EvalReplayScenario::Road &road = scenario.roads[road_idx];
        if (road.x.empty() || road.y.empty()) continue;
        int draw_type = -1;
        if (road.type >= 1 && road.type <= 3) draw_type = 0;
        if (road.type >= 11 && road.type <= 18) draw_type = 1;
        if (road.type >= 21 && road.type <= 23) draw_type = 2;
        if (draw_type < 0) continue;
        const size_t count = std::min(road.x.size(), road.y.size());
        road_lengths.push_back(static_cast<int32_t>(count));
        road_types.push_back(static_cast<int16_t>(draw_type));
        road_ids.push_back(static_cast<int32_t>(road.id));  // my_get: a road's id is its index
        for (size_t point = 0; point < count; ++point) {
            road_points.push_back(road.x[point]);
            road_points.push_back(road.y[point]);
            road_points.push_back(point < road.z.size() ? road.z[point] : 0.0f);
        }
    }
    const int road_polyline_count = static_cast<int>(road_lengths.size());
    if (road_lengths.empty()) {
        road_points = {0.0f, 0.0f, 0.0f};
        road_lengths = {0};
        road_types = {0};
        road_ids = {0};
    }
    std::vector<float> traffic_stop_lines;
    std::vector<int16_t> traffic_types;
    for (const EvalReplayScenario::Traffic &traffic : scenario.traffic) {
        traffic_stop_lines.insert(traffic_stop_lines.end(), traffic.stop_line, traffic.stop_line + 6);
        traffic_types.push_back(static_cast<int16_t>(traffic.type));
    }
    const int traffic_static_count = static_cast<int>(traffic_types.size());
    if (traffic_types.empty()) {
        traffic_stop_lines.assign(6, 0.0f);
        traffic_types = {0};
    }

    std::vector<Chunk> chunks;
    chunks.push_back(make_chunk<float>("road_points", "float32", {static_cast<int64_t>(road_points.size() / 3), 3},
                                       road_points));
    chunks.push_back(make_chunk<int32_t>("road_lengths", "int32", {static_cast<int64_t>(road_lengths.size())},
                                         road_lengths));
    chunks.push_back(make_chunk<int16_t>("road_types", "int16", {static_cast<int64_t>(road_types.size())}, road_types));
    chunks.push_back(make_chunk<int32_t>("road_ids", "int32", {static_cast<int64_t>(road_ids.size())}, road_ids));
    chunks.push_back(make_chunk<float>("traffic_stop_lines", "float32",
                                       {static_cast<int64_t>(traffic_stop_lines.size() / 6), 6}, traffic_stop_lines));
    chunks.push_back(make_chunk<int16_t>("traffic_types", "int16", {static_cast<int64_t>(traffic_types.size())},
                                         traffic_types));
    // viz.py REPLAY_CHUNK_DTYPES, in its order
    chunks.push_back(make_chunk<float>("agent_f32", "float32", {frames, agent_cap, fields.agent_f32}, env.agent_f32));
    chunks.push_back(make_chunk<int32_t>("agent_i32", "int32", {frames, agent_cap, fields.agent_i32}, env.agent_i32));
    chunks.push_back(make_chunk<float>("metrics_f32", "float32", {frames, agent_cap, fields.metrics_f32},
                                       env.metrics_f32));
    chunks.push_back(make_chunk<int16_t>("traffic_i16", "int16", {frames, env.traffic_capacity, fields.traffic_i16},
                                         env.traffic_i16));
    chunks.push_back(make_chunk<float>("raw_action", "float32",
                                       policy.raw_action_width == 0
                                           ? std::vector<int64_t>{frames, active}
                                           : std::vector<int64_t>{frames, active, policy.raw_action_width},
                                       policy.raw_action));
    chunks.push_back(make_chunk<float>("clipped_action", "float32", {frames, active, 2}, policy.clipped_action));
    chunks.push_back(make_chunk<float>("value", "float32", {frames, active}, policy.value));
    chunks.push_back(make_chunk<float>("entropy", "float32", {frames, active}, policy.entropy));
    // viz.py OPTIONAL_REPLAY_CHUNK_DTYPES that a C++ evaluation has, in its order
    chunks.push_back(make_chunk<float>("goals_f32", "float32", {frames, agent_cap, env.goal_slots * fields.goal_xy},
                                       env.goals_f32));
    chunks.push_back(make_chunk<float>("rewards_f32", "float32", {frames, agent_cap, fields.reward_f32},
                                       env.rewards_f32));
    chunks.push_back(make_chunk<float>("coefs_f32", "float32", {frames, agent_cap, fields.reward_coefs},
                                       env.coefs_f32));
    const bool has_observations = !policy.observations.empty() || !policy.observations_f32.empty();
    if (has_observations) {
        std::vector<int16_t> quantized;
        std::vector<float> scale;
        quantize_observations(policy, quantized, scale);
        chunks.push_back(make_chunk<int16_t>("obs", "int16", {active, policy.obs_dim, frames}, quantized));
        chunks.push_back(make_chunk<float>("obs_scale", "float32", {policy.obs_dim}, scale));
    }
    chunks.push_back(make_chunk<float>("policy_probs", "float32", {frames, active, policy.class_count},
                                       policy.policy_probs));
    if (!policy.action_index.empty()) {
        chunks.push_back(make_chunk<int32_t>("action_index", "int32", {frames, active}, policy.action_index));
    }
    for (const char *pool_name : {"pool_partner", "pool_lane", "pool_boundary", "pool_traffic"}) {
        for (const EvalReplayPolicy::Pool &pool : policy.pools) {
            if (pool.name == pool_name) {
                chunks.push_back(make_chunk<int16_t>(pool.name, "int16", {frames, active, pool.slot_count},
                                                     pool.counts));
            }
        }
    }
    // the logged trajectory of every active slot from init_step on: [x, y, heading, length, width]; width 0 where
    // the log is invalid
    std::vector<float> ghost(static_cast<size_t>(frames * std::max<int64_t>(1, active) * 5), 0.0f);
    const int64_t ghost_slots = std::max<int64_t>(1, active);
    const int64_t init_step = config.init_step;
    // an explicit ghost replaces the derived one (viz.py: the scenario's active slots are then not read)
    const bool explicit_ghost = policy.ghost_f32.has_value();
    if (explicit_ghost) {
        SPC_CHECK(policy.ghost_f32->size() == ghost.size(), "ghost_f32 has {} values, the replay's shape {}",
                  policy.ghost_f32->size(), ghost.size());
        ghost = *policy.ghost_f32;
    }
    const int64_t derived_slots =
        explicit_ghost ? 0 : std::min<int64_t>(active, static_cast<int64_t>(scenario.active_agent_indices.size()));
    for (int64_t slot = 0; slot < derived_slots; ++slot) {
        const int agent_idx = scenario.active_agent_indices[static_cast<size_t>(slot)];
        if (agent_idx < 0 || agent_idx >= static_cast<int>(scenario.agents.size())) continue;
        const EvalReplayScenario::Agent &agent = scenario.agents[static_cast<size_t>(agent_idx)];
        const int64_t logged = std::min<int64_t>(frames, std::max<int64_t>(0, static_cast<int64_t>(agent.log_x.size())
                                                                                  - init_step));
        for (int64_t frame = 0; frame < logged; ++frame) {
            float *out = ghost.data() + (frame * ghost_slots + slot) * 5;
            const size_t at = static_cast<size_t>(init_step + frame);
            out[0] = agent.log_x[at];
            out[1] = agent.log_y[at];
            out[2] = agent.log_heading[at];
            out[3] = agent.sim_length;
            const bool valid_known = static_cast<int64_t>(agent.log_valid.size()) >= init_step + logged;
            out[4] = valid_known && agent.log_valid[at] == 0 ? 0.0f : agent.sim_width;
        }
    }
    chunks.push_back(make_chunk<float>("ghost_f32", "float32", {frames, ghost_slots, 5}, ghost));

    // the header: encode_interactive_replay's metadata, then the chunk table of _pack_replay_binary
    std::vector<int32_t> expert_indices;
    for (size_t agent_idx = 0; agent_idx < scenario.agents.size(); ++agent_idx) {
        if (scenario.agents[agent_idx].mark_as_expert == 1) expert_indices.push_back(static_cast<int32_t>(agent_idx));
    }
    const double position_per_meter = 1.0 / config.obs_norm_xy_offset_m;
    std::string header = "{";
    auto field = [&](std::string_view key, const std::string &value) {
        if (header.size() > 1) header += ',';
        append_json_string(header, key);
        header += ':';
        header += value;
    };
    field("map_name", json_optional_text(scenario.map_name));
    field("scenario_id", json_optional_text(scenario.scenario_id));
    field("expert_indices", json_int_list<int32_t>(expert_indices));
    field("total_agents", std::to_string(scenario.num_total_agents));
    field("frames", std::to_string(frames));
    field("agent_cap", std::to_string(agent_cap));
    field("agent_goal_radius_field", std::to_string(fields.agent_f32_goal_radius_idx));
    field("default_goal_radius_meters", python_float_repr(config.goal_radius));
    field("traffic_cap", std::to_string(env.traffic_capacity));
    field("active_count", std::to_string(active));
    field("obs_dim", std::to_string(has_observations ? policy.obs_dim : 0));
    field("obs_layout", has_observations ? json_text("agent_dim_frame_delta") : std::string("null"));
    field("obs_agents", policy.obs_agents ? json_int_list<int>(*policy.obs_agents) : std::string("null"));
    field("action_type", json_text(policy.action_type));  // env_cfg.get("action_type", "continuous")
    field("num_goals", std::to_string(config.num_goals));
    field("reward_conditioning", config.reward_conditioning ? "true" : "false");
    field("obs_slots_partners_n", std::to_string(config.obs_slots_partners_n));
    field("ego_dim", std::to_string(features.ego));
    // the page reads this many columns after the ego's: the coefficients, and the braking limit's where it is drawn
    // (env.brake_limit_random_max_mps2, sim_observation_layout's reward_coefficient_count)
    field("reward_coef_count",
          std::to_string(features.reward_coefs + (config.brake_limit_random_max_mps2.has_value ? 1 : 0)));
    field("partner_features", std::to_string(features.partner + features.partner_relative_velocity));
    field("lane_features", std::to_string(features.lane + features.lane_speed_limit));
    field("lane_speed_limit_idx", std::to_string(features.lane));
    field("boundary_features", std::to_string(features.boundary));
    field("traffic_features", std::to_string(features.traffic_control + (config.obs_traffic_light_yellow_remaining
                                                                              ? features.traffic_control_yellow_remaining
                                                                              : 0)));
    field("lane_count", std::to_string(effective_count(config.obs_slots_lane_n, config.obs_dropout_lane)));
    field("boundary_count", std::to_string(effective_count(config.obs_slots_boundary_n, config.obs_dropout_boundary)));
    field("traffic_obs_count", std::to_string(config.obs_slots_traffic_controls_n));
    field("goal_features", std::to_string(features.goal));
    field("scales", std::format("{{\"meters_to_position\":{},\"veh_width_to_position\":{},\"veh_len_to_position\":{},"
                                "\"goal_to_position\":{},\"road_length_to_position\":{},\"road_width_to_position\":{},"
                                "\"speed_to_mps\":{}}}",
                                python_float_repr(position_per_meter),
                                python_float_repr(config.obs_norm_veh_width_m * position_per_meter),
                                python_float_repr(config.obs_norm_veh_length_m * position_per_meter),
                                python_float_repr(config.obs_norm_goal_offset_m * position_per_meter),
                                python_float_repr(config.obs_norm_road_seg_length_m * position_per_meter),
                                python_float_repr(config.obs_norm_road_seg_width_m * position_per_meter),
                                python_float_repr(config.obs_norm_speed_mps)));
    field("road_polyline_count", std::to_string(road_polyline_count));
    field("traffic_static_count", std::to_string(traffic_static_count));
    std::string table = "{";
    uint64_t offset = 0;
    for (const Chunk &chunk : chunks) {
        if (table.size() > 1) table += ',';
        append_json_string(table, chunk.name);
        table += std::format(":{{\"dtype\":\"{}\",\"shape\":{},\"offset\":{},\"nbytes\":{}}}", chunk.dtype,
                             json_int_list<int64_t>(chunk.shape), offset, chunk.bytes.size());
        offset += chunk.bytes.size();
        offset += (4 - offset % 4) % 4;
    }
    field("chunks", table + "}");
    header += '}';
    return {std::move(header), std::move(chunks)};
}

// The pieces _pack_replay_binary feeds its compressor, in order: the length, the header and its padding, then each
// chunk and, when it has one, its padding.
template <class Consumer>
void for_each_piece(const ReplayLayout &layout, Consumer &&consume) {
    std::vector<uint8_t> first(4 + layout.header.size());
    const uint32_t header_length = static_cast<uint32_t>(layout.header.size());
    std::memcpy(first.data(), &header_length, 4);  // "<I": little-endian, as this machine is
    std::memcpy(first.data() + 4, layout.header.data(), layout.header.size());
    first.resize(first.size() + (4 - first.size() % 4) % 4, 0);
    consume(std::span<const uint8_t>(first));
    for (const Chunk &chunk : layout.chunks) {
        consume(std::span<const uint8_t>(chunk.bytes));
        const size_t pad = (4 - chunk.bytes.size() % 4) % 4;
        if (pad) {
            const uint8_t zeros[4] = {};
            consume(std::span<const uint8_t>(zeros, pad));
        }
    }
}

const char kBase64Alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void append_base64(std::string &out, std::span<const uint8_t> bytes) {
    size_t index = 0;
    for (; index + 3 <= bytes.size(); index += 3) {
        const uint32_t triple = (uint32_t(bytes[index]) << 16) | (uint32_t(bytes[index + 1]) << 8) | bytes[index + 2];
        out += kBase64Alphabet[(triple >> 18) & 63];
        out += kBase64Alphabet[(triple >> 12) & 63];
        out += kBase64Alphabet[(triple >> 6) & 63];
        out += kBase64Alphabet[triple & 63];
    }
    const size_t rest = bytes.size() - index;
    if (rest) {
        const uint32_t triple = (uint32_t(bytes[index]) << 16) | (rest == 2 ? uint32_t(bytes[index + 1]) << 8 : 0u);
        out += kBase64Alphabet[(triple >> 18) & 63];
        out += kBase64Alphabet[(triple >> 12) & 63];
        out += rest == 2 ? kBase64Alphabet[(triple >> 6) & 63] : '=';
        out += '=';
    }
}

std::string replace_all(std::string text, std::string_view from, std::string_view to) {
    size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
    return text;
}

std::expected<void, std::string> write_text_file(const std::string &path, const auto &write_pieces) {
    std::expected<AtomicFileWriter, std::string> writer = atomic_file_begin(path);
    if (!writer) return std::unexpected(writer.error());
    std::expected<void, std::string> status;
    write_pieces([&](std::string_view piece) {
        if (status) status = write_all(writer->file_descriptor, piece.data(), piece.size(), path);
    });
    if (!status) {
        atomic_file_abort(*writer);
        return status;
    }
    return atomic_file_commit(*writer);
}

}  // namespace

void eval_replay_keep_infracting_observations(const EvalReplayCapture &env, EvalReplayPolicy &policy) {
    SimReplayFieldCounts fields;
    sim_replay_field_counts(&fields);
    const size_t frames = static_cast<size_t>(env.frame_count);
    const size_t agents = static_cast<size_t>(policy.agent_count);
    std::vector<int> infracting;
    for (size_t agent = 0; agent < agents; ++agent) {
        bool any = false;
        for (size_t frame = 0; frame < frames && !any; ++frame) {
            const float *metrics = env.metrics_f32.data()
                                   + (frame * static_cast<size_t>(env.agent_capacity) + agent) * fields.metrics_f32;
            for (int metric : kInfractionMetrics) any = any || metrics[metric] > 0.0f;
        }
        if (any) {
            infracting.push_back(static_cast<int>(agent));
            continue;
        }
        for (size_t frame = 0; frame < frames; ++frame) {
            if (!policy.observations.empty()) {
                std::fill_n(policy.observations.begin() + static_cast<ptrdiff_t>((frame * agents + agent) * policy.obs_dim),
                            policy.obs_dim, uint16_t{0});
            }
            for (EvalReplayPolicy::Pool &pool : policy.pools) {
                std::fill_n(pool.counts.begin() + static_cast<ptrdiff_t>((frame * agents + agent) * pool.slot_count),
                            pool.slot_count, int16_t{0});
            }
        }
    }
    policy.obs_agents = std::move(infracting);
}

std::vector<uint8_t> eval_replay_raw(const EvalReplayCapture &env, const EvalReplayPolicy &policy,
                                     const SimEnvConfig &env_config) {
    std::vector<uint8_t> raw;
    for_each_piece(replay_layout(env, policy, env_config),
                   [&](std::span<const uint8_t> piece) { raw.insert(raw.end(), piece.begin(), piece.end()); });
    return raw;
}

std::vector<uint8_t> eval_replay_compressed(const EvalReplayCapture &env, const EvalReplayPolicy &policy,
                                            const SimEnvConfig &env_config) {
    // zlib.compressobj(level=1): deflate with zlib's defaults otherwise, fed piece by piece, then finished
    z_stream stream{};
    SPC_CHECK(deflateInit2(&stream, kReplayCompressionLevel, Z_DEFLATED, MAX_WBITS, 8, Z_DEFAULT_STRATEGY) == Z_OK,
              "deflateInit2 failed");
    std::vector<uint8_t> compressed;
    std::vector<uint8_t> buffer(1 << 16);
    // zlib's zpipe pattern: deflate until it leaves output room, which means all input is taken (and with Z_FINISH
    // the stream is complete). The output does not depend on the buffer size.
    auto run = [&](std::span<const uint8_t> piece, int flush) {
        stream.next_in = const_cast<Bytef *>(piece.data());
        stream.avail_in = static_cast<uInt>(piece.size());
        SPC_CHECK(piece.size() == stream.avail_in, "replay piece of {} bytes is too large for one deflate call",
                  piece.size());
        int status = Z_OK;
        do {
            stream.next_out = buffer.data();
            stream.avail_out = static_cast<uInt>(buffer.size());
            status = deflate(&stream, flush);
            SPC_CHECK(status != Z_STREAM_ERROR, "deflate failed");
            compressed.insert(compressed.end(), buffer.data(), buffer.data() + (buffer.size() - stream.avail_out));
        } while (stream.avail_out == 0);
        SPC_CHECK(stream.avail_in == 0 && (flush != Z_FINISH || status == Z_STREAM_END), "deflate left input behind");
    };
    for_each_piece(replay_layout(env, policy, env_config), [&](std::span<const uint8_t> piece) { run(piece, Z_NO_FLUSH); });
    run({}, Z_FINISH);
    deflateEnd(&stream);
    return compressed;
}

std::expected<void, std::string> eval_write_replay_page(const std::string &path, std::span<const uint8_t> payload,
                                                        std::string_view body_prefix) {
    std::string labels = "[";
    for (size_t index = 0; index < std::size(kMetricLabels); ++index) {
        if (index) labels += ',';
        append_json_string(labels, kMetricLabels[index]);
    }
    labels += ']';
    std::string page = replace_all(std::string(kVizReplayPageTemplate), "__METRIC_LABELS__", labels);
    if (!body_prefix.empty()) {  // page.replace("<body>", "<body>" + panel, 1): the payload holds no "<"
        const size_t body = page.find("<body>");
        SPC_CHECK(body != std::string::npos, "the page template has no <body>");
        page.insert(body + std::string_view("<body>").size(), body_prefix);
    }
    const size_t split = page.find("__PAYLOAD_CHUNKS__");
    SPC_CHECK(split != std::string::npos && page.find("__PAYLOAD_CHUNKS__", split + 1) == std::string::npos,
              "the page template must hold __PAYLOAD_CHUNKS__ once");
    return write_text_file(path, [&](auto &&write) {
        write(std::string_view(page).substr(0, split));
        std::string chunk_text;
        for (size_t start = 0; start < payload.size(); start += kPayloadChunkRawBytes) {
            chunk_text.clear();
            if (start) chunk_text += '\n';
            chunk_text += "    <script type=\"application/octet-stream\" class=\"payload-chunk\">";
            append_base64(chunk_text, payload.subspan(start, std::min(kPayloadChunkRawBytes, payload.size() - start)));
            chunk_text += "</script>";
            write(chunk_text);
        }
        write(std::string_view(page).substr(split + std::string_view("__PAYLOAD_CHUNKS__").size()));
    });
}

std::expected<void, std::string> eval_write_gallery_index(const std::string &folder, std::vector<EvalGalleryPage> pages,
                                                          const std::vector<std::pair<std::string, std::string>> &links) {
    std::sort(pages.begin(), pages.end(),
              [](const EvalGalleryPage &a, const EvalGalleryPage &b) { return a.file_name < b.file_name; });
    if (pages.empty()) return {};  // the reference writes no index without pages
    auto metric_of = [](const EvalGalleryPage &page, std::string_view key) {
        for (const auto &[name, value] : page.metrics) {
            if (name == key) return value;
        }
        return 0.0;
    };
    auto present = [&](std::string_view key) {
        for (const EvalGalleryPage &page : pages) {
            for (const auto &metric : page.metrics) {
                if (metric.first == key) return true;
            }
        }
        return false;
    };
    std::string options_html;
    for (size_t page_idx = 0; page_idx < pages.size(); ++page_idx) {
        const std::string &file_name = pages[page_idx].file_name;
        if (page_idx) options_html += '\n';
        options_html += std::format("<option value=\"{}\" data-name=\"{}\" ", file_name, file_name);
        for (size_t filter_idx = 0; filter_idx < std::size(kFailureFilters); ++filter_idx) {
            if (filter_idx) options_html += ' ';
            const bool flagged = metric_of(pages[page_idx], kFailureFilters[filter_idx].metric) > 0.0;
            options_html += std::format("data-{}=\"{}\"", kFailureFilters[filter_idx].key, flagged ? "true" : "false");
        }
        const std::string_view stem = std::string_view(file_name).ends_with(".html")
                                          ? std::string_view(file_name).substr(0, file_name.size() - 5)
                                          : std::string_view(file_name);
        options_html += std::format(">{}</option>", stem);
    }
    std::string category_filter_ui;
    std::string category_buttons;
    for (const FailureFilter &filter : kFailureFilters) {
        if (!present(filter.metric)) continue;
        int failure_count = 0;
        for (const EvalGalleryPage &page : pages) failure_count += metric_of(page, filter.metric) > 0.0 ? 1 : 0;
        category_buttons += std::format(
            "<button class=\"filter-button category-button\" type=\"button\" data-filter=\"{}\" aria-pressed=\"false\""
            "{}><span class=\"selection-mark\" aria-hidden=\"true\">&#10003;</span><span class=\"filter-dot {}-dot\">"
            "</span><span>{}</span><span class=\"category-count\">{}</span></button>",
            filter.key, failure_count == 0 ? " disabled" : "", filter.key, filter.label, failure_count);
    }
    if (!category_buttons.empty()) {
        category_filter_ui = std::format(
            "<nav class=\"category-bar\" aria-label=\"Replay category\"><div class=\"category-filters\" role=\"group\" "
            "aria-label=\"Replay category\"><button class=\"filter-button category-button is-active\" type=\"button\" "
            "data-filter=\"all\" aria-pressed=\"true\"><span class=\"selection-mark\" aria-hidden=\"true\">&#10003;"
            "</span><span class=\"filter-dot all-dot\"></span><span>All replays</span><span class=\"category-count\">{}"
            "</span></button>{}</div></nav>",
            pages.size(), category_buttons);
    }
    std::string html = replace_all(std::string(kVizGalleryTemplate), "__OPTIONS__", options_html);
    html = replace_all(std::move(html), "__FIRST__", pages.front().file_name);
    html = replace_all(std::move(html), "__CATEGORY_FILTER_UI__", category_filter_ui);
    std::string links_html;  // f'<a class="brand-link" href="{href}">{label}</a>' for each link
    for (const auto &[label, href] : links) links_html += std::format("<a class=\"brand-link\" href=\"{}\">{}</a>", href, label);
    html = replace_all(std::move(html), "__BRAND_LINKS__", links_html);
    return write_text_file(folder + "/index.html", [&](auto &&write) { write(html); });
}

std::string eval_replay_stem(std::string_view map_path, uint64_t seed, int episode_id) {
    // os.path.splitext(os.path.basename(map_name))[0]: the extension after the last dot only
    const size_t slash = map_path.find_last_of('/');
    std::string_view name = slash == std::string_view::npos ? map_path : map_path.substr(slash + 1);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string_view::npos && dot > 0) name = name.substr(0, dot);
    return std::format("{}__seed_{}__episode_{:06d}", name, seed, episode_id);
}

}  // namespace spc
