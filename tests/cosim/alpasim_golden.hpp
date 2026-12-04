// The AlpaSim goldens as the AlpaSim tests read them: the expected lines and tensors of a scene, its recorded inputs
// as driver ticks, the reference's policy outputs in the network's place, the golden run's settings.
//   tests/golden/alpasim/        the teacher of alpasim-training 3b8a0b0 (goal mode gt_time:5) closed loop through a
//                                stand-in AlpaSim (tools/export_alpasim_goldens.py until 2026-11-25, git history);
//                                inputs: <scene>.inputs.jsonl.gz, one driver tick per line
//   tests/golden/alpasim_route/  the teacher of alpasim-training 2469b83 (goal mode alpasim_route) replayed over
//                                real rollouts (tools/make_alpasim_route_goldens.py); inputs: <scene>.trace.jsonl.gz,
//                                every message AlpaSim's runtime sent the driver (tools/alpasim_asl_trace.py);
//                                <scene>.takeover.txt: the reference's handover fit (numpy's least squares)
// <scene>.expected.txt is written by test_alpasim_driver in the golden update mode; the inputs (the ticks and traces,
// the scene bins, the recorded policy outputs of <scene>.expected.safetensors, <scene>.takeover.txt,
// python_numeric.txt, run/, scene_manifest.jsonl) never are.
#pragma once
#include "config/trainer_config.hpp"
#include "cosim/alpasim_driver.hpp"
#include "cosim/alpasim_service.hpp"
#include "io/json.hpp"
#include "io/safetensors.hpp"
#include "tests/cosim/alpasim_trace.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace alpasim_golden {

namespace fs = std::filesystem;

inline const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";
inline const std::string kGoldenRoute = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim_route";
inline const std::string kSceneBinPlaceholder = "${SCENE_BIN}";

inline std::vector<std::string> tokens_of(const std::string &line) {
    std::vector<std::string> tokens;
    std::stringstream stream(line);
    for (std::string token; stream >> token;) tokens.push_back(token);
    return tokens;
}

inline double hex_double(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

inline float hex_float32(const std::string &bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(std::strtoul(bits.c_str(), nullptr, 16)));
}

inline std::string crc_hex(const void *data, size_t bytes) { return std::format("{:08x}", golden::crc32_zlib(data, bytes)); }

using alpasim_trace::gzip_lines;  // a missing file ends the test case (an exception the harness reports)

struct Expected {
    std::vector<std::string> scene_line;
    std::vector<std::array<float, 5>> goals;
    std::vector<std::vector<std::string>> ticks;
    std::string replay_header;
    size_t replay_data = 0;
    std::vector<std::tuple<std::string, size_t, std::string>> replay_chunks;
    spc::SafetensorsFile tensors;
};

inline Expected load_expected(const std::string &scene_id, const std::string &golden_dir = kGolden) {
    Expected expected;
    std::ifstream file(golden_dir + "/" + scene_id + ".expected.txt");
    REQUIRE(file.good());
    for (std::string line; std::getline(file, line);) {
        const std::vector<std::string> tokens = tokens_of(line);
        if (tokens.empty()) continue;
        if (tokens[0] == "scene") {
            expected.scene_line = tokens;
        } else if (tokens[0] == "goal") {
            std::array<float, 5> goal{};
            for (size_t k = 0; k < 5; ++k) goal[k] = hex_float32(tokens[2 + k]);
            expected.goals.push_back(goal);
        } else if (tokens[0] == "tick") {
            expected.ticks.push_back(tokens);
        } else if (tokens[0] == "replay_header") {
            expected.replay_header = line.substr(std::string("replay_header ").size());
        } else if (tokens[0] == "replay_data") {
            expected.replay_data = std::stoull(tokens[1]);
        } else if (tokens[0] == "replay_chunk") {
            expected.replay_chunks.emplace_back(tokens[1], std::stoull(tokens[2]), tokens[3]);
        }
    }
    auto tensors = spc::safetensors_read(golden_dir + "/" + scene_id + ".expected.safetensors");
    REQUIRE(tensors.has_value());
    expected.tensors = std::move(*tensors);
    return expected;
}

template <class T>
std::span<const T> tensor(const spc::SafetensorsFile &file, const std::string &name, const char *dtype) {
    const spc::TensorEntry *entry = file.find(name);
    REQUIRE(entry != nullptr);
    return spc::tensor_entry_as_span<T>(*entry, dtype);
}

// Where a tick line holds the CRC32 of the observation row the reference's policy saw (the token after "obs").
inline constexpr size_t kObsToken = 23;       // tests/golden/alpasim
inline constexpr size_t kRouteObsToken = 28;  // tests/golden/alpasim_route: the route's goals come before it
// Where a tick line of either golden holds the command: the steering angle and the acceleration as float.hex().
inline constexpr size_t kSteeringToken = 5, kAccelToken = 7;

// The reference's policy outputs, tick by tick, in place of the network; counts the observation rows that are not the
// ones the reference's policy saw (the tick lines' "obs" CRC32).
struct RecordedPolicy {
    const Expected *expected = nullptr;
    size_t obs_token = kObsToken;
    size_t tick = 0;
    int row_mismatches = 0;
    int first_mismatch = -1;
    std::vector<std::string> row_crcs;  // the CRC32 of every row given, in order

    spc::CosimPolicyStep operator()(std::span<const float> row, bool with_details) {
        const auto actions = tensor<float>(expected->tensors, "action", "F32");
        const auto index = tensor<int32_t>(expected->tensors, "action_index", "I32");
        const size_t ticks = index.size();
        REQUIRE(tick < ticks && expected->ticks.size() == ticks);
        row_crcs.push_back(crc_hex(row.data(), row.size_bytes()));
        REQUIRE(expected->ticks[tick].size() > obs_token && expected->ticks[tick][obs_token - 1] == "obs");
        if (row_crcs.back() != expected->ticks[tick][obs_token]) {
            if (first_mismatch < 0) first_mismatch = static_cast<int>(tick);
            ++row_mismatches;
        }
        spc::CosimPolicyStep out;
        out.action = {actions[2 * tick], actions[2 * tick + 1]};
        out.action_index = index[tick];
        if (with_details) {
            out.value = tensor<float>(expected->tensors, "value", "F32")[tick];
            out.entropy = tensor<float>(expected->tensors, "entropy", "F32")[tick];
            const auto probs = tensor<float>(expected->tensors, "probs", "F32");
            const size_t classes = probs.size() / ticks;
            out.probs.assign(probs.begin() + static_cast<std::ptrdiff_t>(tick * classes),
                             probs.begin() + static_cast<std::ptrdiff_t>((tick + 1) * classes));
            for (const char *name : {"pool_lane", "pool_boundary", "pool_partner", "pool_traffic"}) {
                const spc::TensorEntry *entry = expected->tensors.find(name);
                if (entry == nullptr) continue;
                const auto counts = spc::tensor_entry_as_span<int16_t>(*entry, "I16");
                const size_t slots = counts.size() / ticks;
                out.pools.push_back({name, std::vector<int16_t>(counts.begin() + static_cast<std::ptrdiff_t>(tick * slots),
                                                                counts.begin() + static_cast<std::ptrdiff_t>((tick + 1) * slots))});
            }
        }
        ++tick;
        return out;
    }
};

using alpasim_trace::number;

inline spc::AlpasimTick tick_from_json(const std::string &line) {
    auto parsed = spc::json_parse(line);
    REQUIRE(parsed.has_value());
    spc::AlpasimTick tick;
    tick.time_now_us = spc::json_find(*parsed, "time_now_us")->integer_value;
    const spc::JsonValue &ego = *spc::json_find(*parsed, "ego");
    auto field = [&ego](const char *name) { return number(*spc::json_find(ego, name)); };
    tick.ego.position = {field("x"), field("y"), field("z")};
    tick.ego.quaternion_wxyz = {field("qw"), field("qx"), field("qy"), field("qz")};
    tick.ego.velocity_xy_rig = {field("vx"), field("vy")};
    tick.ego.yaw_rate = field("wz");
    for (const spc::JsonValue &actor : spc::json_find(*parsed, "actors")->array_items) {
        const auto &a = actor.array_items;
        REQUIRE(a.size() == 9);
        tick.actors.push_back({a[0].string_value, number(a[1]), number(a[2]), number(a[3]), number(a[4]), number(a[5]),
                               number(a[6]), number(a[7]), a[8].string_value});
    }
    return tick;
}

// The golden run's settings as spc_alpasim reads them (config_load_run_settings: the file has none of the extensions
// design keys, which read as the reference's design it trained).
inline spc::TrainerConfig golden_run() {
    auto loaded = spc::config_load_run_settings(kGolden + "/run");
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    return loaded->config;
}

inline std::vector<std::pair<std::string, std::string>> golden_scenes(const std::string &golden_dir = kGolden) {
    std::ifstream file(golden_dir + "/scenes.txt");
    REQUIRE(file.good());
    std::vector<std::pair<std::string, std::string>> scenes;
    for (std::string line; std::getline(file, line);) {
        const std::vector<std::string> tokens = tokens_of(line);
        if (tokens.size() == 3 && tokens[0] == "scene") scenes.emplace_back(tokens[1], tokens[2]);
    }
    return scenes;
}

// A scene's recorded rollout (tests/cosim/alpasim_trace.hpp) and its drive requests as the driver must be given them.
using TraceMessage = alpasim_trace::Message;
inline std::vector<TraceMessage> load_trace(const std::string &scene_id) {
    return alpasim_trace::read(kGoldenRoute + "/" + scene_id + ".trace.jsonl.gz");
}
inline std::vector<spc::AlpasimTick> ticks_of_trace(const std::vector<TraceMessage> &trace) {
    return alpasim_trace::ticks(trace);
}

// The settings of the route goldens' recording (tools/make_alpasim_route_goldens.py: the evaluation's).
inline spc::AlpasimDriverSettings route_driver_settings(const std::string &replay_dir) {
    auto mode = spc::alpasim_goal_mode_parse("alpasim_route");
    REQUIRE(mode.has_value() && mode->alpasim_route);
    return spc::AlpasimDriverSettings{.goal_mode = *mode,
                                      .goal_radius = 2.0,
                                      .init_step = 17,
                                      .vru_size_pad_m = 0.8,
                                      .partner_split_length_m = 7.0,
                                      .obs_replay_dir = replay_dir};
}

}  // namespace alpasim_golden
