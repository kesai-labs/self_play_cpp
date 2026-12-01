// The AlpaSim goldens (tests/golden/alpasim/; the committed ones are the reference's, recorded by
// tools/export_alpasim_goldens.py until 2026-11-25, git history) as the AlpaSim tests read them: the expected lines
// and tensors of a scene, its recorded inputs as driver ticks, the reference's policy outputs in the network's place,
// the golden run's settings. <scene>.expected.txt is written by test_alpasim_driver in the golden update mode; the
// inputs (<scene>.inputs.jsonl.gz, the scene bins, the recorded policy outputs of <scene>.expected.safetensors, run/,
// scene_manifest.jsonl) never are.
#pragma once
#include "config/trainer_config.hpp"
#include "cosim/alpasim_driver.hpp"
#include "io/json.hpp"
#include "io/safetensors.hpp"
#include "tests/env/crc32.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <bit>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace alpasim_golden {

namespace fs = std::filesystem;

inline const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/alpasim";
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

inline std::vector<std::string> gzip_lines(const std::string &path) {
    gzFile file = gzopen(path.c_str(), "rb");
    REQUIRE(file != nullptr);
    std::string text;
    char buffer[1 << 16];
    for (int got; (got = gzread(file, buffer, sizeof buffer)) > 0;) text.append(buffer, static_cast<size_t>(got));
    gzclose(file);
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

struct Expected {
    std::vector<std::string> scene_line;
    std::vector<std::array<float, 5>> goals;
    std::vector<std::vector<std::string>> ticks;
    std::string replay_header;
    size_t replay_data = 0;
    std::vector<std::tuple<std::string, size_t, std::string>> replay_chunks;
    spc::SafetensorsFile tensors;
};

inline Expected load_expected(const std::string &scene_id) {
    Expected expected;
    std::ifstream file(kGolden + "/" + scene_id + ".expected.txt");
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
    auto tensors = spc::safetensors_read(kGolden + "/" + scene_id + ".expected.safetensors");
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

// The reference's policy outputs, tick by tick, in place of the network; counts the observation rows that are not the
// ones the reference's policy saw (the tick lines' "obs" CRC32).
struct RecordedPolicy {
    const Expected *expected = nullptr;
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
        if (row_crcs.back() != expected->ticks[tick][23]) {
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

inline double number(const spc::JsonValue &value) {
    return value.kind == spc::JsonKind::integer ? static_cast<double>(value.integer_value) : value.number_value;
}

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

inline std::vector<std::pair<std::string, std::string>> golden_scenes() {
    std::ifstream file(kGolden + "/scenes.txt");
    REQUIRE(file.good());
    std::vector<std::pair<std::string, std::string>> scenes;
    for (std::string line; std::getline(file, line);) {
        const std::vector<std::string> tokens = tokens_of(line);
        if (tokens.size() == 3 && tokens[0] == "scene") scenes.emplace_back(tokens[1], tokens[2]);
    }
    return scenes;
}

}  // namespace alpasim_golden
