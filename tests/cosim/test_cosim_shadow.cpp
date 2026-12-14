// The C++ shadow ego and policy server (src/cosim) against the goldens tests/golden/cosim/lb1_* (the committed ones
// are the reference server's, recorded by tools/export_cosim_goldens.py until 2026-11-25, git history; inputs, never
// written: the stream lb1_stream.jsonl and the recorded policy outputs of lb1_expected.safetensors; in the golden
// update mode the first test case writes lb1_expected.txt, lb1_telemetry.csv and lb1_replay.txt): a synthetic
// Leaderboard 1.0 route through a Town01 junction, its messages replayed
// with the reference's policy outputs in place of the network (the network has its own test, test_cosim_policy), so
// that everything else must agree bit for bit: the route's set-up, every observation row, every reply, the shadow
// env's state after every tick, the telemetry file, the world log's arrays and the replay. The offset calibration's
// least squares are the one tolerance (numpy's lstsq against the normal equations, cosim_bridge.hpp).
#include "cosim/alpasim_bridge.hpp"
#include "cosim/cosim_bridge.hpp"
#include "cosim/cosim_npz.hpp"
#include "cosim/cosim_numeric.hpp"
#include "cosim/cosim_server.hpp"
#include "io/safetensors.hpp"
#include "tests/env/crc32.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;

const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/cosim";
const std::string kOutput = SPC_TEST_OUTPUT_DIR;

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

std::vector<std::string> lines_of(const std::string &text) {
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

std::vector<std::string> tokens_of(const std::string &line) {
    std::vector<std::string> tokens;
    std::stringstream stream(line);
    for (std::string token; stream >> token;) tokens.push_back(token);
    return tokens;
}

// float.hex() text -> the double
double hex(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

// "${REPO_ROOT}/..." -> this checkout's root (the town maps: "${REPO_ROOT}/maps/carla/...")
std::string portable(std::string text) {
    const std::string placeholder = "${REPO_ROOT}";
    for (size_t at = text.find(placeholder); at != std::string::npos; at = text.find(placeholder, at)) {
        text.replace(at, placeholder.size(), std::string(SPC_REPO_ROOT));
    }
    return text;
}

std::string crc_hex(const void *data, size_t bytes) { return std::format("{:08x}", golden::crc32_zlib(data, bytes)); }

// The golden expectations: the text lines keyed by their first token (ticks in order) and the tensors.
struct Expected {
    std::map<std::string, std::vector<std::string>> lines;  // tag -> tokens after the tag (last one wins)
    std::vector<std::vector<std::string>> ticks;
    std::vector<std::string> world_log;                      // "world_log ..." lines
    std::string controller_stats, world_log_meta;
    spc::SafetensorsFile tensors;
};

Expected load_expected() {
    Expected expected;
    for (const std::string &line : lines_of(read_file(kGolden + "/lb1_expected.txt"))) {
        std::vector<std::string> tokens = tokens_of(line);
        if (tokens.empty() || tokens[0] == "end") continue;
        if (tokens[0] == "tick") {
            expected.ticks.push_back(tokens);
        } else if (tokens[0] == "world_log") {
            expected.world_log.push_back(line);
        } else if (tokens[0] == "controller_stats") {
            expected.controller_stats = line.substr(std::string("controller_stats ").size());
        } else if (tokens[0] == "world_log_meta") {
            expected.world_log_meta = line.substr(std::string("world_log_meta ").size());
        } else {
            expected.lines[tokens[0]] = std::vector<std::string>(tokens.begin() + 1, tokens.end());
        }
    }
    auto file = spc::safetensors_read(kGolden + "/lb1_expected.safetensors");
    REQUIRE(file.has_value());
    expected.tensors = std::move(*file);
    return expected;
}

template <class T>
std::span<const T> tensor(const spc::SafetensorsFile &file, const std::string &name, const char *dtype) {
    const spc::TensorEntry *entry = file.find(name);
    REQUIRE(entry != nullptr);
    return spc::tensor_entry_as_span<T>(*entry, dtype);
}

// The reference's policy outputs, tick by tick, in place of the network; records the CRC of every row it is given.
struct RecordedPolicy {
    const spc::SafetensorsFile *tensors = nullptr;
    int tick = 0;
    std::vector<std::string> row_crcs;

    spc::CosimPolicyStep operator()(std::span<const float> row, bool with_details) {
        row_crcs.push_back(crc_hex(row.data(), row.size_bytes()));
        const auto actions = tensor<float>(*tensors, "actions", "F32");
        const auto index = tensor<int32_t>(*tensors, "action_index", "I32");
        const auto value = tensor<float>(*tensors, "value", "F32");
        const auto entropy = tensor<float>(*tensors, "entropy", "F32");
        const auto probs = tensor<float>(*tensors, "policy_probs", "F32");
        const size_t classes = probs.size() / index.size();
        spc::CosimPolicyStep step;
        step.action = {actions[2 * tick], actions[2 * tick + 1]};
        step.action_index = index[tick];
        if (with_details) {
            step.value = value[tick];
            step.entropy = entropy[tick];
            step.probs.assign(probs.begin() + static_cast<std::ptrdiff_t>(tick * classes),
                              probs.begin() + static_cast<std::ptrdiff_t>((tick + 1) * classes));
            for (const char *name : {"pool_lane", "pool_boundary", "pool_partner", "pool_traffic"}) {
                const auto counts = tensor<int16_t>(*tensors, name, "I16");
                const size_t slots = counts.size() / index.size();
                step.pools.push_back({name, std::vector<int16_t>(counts.begin() + static_cast<std::ptrdiff_t>(tick * slots),
                                                                 counts.begin() + static_cast<std::ptrdiff_t>((tick + 1) * slots))});
            }
        }
        ++tick;
        return step;
    }
};

std::vector<spc::JsonValue> stream_messages() {
    std::vector<spc::JsonValue> messages;
    for (const std::string &line : lines_of(read_file(kGolden + "/lb1_stream.jsonl"))) {
        auto parsed = spc::json_parse(line);
        REQUIRE(parsed.has_value());
        messages.push_back(std::move(*parsed));
    }
    return messages;
}

// The reference server's settings: its recorded outputs (lb1_*) pad the stream's two-wheelers as walkers, by 0.8 m
spc::CosimSettings settings_in(const std::string &folder) {
    fs::remove_all(folder);
    spc::CosimSettings settings;
    settings.two_wheeler_size_pad_m = settings.vru_size_pad_m;
    settings.town_bin_dir = std::string(SPC_REPO_ROOT) + "/maps/carla";
    settings.telemetry_dir = folder + "/telemetry";
    settings.world_log_dir = folder + "/world_log";
    settings.obs_html_dir = folder + "/obs_html";
    settings.obs_html_render = false;
    return settings;
}

const std::string kModel = kGolden + "/run_reference/final_model.safetensors";

std::vector<uint8_t> inflate_all(const std::string &compressed) {
    std::vector<uint8_t> out(compressed.size() * 8 + 1024);
    for (;;) {
        uLongf length = out.size();
        const int status = uncompress(out.data(), &length, reinterpret_cast<const Bytef *>(compressed.data()),
                                      compressed.size());
        if (status == Z_OK) {
            out.resize(length);
            return out;
        }
        REQUIRE(status == Z_BUF_ERROR);
        out.resize(out.size() * 2);
    }
}

// Python's float.hex() of a value (the goldens' number text: equal text is equal bits).
std::string hex_text(double value) { return golden::python_float_hex(value); }

// The inverse of portable(): this checkout's root as "${REPO_ROOT}".
std::string recorded(std::string text) {
    const std::string root = SPC_REPO_ROOT;
    for (size_t at = text.find(root); at != std::string::npos; at = text.find(root, at)) {
        text.replace(at, root.size(), "${REPO_ROOT}");
    }
    return text;
}

// numpy's name of an array's dtype ("<f4" -> float32).
std::string numpy_dtype(const std::string &descr) {
    if (descr == "<f4") return "float32";
    if (descr == "<f8") return "float64";
    if (descr == "|i1") return "int8";
    if (descr == "|u1") return "uint8";
    if (descr == "<i2") return "int16";
    if (descr == "<i4") return "int32";
    if (descr == "<i8") return "int64";
    REQUIRE(false);
    return {};
}

// What one run of the golden route through the shadow ego makes, in the goldens' text: lb1_expected.txt's lines,
// lb1_telemetry.csv and lb1_replay.txt; the calibration and transform also as numbers (the least squares are compared
// with a tolerance).
struct RouteRun {
    spc::CarlaCalibration calibration{};
    spc::CarlaTransform transform{};
    std::map<std::string, std::string> setup;  // tag -> the rest of its line, for the tags of kSetupTags
    std::vector<std::string> ticks;            // "tick <t> obs <row crc> control ..."
    std::vector<std::string> world_log;        // "world_log <name> <dtype> [<shape>] <crc>", by name
    std::string telemetry_csv;
    std::string replay;                        // lb1_replay.txt
};

constexpr const char *kSetupTags[] = {"light_map",         "line_overrides", "stop_sign_lines", "num_traffic",
                                      "route_goals",       "stop_line_centers", "partner_slots", "env"};

// The route of lb1_stream.jsonl with the recorded policy outputs, in `folder` (telemetry, world log, replay).
// replay_max_steps above 0: the replay in files of that many frames, replay_max_parts of them at most (0: no limit).
// replay_compact above 0: the compact capture with that many partners of a frame at most (COSIM_OBS_HTML_COMPACT).
RouteRun run_golden_route(const Expected &expected, const std::vector<spc::JsonValue> &messages, const std::string &folder,
                          int replay_max_steps = 0, int replay_max_parts = 1, int replay_compact = 0) {
    spc::CosimSettings settings = settings_in(folder);
    settings.obs_html_compact = replay_compact;
    if (replay_max_steps > 0) {
        settings.obs_html_max_steps = replay_max_steps;
        settings.obs_html_max_parts = replay_max_parts;
    }
    auto recorded_policy = std::make_shared<RecordedPolicy>();
    recorded_policy->tensors = &expected.tensors;
    auto created = spc::ShadowEgo::create(kModel, "route_golden", settings,
                                          [recorded_policy](std::span<const float> row, bool details) {
                                              return (*recorded_policy)(row, details);
                                          });
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    RouteRun run;

    // the route's set-up
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    auto initialized = shadow.init_route(*route);
    if (!initialized) std::printf("init_route: %s\n", initialized.error().c_str());
    REQUIRE(initialized.has_value());
    run.calibration = shadow.calibration();
    run.transform = shadow.transform();
    std::string light_map = "[";
    for (size_t i = 0; i < shadow.light_map().size(); ++i) {
        light_map += i == 0 ? "[" : ",[";
        for (size_t k = 0; k < shadow.light_map()[i].size(); ++k) {
            light_map += std::format("{}{}", k == 0 ? "" : ",", shadow.light_map()[i][k]);
        }
        light_map += "]";
    }
    run.setup["light_map"] = light_map + "]";
    std::string overrides;
    for (int32_t index : shadow.line_overrides().indices) overrides += std::format("{} ", index);
    overrides += "|";
    for (float value : shadow.line_overrides().lines) overrides += " " + hex_text(value);
    run.setup["line_overrides"] = overrides;
    std::string stop_signs;
    for (float value : shadow.stop_sign_lines().lines) stop_signs += (stop_signs.empty() ? "" : " ") + hex_text(value);
    run.setup["stop_sign_lines"] = stop_signs;
    run.setup["num_traffic"] = std::to_string(shadow.traffic_element_count());
    std::string goals = std::to_string(shadow.goal_window().goals().size());
    for (const spc::RouteGoal &goal : shadow.goal_window().goals()) {
        for (float value : goal) goals += " " + hex_text(value);
    }
    run.setup["route_goals"] = goals;
    std::vector<double> centers;
    for (const auto &[x, y] : shadow.stop_line_centers()) {
        centers.push_back(x);
        centers.push_back(y);
    }
    run.setup["stop_line_centers"] = crc_hex(centers.data(), centers.size() * sizeof(double));
    run.setup["partner_slots"] = std::to_string(shadow.partner_slots());
    const SimEnvConfig &env = shadow.env_config();
    run.setup["env"] = std::format("obs_slots_partners_n {} max_speed_mps {} goal_radius {} num_goals {}",
                                   env.obs_slots_partners_n, hex_text(env.max_speed_mps.value),
                                   hex_text(env.goal_radius), env.num_goals);

    // every tick (the stream: the route's message, one message per tick, the finish)
    std::optional<spc::LeaderboardOneGroundTruth> ground_truth;
    if (route->ground_truth) ground_truth.emplace(route->lights, route->stop_signs, route->ego.extent[0]);
    REQUIRE(ground_truth.has_value());
    for (size_t t = 0; t + 2 < messages.size(); ++t) {
        const spc::JsonValue &message = messages[t + 1];
        auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(message, "snapshot"));
        REQUIRE(snapshot.has_value());
        auto result = shadow.step(*snapshot);
        if (!result) std::printf("tick %zu: %s\n", t, result.error().c_str());
        REQUIRE(result.has_value());
        auto observation = spc::lb1_observation_from_json(*spc::json_find(message, "ground_truth"));
        REQUIRE(observation.has_value());
        std::map<int64_t, std::string> light_states;
        for (const auto &[id, name] : snapshot->light_states) light_states[id] = name;
        const spc::InfractionFlags carla = ground_truth->update(snapshot->ego, light_states, *observation);
        shadow.telemetry(*result, carla);
        const spc::InfractionFlags pd = *result->pd_flags;
        run.ticks.push_back(std::format(
            "tick {} obs {} control {} {} {} pd {:.0f}{:.0f}{:.0f}{:.0f} carla {:.0f}{:.0f}{:.0f}{:.0f} target_speed {} "
            "goal {} {} intent {} {} held {} gear {} lights {} {}",
            t, recorded_policy->row_crcs.back(), hex_text(result->control[0]), hex_text(result->control[1]),
            hex_text(result->control[2]), pd.collision, pd.offroad, pd.red_light, pd.stop_sign, carla.collision,
            carla.offroad, carla.red_light, carla.stop_sign, hex_text(shadow.target_speed_mps()),
            shadow.goal_window().current_index(), shadow.goal_window().window_start(),
            hex_text(shadow.intent_accel_mps2()), hex_text(shadow.intent_steering_rad()), shadow.held() ? 1 : 0,
            shadow.controller().engaged_gear(),
            crc_hex(shadow.light_states().data(), shadow.light_states().size() * sizeof(int32_t)),
            crc_hex(shadow.yellow_remaining_s().data(), shadow.yellow_remaining_s().size() * sizeof(float))));
    }

    // the outputs
    for (const spc::NpyArray &array : shadow.world_log_arrays()) {
        if (array.descr.starts_with("<U")) continue;  // text: the meta, which world_log_meta records
        std::string shape;
        for (size_t dim = 0; dim < array.shape.size(); ++dim) shape += std::format("{}{}", dim == 0 ? "" : ", ", array.shape[dim]);
        run.world_log.push_back(std::format("world_log {} {} [{}] {}", array.name, numpy_dtype(array.descr), shape,
                                            crc_hex(array.bytes.data(), array.bytes.size())));
    }
    std::ranges::sort(run.world_log);
    auto finished = shadow.finish();
    REQUIRE(finished.has_value());
    run.telemetry_csv = read_file(settings.telemetry_dir + "/route_golden.csv");
    REQUIRE(fs::is_regular_file(settings.world_log_dir + "/route_golden.npz"));
    const std::vector<uint8_t> raw = inflate_all(read_file(settings.obs_html_dir + "/route_golden.replay.zlib"));
    uint32_t header_length = 0;
    std::memcpy(&header_length, raw.data(), 4);
    const std::string header(reinterpret_cast<const char *>(raw.data()) + 4, header_length);
    const size_t data_start = 4 + header_length + (4 - (4 + header_length) % 4) % 4;
    run.replay = std::format("replay_data {}\nreplay_header {}\n", raw.size() - data_start, recorded(header));
    auto parsed = spc::json_parse(header);
    REQUIRE(parsed.has_value());
    const spc::JsonValue *chunks = spc::json_find(*parsed, "chunks");
    REQUIRE(chunks != nullptr);
    for (const spc::JsonMember &chunk : chunks->object_members) {
        const auto offset = static_cast<size_t>(spc::json_find(chunk.value, "offset")->integer_value);
        const auto bytes = static_cast<size_t>(spc::json_find(chunk.value, "nbytes")->integer_value);
        REQUIRE(data_start + offset + bytes <= raw.size());
        run.replay += std::format("replay_chunk {} {} {}\n", chunk.key, bytes, crc_hex(raw.data() + data_start + offset, bytes));
    }
    run.replay += "end\n";
    return run;
}

// A replay file: its frame count, its slot counts and the bytes of each chunk.
struct ReplayFile {
    int64_t frames = 0;
    int64_t agent_cap = 0, total_agents = 0, traffic_cap = 0, traffic_static_count = 0;
    std::map<std::string, std::string> chunks;
};

ReplayFile replay_file(const std::string &path) {
    const std::vector<uint8_t> raw = inflate_all(read_file(path));
    uint32_t header_length = 0;
    std::memcpy(&header_length, raw.data(), 4);
    const size_t data_start = 4 + header_length + (4 - (4 + header_length) % 4) % 4;
    auto header = spc::json_parse(std::string(reinterpret_cast<const char *>(raw.data()) + 4, header_length));
    REQUIRE(header.has_value());
    ReplayFile replay;
    replay.frames = spc::json_find(*header, "frames")->integer_value;
    replay.agent_cap = spc::json_find(*header, "agent_cap")->integer_value;
    replay.total_agents = spc::json_find(*header, "total_agents")->integer_value;
    replay.traffic_cap = spc::json_find(*header, "traffic_cap")->integer_value;
    replay.traffic_static_count = spc::json_find(*header, "traffic_static_count")->integer_value;
    for (const spc::JsonMember &chunk : spc::json_find(*header, "chunks")->object_members) {
        const auto offset = static_cast<size_t>(spc::json_find(chunk.value, "offset")->integer_value);
        const auto bytes = static_cast<size_t>(spc::json_find(chunk.value, "nbytes")->integer_value);
        REQUIRE(data_start + offset + bytes <= raw.size());
        replay.chunks[chunk.key] = std::string(reinterpret_cast<const char *>(raw.data()) + data_start + offset, bytes);
    }
    return replay;
}

// lb1_expected.txt from a run: the calibration, the transform, the set-up lines, the ticks, then controller_stats and
// world_log_meta as the golden has them (recorded by the reference and not compared here), the world log's arrays.
std::string expected_text(const RouteRun &run, const std::string &golden_text) {
    std::string text = std::format("calibration {} {} {} {} {}\n", hex_text(run.calibration.tx),
                                   hex_text(run.calibration.ty), hex_text(run.calibration.z_offset),
                                   hex_text(run.calibration.residual_before_m), hex_text(run.calibration.residual_after_m));
    text += std::format("transform {} {} {}\n", hex_text(run.transform.tx), hex_text(run.transform.ty),
                        hex_text(run.transform.tz));
    for (const char *tag : kSetupTags) text += std::string(tag) + " " + run.setup.at(tag) + "\n";
    for (const std::string &tick : run.ticks) text += tick + "\n";
    for (const std::string &line : lines_of(golden_text)) {
        if (line.starts_with("controller_stats ") || line.starts_with("world_log_meta ")) text += line + "\n";
    }
    for (const std::string &line : run.world_log) text += line + "\n";
    return text + "end\n";
}

// The rest of a golden line after its tag, as load_expected split it.
std::string joined(const std::vector<std::string> &tokens, size_t first = 0) {
    std::string text;
    for (size_t k = first; k < tokens.size(); ++k) text += (k == first ? "" : " ") + tokens[k];
    return text;
}

}  // namespace

// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): lb1_expected.txt, lb1_telemetry.csv and
// lb1_replay.txt are written first from a run of the route (the stream and the recorded policy outputs of
// lb1_expected.safetensors are inputs and stay).
TEST_CASE(the_shadow_ego_reproduces_the_reference_server_on_the_golden_route) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    REQUIRE(messages.size() >= 3);
    Expected expected = load_expected();
    if (test::updating_goldens()) {
        const RouteRun written = run_golden_route(expected, messages, kOutput + "/shadow_update");
        test::write_golden_file(kGolden + "/lb1_expected.txt", expected_text(written, read_file(kGolden + "/lb1_expected.txt")));
        test::write_golden_file(kGolden + "/lb1_telemetry.csv", written.telemetry_csv);
        test::write_golden_file(kGolden + "/lb1_replay.txt", written.replay);
        expected = load_expected();
    }
    const RouteRun run = run_golden_route(expected, messages, kOutput + "/shadow");

    // the route's set-up: the offset calibration's least squares to within 1e-9 (numpy's lstsq against the normal
    // equations, cosim_bridge.hpp), everything else as the golden's text (a number's text is its bits)
    const auto &calibration = expected.lines.at("calibration");
    CHECK_NEAR(run.calibration.tx, hex(calibration[0]), 1e-9);
    CHECK_NEAR(run.calibration.ty, hex(calibration[1]), 1e-9);
    CHECK_NEAR(run.calibration.z_offset, hex(calibration[2]), 1e-9);
    CHECK_NEAR(run.calibration.residual_before_m, hex(calibration[3]), 1e-9);
    CHECK_NEAR(run.calibration.residual_after_m, hex(calibration[4]), 1e-9);
    const auto &transform = expected.lines.at("transform");
    CHECK_NEAR(run.transform.tx, hex(transform[0]), 1e-9);
    CHECK_NEAR(run.transform.ty, hex(transform[1]), 1e-9);
    CHECK_NEAR(run.transform.tz, hex(transform[2]), 1e-9);
    for (const char *tag : kSetupTags) {
        if (!CHECK_EQ(run.setup.at(tag), joined(expected.lines.at(tag)))) test::note(std::string("set-up line ") + tag);
    }

    // every tick
    REQUIRE(run.ticks.size() == expected.ticks.size());
    int mismatched_ticks = 0;
    for (size_t t = 0; t < run.ticks.size(); ++t) {
        const std::string wanted = joined(expected.ticks[t]);
        if (run.ticks[t] != wanted) {
            if (mismatched_ticks < 5) std::printf("tick %zu\n  want %s\n  got  %s\n", t, wanted.c_str(), run.ticks[t].c_str());
            ++mismatched_ticks;
        }
    }
    CHECK_EQ(mismatched_ticks, 0);

    // the outputs: the world log's arrays, the telemetry file, the replay's header, size and chunks
    CHECK_EQ(run.world_log, expected.world_log);
    CHECK_EQ(run.telemetry_csv, read_file(kGolden + "/lb1_telemetry.csv"));
    CHECK_EQ(run.replay, read_file(kGolden + "/lb1_replay.txt"));
}

// Not in the reference, which keeps a route's first COSIM_OBS_HTML_MAX_STEPS ticks: with COSIM_OBS_HTML_MAX_PARTS the
// rest follows in further files of as many frames each (cosim_obs_replay.hpp), which together hold what one file of
// the whole route holds.
TEST_CASE(a_long_route_is_kept_whole_in_replay_files_of_max_steps_frames_each) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    const Expected expected = load_expected();
    const auto ticks = static_cast<int64_t>(messages.size()) - 2;
    REQUIRE(ticks > 2 * 128 && ticks < 3 * 128);
    const RouteRun whole_run = run_golden_route(expected, messages, kOutput + "/shadow_whole");
    const ReplayFile whole = replay_file(kOutput + "/shadow_whole/obs_html/route_golden.replay.zlib");
    REQUIRE(whole.frames == ticks);

    // no limit: three files, the last with the rest; the route is driven as without parts
    const std::string folder = kOutput + "/shadow_parts/obs_html/";
    const RouteRun parts_run = run_golden_route(expected, messages, kOutput + "/shadow_parts", 128, 0);
    CHECK(parts_run.ticks == whole_run.ticks);
    CHECK_EQ(parts_run.telemetry_csv, whole_run.telemetry_csv);
    CHECK_EQ(spc::cosim_obs_replay_file(folder + "route_golden", 1), folder + "route_golden.replay.zlib");
    CHECK_EQ(spc::cosim_obs_replay_file(folder + "route_golden", 3), folder + "route_golden.replay.part3.zlib");
    CHECK_EQ(spc::cosim_obs_replay_page_file(folder + "route_golden", 1), folder + "route_golden.html");
    CHECK_EQ(spc::cosim_obs_replay_page_file(folder + "route_golden", 3), folder + "route_golden_part3.html");
    std::vector<ReplayFile> parts;
    for (int part = 1; part <= 3; ++part) {
        REQUIRE(fs::is_regular_file(spc::cosim_obs_replay_file(folder + "route_golden", part)));
        parts.push_back(replay_file(spc::cosim_obs_replay_file(folder + "route_golden", part)));
    }
    CHECK(!fs::exists(spc::cosim_obs_replay_file(folder + "route_golden", 4)));
    CHECK_EQ(parts[0].frames, int64_t{128});
    CHECK_EQ(parts[1].frames, int64_t{128});
    CHECK_EQ(parts[2].frames, ticks - 2 * 128);
    // every chunk with one row per frame: the parts' rows one after the other are the whole route's
    for (const char *name : {"agent_f32", "agent_i32", "metrics_f32", "traffic_i16", "goals_f32", "rewards_f32",
                             "coefs_f32", "raw_action", "clipped_action", "value", "entropy", "action_index",
                             "policy_probs"}) {
        REQUIRE(whole.chunks.contains(name));
        std::string joined_parts;
        for (const ReplayFile &part : parts) {
            REQUIRE(part.chunks.contains(name));
            joined_parts += part.chunks.at(name);
        }
        if (!CHECK(joined_parts == whole.chunks.at(name))) test::note(std::string("chunk ") + name);
    }

    // two parts allowed: the route's first 256 ticks; one (the default, the reference): its first 128
    run_golden_route(expected, messages, kOutput + "/shadow_two_parts", 128, 2);
    const std::string two = kOutput + "/shadow_two_parts/obs_html/route_golden";
    CHECK_EQ(replay_file(spc::cosim_obs_replay_file(two, 1)).frames, int64_t{128});
    const ReplayFile second = replay_file(spc::cosim_obs_replay_file(two, 2));
    CHECK_EQ(second.frames, int64_t{128});
    CHECK(second.chunks.at("agent_f32") == parts[1].chunks.at("agent_f32"));
    CHECK(!fs::exists(spc::cosim_obs_replay_file(two, 3)));
    run_golden_route(expected, messages, kOutput + "/shadow_one_part", 128, 1);
    const std::string one = kOutput + "/shadow_one_part/obs_html/route_golden";
    const ReplayFile first = replay_file(spc::cosim_obs_replay_file(one, 1));
    CHECK_EQ(first.frames, int64_t{128});
    CHECK(first.chunks.at("agent_f32") == parts[0].chunks.at("agent_f32"));
    CHECK(!fs::exists(spc::cosim_obs_replay_file(one, 2)));
}

// Not in the reference: the compact capture (COSIM_OBS_HTML_COMPACT; cosim_obs_replay.hpp). Its file holds of every
// frame the full file's rows of the agent slots in use (the ego and the tick's partners) and of the traffic controls
// within 250 m of the route, nothing of the slots the shadow ego parks far away, and the policy's outputs as they
// are: the viewer's format with fewer slots.
TEST_CASE(a_compact_replay_holds_the_agent_slots_in_use_and_the_traffic_controls_near_the_route) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    const Expected expected = load_expected();
    const RouteRun full_run = run_golden_route(expected, messages, kOutput + "/shadow_full");
    const ReplayFile full = replay_file(kOutput + "/shadow_full/obs_html/route_golden.replay.zlib");
    const RouteRun compact_run = run_golden_route(expected, messages, kOutput + "/shadow_compact", 0, 1, 149);
    const ReplayFile compact = replay_file(kOutput + "/shadow_compact/obs_html/route_golden.replay.zlib");
    CHECK(compact_run.ticks == full_run.ticks);  // the route is driven as with the full capture
    CHECK_EQ(compact_run.telemetry_csv, full_run.telemetry_csv);
    REQUIRE(compact.frames == full.frames);
    const auto frames = static_cast<size_t>(full.frames);
    REQUIRE(frames + 2 == messages.size());

    // the agent slots: as many as the fullest tick uses, the ego and its partners
    std::vector<size_t> in_use;
    size_t most = 1;
    for (size_t t = 0; t < frames; ++t) {
        const spc::JsonValue *snapshot = spc::json_find(messages[t + 1], "snapshot");
        REQUIRE(snapshot != nullptr);
        in_use.push_back(1 + spc::json_find(*snapshot, "partners")->array_items.size());
        most = std::max(most, in_use.back());
    }
    const auto full_slots = static_cast<size_t>(full.agent_cap);
    REQUIRE(most > 1 && most < full_slots);  // the route has partners, and slots without one
    CHECK_EQ(compact.agent_cap, static_cast<int64_t>(most));
    CHECK_EQ(compact.total_agents, static_cast<int64_t>(most));
    for (const char *name : {"agent_f32", "agent_i32", "metrics_f32", "goals_f32", "rewards_f32", "coefs_f32"}) {
        const std::string &whole = full.chunks.at(name), &kept = compact.chunks.at(name);
        const size_t width = whole.size() / (frames * full_slots);  // bytes of one slot's row
        REQUIRE(width > 0 && whole.size() == frames * full_slots * width);
        REQUIRE(kept.size() == frames * most * width);
        int wrong_rows = 0, filled_unused_rows = 0;
        for (size_t t = 0; t < frames; ++t) {
            const std::string_view row_whole(whole.data() + t * full_slots * width, in_use[t] * width);
            const std::string_view row_kept(kept.data() + t * most * width, in_use[t] * width);
            if (row_whole != row_kept) ++wrong_rows;
            const std::string_view unused(kept.data() + (t * most + in_use[t]) * width, (most - in_use[t]) * width);
            if (unused.find_first_not_of('\0') != std::string_view::npos) ++filled_unused_rows;
        }
        if (!CHECK_EQ(wrong_rows, 0)) test::note(std::string("chunk ") + name);
        if (!CHECK_EQ(filled_unused_rows, 0)) test::note(std::string("chunk ") + name);
    }
    // a slot not in use is no agent to the viewer (agent_i32's field 2, sim_valid), where the full file has a
    // parked one
    const size_t i32_width = full.chunks.at("agent_i32").size() / (frames * full_slots);
    int32_t parked_valid = 0;
    std::memcpy(&parked_valid, full.chunks.at("agent_i32").data() + (full_slots - 1) * i32_width + 2 * sizeof(int32_t),
                sizeof parked_valid);
    CHECK_EQ(parked_valid, 1);

    // the traffic controls: those with an end of their stop line within 250 m of the route's dense plan
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    const std::string &lines = full.chunks.at("traffic_stop_lines");
    const auto controls = static_cast<size_t>(full.traffic_static_count);
    REQUIRE(lines.size() == controls * 6 * sizeof(float));
    std::vector<size_t> kept_controls;
    for (size_t control = 0; control < controls; ++control) {
        float line[6];
        std::memcpy(line, lines.data() + control * sizeof line, sizeof line);
        bool near = false;
        for (const auto &point : route->dense_plan) {
            const auto [bx, by] = full_run.transform.loc_to_bin(point[0], point[1]);
            const auto x = static_cast<float>(bx), y = static_cast<float>(by);
            near = near || std::hypot(line[0] - x, line[1] - y) <= 250.0f || std::hypot(line[3] - x, line[4] - y) <= 250.0f;
        }
        if (near) kept_controls.push_back(control);
    }
    REQUIRE(!kept_controls.empty());
    CHECK_EQ(compact.traffic_static_count, static_cast<int64_t>(kept_controls.size()));
    CHECK_EQ(compact.traffic_cap, static_cast<int64_t>(kept_controls.size()));
    const std::string &types = full.chunks.at("traffic_types"), &states = full.chunks.at("traffic_i16");
    const size_t state_width = states.size() / (frames * controls);
    std::string kept_lines, kept_types, kept_states;
    for (size_t control : kept_controls) {
        kept_lines += lines.substr(control * 6 * sizeof(float), 6 * sizeof(float));
        kept_types += types.substr(control * sizeof(int16_t), sizeof(int16_t));
    }
    for (size_t t = 0; t < frames; ++t) {
        for (size_t control : kept_controls) kept_states += states.substr((t * controls + control) * state_width, state_width);
    }
    CHECK(compact.chunks.at("traffic_stop_lines") == kept_lines);
    CHECK(compact.chunks.at("traffic_types") == kept_types);
    CHECK(compact.chunks.at("traffic_i16") == kept_states);

    // everything else is the full file's: the roads, the policy's outputs, the observations
    for (const auto &[name, bytes] : full.chunks) {
        if (name.starts_with("agent_") || name.starts_with("traffic_") || name == "metrics_f32" || name == "goals_f32"
            || name == "rewards_f32" || name == "coefs_f32") {
            continue;
        }
        REQUIRE(compact.chunks.contains(name));
        if (!CHECK(compact.chunks.at(name) == bytes)) test::note("chunk " + name);
    }
    CHECK_EQ(compact.chunks.size(), full.chunks.size());

    // with a limit below the fullest tick's partners a frame keeps the ego and its first two partners (the agent
    // sends them nearest first): the route is driven alike, and the file has three slots
    const RouteRun capped_run = run_golden_route(expected, messages, kOutput + "/shadow_compact_capped", 0, 1, 2);
    const ReplayFile capped = replay_file(kOutput + "/shadow_compact_capped/obs_html/route_golden.replay.zlib");
    CHECK(capped_run.ticks == full_run.ticks);
    CHECK_EQ(capped_run.telemetry_csv, full_run.telemetry_csv);
    REQUIRE(capped.frames == full.frames && most > 3);
    CHECK_EQ(capped.agent_cap, static_cast<int64_t>(3));
    CHECK_EQ(capped.total_agents, static_cast<int64_t>(3));
    for (const char *name : {"agent_f32", "agent_i32", "metrics_f32", "goals_f32", "rewards_f32", "coefs_f32"}) {
        const std::string &whole = full.chunks.at(name), &kept = capped.chunks.at(name);
        const size_t width = whole.size() / (frames * full_slots);
        REQUIRE(kept.size() == frames * 3 * width);
        int wrong_rows = 0, filled_unused_rows = 0;
        for (size_t t = 0; t < frames; ++t) {
            const size_t slots = std::min<size_t>(in_use[t], 3);
            if (std::string_view(whole.data() + t * full_slots * width, slots * width)
                != std::string_view(kept.data() + t * 3 * width, slots * width)) {
                ++wrong_rows;
            }
            const std::string_view unused(kept.data() + (t * 3 + slots) * width, (3 - slots) * width);
            if (unused.find_first_not_of('\0') != std::string_view::npos) ++filled_unused_rows;
        }
        if (!CHECK_EQ(wrong_rows, 0)) test::note(std::string("capped chunk ") + name);
        if (!CHECK_EQ(filled_unused_rows, 0)) test::note(std::string("capped chunk ") + name);
    }
    for (const auto &[name, bytes] : compact.chunks) {  // everything but the agents' rows is the compact file's
        if (name.starts_with("agent_") || name == "metrics_f32" || name == "goals_f32" || name == "rewards_f32"
            || name == "coefs_f32") {
            continue;
        }
        REQUIRE(capped.chunks.contains(name));
        if (!CHECK(capped.chunks.at(name) == bytes)) test::note("capped chunk " + name);
    }

    // in parts, each part has its own fullest frame, the limit at most, and the same controls
    run_golden_route(expected, messages, kOutput + "/shadow_compact_parts", 128, 0, 2);
    const std::string parts = kOutput + "/shadow_compact_parts/obs_html/route_golden";
    size_t first_frame = 0;
    for (int part = 1; part <= 3; ++part) {
        const ReplayFile file = replay_file(spc::cosim_obs_replay_file(parts, part));
        const auto part_frames = static_cast<size_t>(file.frames);
        REQUIRE(first_frame + part_frames <= frames);
        size_t part_most = 1;
        for (size_t t = first_frame; t < first_frame + part_frames; ++t) part_most = std::max(part_most, in_use[t]);
        CHECK_EQ(file.agent_cap, static_cast<int64_t>(std::min<size_t>(part_most, 3)));
        CHECK(file.chunks.at("traffic_stop_lines") == kept_lines);
        CHECK(file.chunks.at("traffic_i16")
              == kept_states.substr(first_frame * kept_controls.size() * state_width,
                                    part_frames * kept_controls.size() * state_width));
        first_frame += part_frames;
    }
    CHECK_EQ(first_frame, frames);

    // the rule for the controls alone: an end of the stop line within the margin of a point of the route
    spc::CosimObsReplay capture;
    capture.env.scenario.traffic.resize(4);
    const float stop_lines[4][6] = {{0.0f, 30.0f, 0.0f, 3.0f, 30.0f, 0.0f},         // 30 m beside the first point
                                    {500.0f, 400.0f, 0.0f, 500.0f, 40.0f, 0.0f},    // its second end 40 m from the last
                                    {250.0f, 60.0f, 0.0f, 250.0f, 63.0f, 0.0f},     // 60 m from the route between its points
                                    {0.0f, -51.0f, 0.0f, 3.0f, -51.0f, 0.0f}};      // 51 m beside the first point
    for (size_t control = 0; control < 4; ++control) {
        std::copy_n(stop_lines[control], 6, capture.env.scenario.traffic[control].stop_line);
    }
    const std::vector<std::array<float, 2>> two_points = {{0.0f, 0.0f}, {500.0f, 0.0f}};
    spc::cosim_obs_replay_compact(capture, two_points, 50.0f, 7);
    REQUIRE(capture.compact.has_value());
    CHECK_EQ(capture.compact->max_agent_slots, 8);  // the ego's and seven partners'
    CHECK(capture.compact->traffic_kept == std::vector<int>({0, 1}));
}

TEST_CASE(the_policy_server_answers_the_route_over_its_socket) {
    // policy_server.py's protocol end to end: the stream's messages in, the replies' pedals as the reference's
    const Expected expected = load_expected();
    const std::vector<spc::JsonValue> messages = stream_messages();
    const spc::CosimSettings settings = settings_in(kOutput + "/server");
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->tensors = &expected.tensors;
    auto created = spc::ShadowEgo::create(kModel, "route_golden", settings,
                                          [recorded](std::span<const float> row, bool details) {
                                              return (*recorded)(row, details);
                                          });
    REQUIRE(created.has_value());
    int sockets[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    std::expected<void, std::string> served;
    std::thread server([&] { served = spc::cosim_serve(sockets[1], **created); });
    auto receive = [&] {
        auto text = spc::lb1_receive(sockets[0]);
        REQUIRE(text.has_value() && text->has_value());
        auto parsed = spc::json_parse(**text);
        REQUIRE(parsed.has_value());
        return *parsed;
    };
    const spc::JsonValue config = receive();
    CHECK_EQ(spc::json_find(config, "type")->string_value, std::string("config"));
    CHECK_EQ(spc::json_find(config, "partner_slots")->integer_value, int64_t{149});
    CHECK_EQ(spc::json_write(*spc::json_find(config, "light_probe_steps_m")), std::string("[0.0,3.0,6.0,10.0,15.0]"));
    for (size_t m = 0; m < messages.size(); ++m) {
        REQUIRE(spc::lb1_send(sockets[0], spc::json_write(messages[m])).has_value());
        const spc::JsonValue reply = receive();
        const std::string type = spc::json_find(reply, "type")->string_value;
        if (m == 0) {
            CHECK_EQ(type, std::string("ready"));
        } else if (m + 1 == messages.size()) {
            CHECK_EQ(type, std::string("done"));
        } else {
            REQUIRE(type == "control");
            const auto &control = spc::json_find(reply, "control")->array_items;
            const auto &e = expected.ticks[m - 1];
            for (size_t k = 0; k < 3; ++k) CHECK_EQ(control[k].number_value, hex(e[5 + k]));
        }
    }
    server.join();
    ::close(sockets[0]);
    ::close(sockets[1]);
    CHECK(served.has_value());
    CHECK_EQ(read_file(settings.telemetry_dir + "/route_golden.csv"), read_file(kGolden + "/lb1_telemetry.csv"));
}

TEST_CASE(an_npz_archive_holds_numpy_files) {
    const std::string path = kOutput + "/arrays.npz";
    fs::create_directories(kOutput);
    std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    REQUIRE(spc::npz_write(path, {spc::npy_array("a", "<f4", {2, 3}, values), spc::npy_string("meta", "{\"k\": 1}")})
                .has_value());
    const std::string archive = read_file(path);
    CHECK(archive.starts_with("PK\x03\x04"));
    CHECK(archive.find("a.npy") != std::string::npos);
    CHECK(archive.find("meta.npy") != std::string::npos);
    const std::vector<uint8_t> npy = spc::npy_bytes(spc::npy_array("a", "<f4", {2, 3}, values));
    const std::string head(reinterpret_cast<const char *>(npy.data()), 10);
    CHECK(head.starts_with("\x93NUMPY"));
    const size_t header_length = npy[8] | (npy[9] << 8);
    CHECK_EQ((10 + header_length) % 64, size_t{0});
    const std::string header(reinterpret_cast<const char *>(npy.data()) + 10, header_length);
    CHECK(header.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"));
    CHECK(header.ends_with("\n"));
    CHECK_EQ(npy.size(), 10 + header_length + values.size() * sizeof(float));
    const std::vector<uint8_t> text = spc::npy_bytes(spc::npy_string("meta", "ab"));
    const size_t text_header = text[8] | (text[9] << 8);
    CHECK(std::string(reinterpret_cast<const char *>(text.data()) + 10, text_header).starts_with("{'descr': '<U2', 'fortran_order': False, 'shape': (), }"));
}

// The reference's tests/unit_tests/test_light_timing.py checked carla_bridge.carla_yellow_remaining_s with these cases;
// the Python test went with carla_bridge.py (eval/, 2026-11-24), so the port keeps them here.
TEST_CASE(the_yellow_time_left_is_carlas_phase_timer_unless_a_scenario_froze_it) {
    const std::optional<double> left = spc::carla_yellow_remaining_s(0.5, 3.1);
    CHECK(left.has_value() && std::abs(*left - 2.6) < 1e-12);
    CHECK(spc::carla_yellow_remaining_s(3.3, 3.1) == std::optional<double>(0.0));
    CHECK(!spc::carla_yellow_remaining_s(0.5, 1e9).has_value());
}

TEST_CASE(python_and_numpy_arithmetic_helpers) {
    CHECK_EQ(spc::py::radians(180.0), 3.141592653589793);
    CHECK_EQ(spc::py::degrees(3.141592653589793), 180.0);
    CHECK_EQ(spc::py::mod(-30.0, 360.0), 330.0);
    CHECK_EQ(spc::py::mod(390.0, 360.0), 30.0);
    CHECK_EQ(spc::py::median({3.0, 1.0, 2.0}), 2.0);
    CHECK_EQ(spc::py::median({4.0, 1.0, 3.0, 2.0}), 2.5);
    CHECK(std::isnan(spc::py::median({})));
    const std::vector<double> xp = {0.0, 2.0, 4.0}, fp = {10.0, 20.0, 40.0};
    CHECK_EQ(spc::py::interp(-1.0, xp, fp), 10.0);
    CHECK_EQ(spc::py::interp(5.0, xp, fp), 40.0);
    CHECK_EQ(spc::py::interp(2.0, xp, fp), 20.0);
    CHECK_EQ(spc::py::interp(1.0, xp, fp), 15.0);
    CHECK_EQ(spc::py::interp(3.0, xp, fp), 30.0);
    CHECK_EQ(spc::py::clip(2.0, -1.0, 1.0), 1.0);
    CHECK(std::isnan(spc::py::clip(std::nan(""), -1.0, 1.0)));
}

TEST_CASE(the_settings_come_from_the_environment_with_the_reference_checks) {
    const std::string towns = std::string(SPC_REPO_ROOT) + "/maps/carla";
    for (const char *name : {"COSIM_MAX_SPEED_MPS", "COSIM_ZERO_PARTNER_STOPPED_TIME", "COSIM_VRU_SIZE_PAD_M",
                             "COSIM_OBS_SLOTS_PARTNERS_N", "COSIM_PEDAL_YELLOW_MARGIN", "COSIM_PEDAL_REVERSE",
                             "COSIM_SLIP_FORWARD_ONLY", "COSIM_STOP_SIGN_LANE_LINES", "COSIM_BRAKE_LIMIT_MPS2",
                             "COSIM_STEER_LIMIT_RAD", "COSIM_LATERAL_LIMIT_MPS2", "COSIM_ACCEL_LIMIT_MPS2", "COSIM_GOAL_RADIUS_M", "COSIM_ROUTE_GOAL_LANES",
                             "COSIM_GATE_GOAL_RADIUS_M", "COSIM_TWO_WHEELER_SIZE_PAD_M", "COSIM_PERCEIVED_SIZE_MARGIN_M",
                             "COSIM_STANDSTILL_JERK_DEADBAND_MPS3", "COSIM_TOWN_BIN_DIR",
                             "COSIM_TELEMETRY", "COSIM_OBS_HTML", "COSIM_OBS_HTML_RENDER", "COSIM_OBS_HTML_MAX_STEPS",
                             "COSIM_OBS_HTML_MAX_PARTS", "COSIM_OBS_HTML_COMPACT", "COSIM_WORLD_LOG", "COSIM_DEVICE"}) {
        ::unsetenv(name);
    }
    auto defaults = spc::cosim_settings_from_environment(towns);
    REQUIRE(defaults.has_value());
    CHECK_EQ(*defaults->max_speed_mps, 30.0);
    CHECK_EQ(*defaults->obs_slots_partners_n, 40);
    CHECK(defaults->zero_partner_stopped_time && defaults->pedal_yellow_margin && defaults->obs_html_render);
    CHECK_EQ(defaults->vru_size_pad_m, 0.8);
    CHECK_EQ(defaults->two_wheeler_size_pad_m, 0.0);  // ours, the true box (the reference: padded as a walker)
    CHECK_EQ(defaults->obs_html_max_steps, 12000);
    CHECK_EQ(defaults->obs_html_max_parts, 1);  // the reference: a route's first obs_html_max_steps ticks
    CHECK_EQ(defaults->obs_html_compact, 0);    // the reference: every agent slot and traffic control in a frame
    CHECK(!defaults->pedal_reverse);            // the reference: a standing ego never backs up
    CHECK(!defaults->slip_forward_only);        // the reference: the travel heading at every speed
    CHECK(!defaults->stop_sign_lane_lines);     // the reference: the trigger volume's reported width
    CHECK(!defaults->brake_limit_mps2);         // the reference: every agent brakes at 5 m/s^2 and is not told
    CHECK(!defaults->steer_limit_rad);          // the reference: 0.55 rad
    CHECK(!defaults->lateral_limit_mps2);       // the reference: 4 m/s^2
    CHECK(!defaults->accel_limit_mps2);         // the reference: C_acc 1, a positive cap of 2.5 m/s^2
    CHECK(!defaults->goal_radius_m);            // the reference: 10 m
    CHECK(!defaults->route_goal_lanes);         // the reference: the lane nearest to each goal
    CHECK(!defaults->gate_goal_radius_m);       // the reference: one radius for every goal
    CHECK_EQ(defaults->perceived_size_margin_m, 0.2);         // the reference's COSIM_EVAL_OVERRIDES
    CHECK_EQ(defaults->standstill_jerk_deadband_mps3, 1.5);
    CHECK(defaults->telemetry_dir.empty() && defaults->obs_html_dir.empty() && defaults->world_log_dir.empty());
    ::setenv("COSIM_MAX_SPEED_MPS", "", 1);
    ::setenv("COSIM_OBS_SLOTS_PARTNERS_N", "", 1);
    auto own_cap = spc::cosim_settings_from_environment(towns);
    REQUIRE(own_cap.has_value());
    CHECK(!own_cap->max_speed_mps && !own_cap->obs_slots_partners_n);
    ::setenv("COSIM_ZERO_PARTNER_STOPPED_TIME", "yes", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_ZERO_PARTNER_STOPPED_TIME");
    ::setenv("COSIM_VRU_SIZE_PAD_M", "-1", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::setenv("COSIM_VRU_SIZE_PAD_M", "0.5", 1);
    auto walker_pad = spc::cosim_settings_from_environment(towns);
    REQUIRE(walker_pad.has_value());
    CHECK_EQ(walker_pad->vru_size_pad_m, 0.5);
    CHECK_EQ(walker_pad->two_wheeler_size_pad_m, 0.0);  // the walkers' pad leaves the two-wheelers' alone
    ::setenv("COSIM_TWO_WHEELER_SIZE_PAD_M", "0.8", 1);  // the reference's
    auto two_wheeler_pad = spc::cosim_settings_from_environment(towns);
    REQUIRE(two_wheeler_pad.has_value());
    CHECK_EQ(two_wheeler_pad->vru_size_pad_m, 0.5);
    CHECK_EQ(two_wheeler_pad->two_wheeler_size_pad_m, 0.8);
    ::setenv("COSIM_TWO_WHEELER_SIZE_PAD_M", "", 1);  // empty text: unset
    auto empty_two_wheeler_pad = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_two_wheeler_pad.has_value());
    CHECK_EQ(empty_two_wheeler_pad->two_wheeler_size_pad_m, 0.0);
    for (const char *refused_pad : {"-0.1", "abc", "inf", "nan"}) {
        ::setenv("COSIM_TWO_WHEELER_SIZE_PAD_M", refused_pad, 1);
        auto refused_settings = spc::cosim_settings_from_environment(towns);
        REQUIRE(!refused_settings.has_value());
        CHECK(refused_settings.error().starts_with("COSIM_TWO_WHEELER_SIZE_PAD_M"));
    }
    ::unsetenv("COSIM_TWO_WHEELER_SIZE_PAD_M");
    ::unsetenv("COSIM_VRU_SIZE_PAD_M");
    ::setenv("COSIM_OBS_SLOTS_PARTNERS_N", "0", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_OBS_SLOTS_PARTNERS_N");
    ::setenv("COSIM_DEVICE", "cuda", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_DEVICE");
    ::setenv("COSIM_OBS_HTML_MAX_PARTS", "0", 1);  // the whole route
    auto whole_route = spc::cosim_settings_from_environment(towns);
    REQUIRE(whole_route.has_value());
    CHECK_EQ(whole_route->obs_html_max_parts, 0);
    for (const char *refused_parts : {"-1", "many"}) {
        ::setenv("COSIM_OBS_HTML_MAX_PARTS", refused_parts, 1);
        CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    }
    ::unsetenv("COSIM_OBS_HTML_MAX_PARTS");
    ::setenv("COSIM_OBS_HTML_COMPACT", "50", 1);
    auto compact_replay = spc::cosim_settings_from_environment(towns);
    REQUIRE(compact_replay.has_value());
    CHECK_EQ(compact_replay->obs_html_compact, 50);
    for (const char *refused_compact : {"yes", "-1"}) {
        ::setenv("COSIM_OBS_HTML_COMPACT", refused_compact, 1);
        CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    }
    ::unsetenv("COSIM_OBS_HTML_COMPACT");
    ::setenv("COSIM_PEDAL_REVERSE", "1", 1);
    auto with_reverse = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_reverse.has_value());
    CHECK(with_reverse->pedal_reverse);
    ::setenv("COSIM_PEDAL_REVERSE", "true", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_PEDAL_REVERSE");
    ::setenv("COSIM_SLIP_FORWARD_ONLY", "1", 1);
    auto slip_forward_only = spc::cosim_settings_from_environment(towns);
    REQUIRE(slip_forward_only.has_value());
    CHECK(slip_forward_only->slip_forward_only);
    ::setenv("COSIM_SLIP_FORWARD_ONLY", "yes", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_SLIP_FORWARD_ONLY");
    ::setenv("COSIM_STOP_SIGN_LANE_LINES", "1", 1);
    auto lane_lines = spc::cosim_settings_from_environment(towns);
    REQUIRE(lane_lines.has_value());
    CHECK(lane_lines->stop_sign_lane_lines);
    ::setenv("COSIM_STOP_SIGN_LANE_LINES", "yes", 1);
    auto refused_lane_lines = spc::cosim_settings_from_environment(towns);
    REQUIRE(!refused_lane_lines.has_value());
    CHECK_EQ(refused_lane_lines.error(), std::string("COSIM_STOP_SIGN_LANE_LINES must be '0' or '1', got 'yes'"));
    ::unsetenv("COSIM_STOP_SIGN_LANE_LINES");
    ::setenv("COSIM_BRAKE_LIMIT_MPS2", "7.5", 1);
    auto with_brake = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_brake.has_value());
    REQUIRE(with_brake->brake_limit_mps2.has_value());
    CHECK_EQ(*with_brake->brake_limit_mps2, 7.5);
    ::setenv("COSIM_BRAKE_LIMIT_MPS2", "", 1);  // empty text: the reference's 5, as unset
    auto empty_brake = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_brake.has_value());
    CHECK(!empty_brake->brake_limit_mps2);
    for (const char *refused_brake : {"abc", "0", "-1", "inf", "nan"}) {
        ::setenv("COSIM_BRAKE_LIMIT_MPS2", refused_brake, 1);
        auto refused_settings = spc::cosim_settings_from_environment(towns);
        REQUIRE(!refused_settings.has_value());
        CHECK(refused_settings.error().starts_with("COSIM_BRAKE_LIMIT_MPS2"));
    }
    ::unsetenv("COSIM_BRAKE_LIMIT_MPS2");
    ::setenv("COSIM_STEER_LIMIT_RAD", "0.83", 1);
    ::setenv("COSIM_LATERAL_LIMIT_MPS2", "7", 1);
    auto with_limits = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_limits.has_value());
    REQUIRE(with_limits->steer_limit_rad.has_value() && with_limits->lateral_limit_mps2.has_value());
    CHECK_EQ(*with_limits->steer_limit_rad, 0.83);
    CHECK_EQ(*with_limits->lateral_limit_mps2, 7.0);
    CHECK(!with_limits->brake_limit_mps2);
    ::setenv("COSIM_LATERAL_LIMIT_MPS2", "", 1);
    ::setenv("COSIM_STEER_LIMIT_RAD", "0", 1);
    auto refused_steer = spc::cosim_settings_from_environment(towns);
    REQUIRE(!refused_steer.has_value());
    CHECK_EQ(refused_steer.error(), std::string("COSIM_STEER_LIMIT_RAD must be a positive number of rad, got '0'"));
    ::unsetenv("COSIM_STEER_LIMIT_RAD");
    ::unsetenv("COSIM_LATERAL_LIMIT_MPS2");
    ::setenv("COSIM_ACCEL_LIMIT_MPS2", "3.75", 1);
    auto with_accel = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_accel.has_value());
    REQUIRE(with_accel->accel_limit_mps2.has_value());
    CHECK_EQ(*with_accel->accel_limit_mps2, 3.75);
    ::setenv("COSIM_ACCEL_LIMIT_MPS2", "", 1);  // empty text: the reference's C_acc 1, as unset
    auto empty_accel = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_accel.has_value());
    CHECK(!empty_accel->accel_limit_mps2);
    for (const char *refused_accel : {"abc", "0", "-1", "inf", "nan"}) {
        ::setenv("COSIM_ACCEL_LIMIT_MPS2", refused_accel, 1);
        auto refused_settings = spc::cosim_settings_from_environment(towns);
        REQUIRE(!refused_settings.has_value());
        CHECK(refused_settings.error().starts_with("COSIM_ACCEL_LIMIT_MPS2"));
    }
    ::unsetenv("COSIM_ACCEL_LIMIT_MPS2");
    ::setenv("COSIM_GOAL_RADIUS_M", "4.5", 1);
    auto with_radius = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_radius.has_value());
    REQUIRE(with_radius->goal_radius_m.has_value());
    CHECK_EQ(*with_radius->goal_radius_m, 4.5);
    ::setenv("COSIM_GOAL_RADIUS_M", "", 1);  // empty text: the reference's 10 m, as unset
    auto empty_radius = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_radius.has_value());
    CHECK(!empty_radius->goal_radius_m);
    for (const char *refused_radius : {"abc", "0", "-1", "inf", "nan"}) {
        ::setenv("COSIM_GOAL_RADIUS_M", refused_radius, 1);
        auto refused_settings = spc::cosim_settings_from_environment(towns);
        REQUIRE(!refused_settings.has_value());
        CHECK(refused_settings.error().starts_with("COSIM_GOAL_RADIUS_M"));
    }
    ::unsetenv("COSIM_GOAL_RADIUS_M");
    ::setenv("COSIM_ROUTE_GOAL_LANES", "1", 1);
    ::setenv("COSIM_GATE_GOAL_RADIUS_M", "2.5", 1);
    auto with_gates = spc::cosim_settings_from_environment(towns);
    REQUIRE(with_gates.has_value());
    CHECK(with_gates->route_goal_lanes);
    REQUIRE(with_gates->gate_goal_radius_m.has_value());
    CHECK_EQ(*with_gates->gate_goal_radius_m, 2.5);
    ::setenv("COSIM_GATE_GOAL_RADIUS_M", "", 1);  // empty text: no gates, as unset
    auto empty_gate = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_gate.has_value());
    CHECK(!empty_gate->gate_goal_radius_m);
    for (const char *refused_gate : {"abc", "0", "-1", "inf", "nan"}) {
        ::setenv("COSIM_GATE_GOAL_RADIUS_M", refused_gate, 1);
        auto refused_settings = spc::cosim_settings_from_environment(towns);
        REQUIRE(!refused_settings.has_value());
        CHECK(refused_settings.error().starts_with("COSIM_GATE_GOAL_RADIUS_M"));
    }
    ::unsetenv("COSIM_GATE_GOAL_RADIUS_M");
    ::setenv("COSIM_ROUTE_GOAL_LANES", "yes", 1);
    CHECK(!spc::cosim_settings_from_environment(towns).has_value());
    ::unsetenv("COSIM_ROUTE_GOAL_LANES");
    ::setenv("COSIM_PERCEIVED_SIZE_MARGIN_M", "0", 1);  // Town13 validation's (user, 2026-12-11)
    ::setenv("COSIM_STANDSTILL_JERK_DEADBAND_MPS3", "0", 1);
    auto true_size = spc::cosim_settings_from_environment(towns);
    REQUIRE(true_size.has_value());
    CHECK_EQ(true_size->perceived_size_margin_m, 0.0);
    CHECK_EQ(true_size->standstill_jerk_deadband_mps3, 0.0);
    ::setenv("COSIM_PERCEIVED_SIZE_MARGIN_M", "", 1);  // empty text: the reference's, as unset
    ::setenv("COSIM_STANDSTILL_JERK_DEADBAND_MPS3", "", 1);
    auto empty_margin = spc::cosim_settings_from_environment(towns);
    REQUIRE(empty_margin.has_value());
    CHECK_EQ(empty_margin->perceived_size_margin_m, 0.2);
    CHECK_EQ(empty_margin->standstill_jerk_deadband_mps3, 1.5);
    for (const char *name : {"COSIM_PERCEIVED_SIZE_MARGIN_M", "COSIM_STANDSTILL_JERK_DEADBAND_MPS3"}) {
        for (const char *refused_value : {"-0.1", "abc", "inf", "nan"}) {
            ::setenv(name, refused_value, 1);
            auto refused_settings = spc::cosim_settings_from_environment(towns);
            REQUIRE(!refused_settings.has_value());
            CHECK(refused_settings.error().starts_with(name));
        }
        ::unsetenv(name);
    }
    CHECK(!spc::cosim_settings_from_environment(kOutput).has_value());  // a folder without town maps
    ::unsetenv("COSIM_MAX_SPEED_MPS");

    // a speed cap outside the run's trained C_vel range is refused when the server starts (this run:
    // base_max_speed_mps 20, conditioning_speed_scale 2: [10, 40] m/s)
    spc::CosimSettings settings = *defaults;
    settings.max_speed_mps = 40.0;
    CHECK(spc::ShadowEgo::create(kModel, "route", settings).has_value());
    settings.max_speed_mps = 41.0;
    auto refused = spc::ShadowEgo::create(kModel, "route", settings);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("outside the trained C_vel range") != std::string::npos);
    // so is a braking limit for this run, which was trained without env.brake_limit_random_max_mps2
    settings.max_speed_mps = 30.0;
    settings.brake_limit_mps2 = 7.0;
    auto untrained_brake = spc::ShadowEgo::create(kModel, "route", settings);
    REQUIRE(!untrained_brake.has_value());
    CHECK(untrained_brake.error().find("needs a run trained with env.brake_limit_random_max_mps2") !=
          std::string::npos);
}

TEST_CASE(a_braking_limit_reaches_the_shadow_env_only_within_the_runs_trained_range) {
    // COSIM_BRAKE_LIMIT_MPS2 (ours; sim/README.md "The braking limit per agent"): the shadow env's
    // SimCosimSettings.brake_limit_mps2, 0 (the reference's 5 m/s^2) when unset
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::TrainerConfig config = run->config;
    REQUIRE(!config.env.brake_limit_random_max_mps2.has_value);
    spc::CosimCarlaSettings settings;
    settings.town_bin = "unused.bin";
    auto plain = spc::cosim_carla_env_setup(config, settings);
    REQUIRE(plain.has_value());
    CHECK_EQ(plain->cosim.brake_limit_mps2, 0.0);
    settings.brake_limit_mps2 = 7.0;
    auto untrained = spc::cosim_carla_env_setup(config, settings);
    REQUIRE(!untrained.has_value());
    CHECK(untrained.error().starts_with(
        "COSIM_BRAKE_LIMIT_MPS2=7.0 needs a run trained with env.brake_limit_random_max_mps2"));

    config.env.brake_limit_random_max_mps2 = {true, 11.0};
    auto trained = spc::cosim_carla_env_setup(config, settings);
    REQUIRE(trained.has_value());
    CHECK_EQ(trained->cosim.brake_limit_mps2, 7.0);
    CHECK(trained->env.brake_limit_random_max_mps2.has_value);
    CHECK_EQ(trained->env.brake_limit_random_max_mps2.value, 11.0);
    for (double edge : {5.0, 11.0}) {  // the ends of the trained draw U(5, 11)
        settings.brake_limit_mps2 = edge;
        auto at_edge = spc::cosim_carla_env_setup(config, settings);
        REQUIRE(at_edge.has_value());
        CHECK_EQ(at_edge->cosim.brake_limit_mps2, edge);
    }
    for (double outside : {12.0, 4.0}) {
        settings.brake_limit_mps2 = outside;
        auto refused = spc::cosim_carla_env_setup(config, settings);
        REQUIRE(!refused.has_value());
        CHECK(refused.error().find("is outside the trained braking range [5.0, 11.0] m/s^2") != std::string::npos);
    }
    settings.brake_limit_mps2.reset();
    auto unset = spc::cosim_carla_env_setup(config, settings);
    REQUIRE(unset.has_value());
    CHECK_EQ(unset->cosim.brake_limit_mps2, 0.0);
}

TEST_CASE(the_policy_is_told_the_braking_limit_of_the_carla_car) {
    // The whole shadow ego on the golden route's first tick, for a copy of the golden run that says it trained with
    // env.brake_limit_random_max_mps2 = 11 (a scripted policy in place of the network, which has one input fewer):
    // the column after the 18 reward coefficients is 2 * (7 - 5) / (11 - 5) - 1
    const std::string run_dir = kOutput + "/brake_run";
    fs::remove_all(run_dir);
    fs::create_directories(run_dir);
    fs::copy_file(kModel, run_dir + "/final_model.safetensors");
    fs::copy_file(kGolden + "/run_reference/config.yaml", run_dir + "/config.yaml");
    std::string config_full = read_file(kGolden + "/run_reference/config_full.yaml");
    const std::string anchor = "\n  max_speed_mps: null\n";
    const size_t at = config_full.find(anchor);
    REQUIRE(at != std::string::npos);
    config_full.insert(at + anchor.size(), "  brake_limit_random_max_mps2: 11.0\n");
    {
        std::ofstream file(run_dir + "/config_full.yaml", std::ios::binary);
        file << config_full;
        REQUIRE(file.good());
    }
    const std::vector<spc::JsonValue> messages = stream_messages();
    spc::CosimSettings settings = settings_in(kOutput + "/brake");
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    settings.brake_limit_mps2 = 7.0;
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto created = spc::ShadowEgo::create(run_dir + "/final_model.safetensors", "route_brake", settings,
                                          [rows](std::span<const float> row, bool) {
                                              rows->emplace_back(row.begin(), row.end());
                                              spc::CosimPolicyStep step;
                                              step.action = {0.0f, 0.0f};
                                              step.action_index = 0;
                                              return step;
                                          });
    if (!created) std::printf("ShadowEgo::create: %s\n", created.error().c_str());
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    auto initialized = shadow.init_route(*route);
    if (!initialized) std::printf("init_route: %s\n", initialized.error().c_str());
    REQUIRE(initialized.has_value());
    auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(snapshot.has_value());
    REQUIRE(shadow.step(*snapshot).has_value());
    REQUIRE(rows->size() == 1);
    const spc::ObservationLayout layout = spc::observation_layout(shadow.env_config());
    REQUIRE(rows->front().size() == static_cast<size_t>(layout.row_float_count));
    const size_t column = static_cast<size_t>(layout.ego_feature_count + 18);
    CHECK_NEAR(rows->front()[column], 2.0 * (7.0 - 5.0) / (11.0 - 5.0) - 1.0, 1e-6);
}

TEST_CASE(the_cars_limits_reach_the_shadow_envs_only_for_runs_that_were_told_them) {
    // sim/README.md "The car's options" (ours). CARLA's are named (COSIM_STEER_LIMIT_RAD, COSIM_LATERAL_LIMIT_MPS2); the
    // steering limits of nuPlan's and AlpaSim's cars are known, and a run that was trained with the key is told them
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::TrainerConfig config = run->config;
    spc::CosimCarlaSettings carla;
    carla.town_bin = "unused.bin";
    spc::CosimNuplanSettings nuplan{.city_bin = "unused.bin", .dt = 0.1, .iterations = 149, .num_agents = 64, .env_overrides = {}};
    spc::CosimAlpasimSettings alpasim;
    alpasim.scene_bin = "unused.bin";
    alpasim.ego_length_m = 5.0;
    for (const auto &setup : {spc::cosim_carla_env_setup(config, carla), spc::cosim_nuplan_env_setup(config, nuplan),
                              spc::cosim_alpasim_env_setup(config, alpasim)}) {
        REQUIRE(setup.has_value());
        CHECK_EQ(setup->cosim.steer_limit_rad, 0.0);
        CHECK_EQ(setup->cosim.lateral_limit_mps2, 0.0);
    }
    carla.steer_limit_rad = 0.83;
    auto untrained = spc::cosim_carla_env_setup(config, carla);
    REQUIRE(!untrained.has_value());
    CHECK(untrained.error().starts_with("COSIM_STEER_LIMIT_RAD=0.83 needs a run trained with env.steer_limit_random_max_rad"));

    config.env.steer_limit_random_max_rad = {true, 0.85};
    config.env.lateral_limit_random_max_mps2 = {true, 8.0};
    carla.lateral_limit_mps2 = 7.0;
    auto named = spc::cosim_carla_env_setup(config, carla);
    REQUIRE(named.has_value());
    CHECK_EQ(named->cosim.steer_limit_rad, 0.83);
    CHECK_EQ(named->cosim.lateral_limit_mps2, 7.0);
    carla.lateral_limit_mps2 = 3.5;
    auto refused = spc::cosim_carla_env_setup(config, carla);
    REQUIRE(!refused.has_value());
    CHECK(refused.error().find("is outside the trained cornering range [4.0, 8.0] m/s^2") != std::string::npos);

    auto city = spc::cosim_nuplan_env_setup(config, nuplan);
    REQUIRE(city.has_value());
    CHECK_EQ(city->cosim.steer_limit_rad, 0.85);  // its car steers by pi / 3: the top of the trained range
    CHECK_EQ(city->cosim.lateral_limit_mps2, 0.0);
    auto scene = spc::cosim_alpasim_env_setup(config, alpasim);
    REQUIRE(scene.has_value());
    // tan(0.667) / 2.85 m is AlpaSim's tightest curvature; the jerk model's car of 5 m has a wheelbase of 3 m
    CHECK_NEAR(scene->cosim.steer_limit_rad, std::atan(std::tan(0.667) / 2.85 * 3.0), 1e-12);
    CHECK_NEAR(spc::alpasim_steering(scene->cosim.steer_limit_rad, 3.0), 0.667, 1e-12);
    alpasim.ego_length_m = 0.0;  // a setup without a scene's ego keeps the reference's
    CHECK_EQ(spc::cosim_alpasim_env_setup(config, alpasim)->cosim.steer_limit_rad, 0.0);
}

TEST_CASE(the_shadow_envs_comfort_metric_counts_gas_whatever_the_run_trained_with) {
    // env.comfort_ignores_gas (ours; sim/README.md "Gas and the comfort term"): the replay pages show the reference's metric
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::TrainerConfig config = run->config;
    spc::CosimCarlaSettings carla;
    carla.town_bin = "unused.bin";
    const spc::CosimNuplanSettings nuplan{
        .city_bin = "unused.bin", .dt = 0.1, .iterations = 149, .num_agents = 64, .env_overrides = {}};
    spc::CosimAlpasimSettings alpasim;
    alpasim.scene_bin = "unused.bin";
    for (const bool ignored : {false, true}) {
        config.env.comfort_ignores_gas = ignored;
        for (const auto &setup : {spc::cosim_carla_env_setup(config, carla), spc::cosim_nuplan_env_setup(config, nuplan),
                                  spc::cosim_alpasim_env_setup(config, alpasim)}) {
            REQUIRE(setup.has_value());
            CHECK(!setup->env.comfort_ignores_gas);
        }
    }
}

TEST_CASE(a_shadow_env_knows_how_its_simulators_car_understeers_behind_the_commands) {
    // sim/README.md "The car's options" (ours): CARLA's car drives what the pedal map is given and nuPlan's is kinematic;
    // AlpaSim's understeers where the driver sends the commands as they are. Only a run trained with understeering cars
    // gets it, and no more than training drew
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::TrainerConfig config = run->config;
    spc::CosimCarlaSettings carla;
    carla.town_bin = "unused.bin";
    const spc::CosimNuplanSettings nuplan{
        .city_bin = "unused.bin", .dt = 0.1, .iterations = 149, .num_agents = 64, .env_overrides = {}};
    spc::CosimAlpasimSettings corrected, plain;
    corrected.scene_bin = plain.scene_bin = "unused.bin";
    plain.understeer_s2pm2 = 0.00122;
    CHECK_EQ(spc::cosim_alpasim_env_setup(config, plain)->cosim.understeer_s2pm2, 0.0);  // trained without the key
    for (const auto &[key, expected] : {std::pair{0.002, 0.00122}, std::pair{0.001, 0.001}}) {
        config.env.understeer_random_max_s2pm2 = {true, key};
        CHECK_EQ(spc::cosim_carla_env_setup(config, carla)->cosim.understeer_s2pm2, 0.0);
        CHECK_EQ(spc::cosim_nuplan_env_setup(config, nuplan)->cosim.understeer_s2pm2, 0.0);
        CHECK_EQ(spc::cosim_alpasim_env_setup(config, corrected)->cosim.understeer_s2pm2, 0.0);
        CHECK_EQ(spc::cosim_alpasim_env_setup(config, plain)->cosim.understeer_s2pm2, expected);
    }
}

TEST_CASE(a_run_with_the_cars_options_is_told_carlas_yaw_its_limits_and_what_the_car_does) {
    // The whole shadow ego on three ticks of the golden route for a copy of the golden run that says it trained with the
    // car's options: the car speeds up by 2 m/s^2 and turns by 10 degrees a second, its centre swinging sideways
    const std::string run_dir = kOutput + "/car_options_run";
    fs::remove_all(run_dir);
    fs::create_directories(run_dir);
    fs::copy_file(kModel, run_dir + "/final_model.safetensors");
    fs::copy_file(kGolden + "/run_reference/config.yaml", run_dir + "/config.yaml");
    std::string config_full = read_file(kGolden + "/run_reference/config_full.yaml");
    const std::string anchor = "\n  max_speed_mps: null\n";
    const size_t at = config_full.find(anchor);
    REQUIRE(at != std::string::npos);
    config_full.insert(at + anchor.size(), "  steer_limit_random_max_rad: 0.85\n  lateral_limit_random_max_mps2: 8.0\n"
                                           "  rear_axle_random_max_ratio: 0.34\n  understeer_random_max_s2pm2: 0.002\n"
                                           "  steer_lag_random_max_s: 0.3\n  accel_lag_random_max_s: 0.3\n"
                                           "  steer_offset_random_max_rad: 0.07\n  obs_measured_motion: true\n");
    {
        std::ofstream file(run_dir + "/config_full.yaml", std::ios::binary);
        file << config_full;
        REQUIRE(file.good());
    }
    const std::vector<spc::JsonValue> messages = stream_messages();
    spc::CosimSettings settings = settings_in(kOutput + "/car_options");
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    settings.steer_limit_rad = 0.83;
    settings.lateral_limit_mps2 = 7.0;
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto created = spc::ShadowEgo::create(run_dir + "/final_model.safetensors", "route_car_options", settings,
                                          [rows](std::span<const float> row, bool) {
                                              rows->emplace_back(row.begin(), row.end());
                                              spc::CosimPolicyStep step;
                                              step.action = {0.5f, 1.0f};  // 2 and 4 m/s^3
                                              step.action_index = 0;
                                              return step;
                                          });
    if (!created) std::printf("ShadowEgo::create: %s\n", created.error().c_str());
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    REQUIRE(shadow.init_route(*route).has_value());
    auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(snapshot.has_value());
    snapshot->partners.clear();
    snapshot->ego_gear = 1;
    const double yaw_rad = snapshot->ego[3] * std::numbers::pi / 180.0;
    constexpr double kTickS = 0.05, kSwingMps = 0.3;
    REQUIRE(route->tick_dt == kTickS);
    for (int tick = 0; tick < 4; ++tick) {
        const double speed = 8.0 + 2.0 * kTickS * tick;
        snapshot->ego[4] = speed * std::cos(yaw_rad) - kSwingMps * std::sin(yaw_rad);
        snapshot->ego[5] = speed * std::sin(yaw_rad) + kSwingMps * std::cos(yaw_rad);
        snapshot->ego[7] = -10.0;  // degrees a second; CARLA's y axis is mirrored, so this is a turn to the left here
        auto stepped = shadow.step(*snapshot);
        if (!stepped) std::printf("step: %s\n", stepped.error().c_str());
        REQUIRE(stepped.has_value());
        const spc::CarlaBinState bin = shadow.transform().state_to_bin(
            snapshot->ego[0], snapshot->ego[1], snapshot->ego[2], snapshot->ego[3], snapshot->ego[4], snapshot->ego[5],
            snapshot->ego[7], snapshot->ego[8], snapshot->ego[9], route->ego.box_z, route->ego.extent[2]);
        CHECK_EQ(shadow.told_heading_rad(), bin.heading);  // no slip, though the command steers from the second tick on
        CHECK_NEAR(shadow.measured_yaw_rate_radps(), 10.0 * std::numbers::pi / 180.0, 1e-12);
        CHECK_NEAR(shadow.measured_accel_mps2(), tick == 0 ? 0.0 : 2.0, 1e-9);
    }
    REQUIRE(rows->size() == 4);
    const SimEnvConfig &env = shadow.env_config();
    const spc::ObservationLayout layout = spc::observation_layout(env);
    const std::vector<float> &row = rows->back();
    REQUIRE(row.size() == static_cast<size_t>(layout.row_float_count));
    const auto ego_columns = static_cast<size_t>(layout.ego_feature_count);
    CHECK_EQ(layout.ego_feature_count, 14);
    CHECK_NEAR(row[0] * env.obs_norm_speed_mps, 8.3, 1e-4);  // along the car, without the centre's swing
    CHECK_NEAR(row[4] * 5.0, 3 * 2.0 * kTickS, 1e-5);        // the commands: three ticks of 2 and 4 m/s^3 ...
    CHECK_NEAR(row[5] * 4.0, 3 * 4.0 * kTickS, 0.05);        // (a held steering asks for more as the speed grows)
    CHECK_NEAR(row[ego_columns - 3], 10.0 * std::numbers::pi / 180.0, 1e-6);  // ... and what the car does
    CHECK_NEAR(row[ego_columns - 2] * 5.0, 2.0, 1e-5);
    CHECK_NEAR(row[ego_columns - 1] * 4.0, 8.3 * 10.0 * std::numbers::pi / 180.0, 1e-4);
    CHECK_NEAR(row[ego_columns + 18], 2.0 * 0.33 / 0.35 - 1.0, 1e-5);  // no braking limit's column in this run
    CHECK_NEAR(row[ego_columns + 19], 0.5, 1e-6);

    // At 25 m/s the policy, which steers ever more, commands the 7 m/s^2 of cornering it is told and no more: CARLA's car
    // drives what the pedal map is given, however much training's cars understeered (a car with k = 0.002 would need 15.75)
    for (int tick = 0; tick < 60; ++tick) {
        snapshot->ego[4] = 25.0 * std::cos(yaw_rad);
        snapshot->ego[5] = 25.0 * std::sin(yaw_rad);
        REQUIRE(shadow.step(*snapshot).has_value());
    }
    CHECK_NEAR(rows->back()[0] * env.obs_norm_speed_mps, 25.0, 1e-4);
    CHECK_NEAR(rows->back()[5] * 4.0, 7.0, 0.1);  // the steering for it at the step's end, 0.125 m/s faster
    REQUIRE(shadow.finish().has_value());
}

TEST_CASE(an_acceleration_cap_reaches_the_shadow_env_as_c_acc_only_within_the_trained_range) {
    // COSIM_ACCEL_LIMIT_MPS2 (ours): SimCosimSettings.conditioning_accel_scale = the cap / 2.5 m/s^2, 1.0 (the
    // reference's) when unset; every run draws C_acc from [0.666, 1.5]
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::CosimCarlaSettings settings;
    settings.town_bin = "unused.bin";
    auto plain = spc::cosim_carla_env_setup(run->config, settings);
    REQUIRE(plain.has_value());
    CHECK_EQ(plain->cosim.conditioning_accel_scale, 1.0);
    for (const auto &[cap, accel_scale] : {std::pair{3.75, 1.5}, std::pair{2.0, 0.8}, std::pair{1.7, 0.68}}) {
        settings.accel_limit_mps2 = cap;
        auto inside = spc::cosim_carla_env_setup(run->config, settings);
        REQUIRE(inside.has_value());
        CHECK_NEAR(inside->cosim.conditioning_accel_scale, accel_scale, 1e-15);
    }
    for (double outside : {3.8, 1.6}) {
        settings.accel_limit_mps2 = outside;
        auto refused = spc::cosim_carla_env_setup(run->config, settings);
        REQUIRE(!refused.has_value());
        CHECK(refused.error().find("is outside the trained acceleration range [1.665, 3.75] m/s^2 (C_acc [0.666, 1.5] "
                                   "times 2.5 m/s^2)") != std::string::npos);
    }
    // a run trained with env.accel_scale_random_max = 3 may be told up to 7.5 m/s^2
    spc::TrainerConfig wide = run->config;
    wide.env.accel_scale_random_max = {true, 3.0};
    for (const auto &[cap, accel_scale] : {std::pair{7.5, 3.0}, std::pair{6.1, 2.44}, std::pair{3.8, 1.52}}) {
        settings.accel_limit_mps2 = cap;
        auto inside = spc::cosim_carla_env_setup(wide, settings);
        if (!inside) std::printf("cosim_carla_env_setup: %s\n", inside.error().c_str());
        REQUIRE(inside.has_value());
        CHECK_NEAR(inside->cosim.conditioning_accel_scale, accel_scale, 1e-12);
    }
    settings.accel_limit_mps2 = 7.6;
    auto beyond = spc::cosim_carla_env_setup(wide, settings);
    REQUIRE(!beyond.has_value());
    CHECK(beyond.error().find("is outside the trained acceleration range [1.665, 7.5] m/s^2 (C_acc [0.666, 3] times "
                              "2.5 m/s^2)") != std::string::npos);
}

// Leaderboard 2.0 ends a route after 300 s plus its driven length at a tenth of the speed limit (RouteTimeoutBehavior).
// The server's own cap lies beyond that for the longest route of the benchmarks (Town13 validation, 13,548 m) at 30 km/h,
// so it ends no route (user, 2026-12-13: "should not cut any route").
TEST_CASE(no_route_reaches_the_servers_step_cap_before_the_leaderboards_time_out) {
    constexpr double kTickS = 0.05, kLongestRouteM = 13548.0, kSlowestLimitMps = 30.0 / 3.6;
    const double leaderboard_s = 300.0 + kLongestRouteM / (0.1 * kSlowestLimitMps);
    CHECK(leaderboard_s > 16500.0);
    CHECK(spc::kCosimMaxPolicySteps * kTickS > 1.2 * leaderboard_s);
}

TEST_CASE(a_goal_radius_reaches_the_shadow_env_only_within_the_trained_range) {
    // COSIM_GOAL_RADIUS_M (ours): env.goal_radius, which the simulator reaches goals by and shows the policy; the
    // clean-eval profile's 10 m when unset; every run draws it from [2, 12] m
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::CosimCarlaSettings settings;
    settings.town_bin = "unused.bin";
    auto plain = spc::cosim_carla_env_setup(run->config, settings);
    REQUIRE(plain.has_value());
    CHECK_EQ(plain->env.goal_radius, 10.0);
    for (double radius : {2.0, 4.5, 12.0}) {
        settings.goal_radius_m = radius;
        auto inside = spc::cosim_carla_env_setup(run->config, settings);
        REQUIRE(inside.has_value());
        CHECK_EQ(inside->env.goal_radius, radius);
    }
    for (double outside : {1.9, 12.5}) {
        settings.goal_radius_m = outside;
        auto refused = spc::cosim_carla_env_setup(run->config, settings);
        REQUIRE(!refused.has_value());
        CHECK(refused.error().find("is outside the trained goal radii [2, 12] m") != std::string::npos);
    }
}

TEST_CASE(the_policy_is_told_the_acceleration_cap_and_the_goal_radius) {
    // The whole shadow ego on the golden route's first tick (a scripted policy in place of the network): the
    // observation's C_acc column, reward coefficient 16 after the ego features, normalized over the trained range
    // [0.666, 1.5] to [-1, 1] (fast_observations.h); the goal radius is coefficient 0, over [2, 12] m
    const auto told_coefficient = [](int coefficient, std::optional<double> accel_limit_mps2,
                                     std::optional<double> goal_radius_m, const std::string &tag) {
        const std::vector<spc::JsonValue> messages = stream_messages();
        spc::CosimSettings settings = settings_in(kOutput + "/" + tag);
        settings.obs_html_dir.clear();
        settings.world_log_dir.clear();
        settings.accel_limit_mps2 = accel_limit_mps2;
        settings.goal_radius_m = goal_radius_m;
        auto rows = std::make_shared<std::vector<std::vector<float>>>();
        auto created = spc::ShadowEgo::create(kModel, tag, settings, [rows](std::span<const float> row, bool) {
            rows->emplace_back(row.begin(), row.end());
            spc::CosimPolicyStep step;
            step.action = {0.0f, 0.0f};
            step.action_index = 0;
            return step;
        });
        REQUIRE(created.has_value());
        spc::ShadowEgo &shadow = **created;
        auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
        REQUIRE(route.has_value());
        REQUIRE(shadow.init_route(*route).has_value());
        auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
        REQUIRE(snapshot.has_value());
        REQUIRE(shadow.step(*snapshot).has_value());
        REQUIRE(rows->size() == 1);
        const spc::ObservationLayout layout = spc::observation_layout(shadow.env_config());
        REQUIRE(rows->front().size() == static_cast<size_t>(layout.row_float_count));
        return static_cast<double>(rows->front()[static_cast<size_t>(layout.ego_feature_count + coefficient)]);
    };
    const double low = static_cast<double>(0.666f), high = 1.5;
    const std::optional<double> unset;
    CHECK_NEAR(told_coefficient(16, unset, unset, "accel_unset"), 2.0 * (1.0 - low) / (high - low) - 1.0, 1e-6);
    CHECK_NEAR(told_coefficient(16, 3.75, unset, "accel_top"), 1.0, 1e-6);  // C_acc 1.5, the top of the trained range
    CHECK_NEAR(told_coefficient(0, unset, unset, "radius_unset"), 2.0 * (10.0 - 2.0) / 10.0 - 1.0, 1e-6);
    CHECK_NEAR(told_coefficient(0, unset, 4.0, "radius_4"), 2.0 * (4.0 - 2.0) / 10.0 - 1.0, 1e-6);
}

namespace {

// A CARLA route through Town05, made from the bin's own lanes: along the right one of two lanes (99, 134 m), the right turn
// that this lane alone takes (380) and the road behind it (271); beside it runs lane 98, which leads elsewhere. The plan is
// as the leaderboard's: a point a metre, both ends of every stretch, so that the junction's entry and exit are two points a
// rounding error apart, here across the road; the target points are the start, the entry, the exit and the end.
constexpr int kApproachLane = 99, kBesideLane = 98, kTurnLane = 380, kExitLane = 271;

struct Town05Turn {
    spc::TownMap town;
    spc::CarlaTransform transform;
    spc::CosimRoute route;
    double approach_m = 0.0;  // the approach lane's length: the arc length of the junction's entry

    // the ego's state (CARLA frame) along_m on the approach lane, left_m beside its middle, driving on at speed_mps
    spc::CarlaActorState ego_at(double along_m, double left_m, double speed_mps) const {
        const spc::TownRoad &lane = town.roads[kApproachLane];
        double left = along_m;
        size_t p = 0;
        double length = 0.0;
        for (;; ++p) {
            length = std::hypot(lane.x[p + 1] - lane.x[p], lane.y[p + 1] - lane.y[p]);
            if (left <= length || p + 2 == lane.x.size()) break;
            left -= length;
        }
        const double ux = (lane.x[p + 1] - lane.x[p]) / length, uy = (lane.y[p + 1] - lane.y[p]) / length;
        const double x = lane.x[p] + left * ux - left_m * uy, y = lane.y[p] + left * uy + left_m * ux;
        return {x - transform.tx, transform.ty - y, lane.z[p], -std::atan2(uy, ux) * 180.0 / std::numbers::pi,
                speed_mps * ux, -speed_mps * uy, 0.0, 0.0, 0.0, 0.0};
    }
};

Town05Turn town05_turn() {
    Town05Turn turn;
    auto town = spc::town_map_read(std::string(SPC_REPO_ROOT) + "/maps/carla/opendrive__Town05.bin");
    REQUIRE(town.has_value());
    turn.town = std::move(*town);
    turn.transform = *spc::carla_town_offset("Town05");
    const auto carla = [&](double x, double y, double z) {
        return std::array<double, 3>{x - turn.transform.tx, turn.transform.ty - y, z};
    };
    spc::CosimRoute &route = turn.route;
    route.town = "Town05";
    route.tick_dt = 0.05;
    for (int id : {kApproachLane, kTurnLane, kExitLane}) {
        const spc::TownRoad &lane = turn.town.roads[static_cast<size_t>(id)];
        const size_t stretch_start = route.dense_plan.size();
        double walked = 0.0;
        for (size_t p = 0; p + 1 < lane.x.size(); ++p) {
            const double dx = lane.x[p + 1] - lane.x[p], dy = lane.y[p + 1] - lane.y[p], length = std::hypot(dx, dy);
            for (double s = 0.0; s < length; s += 1.0) {
                double x = lane.x[p] + s / length * dx, y = lane.y[p] + s / length * dy;
                if (p == 0 && s == 0.0 && id != kApproachLane) {  // the rounding error, across the road
                    x += 0.0005 * dy / length;
                    y -= 0.0005 * dx / length;
                }
                route.dense_plan.push_back(carla(x, y, lane.z[p]));
            }
            walked += length;
        }
        route.dense_plan.push_back(carla(lane.x.back(), lane.y.back(), lane.z.back()));
        route.sparse_plan.push_back(route.dense_plan[stretch_start]);  // the new stretch's first point, as the leaderboard
        if (id == kApproachLane) turn.approach_m = walked;
        if (id == kExitLane) route.sparse_plan.push_back(carla(lane.x.back(), lane.y.back(), lane.z.back()));
    }
    // CARLA's driving waypoints, for the calibration of the bin's offset: the bin's lanes, so it finds none
    for (const spc::TownRoad &road : turn.town.roads) {
        if (road.type < 0 || road.type > 9) continue;
        const double dx = road.x[1] - road.x[0], dy = road.y[1] - road.y[0], length = std::hypot(dx, dy);
        const auto at = carla(0.5 * (road.x[0] + road.x[1]), 0.5 * (road.y[0] + road.y[1]), 0.5 * (road.z[0] + road.z[1]));
        route.driving_waypoints.push_back({at[0], at[1], at[2], dy / length, dx / length});
    }
    route.ego.extent = {2.45, 0.92, 0.75};
    route.ego.box_z = 0.75;
    route.ego.blueprint = "vehicle.lincoln.mkz_2020";
    route.ego.state = turn.ego_at(1.0, 0.0, 0.0);
    return turn;
}

// The shadow ego on that route; what the policy was shown in each step.
struct TurnDrive {
    std::unique_ptr<spc::ShadowEgo> shadow;
    std::shared_ptr<std::vector<std::vector<float>>> rows = std::make_shared<std::vector<std::vector<float>>>();

    TurnDrive(const Town05Turn &turn, spc::CosimSettings settings, const std::string &tag) {
        auto created = spc::ShadowEgo::create(kModel, tag, settings, [kept = rows](std::span<const float> row, bool) {
            kept->emplace_back(row.begin(), row.end());
            spc::CosimPolicyStep step;
            step.action = {0.0f, 0.0f};
            step.action_index = 0;
            return step;
        });
        if (!created) std::printf("ShadowEgo::create: %s\n", created.error().c_str());
        REQUIRE(created.has_value());
        shadow = std::move(*created);
        auto initialized = shadow->init_route(turn.route);
        if (!initialized) std::printf("init_route: %s\n", initialized.error().c_str());
        REQUIRE(initialized.has_value());
    }
    void step(const spc::CarlaActorState &ego) {
        spc::CosimSnapshot snapshot;
        snapshot.ego = ego;
        snapshot.ego_gear = 2;
        auto stepped = shadow->step(snapshot);
        if (!stepped) std::printf("step: %s\n", stepped.error().c_str());
        REQUIRE(stepped.has_value());
    }
    double told_radius_m() const {  // reward coefficient 0 after the ego features, [2, 12] m as [-1, 1]
        const spc::ObservationLayout layout = spc::observation_layout(shadow->env_config());
        return 2.0 + 5.0 * (static_cast<double>(rows->back()[static_cast<size_t>(layout.ego_feature_count)]) + 1.0);
    }
    // the distance to the goal's lane that the rows of the road's lanes show (column 7, of 500 m), least and most over the
    // lane segments beside the ego in its direction whose middle lies left_low to left_high m to its left
    std::pair<double, double> told_lane_distance(double left_low, double left_high) const {
        const spc::ObservationLayout layout = spc::observation_layout(shadow->env_config());
        const double norm_m = shadow->env_config().obs_norm_xy_offset_m;
        std::pair<double, double> range{1e9, -1e9};
        for (int slot = 0; slot < layout.lane_slot_count; ++slot) {
            const size_t at = static_cast<size_t>(layout.ego_feature_count + layout.context_feature_count
                                                  + layout.partner_slot_count * layout.partner_feature_count
                                                  + slot * layout.lane_feature_count);
            const float *row = rows->back().data() + at;
            const double ahead = row[0] * norm_m, left = row[1] * norm_m;
            if (row[4] < 0.98f || std::abs(ahead) > 12.0 || left < left_low || left > left_high) continue;
            range = {std::min(range.first, static_cast<double>(row[7])), std::max(range.second, static_cast<double>(row[7]))};
        }
        return range;
    }
};

spc::CosimSettings turn_settings(const std::string &tag) {
    spc::CosimSettings settings = settings_in(kOutput + "/" + tag);
    settings.obs_html_dir.clear();
    settings.world_log_dir = kOutput + "/" + tag + "/world_log";
    return settings;
}

}  // namespace

// COSIM_ROUTE_GOAL_LANES (ours): the goal at a junction's entry lies on two plan points a rounding error apart, so the
// reference gives it no lane, or one that crosses, and the policy is not shown which lane leads to the turn. Seen on
// Town13's route 0, where every run came to its third junction in the lane beside the route's and left the route there.
TEST_CASE(a_goal_at_a_junctions_entry_leads_to_the_lane_that_takes_the_turn) {
    const Town05Turn turn = town05_turn();
    const double gate_m = turn.approach_m;
    TurnDrive reference(turn, turn_settings("turn_reference"), "turn_reference");
    const std::vector<spc::RouteGoal> &goals = reference.shadow->goal_window().goals();
    REQUIRE(goals.size() == 3);  // the start is under the ego
    CHECK(std::hypot(goals[0][3], goals[0][4]) < 0.01);
    CHECK(reference.shadow->goal_window().goal_lanes().empty());
    reference.step(turn.ego_at(gate_m - 50.0, 3.5, 8.0));  // in the lane beside the route's
    // the route's lane, to the ego's right, is not the one the distances lead to
    CHECK(!(reference.told_lane_distance(-4.5, -2.5).first > 0.2 && reference.told_lane_distance(-4.5, -2.5).second < 0.35));

    spc::CosimSettings settings = turn_settings("turn_lanes");
    settings.route_goal_lanes = true;
    TurnDrive fixed(turn, settings, "turn_lanes");
    CHECK(fixed.shadow->goal_window().goal_lanes() == (std::vector<int>{kTurnLane, kExitLane, kExitLane}));
    CHECK(fixed.shadow->goal_window().goals() == goals);  // the goals themselves stay where the leaderboard has them
    fixed.step(turn.ego_at(gate_m - 50.0, 3.5, 8.0));
    const auto [route_least, route_most] = fixed.told_lane_distance(-4.5, -2.5);
    CHECK_NEAR(route_least, turn.approach_m / 500.0, 0.02);  // the lane graph's distance from the approach lane's start
    CHECK_NEAR(route_most, turn.approach_m / 500.0, 0.02);
    CHECK_EQ(fixed.told_lane_distance(-1.0, 1.0).first, 1.0);  // the ego's own lane: 500 m and more
    CHECK_NEAR(fixed.told_radius_m(), 10.0, 1e-5);
    // the simulator takes the lanes of the goals it is given and nothing else
    REQUIRE(reference.shadow->finish().has_value());
    REQUIRE(fixed.shadow->finish().has_value());

    // a target point about a metre short of the entry: the simulator finds the lane that ends there, and it stays
    Town05Turn short_of_it = turn;
    std::vector<std::array<double, 3>> &plan = short_of_it.route.dense_plan, &targets = short_of_it.route.sparse_plan;
    auto point = std::ranges::find(plan, targets[1]);
    REQUIRE(point != plan.end());
    while (std::hypot((*point)[0] - targets[1][0], (*point)[1] - targets[1][1]) < 0.6) --point;
    CHECK(std::hypot((*point)[0] - targets[1][0], (*point)[1] - targets[1][1]) < 1.7);
    targets[1] = *point;
    TurnDrive kept(short_of_it, settings, "turn_lanes_kept");
    CHECK(kept.shadow->goal_window().goal_lanes() == (std::vector<int>{kApproachLane, kExitLane, kExitLane}));
}

// COSIM_GATE_GOAL_RADIUS_M (ours): the entry of a turn that the route's lane alone takes counts only from that lane
TEST_CASE(a_turn_gate_has_its_own_radius_which_the_policy_is_told_while_it_is_the_goal) {
    const Town05Turn turn = town05_turn();
    const double gate_m = turn.approach_m;
    // without gates 10 m reach it from the lane beside
    spc::CosimSettings settings = turn_settings("turn_no_gates");
    settings.route_goal_lanes = true;
    {
        TurnDrive plain(turn, settings, "turn_no_gates");
        plain.step(turn.ego_at(gate_m - 14.0, 3.5, 8.0));
        CHECK_EQ(plain.shadow->goal_window().current_index(), 0);
        plain.step(turn.ego_at(gate_m - 8.0, 3.5, 8.0));  // consumed by this step, seen by the next
        plain.step(turn.ego_at(gate_m - 7.6, 3.5, 8.0));
        CHECK_EQ(plain.shadow->goal_window().current_index(), 1);
        CHECK_NEAR(plain.told_radius_m(), 10.0, 1e-5);
        for (const spc::NpyArray &array : plain.shadow->world_log_arrays()) CHECK(array.name != "goal_radii");
    }
    settings.gate_goal_radius_m = 2.0;
    const auto gated = [&](const std::string &tag) { return TurnDrive(turn, settings, tag); };
    {  // in the lane beside it: not reached, and behind it the route goes on with the next goal
        TurnDrive drive = gated("turn_gate_beside");
        const spc::RouteGoalWindow &window = drive.shadow->goal_window();
        CHECK_EQ(window.goal_radius(0), 2.0);
        CHECK_EQ(window.goal_radius(1), 10.0);
        CHECK_EQ(window.goal_radius(2), 10.0);
        for (double before : {60.0, 14.0, 8.0, 3.0, 0.5, 0.0}) {
            drive.step(turn.ego_at(gate_m - before, 3.5, 8.0));
            CHECK_EQ(window.current_index(), 0);
            CHECK_NEAR(drive.told_radius_m(), 2.0, 1e-5);
        }
        const auto behind = [&](double past_m, double left_m) {
            spc::CarlaActorState ego = turn.ego_at(gate_m, left_m, 8.0);
            const double yaw = ego[3] * std::numbers::pi / 180.0;
            ego[0] += past_m * std::cos(yaw);
            ego[1] += past_m * std::sin(yaw);
            return ego;
        };
        drive.step(behind(1.8, 3.5));
        CHECK_EQ(window.current_index(), 0);
        drive.step(behind(2.3, 3.5));  // straight on
        CHECK_EQ(window.current_index(), 1);
        CHECK_NEAR(drive.told_radius_m(), 10.0, 1e-5);
        TurnDrive far_side = gated("turn_gate_two_lanes_beside");
        far_side.step(behind(1.0, 7.0));
        CHECK_EQ(far_side.shadow->goal_window().current_index(), 0);
        far_side.step(behind(2.3, 7.0));
        CHECK_EQ(far_side.shadow->goal_window().current_index(), 1);
    }
    {  // in its lane: reached within 2 m, and the next goal has the others' radius again
        TurnDrive drive = gated("turn_gate_lane");
        const spc::RouteGoalWindow &window = drive.shadow->goal_window();
        drive.step(turn.ego_at(gate_m - 5.0, 0.3, 8.0));
        drive.step(turn.ego_at(gate_m - 4.6, 0.3, 8.0));
        CHECK_EQ(window.current_index(), 0);
        CHECK_NEAR(drive.told_radius_m(), 2.0, 1e-5);
        drive.step(turn.ego_at(gate_m - 1.5, 0.3, 8.0));
        drive.step(turn.ego_at(gate_m - 1.1, 0.3, 8.0));
        CHECK_EQ(window.current_index(), 1);
        CHECK_NEAR(drive.told_radius_m(), 10.0, 1e-5);
        // the world log records each goal's radius
        bool recorded = false;
        for (const spc::NpyArray &array : drive.shadow->world_log_arrays()) {
            if (array.name != "goal_radii") continue;
            recorded = true;
            REQUIRE(array.shape == std::vector<int64_t>{3});
            float radii[3];
            REQUIRE(array.bytes.size() == sizeof radii);
            std::memcpy(radii, array.bytes.data(), sizeof radii);
            CHECK(radii[0] == 2.0f && radii[1] == 10.0f && radii[2] == 10.0f);
        }
        CHECK(recorded);
    }
}

TEST_CASE(the_gates_radius_lies_between_the_smallest_trained_one_and_the_other_goals) {
    spc::CosimSettings settings = settings_in(kOutput + "/gate_range");
    for (const auto &[gate_m, others_m] : {std::pair{2.0, 10.0}, std::pair{3.5, 5.0}, std::pair{4.0, 4.0}}) {
        settings.gate_goal_radius_m = gate_m;
        settings.goal_radius_m = others_m;
        CHECK(spc::ShadowEgo::create(kModel, "route", settings).has_value());
    }
    for (const auto &[gate_m, others_m] : {std::pair{1.9, 10.0}, std::pair{5.5, 5.0}}) {
        settings.gate_goal_radius_m = gate_m;
        settings.goal_radius_m = others_m;
        auto refused = spc::ShadowEgo::create(kModel, "route", settings);
        REQUIRE(!refused.has_value());
        CHECK(refused.error().starts_with(std::format("COSIM_GATE_GOAL_RADIUS_M={} must be from 2 m", gate_m)));
    }
}

namespace {

// The boxes (length, width in m, sorted) of the partner rows in the policy's observation on the golden route's first
// tick, with three partners 8, 14 and 20 m ahead of the ego in place of the stream's: a car of 4.0 x 1.8 m, a walker
// of CARLA's most common box (0.38 x 0.38 m) and the bicycle vehicle.diamondback.century (1.66 x 0.58 m), as the
// agent sends them (cosim/carla_agent.py: extents, then is walker, is two-wheeler, actor id).
std::vector<std::pair<double, double>> told_partner_boxes(const spc::CosimSettings &settings, const std::string &tag) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto created = spc::ShadowEgo::create(kModel, tag, settings, [rows](std::span<const float> row, bool) {
        rows->emplace_back(row.begin(), row.end());
        spc::CosimPolicyStep step;
        step.action = {0.0f, 0.0f};
        step.action_index = 0;
        return step;
    });
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    REQUIRE(shadow.init_route(*route).has_value());
    auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(snapshot.has_value());
    const spc::CarlaActorState &ego = snapshot->ego;
    const double yaw_rad = ego[3] * std::numbers::pi / 180.0;
    struct Partner {
        double extent_x, extent_y, is_walker, is_two_wheeler, ahead_m;
    };
    const Partner partners[] = {{2.0, 0.9, 0.0, 0.0, 8.0}, {0.19, 0.19, 1.0, 0.0, 14.0}, {0.83, 0.29, 0.0, 1.0, 20.0}};
    snapshot->partners.clear();
    double actor_id = 9001.0;
    for (const Partner &partner : partners) {
        spc::CarlaPartnerRow row{};  // standing, heading as the ego, on its ground
        row[0] = ego[0] + partner.ahead_m * std::cos(yaw_rad);
        row[1] = ego[1] + partner.ahead_m * std::sin(yaw_rad);
        row[2] = ego[2];
        row[3] = ego[3];
        row[10] = route->ego.box_z;
        row[11] = partner.extent_x;
        row[12] = partner.extent_y;
        row[13] = route->ego.extent[2];
        row[14] = partner.is_walker;
        row[15] = partner.is_two_wheeler;
        row[16] = actor_id++;
        snapshot->partners.push_back(row);
    }
    REQUIRE(shadow.step(*snapshot).has_value());
    REQUIRE(rows->size() == 1);
    const spc::ObservationLayout layout = spc::observation_layout(shadow.env_config());
    const SimEnvConfig &env = shadow.env_config();
    std::vector<std::pair<double, double>> boxes;
    for (int slot = 0; slot < layout.partner_slot_count; ++slot) {
        const auto at = static_cast<size_t>(layout.ego_feature_count + layout.context_feature_count
                                            + slot * layout.partner_feature_count);
        const double length = rows->front()[at + 3] * env.obs_norm_veh_length_m;
        const double width = rows->front()[at + 4] * env.obs_norm_veh_width_m;
        if (length != 0.0 || width != 0.0) boxes.emplace_back(length, width);
    }
    REQUIRE(shadow.finish().has_value());
    std::ranges::sort(boxes);
    return boxes;
}

void check_boxes(const std::vector<std::pair<double, double>> &told, std::vector<std::pair<double, double>> expected) {
    std::ranges::sort(expected);
    REQUIRE(told.size() == expected.size());
    for (size_t k = 0; k < told.size(); ++k) {
        CHECK_NEAR(told[k].first, expected[k].first, 1e-5);
        CHECK_NEAR(told[k].second, expected[k].second, 1e-5);
    }
}

}  // namespace

TEST_CASE(walkers_are_shown_padded_and_two_wheelers_at_their_true_box_unless_they_get_a_pad) {
    // COSIM_VRU_SIZE_PAD_M pads a walker's box, a car's never; COSIM_TWO_WHEELER_SIZE_PAD_M (ours) a two-wheeler's,
    // by 0 unless set (user, 2026-12-11); the reference padded both by 0.8 m
    spc::CosimSettings settings = settings_in(kOutput + "/vru_pad");
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    check_boxes(told_partner_boxes(settings, "route_vru_pad"), {{4.0, 1.8}, {1.18, 1.18}, {2.46, 1.38}});
    settings.two_wheeler_size_pad_m = spc::CosimSettings{}.two_wheeler_size_pad_m;  // the default
    check_boxes(told_partner_boxes(settings, "route_two_wheeler_pad_0"), {{4.0, 1.8}, {1.18, 1.18}, {1.66, 0.58}});
    settings.two_wheeler_size_pad_m = 0.3;
    settings.vru_size_pad_m = 0.0;
    check_boxes(told_partner_boxes(settings, "route_walker_pad_0"), {{4.0, 1.8}, {0.38, 0.38}, {1.96, 0.88}});
}

namespace {

// The ego's own box (length, width in m) in the policy's observation on the golden route's first tick, and CARLA's
// box of the route's ego (twice its extent)
struct EgoBoxes {
    double told_length, told_width, carla_length, carla_width;
};

EgoBoxes told_ego_box(const spc::CosimSettings &settings, const std::string &tag) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto created = spc::ShadowEgo::create(kModel, tag, settings, [rows](std::span<const float> row, bool) {
        rows->emplace_back(row.begin(), row.end());
        spc::CosimPolicyStep step;
        step.action = {0.0f, 0.0f};
        step.action_index = 0;
        return step;
    });
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    REQUIRE(shadow.init_route(*route).has_value());
    auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(snapshot.has_value());
    REQUIRE(shadow.step(*snapshot).has_value());
    REQUIRE(rows->size() == 1);
    const SimEnvConfig &env = shadow.env_config();
    // write_ego_obs: speed, then width and length with the margin on each side
    const EgoBoxes boxes{rows->front()[2] * env.obs_norm_veh_length_m, rows->front()[1] * env.obs_norm_veh_width_m,
                         2.0 * route->ego.extent[0], 2.0 * route->ego.extent[1]};
    REQUIRE(shadow.finish().has_value());
    return boxes;
}

}  // namespace

TEST_CASE(the_size_margin_and_the_standstill_deadband_reach_the_shadow_env_and_the_egos_own_row) {
    // COSIM_PERCEIVED_SIZE_MARGIN_M and COSIM_STANDSTILL_JERK_DEADBAND_MPS3 (ours; 0 on Town13 validation, user
    // 2026-12-11): the reference's COSIM_EVAL_OVERRIDES, 0.2 m and 1.5 m/s^3, unless set
    auto run = spc::config_load_run_settings(kGolden + "/run_reference");
    REQUIRE(run.has_value());
    spc::CosimCarlaSettings carla;
    carla.town_bin = "unused.bin";
    auto reference = spc::cosim_carla_env_setup(run->config, carla);
    REQUIRE(reference.has_value());
    CHECK_EQ(reference->env.eval_perceived_size_margin_m, 0.2);
    CHECK_EQ(reference->env.eval_standstill_jerk_deadband_mps3, 1.5);
    carla.perceived_size_margin_m = 0.0;
    carla.standstill_jerk_deadband_mps3 = 0.0;
    auto town13 = spc::cosim_carla_env_setup(run->config, carla);
    REQUIRE(town13.has_value());
    CHECK_EQ(town13->env.eval_perceived_size_margin_m, 0.0);
    CHECK_EQ(town13->env.eval_standstill_jerk_deadband_mps3, 0.0);
    carla.perceived_size_margin_m = -0.1;
    auto refused_margin = spc::cosim_carla_env_setup(run->config, carla);
    REQUIRE(!refused_margin.has_value());
    CHECK(refused_margin.error().starts_with("COSIM_PERCEIVED_SIZE_MARGIN_M=-0.1 must be a number of metres >= 0"));
    carla.perceived_size_margin_m = 0.0;
    carla.standstill_jerk_deadband_mps3 = std::numeric_limits<double>::infinity();
    auto refused_deadband = spc::cosim_carla_env_setup(run->config, carla);
    REQUIRE(!refused_deadband.has_value());
    CHECK(refused_deadband.error().starts_with("COSIM_STANDSTILL_JERK_DEADBAND_MPS3=.inf must be a number"));

    // the policy is shown CARLA's box of the ego, longer and wider by twice the margin
    spc::CosimSettings settings = settings_in(kOutput + "/size_margin");
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    const EgoBoxes padded = told_ego_box(settings, "route_size_margin_reference");
    CHECK_NEAR(padded.told_length, padded.carla_length + 0.4, 1e-5);
    CHECK_NEAR(padded.told_width, padded.carla_width + 0.4, 1e-5);
    settings.perceived_size_margin_m = 0.0;
    settings.standstill_jerk_deadband_mps3 = 0.0;
    const EgoBoxes true_box = told_ego_box(settings, "route_size_margin_0");
    CHECK_NEAR(true_box.told_length, true_box.carla_length, 1e-5);
    CHECK_NEAR(true_box.told_width, true_box.carla_width, 1e-5);
}

TEST_CASE(the_network_drives_the_golden_route_like_the_reference) {
    // What spc_cosim_server runs: the run's network on the CPU. Its float32 sums differ from PyTorch's in the last
    // bits (test_cosim_policy), so the shadow env's integrated acceleration and steering, and with them the pedals,
    // may drift by rounding; the first observation, before any action, is the reference's bit for bit.
    const Expected expected = load_expected();
    const std::vector<spc::JsonValue> messages = stream_messages();
    const spc::CosimSettings settings = settings_in(kOutput + "/network");
    auto created = spc::ShadowEgo::create(kModel, "route_golden", settings);
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    REQUIRE(shadow.init_route(*route).has_value());
    double largest[3] = {0.0, 0.0, 0.0};
    int beyond_tolerance = 0;
    for (size_t t = 0; t < expected.ticks.size(); ++t) {
        auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[t + 1], "snapshot"));
        REQUIRE(snapshot.has_value());
        auto result = shadow.step(*snapshot);
        REQUIRE(result.has_value());
        for (int k = 0; k < 3; ++k) {
            const double difference = std::fabs(result->control[static_cast<size_t>(k)] - hex(expected.ticks[t][5 + k]));
            largest[k] = std::max(largest[k], difference);
            if (difference > 1e-4) ++beyond_tolerance;
        }
    }
    std::printf("the network's pedals against the reference's over %zu ticks: largest difference steer %.3g, throttle "
                "%.3g, brake %.3g; %d values beyond 1e-4\n",
                expected.ticks.size(), largest[0], largest[1], largest[2], beyond_tolerance);
    CHECK_EQ(beyond_tolerance, 0);
    REQUIRE(shadow.finish().has_value());
}

namespace {

// A car that answers the pedals exactly as the pedal map's gains say (the inverse of spc::pedals in first gear or in
// reverse), turns with the curvature its steer stands for and stops under a brake instead of turning round: the
// stand-in for CARLA's car in the reverse test below.
struct StandInCar {
    spc::PedalGains gains;
    double x = 0.0, y = 0.0, z = 0.0, yaw_deg = 0.0;
    double speed_mps = 0.0;        // along the forward axis, negative backwards
    double yaw_rate_deg_s = 0.0;   // CARLA's: positive to the right
    int gear = 1;                  // as CARLA reports it: 1 forward, -1 in reverse

    void apply(const std::array<double, 3> &control, bool reverse, double dt) {
        const double direction = reverse ? -1.0 : 1.0;
        const spc::GearGains &gear_gains = reverse ? gains.reverse : gains.gears[0];
        const double drive_speed_mps = std::max(direction * speed_mps, 0.0);
        const double per_throttle = spc::py::interp(drive_speed_mps, gear_gains.speeds_mps, gear_gains.accel_per_throttle_mps2);
        const double holding = spc::py::interp(drive_speed_mps, gear_gains.speeds_mps, gear_gains.throttle_holding_speed);
        const double released = gear_gains.engine_braking_per_mps > 0.0 ? gear_gains.engine_braking_per_mps * drive_speed_mps
                                                                        : holding * per_throttle;
        const double engine_braking = std::min(released, gains.max_engine_braking_mps2);
        const double drive_accel = control[2] > 0.0 ? -(control[2] / gains.brake_per_mps2 + engine_braking)
                                                    : (control[1] - holding) * per_throttle;
        if (drive_accel >= 0.0) {
            speed_mps += direction * drive_accel * dt;
        } else {  // a brake, or the engine's: towards standstill and not beyond
            const double slower = std::max(std::fabs(speed_mps) + drive_accel * dt, 0.0);
            speed_mps = std::copysign(slower, speed_mps);
        }
        const double curvature_per_steer =
            gains.curvature_per_steer_at_rest + gains.curvature_per_steer_per_mps * std::max(speed_mps, 0.0);
        const double yaw_rate_radps = speed_mps * curvature_per_steer * control[0];
        yaw_rate_deg_s = yaw_rate_radps * 180.0 / std::numbers::pi;
        yaw_deg += yaw_rate_deg_s * dt;
        const double yaw_rad = yaw_deg * std::numbers::pi / 180.0;
        x += speed_mps * std::cos(yaw_rad) * dt;
        y += speed_mps * std::sin(yaw_rad) * dt;
        gear = reverse ? spc::kReverseGear : 1;
    }

    spc::CarlaActorState state() const {
        const double yaw_rad = yaw_deg * std::numbers::pi / 180.0;
        return {x, y, z, yaw_deg, speed_mps * std::cos(yaw_rad), speed_mps * std::sin(yaw_rad), 0.0, yaw_rate_deg_s, 0.0, 0.0};
    }
};

// What the policy asks for, tick by tick, in the reverse test: wait, back up (with some steering), then drive off.
constexpr int kWaitTicks = 10, kBackUpJerkTicks = 10, kBackUpTicks = 90, kDriveOffTicks = 100;
constexpr int kScriptTicks = kWaitTicks + kBackUpTicks + kDriveOffTicks;
std::array<float, 2> scripted_action(int tick) {
    if (tick < kWaitTicks) return {0.0f, 0.0f};
    if (tick < kWaitTicks + kBackUpJerkTicks) return {-0.2f, 0.0f};          // -3 m/s^3: beyond the standstill deadband
    if (tick < kWaitTicks + kBackUpTicks) {
        const int backing = tick - kWaitTicks - kBackUpJerkTicks;
        return {0.0f, backing >= 20 && backing < 28 ? 0.25f : 0.0f};         // the acceleration is kept; a bit of steering
    }
    return {1.0f, 0.0f};
}

struct ReverseDrive {
    std::vector<double> car_speed_mps, plant_speed_mps, target_speed_mps;  // per tick, before and after the step
    std::vector<double> told_heading_rad, car_heading_rad;  // per tick: the heading the shadow env was told, CARLA's
    std::vector<std::array<double, 3>> control;
    std::vector<bool> reverse;
    std::string stats, telemetry_csv;
    double floor_mps = 0.0;
};

ReverseDrive drive_the_script(bool pedal_reverse, const std::string &folder, bool slip_forward_only = false) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    spc::CosimSettings settings = settings_in(folder);
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    settings.pedal_reverse = pedal_reverse;
    settings.slip_forward_only = slip_forward_only;
    auto tick_index = std::make_shared<int>(0);
    auto created = spc::ShadowEgo::create(kModel, "route_reverse", settings, [tick_index](std::span<const float>, bool) {
        spc::CosimPolicyStep step;
        step.action = scripted_action((*tick_index)++);
        step.action_index = 0;
        return step;
    });
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    REQUIRE(shadow.init_route(*route).has_value());
    auto first = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(first.has_value());

    auto gains = spc::pedal_gains_for(route->ego.blueprint);
    REQUIRE(gains.has_value());
    StandInCar car{.gains = *gains, .x = first->ego[0], .y = first->ego[1], .z = first->ego[2], .yaw_deg = first->ego[3]};
    SimCosimConstants constants;
    sim_cosim_constants(&constants);
    ReverseDrive drive;
    drive.floor_mps = constants.max_backward_speed;
    for (int tick = 0; tick < kScriptTicks; ++tick) {
        spc::CosimSnapshot snapshot = *first;  // the route's lights as the stream's first tick has them
        snapshot.partners.clear();
        snapshot.ego = car.state();
        snapshot.ego_gear = car.gear;
        auto result = shadow.step(snapshot);
        if (!result) std::printf("tick %d: %s\n", tick, result.error().c_str());
        REQUIRE(result.has_value());
        shadow.telemetry(*result, std::nullopt);
        drive.car_speed_mps.push_back(car.speed_mps);
        drive.plant_speed_mps.push_back(shadow.plant_speed_mps());
        drive.target_speed_mps.push_back(shadow.target_speed_mps());
        drive.told_heading_rad.push_back(shadow.told_heading_rad());
        drive.car_heading_rad.push_back(spc::CarlaTransform::yaw_to_bin(car.yaw_deg));
        drive.control.push_back(result->control);
        drive.reverse.push_back(result->reverse);
        car.apply(result->control, result->reverse, route->tick_dt);
    }
    drive.car_speed_mps.push_back(car.speed_mps);
    drive.stats = shadow.controller().stats();
    REQUIRE(shadow.finish().has_value());
    drive.telemetry_csv = read_file(settings.telemetry_dir + "/route_reverse.csv");
    return drive;
}

}  // namespace

TEST_CASE(with_pedal_reverse_the_ego_backs_up_to_the_floor_stops_and_drives_off) {
    // Not in the reference at the port's commit (COSIM_PEDAL_REVERSE; cosim_plant_hold.hpp): the whole shadow ego
    // with a scripted policy and a stand-in car on the golden route's start
    const ReverseDrive drive = drive_the_script(true, kOutput + "/reverse_on");
    const int back_up_from = kWaitTicks, drive_off_from = kWaitTicks + kBackUpTicks;

    // while the policy asks for nothing the car stands on the full brake
    for (int tick = 0; tick < back_up_from; ++tick) {
        CHECK(!drive.reverse[static_cast<size_t>(tick)]);
        CHECK_EQ(drive.control[static_cast<size_t>(tick)][1], 0.0);
        CHECK_EQ(drive.control[static_cast<size_t>(tick)][2], 1.0);
        CHECK_EQ(drive.car_speed_mps[static_cast<size_t>(tick)], 0.0);
    }
    // the first negative acceleration launches it backwards with the reverse gear's throttle
    CHECK(drive.reverse[static_cast<size_t>(back_up_from)]);
    CHECK(drive.control[static_cast<size_t>(back_up_from)][1] > 0.2);
    CHECK_EQ(drive.control[static_cast<size_t>(back_up_from)][2], 0.0);
    // it backs up to the jerk model's floor and no faster, and the shadow env reads CARLA's speed with its sign
    double slowest = 0.0, slowest_plant = 0.0, slowest_target = 0.0;
    for (int tick = back_up_from; tick < drive_off_from; ++tick) {
        slowest = std::min(slowest, drive.car_speed_mps[static_cast<size_t>(tick)]);
        slowest_plant = std::min(slowest_plant, drive.plant_speed_mps[static_cast<size_t>(tick)]);
        slowest_target = std::min(slowest_target, drive.target_speed_mps[static_cast<size_t>(tick)]);
    }
    CHECK_EQ(drive.floor_mps, -2.0);
    CHECK_NEAR(slowest, drive.floor_mps, 1e-6);
    CHECK_NEAR(slowest_plant, drive.floor_mps, 1e-6);
    CHECK_NEAR(slowest_target, drive.floor_mps, 1e-5);
    CHECK_NEAR(drive.car_speed_mps[static_cast<size_t>(drive_off_from)], drive.floor_mps, 1e-6);  // held there
    // a positive acceleration brakes it in reverse, then it drives off forwards in a forward gear
    bool braked_in_reverse = false;
    int stopped_at = -1;
    for (int tick = drive_off_from; tick < kScriptTicks; ++tick) {
        const auto at = static_cast<size_t>(tick);
        if (drive.reverse[at] && drive.control[at][2] > 0.0) braked_in_reverse = true;
        if (stopped_at < 0 && drive.car_speed_mps[at] > -spc::kPlantStandstillSpeedMps) stopped_at = tick;
        if (stopped_at >= 0) CHECK(!drive.reverse[at]);            // never back into reverse once it stood
        CHECK(drive.car_speed_mps[at + 1] >= drive.car_speed_mps[at] - 1e-12);  // and never faster backwards
    }
    CHECK(braked_in_reverse);
    CHECK(stopped_at > drive_off_from);
    CHECK(drive.car_speed_mps.back() > 1.0);
    // the route summary: the reverse gear with pedals that the car answers exactly, and a steer that turns it
    // backwards as the gains say
    CHECK(drive.stats.find("-1: (") != std::string::npos);
    const std::string gain_tag = "'yaw_rate_gain_reverse': ";
    const size_t gain_at = drive.stats.find(gain_tag);
    REQUIRE(gain_at != std::string::npos);
    CHECK_NEAR(std::strtod(drive.stats.c_str() + gain_at + gain_tag.size(), nullptr), 1.0, 1e-9);
    // the telemetry: the reference's columns, then the pedals'
    const std::vector<std::string> rows = lines_of(drive.telemetry_csv);
    REQUIRE(rows.size() == static_cast<size_t>(kScriptTicks) + 1);
    CHECK(rows[0].ends_with(",carla_infr_stop,plant_speed,steer,throttle,brake,reverse"));
    int reverse_rows = 0;
    for (size_t row = 1; row < rows.size(); ++row) {
        CHECK_EQ(std::ranges::count(rows[row], ','), 20);
        if (rows[row].ends_with(",1")) ++reverse_rows;
    }
    CHECK_EQ(reverse_rows, static_cast<int>(std::ranges::count(drive.reverse, true)));
}

TEST_CASE(with_slip_forward_only_the_heading_told_turns_with_the_car_while_it_backs_up) {
    // COSIM_SLIP_FORWARD_ONLY (ours): the script steers while the car backs up. The travel heading adds the slip of the
    // commanded steer at once, and backwards that slip points against the turn the steer starts (job 14998, route 7
    // seed 0: on 44 % of the reverse ticks). With the setting the ego is told CARLA's yaw while it stands or backs up,
    // and the slip only forwards, whole from kSlipWholeForwardSpeedMps.
    const ReverseDrive always = drive_the_script(true, kOutput + "/slip_always");
    const ReverseDrive forward_only = drive_the_script(true, kOutput + "/slip_forward_only", true);
    // the scripted policy does not read its observation, so both drives move the car alike
    REQUIRE(always.car_heading_rad == forward_only.car_heading_rad);
    REQUIRE(always.plant_speed_mps == forward_only.plant_speed_mps);
    int backwards_turns = 0, against_always = 0, against_forward_only = 0, forward_whole = 0, forward_faded = 0;
    for (size_t tick = 0; tick < always.told_heading_rad.size(); ++tick) {
        const double speed_mps = forward_only.plant_speed_mps[tick];
        if (speed_mps <= 0.0) {
            CHECK_EQ(forward_only.told_heading_rad[tick], forward_only.car_heading_rad[tick]);  // CARLA's yaw itself
        } else if (speed_mps >= spc::kSlipWholeForwardSpeedMps) {
            CHECK_EQ(forward_only.told_heading_rad[tick], always.told_heading_rad[tick]);  // the reference's heading
            ++forward_whole;
        } else {
            // in between, part of the slip: between CARLA's yaw and the travel heading
            const double slip = always.told_heading_rad[tick] - always.car_heading_rad[tick];
            const double told_slip = forward_only.told_heading_rad[tick] - forward_only.car_heading_rad[tick];
            CHECK_NEAR(told_slip, slip * speed_mps / spc::kSlipWholeForwardSpeedMps, 1e-12);
            ++forward_faded;
        }
        if (tick == 0 || speed_mps >= 0.0) continue;
        const double car_turn = forward_only.car_heading_rad[tick] - forward_only.car_heading_rad[tick - 1];
        if (std::fabs(car_turn) < 1e-9) continue;
        ++backwards_turns;
        if ((always.told_heading_rad[tick] - always.told_heading_rad[tick - 1]) * car_turn < 0.0) ++against_always;
        if ((forward_only.told_heading_rad[tick] - forward_only.told_heading_rad[tick - 1]) * car_turn < 0.0) {
            ++against_forward_only;
        }
    }
    CHECK(backwards_turns > 10);
    CHECK(against_always > 0);  // the travel heading turned against the car while the steer wound up
    CHECK_EQ(against_forward_only, 0);
    CHECK(forward_whole > 0);
    CHECK(forward_faded > 0);
}

TEST_CASE(without_pedal_reverse_the_same_requests_leave_the_ego_on_the_brake) {
    const ReverseDrive drive = drive_the_script(false, kOutput + "/reverse_off");
    const int drive_off_from = kWaitTicks + kBackUpTicks;
    CHECK_EQ(std::ranges::count(drive.reverse, true), 0);
    for (int tick = 0; tick < drive_off_from; ++tick) {
        CHECK_EQ(drive.car_speed_mps[static_cast<size_t>(tick)], 0.0);
        CHECK_EQ(drive.control[static_cast<size_t>(tick)][1], 0.0);
        CHECK_EQ(drive.control[static_cast<size_t>(tick)][2], 1.0);
    }
    CHECK(drive.car_speed_mps.back() > 1.0);  // and it drives off when asked to
    CHECK(drive.stats.find("-1: (") == std::string::npos);
    CHECK(drive.stats.find("yaw_rate_gain_reverse") == std::string::npos);
    // the telemetry is the reference's file: no further column
    const std::vector<std::string> rows = lines_of(drive.telemetry_csv);
    REQUIRE(rows.size() == static_cast<size_t>(kScriptTicks) + 1);
    CHECK(rows[0].ends_with(",carla_infr_stop"));
    CHECK_EQ(std::ranges::count(rows[1], ','), 15);
}

namespace {

// CARLA 1.0's car as it was measured (SquaredThrottleDrive, eval/cosim/README.md "CARLA 1.0's car"): the drive, the drag,
// the brake and the steer of its map, what the map leaves out (a standing car moves only for 0.32 m/s^2, a rolling one
// comes to rest below 0.05 m/s without gas) and a gearbox that reports 0 while it stands.
struct StandInCar10 {
    spc::SquaredThrottleDrive drive;
    double slope_sin = 0.0;  // of the road along +x; it pulls by the share of the speed, and not where the car stands
    double x = 0.0, y = 0.0, z = 0.0, yaw_deg = 0.0;
    double speed_mps = 0.0;
    double yaw_rate_deg_s = 0.0;
    int gear = 0;

    void apply(const std::array<double, 3> &control, bool reverse, double dt) {
        const double direction = reverse ? -1.0 : 1.0, ratio = reverse ? drive.reverse_ratio : drive.gear_ratios[0];
        const double pace = std::fabs(speed_mps);
        const double gas = ratio * spc::py::interp(ratio * pace, drive.engine_speeds_mps, drive.engine_accel_mps2) *
                           control[1] * control[1];
        const double rolling = spc::py::interp(pace, drive.drag_speeds_mps, drive.drag_mps2) + drive.brake_mps2 * control[2];
        if (pace == 0.0) {
            if (control[2] == 0.0 && gas > 0.32) speed_mps = direction * (gas - rolling) * dt;
        } else {
            const double way = std::copysign(1.0, speed_mps);
            const double pull = 9.81 * slope_sin * std::min(pace / drive.road_pull_whole_speed_mps, 1.0);
            const double next = speed_mps + (direction * gas - way * rolling - pull) * dt;
            speed_mps = next * way <= 0.0 || (std::fabs(next) < 0.05 && gas < 0.01) ? 0.0 : next;
        }
        const double angle_rad = control[0] * spc::py::interp(std::fabs(speed_mps), drive.steer_speeds_mps, drive.wheel_angle_per_steer_rad);
        const double yaw_rate_radps = speed_mps * std::tan(angle_rad) / drive.wheelbase_m;
        yaw_rate_deg_s = yaw_rate_radps * 180.0 / std::numbers::pi;
        yaw_deg += yaw_rate_deg_s * dt;
        const double yaw_rad = yaw_deg * std::numbers::pi / 180.0;
        x += speed_mps * std::cos(yaw_rad) * dt;
        y += speed_mps * std::sin(yaw_rad) * dt;
        gear = reverse ? spc::kReverseGear : speed_mps == 0.0 ? 0 : 1;
    }

    spc::CarlaActorState state() const {
        const double yaw_rad = yaw_deg * std::numbers::pi / 180.0;
        return {x, y, z, yaw_deg, speed_mps * std::cos(yaw_rad), speed_mps * std::sin(yaw_rad), 0.0, yaw_rate_deg_s, 0.0, 0.0};
    }
};

struct Drive10 {
    std::vector<double> car_speed_mps;     // before each tick
    std::vector<double> model_speed_mps;   // the jerk model's after it
    std::vector<std::array<double, 3>> control;
    std::vector<bool> reverse, held;
    std::string error;  // of a refused tick
};

// The golden route's start with CARLA 1.0's car and a policy that gives `action(tick)`.
Drive10 drive_carla_1_0(const std::function<std::array<float, 2>(int)> &action, int ticks, double slope_sin,
                        const std::string &folder, bool send_slope = true) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    spc::CosimSettings settings = settings_in(folder);
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    settings.telemetry_dir.clear();
    settings.pedal_reverse = true;
    settings.standstill_jerk_deadband_mps3 = 0.0;  // as the Town13 benchmarks have it
    auto tick_index = std::make_shared<int>(0);
    auto created = spc::ShadowEgo::create(kModel, "route_carla_1_0", settings, [tick_index, action](std::span<const float>, bool) {
        spc::CosimPolicyStep step;
        step.action = action((*tick_index)++);
        step.action_index = 0;
        return step;
    });
    REQUIRE(created.has_value());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    REQUIRE(route.has_value());
    route->ego.blueprint = "vehicle.lincoln.mkz";
    REQUIRE(shadow.init_route(*route).has_value());
    auto first = spc::cosim_snapshot_from_json(*spc::json_find(messages[1], "snapshot"));
    REQUIRE(first.has_value());
    CHECK(!first->ego_road_slope_sin.has_value());  // the older agents' messages have none
    StandInCar10 car{.drive = *shadow.controller().gains().squared_throttle, .slope_sin = slope_sin, .x = first->ego[0],
                     .y = first->ego[1], .z = first->ego[2], .yaw_deg = first->ego[3]};
    Drive10 drive;
    for (int tick = 0; tick < ticks; ++tick) {
        spc::CosimSnapshot snapshot = *first;
        snapshot.partners.clear();
        snapshot.ego = car.state();
        snapshot.ego_gear = car.gear;
        if (send_slope) snapshot.ego_road_slope_sin = slope_sin;
        auto result = shadow.step(snapshot);
        if (!result) {
            drive.error = result.error();
            break;
        }
        drive.car_speed_mps.push_back(car.speed_mps);
        drive.model_speed_mps.push_back(shadow.target_speed_mps());
        drive.control.push_back(result->control);
        drive.reverse.push_back(result->reverse);
        drive.held.push_back(shadow.held());
        car.apply(result->control, result->reverse, route->tick_dt);
    }
    drive.car_speed_mps.push_back(car.speed_mps);
    REQUIRE(shadow.finish().has_value());
    return drive;
}

}  // namespace

TEST_CASE(carla_1_0s_car_stands_still_for_a_policy_that_dithers) {
    // what a policy at a red light asks for: a little gas, a little brake, nothing, a second in all (up to 0.16 m/s^2),
    // which in the jerk model move a car by millimetres and leave it where it was. CARLA 1.0's, released for each of
    // them, would start with 0.34 m/s^2 every time
    const auto dither = [](int tick) {
        const int in_second = tick % 20;
        return std::array<float, 2>{in_second < 4 ? 0.2f : in_second < 12 ? -0.05f : 0.0f, 0.0f};
    };
    const Drive10 drive = drive_carla_1_0(dither, 200, 0.0, kOutput + "/carla_1_0_dither");
    REQUIRE(drive.control.size() == 200);
    double largest_model_speed = 0.0;
    for (size_t tick = 0; tick < drive.control.size(); ++tick) {
        CHECK_EQ(drive.car_speed_mps[tick], 0.0);
        CHECK_EQ(drive.control[tick][1], 0.0);
        CHECK_EQ(drive.control[tick][2], 1.0);
        largest_model_speed = std::max(largest_model_speed, std::fabs(drive.model_speed_mps[tick]));
    }
    CHECK(largest_model_speed > 0.01);  // the jerk model's car did move
    CHECK(largest_model_speed < 0.05);
}

TEST_CASE(carla_1_0s_car_follows_the_jerk_model_from_a_creep_to_a_stop_and_backwards) {
    // creep off with 0.1 m/s^2, drive on, brake to a stop, wait, back up, on a level road and on a slope of 3 %
    const auto script = [](int tick) -> std::array<float, 2> {
        if (tick < 10) return {0.0f, 0.0f};
        if (tick < 12) return {0.25f, 0.0f};                  // 1 m/s^3 for 0.1 s, then the acceleration is kept
        if (tick < 60) return {0.0f, 0.0f};
        if (tick < 70) return {0.8f, 0.1f};                   // on to a driving speed, with a bit of steering
        if (tick < 110) return {0.0f, 0.0f};
        if (tick < 120) return {-0.6f, 0.0f};                 // the brake, until it stands
        if (tick < 190) return {0.0f, 0.0f};
        if (tick < 193) return {-0.15f, 0.0f};                // backwards
        return {0.0f, 0.0f};
    };
    for (double slope_sin : {0.0, 0.03}) {
        const Drive10 drive = drive_carla_1_0(script, 260, slope_sin, kOutput + "/carla_1_0_script");
        CHECK(drive.error.empty());
        REQUIRE(drive.control.size() == 260);
        double largest_gap = 0.0, top_speed = 0.0, lowest_speed = 0.0;
        int released_at = -1, stopped_at = -1;
        for (size_t tick = 0; tick < 260; ++tick) {
            const double speed_mps = drive.car_speed_mps[tick];
            top_speed = std::max(top_speed, speed_mps);
            lowest_speed = std::min(lowest_speed, speed_mps);
            if (released_at < 0 && !drive.held[tick]) released_at = static_cast<int>(tick);
            if (top_speed > 1.0 && stopped_at < 0 && speed_mps == 0.0) stopped_at = static_cast<int>(tick);
            // the speed the jerk model wanted after this tick against the car's after it; not during the three ticks of a start
            const double next_mps = drive.car_speed_mps[tick + 1];
            if (std::fabs(next_mps) > 0.1) largest_gap = std::max(largest_gap, std::fabs(next_mps - drive.model_speed_mps[tick]));
        }
        CHECK(released_at > 12 && released_at < 30);  // once the jerk model's car rolls at 0.05 m/s
        CHECK(top_speed > 1.5);
        CHECK(stopped_at > 110 && stopped_at < 190);
        CHECK_EQ(drive.car_speed_mps[188], 0.0);      // and it stands until it is asked to back up
        CHECK(lowest_speed < -0.2 && drive.reverse[250]);
        CHECK(largest_gap < 0.012);
        CHECK(std::ranges::count(drive.reverse, true) > 20);
        for (size_t tick = 0; tick < 190; ++tick) CHECK(!drive.reverse[tick]);
    }
}

TEST_CASE(a_tick_without_the_roads_slope_is_refused_for_carla_1_0s_car) {
    const Drive10 drive = drive_carla_1_0([](int) { return std::array<float, 2>{0.0f, 0.0f}; }, 3, 0.0, kOutput + "/carla_1_0_no_slope", false);
    CHECK(drive.control.empty());
    CHECK(drive.error.find("ego_road_slope") != std::string::npos);
    // the message's field: a sine or nothing
    auto snapshot = stream_messages()[1];
    spc::JsonValue *tick = const_cast<spc::JsonValue *>(spc::json_find(snapshot, "snapshot"));
    spc::json_object_set(*tick, "ego_road_slope", spc::json_number(0.02));
    auto parsed = spc::cosim_snapshot_from_json(*tick);
    REQUIRE(parsed.has_value());
    CHECK_EQ(parsed->ego_road_slope_sin.value_or(9.0), 0.02);
    for (double wrong : {1.5, -2.0}) {
        spc::json_object_set(*tick, "ego_road_slope", spc::json_number(wrong));
        auto refused = spc::cosim_snapshot_from_json(*tick);
        REQUIRE(!refused.has_value());
        CHECK(refused.error().find("ego_road_slope") != std::string::npos);
    }
}

namespace {

// The golden stream through the shadow env with the reference's recorded policy outputs (which it replays by tick,
// whatever the rows), the route's stop signs given the lane widths `lane_widths` (none: as recorded, without), and
// COSIM_STOP_SIGN_LANE_LINES as `lane_lines`.
struct StopSignRun {
    spc::CosimRoute route;
    spc::CarlaTransform transform{};
    spc::CarlaStopSignLines lines;
    int traffic_elements = 0;
    std::vector<size_t> stop_sign_ticks;  // the ticks at which the shadow env flags a stop sign as run
};

std::expected<StopSignRun, std::string> run_the_stop_signs(const Expected &expected, bool lane_lines,
                                                           const std::vector<double> &lane_widths,
                                                           const std::string &folder) {
    const std::vector<spc::JsonValue> messages = stream_messages();
    spc::CosimSettings settings = settings_in(folder);  // with telemetry, for the flags
    settings.obs_html_dir.clear();
    settings.world_log_dir.clear();
    settings.stop_sign_lane_lines = lane_lines;
    auto recorded_policy = std::make_shared<RecordedPolicy>();
    recorded_policy->tensors = &expected.tensors;
    auto created = spc::ShadowEgo::create(kModel, "route_stop_signs", settings,
                                          [recorded_policy](std::span<const float> row, bool details) {
                                              return (*recorded_policy)(row, details);
                                          });
    if (!created) return std::unexpected(created.error());
    spc::ShadowEgo &shadow = **created;
    auto route = spc::cosim_route_from_json(*spc::json_find(messages[0], "route"));
    if (!route) return std::unexpected(route.error());
    for (size_t k = 0; k < lane_widths.size() && k < route->stop_signs.size(); ++k) {
        route->stop_signs[k].lane_width = lane_widths[k];
    }
    if (auto initialized = shadow.init_route(*route); !initialized) return std::unexpected(initialized.error());
    StopSignRun run;
    run.route = *route;
    run.transform = shadow.transform();
    run.lines = shadow.stop_sign_lines();
    run.traffic_elements = shadow.traffic_element_count();
    for (size_t t = 0; t + 2 < messages.size(); ++t) {
        auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(messages[t + 1], "snapshot"));
        if (!snapshot) return std::unexpected(snapshot.error());
        auto result = shadow.step(*snapshot);
        if (!result) return std::unexpected(result.error());
        if (!result->pd_flags) return std::unexpected(std::string("no infraction flags without telemetry"));
        if (result->pd_flags->stop_sign > 0.0) run.stop_sign_ticks.push_back(t);
    }
    return run;
}

}  // namespace

TEST_CASE(with_stop_sign_lane_lines_the_shadow_env_runs_on_lines_across_the_lanes) {
    // COSIM_STOP_SIGN_LANE_LINES (ours): the golden route's two stop signs with the widths of their lanes, which the
    // agent sends since 2026-12-11. The shadow env's lines are carla_stop_sign_lane_lines' for the route's ego and the
    // simulator's zone, and its stop sign rule runs on them: the ego runs the first sign at tick 76 in the reference's
    // run (lb1_expected.txt), and on the line moved 0.33 m along the lane at most a tick later (7.75 m/s).
    const Expected expected = load_expected();
    const auto reference = run_the_stop_signs(expected, false, {}, kOutput + "/stop_lines_reference");
    if (!reference) std::printf("reference: %s\n", reference.error().c_str());
    REQUIRE(reference.has_value());
    CHECK_EQ(reference->stop_sign_ticks, std::vector<size_t>{76});
    // a route whose agent sent no lane width is refused at its start
    const auto unsent = run_the_stop_signs(expected, true, {}, kOutput + "/stop_lines_unsent");
    REQUIRE(!unsent.has_value());
    CHECK(unsent.error().find("COSIM_STOP_SIGN_LANE_LINES=1 needs") != std::string::npos);

    const auto lane = run_the_stop_signs(expected, true, {3.5, 3.0}, kOutput + "/stop_lines_lane");
    if (!lane) std::printf("lane lines: %s\n", lane.error().c_str());
    REQUIRE(lane.has_value());
    SimCosimConstants constants{};
    sim_cosim_constants(&constants);
    const auto bridge_lines = spc::carla_stop_sign_lane_lines(lane->route.stop_signs, lane->transform,
                                                              lane->route.ego.extent[0],
                                                              constants.stop_sign_trigger_half_depth_m);
    REQUIRE(bridge_lines.has_value());
    CHECK_EQ(lane->lines.lines, bridge_lines->lines);
    CHECK_EQ(lane->lines.headings, bridge_lines->headings);
    CHECK_EQ(lane->lines.headings, reference->lines.headings);  // the lane's heading either way
    REQUIRE(lane->lines.lines.size() == 12);
    for (size_t k = 0; k < 2; ++k) {
        const float *line = lane->lines.lines.data() + 6 * k;
        CHECK_NEAR(std::hypot(line[3] - line[0], line[4] - line[1]), lane->route.stop_signs[k].lane_width, 1e-4);
        // the trigger centres lie 0.5 m above their lane points: the line moves 1.7 + 2.4508 - sqrt(16 - 0.25) + 0.15
        CHECK_NEAR(spc::carla_stop_sign_lane_line_shift_m(lane->route.stop_signs[k], lane->route.ego.extent[0],
                                                          constants.stop_sign_trigger_half_depth_m),
                   0.332, 0.001);
    }
    CHECK_EQ(lane->traffic_elements, reference->traffic_elements);  // the bin's controls and the two signs either way
    REQUIRE(lane->stop_sign_ticks.size() == 1);
    CHECK(lane->stop_sign_ticks[0] == 76 || lane->stop_sign_ticks[0] == 77);
}
