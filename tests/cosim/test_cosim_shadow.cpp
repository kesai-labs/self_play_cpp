// The C++ shadow ego and policy server (src/cosim) against the goldens tests/golden/cosim/lb1_* (the committed ones
// are the reference server's, recorded by tools/export_cosim_goldens.py until 2026-11-25, git history; inputs, never
// written: the stream lb1_stream.jsonl and the recorded policy outputs of lb1_expected.safetensors; in the golden
// update mode the first test case writes lb1_expected.txt, lb1_telemetry.csv and lb1_replay.txt): a synthetic
// Leaderboard 1.0 route through a Town01 junction, its messages replayed
// with the reference's policy outputs in place of the network (the network has its own test, test_cosim_policy), so
// that everything else must agree bit for bit: the route's set-up, every observation row, every reply, the shadow
// env's state after every tick, the telemetry file, the world log's arrays and the replay. The offset calibration's
// least squares are the one tolerance (numpy's lstsq against the normal equations, cosim_bridge.hpp).
#include "cosim/cosim_bridge.hpp"
#include "cosim/cosim_npz.hpp"
#include "cosim/cosim_numeric.hpp"
#include "cosim/cosim_server.hpp"
#include "io/safetensors.hpp"
#include "tests/env/crc32.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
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

spc::CosimSettings settings_in(const std::string &folder) {
    fs::remove_all(folder);
    spc::CosimSettings settings;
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
RouteRun run_golden_route(const Expected &expected, const std::vector<spc::JsonValue> &messages, const std::string &folder,
                          int replay_max_steps = 0, int replay_max_parts = 1) {
    spc::CosimSettings settings = settings_in(folder);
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

// A replay file: its frame count and the bytes of each chunk.
struct ReplayFile {
    int64_t frames = 0;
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
                             "COSIM_OBS_SLOTS_PARTNERS_N", "COSIM_PEDAL_YELLOW_MARGIN", "COSIM_TOWN_BIN_DIR",
                             "COSIM_TELEMETRY", "COSIM_OBS_HTML", "COSIM_OBS_HTML_RENDER", "COSIM_OBS_HTML_MAX_STEPS",
                             "COSIM_OBS_HTML_MAX_PARTS", "COSIM_WORLD_LOG", "COSIM_DEVICE"}) {
        ::unsetenv(name);
    }
    auto defaults = spc::cosim_settings_from_environment(towns);
    REQUIRE(defaults.has_value());
    CHECK_EQ(*defaults->max_speed_mps, 30.0);
    CHECK_EQ(*defaults->obs_slots_partners_n, 40);
    CHECK(defaults->zero_partner_stopped_time && defaults->pedal_yellow_margin && defaults->obs_html_render);
    CHECK_EQ(defaults->vru_size_pad_m, 0.8);
    CHECK_EQ(defaults->obs_html_max_steps, 12000);
    CHECK_EQ(defaults->obs_html_max_parts, 1);  // the reference: a route's first obs_html_max_steps ticks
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
