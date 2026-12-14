// The nuPlan planner's server side (src/cosim/nuplan_planner.hpp, nuplan_server.hpp) against the goldens of real
// nuPlan scenarios (tests/golden/nuplan/; the committed ones are the reference planner's, recorded by
// tools/export_nuplan_goldens.py until 2026-11-25, git history; in the golden update mode the first test case writes
// <token>.expected.txt, every other file there is an input): the reference's planner drove
// Pittsburgh scenarios of nuPlan's mini split in nuPlan's run_simulation.py, and the export recorded the messages this
// repository's planner sends (eval/cosim/nuplan_planner.py) with what the reference computed.
//
//   - With the reference's policy outputs in the network's place, everything is the reference's bit for bit: every
//     observation row the policy is given, the frame origin, the light connectors' elements, the route goals, the
//     shadow env's C_acc, per planning call the acceleration and steering-rate commands, the raw action, the goal
//     window and the light states, and the replay file (header and every chunk).
//   - With the run's network on the CPU (float32 sums in another order than PyTorch's), the commands stay within
//     float rounding of the reference's.
//   - The protocol over a socket, as spc_nuplan_server serves it; the settings' checks.
#include "cosim/cosim_server.hpp"
#include "cosim/nuplan_planner.hpp"
#include "cosim/nuplan_server.hpp"
#include "eval/eval_report.hpp"
#include "io/safetensors.hpp"
#include "tests/env/crc32.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/harness/test_harness.hpp"

#include <zlib.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#ifndef SPC_TEST_OUTPUT_DIR
#error "SPC_TEST_OUTPUT_DIR must name a scratch folder for this test"
#endif

namespace {

namespace fs = std::filesystem;

const std::string kGolden = std::string(SPC_REPO_ROOT) + "/tests/golden/nuplan";
const std::string kOutput = SPC_TEST_OUTPUT_DIR;
const std::string kModel = std::string(SPC_REPO_ROOT) + "/tests/golden/cosim/run_reference/final_model.safetensors";
const std::string kCityBinPlaceholder = "${CITY_BIN}";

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

double hex_double(const std::string &text) { return std::strtod(text.c_str(), nullptr); }

float hex_float32(const std::string &bits) {
    const auto value = static_cast<uint32_t>(std::strtoul(bits.c_str(), nullptr, 16));
    return std::bit_cast<float>(value);
}

std::string crc_hex(const void *data, size_t bytes) { return std::format("{:08x}", golden::crc32_zlib(data, bytes)); }

// The lines of a gzip file.
std::vector<std::string> gzip_lines(const std::string &path) {
    gzFile file = gzopen(path.c_str(), "rb");
    REQUIRE(file != nullptr);
    std::string text;
    char buffer[1 << 16];
    for (int got; (got = gzread(file, buffer, sizeof buffer)) > 0;) text.append(buffer, static_cast<size_t>(got));
    gzclose(file);
    return lines_of(text);
}

struct GoldenScenario {
    std::string token, type;
    int steps = 0;
};

struct GoldenIndex {
    std::string city;
    double ox = 0.0, oy = 0.0;
    std::vector<GoldenScenario> scenarios;
};

GoldenIndex load_index() {
    GoldenIndex index;
    for (const std::string &line : lines_of(read_file(kGolden + "/scenarios.txt"))) {
        const auto tokens = tokens_of(line);
        if (tokens.empty()) continue;
        if (tokens[0] == "city") {
            REQUIRE(tokens.size() == 5);
            index.city = tokens[1];
            index.ox = hex_double(tokens[3]);
            index.oy = hex_double(tokens[4]);
        } else if (tokens[0] == "scenario") {
            REQUIRE(tokens.size() == 4);
            index.scenarios.push_back({tokens[1], tokens[2], std::atoi(tokens[3].c_str())});
        }
    }
    REQUIRE(!index.city.empty() && !index.scenarios.empty());
    return index;
}

struct Expected {
    std::map<std::string, std::vector<std::string>> lines;  // tag -> tokens after it
    std::map<std::string, int> connectors;
    std::vector<std::array<float, 5>> goals;
    std::vector<std::vector<std::string>> steps;
    std::string replay_header;
    size_t replay_data = 0;
    std::vector<std::tuple<std::string, size_t, std::string>> replay_chunks;  // name, bytes, CRC
    spc::SafetensorsFile tensors;
};

Expected load_expected(const std::string &token) {
    Expected expected;
    for (const std::string &line : lines_of(read_file(kGolden + "/" + token + ".expected.txt"))) {
        const auto tokens = tokens_of(line);
        if (tokens.empty()) continue;
        if (tokens[0] == "connector") {
            expected.connectors[tokens[1]] = std::atoi(tokens[2].c_str());
        } else if (tokens[0] == "goal") {
            std::array<float, 5> goal{};
            for (size_t k = 0; k < 5; ++k) goal[k] = hex_float32(tokens[2 + k]);
            expected.goals.push_back(goal);
        } else if (tokens[0] == "step") {
            expected.steps.push_back(tokens);
        } else if (tokens[0] == "replay_header") {
            expected.replay_header = line.substr(std::string("replay_header ").size());
        } else if (tokens[0] == "replay_data") {
            expected.replay_data = std::stoull(tokens[1]);
        } else if (tokens[0] == "replay_chunk") {
            expected.replay_chunks.emplace_back(tokens[1], std::stoull(tokens[2]), tokens[3]);
        } else {
            expected.lines[tokens[0]] = std::vector<std::string>(tokens.begin() + 1, tokens.end());
        }
    }
    auto file = spc::safetensors_read(kGolden + "/" + token + ".expected.safetensors");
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

// The reference's policy outputs, step by step, in place of the network; counts the rows that are not the ones the
// reference's policy saw (their CRC32s are the step lines' last token).
struct RecordedPolicy {
    const spc::SafetensorsFile *tensors = nullptr;
    const std::vector<std::vector<std::string>> *step_lines = nullptr;
    int step = 0;
    int row_mismatches = 0;
    int first_mismatch = -1;
    std::vector<std::string> row_crcs;  // the CRC32 of every row given, in order

    spc::CosimPolicyStep operator()(std::span<const float> row, bool with_details) {
        const auto actions = tensor<float>(*tensors, "action", "F32");
        const auto index = tensor<int32_t>(*tensors, "action_index", "I32");
        const size_t steps = index.size();
        REQUIRE(static_cast<size_t>(step) < steps && step_lines->size() == steps);
        row_crcs.push_back(crc_hex(row.data(), row.size_bytes()));
        if (row_crcs.back() != (*step_lines)[static_cast<size_t>(step)].back()) {
            if (first_mismatch < 0) first_mismatch = step;
            ++row_mismatches;
        }
        spc::CosimPolicyStep out;
        out.action = {actions[2 * static_cast<size_t>(step)], actions[2 * static_cast<size_t>(step) + 1]};
        out.action_index = index[static_cast<size_t>(step)];
        if (with_details) {
            out.value = tensor<float>(*tensors, "value", "F32")[static_cast<size_t>(step)];
            out.entropy = tensor<float>(*tensors, "entropy", "F32")[static_cast<size_t>(step)];
            const auto probs = tensor<float>(*tensors, "probs", "F32");
            const size_t classes = probs.size() / steps;
            out.probs.assign(probs.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(step) * classes),
                             probs.begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(step) + 1) * classes));
            for (const char *name : {"pool_lane", "pool_boundary", "pool_partner", "pool_traffic"}) {
                const spc::TensorEntry *entry = tensors->find(name);
                if (entry == nullptr) continue;
                const auto counts = spc::tensor_entry_as_span<int16_t>(*entry, "I16");
                const size_t slots = counts.size() / steps;
                out.pools.push_back(
                    {name, std::vector<int16_t>(counts.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(step) * slots),
                                                counts.begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(step) + 1) * slots))});
            }
        }
        ++step;
        return out;
    }
};

// A folder holding the golden city bin (a link) and its origin as an untagged sidecar (trusted for any copy).
std::string city_folder(const std::string &folder, const GoldenIndex &index) {
    fs::remove_all(folder);
    fs::create_directories(folder);
    const std::string name = std::format("nuplan__{}.bin", index.city);
    fs::create_symlink(fs::path(kGolden) / name, fs::path(folder) / name);
    std::ofstream sidecar(fs::path(folder) / std::format("nuplan__{}.origin.json", index.city));
    sidecar << std::format(R"({{"origin": [{}, {}]}})", spc::python_float_repr(index.ox), spc::python_float_repr(index.oy));
    return folder;
}

// The scenario's messages, with the setup's folders moved into `folder`.
std::vector<spc::JsonValue> scenario_messages(const std::string &token, const std::string &folder,
                                              const GoldenIndex &index) {
    std::vector<spc::JsonValue> messages;
    for (const std::string &line : gzip_lines(kGolden + "/" + token + ".messages.jsonl.gz")) {
        auto parsed = spc::json_parse(line);
        REQUIRE(parsed.has_value());
        messages.push_back(std::move(*parsed));
    }
    REQUIRE(messages.size() >= 3);
    spc::JsonValue &settings = messages[0].object_members[1].value;
    REQUIRE(messages[0].object_members[1].key == "settings");
    spc::json_object_set(settings, "city_bin_dir", spc::json_string(city_folder(folder + "/city_bins", index)));
    spc::json_object_set(settings, "bin_cache_dir", spc::json_string(folder + "/bin_cache"));
    spc::json_object_set(settings, "obs_html_dir", spc::json_string(folder + "/obs_html"));
    return messages;
}

const spc::JsonValue &member(const spc::JsonValue &object, const char *key) {
    const spc::JsonValue *value = spc::json_find(object, key);
    REQUIRE(value != nullptr);
    return *value;
}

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

// The lines of <token>.expected.txt that a run of the scenario with the recorded policy outputs makes, in the
// golden's order; the run's files go to `folder`. Every number is written as Python wrote it (float.hex() for a double,
// the bits of a float32 as eight hex digits), so equal text is equal bits; the replay header names the city bin as
// ${CITY_BIN}. more_env_overrides: further env_overrides of the planner's settings, after the recorded ones;
// neighbor_cache: whether the shadow env was built with the simulator's neighbour cache.
std::vector<std::string> exact_run_lines(const GoldenIndex &index, const GoldenScenario &scenario, const std::string &folder,
                                         const std::vector<std::pair<std::string, std::string>> &more_env_overrides = {},
                                         bool *neighbor_cache = nullptr) {
    fs::remove_all(folder);
    const Expected inputs = load_expected(scenario.token);  // the recorded policy outputs
    const std::vector<spc::JsonValue> messages = scenario_messages(scenario.token, folder, index);
    REQUIRE(spc::json_find(messages[0], "type")->string_value == "setup");
    auto settings = spc::nuplan_settings_from_json(member(messages[0], "settings"));
    REQUIRE(settings.has_value());
    settings->env_overrides.insert(settings->env_overrides.end(), more_env_overrides.begin(), more_env_overrides.end());
    auto scenario_setup = spc::nuplan_scenario_from_json(member(messages[0], "scenario"));
    REQUIRE(scenario_setup.has_value());
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->tensors = &inputs.tensors;
    recorded->step_lines = &inputs.steps;
    auto planner = spc::NuplanPlanner::create(
        kModel, *settings, [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
    REQUIRE(planner.has_value());
    auto setup = (*planner)->setup(*scenario_setup);
    REQUIRE(setup.has_value());
    if (neighbor_cache != nullptr) *neighbor_cache = (*planner)->env_config().use_neighbor_cache;
    REQUIRE(spc::json_find(messages[1], "type")->string_value == "init");
    auto init = spc::nuplan_init_from_json(messages[1]);
    REQUIRE(init.has_value());
    auto initialized = (*planner)->init(*init);
    if (!initialized) test::note(initialized.error());
    REQUIRE(initialized.has_value());

    auto hex = [](double value) { return golden::python_float_hex(value); };
    auto bits = [](float value) { return std::format("{:08x}", std::bit_cast<uint32_t>(value)); };
    std::vector<std::string> lines;
    lines.push_back(std::format("setup goal_min_ahead_m {} registration_needed {}", hex(setup->goal_min_ahead_m),
                                setup->registration_needed ? 1 : 0));
    lines.push_back(std::format("origin {} {}", hex((*planner)->transform().ox), hex((*planner)->transform().oy)));
    lines.push_back(std::format("conditioning_accel_scale {}", hex((*planner)->conditioning_accel_scale())));
    lines.push_back(std::format("scenario_length {}", (*planner)->env_config().scenario_length));
    lines.push_back(std::format("num_traffic {}", (*planner)->traffic_element_count()));
    const std::map<std::string, int> connectors((*planner)->connector_map().begin(), (*planner)->connector_map().end());
    for (const auto &[connector, element] : connectors) lines.push_back(std::format("connector {} {}", connector, element));
    const auto &goals = (*planner)->goal_window().goals();
    for (size_t k = 0; k < goals.size(); ++k) {
        lines.push_back(std::format("goal {} {} {} {} {} {}", k, bits(goals[k][0]), bits(goals[k][1]), bits(goals[k][2]),
                                    bits(goals[k][3]), bits(goals[k][4])));
    }
    size_t step_index = 0;
    for (size_t m = 2; m < messages.size(); ++m) {
        const std::string type = spc::json_find(messages[m], "type")->string_value;
        if (type == "finish") break;
        REQUIRE(type == "step");
        auto input = spc::nuplan_step_from_json(messages[m]);
        REQUIRE(input.has_value());
        auto command = (*planner)->step(*input);
        if (!command) test::note(std::format("step {}: {}", step_index, command.error()));
        REQUIRE(command.has_value());
        REQUIRE(recorded->row_crcs.size() == step_index + 1);  // one policy row per planning call
        const auto &light_states = (*planner)->light_states();
        lines.push_back(std::format(
            "step {} tick {} accel {} steering_rate {} raw_action {} {} window {} {} lights {} obs {}", step_index,
            (*planner)->tick(), hex(command->accel_mps2), hex(command->steering_rate_radps), bits(command->action[0]),
            bits(command->action[1]), (*planner)->goal_window().window_start(), (*planner)->goal_window().current_index(),
            light_states.empty() ? std::string("none")
                                 : crc_hex(light_states.data(), light_states.size() * sizeof(int32_t)),
            recorded->row_crcs.back()));
        ++step_index;
    }
    // the replay file: its data size, its header and every chunk the header lists
    const std::string replay_path = std::format("{}/obs_html/{}.replay.zlib", folder, scenario.token);
    REQUIRE(fs::is_regular_file(replay_path));
    const std::vector<uint8_t> raw = inflate_all(read_file(replay_path));
    uint32_t header_length = 0;
    std::memcpy(&header_length, raw.data(), 4);
    std::string header(reinterpret_cast<const char *>(raw.data() + 4), header_length);
    size_t data_start = 4 + header_length;
    data_start += (4 - data_start % 4) % 4;
    const std::string city_bin = (fs::path(folder) / "city_bins" / std::format("nuplan__{}.bin", index.city)).string();
    const size_t city_at = header.find(city_bin);
    REQUIRE(city_at != std::string::npos);
    header.replace(city_at, city_bin.size(), kCityBinPlaceholder);
    lines.push_back(std::format("replay_data {}", raw.size() - data_start));
    lines.push_back("replay_header " + header);
    auto parsed = spc::json_parse(std::string(reinterpret_cast<const char *>(raw.data() + 4), header_length));
    REQUIRE(parsed.has_value());
    const spc::JsonValue *chunks = spc::json_find(*parsed, "chunks");
    REQUIRE(chunks != nullptr);
    for (const spc::JsonMember &chunk : chunks->object_members) {
        const auto offset = static_cast<size_t>(member(chunk.value, "offset").integer_value);
        const auto bytes = static_cast<size_t>(member(chunk.value, "nbytes").integer_value);
        REQUIRE(data_start + offset + bytes <= raw.size());
        lines.push_back(std::format("replay_chunk {} {} {}", chunk.key, bytes, crc_hex(raw.data() + data_start + offset, bytes)));
    }
    (*planner)->finish();
    return lines;
}

struct RunResult {
    double max_accel_diff = 0.0, max_steering_rate_diff = 0.0;
    int exact_steps = 0, steps = 0;
};

// One scenario through NuplanPlanner with the run's network on the CPU: how far its commands are from the golden's.
RunResult run_scenario_with_the_network(const GoldenIndex &index, const GoldenScenario &scenario) {
    const std::string folder = std::format("{}/{}_network", kOutput, scenario.token);
    fs::remove_all(folder);
    const Expected expected = load_expected(scenario.token);
    const std::vector<spc::JsonValue> messages = scenario_messages(scenario.token, folder, index);
    REQUIRE(spc::json_find(messages[0], "type")->string_value == "setup");
    auto settings = spc::nuplan_settings_from_json(member(messages[0], "settings"));
    REQUIRE(settings.has_value());
    auto scenario_setup = spc::nuplan_scenario_from_json(member(messages[0], "scenario"));
    REQUIRE(scenario_setup.has_value());
    auto planner = spc::NuplanPlanner::create(kModel, *settings, std::nullopt);
    REQUIRE(planner.has_value());
    REQUIRE((*planner)->setup(*scenario_setup).has_value());
    REQUIRE(spc::json_find(messages[1], "type")->string_value == "init");
    auto init = spc::nuplan_init_from_json(messages[1]);
    REQUIRE(init.has_value());
    REQUIRE((*planner)->init(*init).has_value());
    RunResult result;
    size_t step_index = 0;
    for (size_t m = 2; m < messages.size(); ++m) {
        const std::string type = spc::json_find(messages[m], "type")->string_value;
        if (type == "finish") break;
        REQUIRE(type == "step");
        auto input = spc::nuplan_step_from_json(messages[m]);
        REQUIRE(input.has_value());
        auto command = (*planner)->step(*input);
        if (!command) test::note(std::format("step {}: {}", step_index, command.error()));
        REQUIRE(command.has_value());
        REQUIRE(step_index < expected.steps.size());
        // step i tick t accel a steering_rate r raw_action x y window start current lights crc obs crc
        const auto &line = expected.steps[step_index];
        const double accel = hex_double(line[5]), steering_rate = hex_double(line[7]);
        result.max_accel_diff = std::max(result.max_accel_diff, std::abs(command->accel_mps2 - accel));
        result.max_steering_rate_diff =
            std::max(result.max_steering_rate_diff, std::abs(command->steering_rate_radps - steering_rate));
        result.exact_steps += command->accel_mps2 == accel && command->steering_rate_radps == steering_rate;
        ++step_index;
    }
    result.steps = static_cast<int>(step_index);
    CHECK_EQ(step_index, expected.steps.size());
    (*planner)->finish();
    return result;
}

}  // namespace

// With the recorded policy outputs every line of <token>.expected.txt is the golden's text. Golden update mode
// (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): each scenario's expected.txt is written first from such a run
// (the messages, the city bin, scenarios.txt and the recorded policy outputs of expected.safetensors are inputs).
TEST_CASE(the_planner_reproduces_the_reference_planner_on_real_scenarios) {
    const GoldenIndex index = load_index();
    for (const GoldenScenario &scenario : index.scenarios) {
        test::note(std::format("{} ({})", scenario.token, scenario.type));
        const std::string golden_path = kGolden + "/" + scenario.token + ".expected.txt";
        if (test::updating_goldens()) {
            std::string text;
            for (const std::string &line : exact_run_lines(index, scenario, kOutput + "/" + scenario.token + "_update")) {
                text += line + "\n";
            }
            test::write_golden_file(golden_path, text);
        }
        const std::vector<std::string> lines = exact_run_lines(index, scenario, kOutput + "/" + scenario.token + "_exact");
        const std::vector<std::string> wanted = lines_of(read_file(golden_path));
        CHECK_EQ(lines.size(), wanted.size());
        int differing = 0;
        for (size_t k = 0; k < std::min(lines.size(), wanted.size()); ++k) {
            if (lines[k] == wanted[k]) continue;
            if (++differing <= 5) test::note(std::format("line {}\n  want {}\n  got  {}", k + 1, wanted[k], lines[k]));
        }
        CHECK_EQ(differing, 0);
        int steps = 0;
        for (const std::string &line : lines) steps += line.starts_with("step ");
        CHECK_EQ(steps, scenario.steps);
    }
}

// The shadow env is built without the simulator's neighbour cache (cosim_env.cpp: filling it for every cell of a city
// map is seconds of start-up per scenario). The goldens were recorded with the cache, so the test above holds the
// rows written without it against the reference's; here the planner's env_overrides bring the cache back
// (`use_neighbor_cache: true`, the reference's setting) and every line is the same again.
TEST_CASE(the_shadow_env_writes_the_same_rows_without_the_neighbour_cache) {
    const GoldenIndex index = load_index();
    for (const GoldenScenario &scenario : index.scenarios) {
        test::note(std::format("{} ({})", scenario.token, scenario.type));
        bool cache_built = true;
        const std::vector<std::string> without =
            exact_run_lines(index, scenario, kOutput + "/" + scenario.token + "_no_cache", {}, &cache_built);
        CHECK(!cache_built);
        const std::vector<std::string> with = exact_run_lines(
            index, scenario, kOutput + "/" + scenario.token + "_cache", {{"use_neighbor_cache", "true"}}, &cache_built);
        CHECK(cache_built);
        CHECK_EQ(with.size(), without.size());
        CHECK(with == without);
    }
}

// env.obs_measured_motion (ours, sim/README.md "The car's options"): beside its own commands the policy is shown nuPlan's
// yaw rate and the acceleration behind nuPlan's lag. The recorded policy outputs drive the scenario as before.
TEST_CASE(a_run_with_measured_motion_is_shown_what_nuplans_car_does) {
    const GoldenIndex index = load_index();
    const GoldenScenario &scenario = index.scenarios.front();
    const std::string folder = std::format("{}/{}_measured", kOutput, scenario.token);
    fs::remove_all(folder);
    const Expected inputs = load_expected(scenario.token);
    const std::vector<spc::JsonValue> messages = scenario_messages(scenario.token, folder, index);
    auto settings = spc::nuplan_settings_from_json(member(messages[0], "settings"));
    REQUIRE(settings.has_value());
    settings->obs_html_dir.clear();
    settings->env_overrides.emplace_back("obs_measured_motion", "true");
    settings->env_overrides.emplace_back("rear_axle_random_max_ratio", "0.34");
    auto scenario_setup = spc::nuplan_scenario_from_json(member(messages[0], "scenario"));
    REQUIRE(scenario_setup.has_value());
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->tensors = &inputs.tensors;
    recorded->step_lines = &inputs.steps;
    auto rows = std::make_shared<std::vector<std::vector<float>>>();
    auto planner = spc::NuplanPlanner::create(kModel, *settings, [recorded, rows](std::span<const float> row, bool details) {
        rows->emplace_back(row.begin(), row.end());
        return (*recorded)(row, details);
    });
    REQUIRE(planner.has_value());
    REQUIRE((*planner)->setup(*scenario_setup).has_value());
    auto init = spc::nuplan_init_from_json(messages[1]);
    REQUIRE(init.has_value());
    REQUIRE((*planner)->init(*init).has_value());
    const SimEnvConfig &env = (*planner)->env_config();
    const auto ego_columns = static_cast<size_t>(spc::observation_layout(env).ego_feature_count);
    REQUIRE(ego_columns == 14);
    double largest_gap = 0.0;
    size_t step_index = 0;
    for (size_t m = 2; m < messages.size(); ++m) {
        if (spc::json_find(messages[m], "type")->string_value == "finish") break;
        auto input = spc::nuplan_step_from_json(messages[m]);
        REQUIRE(input.has_value());
        auto command = (*planner)->step(*input);
        if (!command) test::note(std::format("step {}: {}", step_index, command.error()));
        REQUIRE(command.has_value());
        const std::vector<float> &seen = rows->at(step_index++);
        const spc::NuplanEgoState &ego = input->ego;
        CHECK_NEAR(seen[0] * env.obs_norm_speed_mps, ego.rear_axle_speed_mps, 1e-4);
        CHECK_NEAR(seen[ego_columns - 3], ego.yaw_rate_radps, 1e-6);
        CHECK_NEAR(seen[ego_columns - 2] * 5.0, ego.rear_axle_accel_mps2, 1e-5);
        CHECK_NEAR(seen[ego_columns - 1] * 4.0, ego.rear_axle_speed_mps * ego.yaw_rate_radps, 1e-4);
        largest_gap = std::max(largest_gap, std::fabs(seen[4] * 5.0 - ego.rear_axle_accel_mps2));
    }
    CHECK_EQ(step_index, static_cast<size_t>(scenario.steps));
    test::note(std::format("largest difference between commanded and measured acceleration {:.3f} m/s^2", largest_gap));
    (*planner)->finish();
}

// The told lateral limit holds on the road (ours, sim/README.md "The car's options"): nuPlan's car is kinematic, so a run
// trained with understeering cars may command the limit itself and no more. The planner drives the devkit's
// KinematicBicycleModel, written again from its source, in closed loop with a policy that steers ever more to the left.
TEST_CASE(nuplans_car_corners_at_the_told_limit_at_most) {
    const GoldenIndex index = load_index();
    const GoldenScenario &scenario = index.scenarios.front();
    const std::string folder = std::format("{}/{}_limit", kOutput, scenario.token);
    fs::remove_all(folder);
    const std::vector<spc::JsonValue> messages = scenario_messages(scenario.token, folder, index);
    auto settings = spc::nuplan_settings_from_json(member(messages[0], "settings"));
    REQUIRE(settings.has_value());
    settings->obs_html_dir.clear();
    for (const auto &[key, value] :
         {std::pair{"brake_limit_random_max_mps2", "11.0"}, std::pair{"lateral_limit_random_max_mps2", "8.0"},
          std::pair{"grip_circle", "true"}, std::pair{"rear_axle_random_max_ratio", "0.34"},
          std::pair{"understeer_random_max_s2pm2", "0.002"}, std::pair{"obs_measured_motion", "true"}}) {
        settings->env_overrides.emplace_back(key, value);
    }
    auto scenario_setup = spc::nuplan_scenario_from_json(member(messages[0], "scenario"));
    auto init = spc::nuplan_init_from_json(messages[1]);
    auto input = spc::nuplan_step_from_json(messages[2]);
    REQUIRE(scenario_setup.has_value() && init.has_value() && input.has_value());
    input->objects.clear();
    const double dt = scenario_setup->database_interval, wheel_base_m = scenario_setup->wheel_base_m;
    for (const double speed_mps : {8.0, 14.0, 19.0}) {
        auto planner = spc::NuplanPlanner::create(kModel, *settings, [](std::span<const float>, bool) {
            return spc::CosimPolicyStep{.action = {0.0f, 1.0f}, .action_index = 0, .probs = {}, .pools = {}};
        });
        REQUIRE(planner.has_value());
        REQUIRE((*planner)->setup(*scenario_setup).has_value());
        REQUIRE((*planner)->init(*init).has_value());
        spc::NuplanStepInput now = *input;
        spc::NuplanEgoState &ego = now.ego;
        ego.rear_axle_speed_mps = speed_mps;
        ego.rear_axle_accel_mps2 = ego.yaw_rate_radps = ego.tire_steering_rad = 0.0;
        double largest_mps2 = 0.0, last_mps2 = 0.0;
        for (int step = 0; step < 80; ++step) {
            auto command = (*planner)->step(now);
            if (!command) test::note(command.error());
            REQUIRE(command.has_value());
            const double steering = ego.tire_steering_rad, speed = ego.rear_axle_speed_mps;
            ego.x += speed * std::cos(ego.heading) * dt;
            ego.y += speed * std::sin(ego.heading) * dt;
            ego.heading += speed * std::tan(steering) / wheel_base_m * dt;
            ego.rear_axle_accel_mps2 += dt / (dt + 0.2) * (command->accel_mps2 - ego.rear_axle_accel_mps2);
            ego.rear_axle_speed_mps += ego.rear_axle_accel_mps2 * dt;
            ego.tire_steering_rad += dt / (dt + 0.05) * command->steering_rate_radps * dt;
            ego.yaw_rate_radps = ego.rear_axle_speed_mps * std::tan(ego.tire_steering_rad) / wheel_base_m;
            ego.time_us += std::llround(dt * 1e6);
            now.iteration += 1;
            last_mps2 = ego.rear_axle_speed_mps * ego.yaw_rate_radps;
            largest_mps2 = std::max(largest_mps2, last_mps2);
        }
        test::note(std::format("at {:.1f} m/s nuPlan's car corners at {:.3f} m/s^2, at most {:.3f}", ego.rear_axle_speed_mps,
                               last_mps2, largest_mps2));
        // the jerk model's wheelbase for this car, 0.6 x 5.176 m, is half a percent longer than nuPlan's 3.089 m
        CHECK(last_mps2 > 3.95);
        CHECK(largest_mps2 < 4.05);
        (*planner)->finish();
    }
}

TEST_CASE(the_network_drives_the_scenarios_like_the_reference) {
    const GoldenIndex index = load_index();
    for (const GoldenScenario &scenario : index.scenarios) {
        const RunResult result = run_scenario_with_the_network(index, scenario);
        test::note(std::format("{}: {} steps, {} bit-equal; largest difference accel {:.3g} m/s^2, steering rate {:.3g} "
                               "rad/s",
                               scenario.token, result.steps, result.exact_steps, result.max_accel_diff,
                               result.max_steering_rate_diff));
        CHECK_EQ(result.steps, scenario.steps);
        CHECK(result.max_accel_diff < 1e-4);
        CHECK(result.max_steering_rate_diff < 1e-4);
    }
}

TEST_CASE(the_server_answers_a_scenario_over_its_socket) {
    const GoldenIndex index = load_index();
    const GoldenScenario &scenario = index.scenarios.front();
    const std::string folder = std::format("{}/{}_socket", kOutput, scenario.token);
    fs::remove_all(folder);
    const Expected expected = load_expected(scenario.token);
    const std::vector<spc::JsonValue> messages = scenario_messages(scenario.token, folder, index);
    int sockets[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    auto recorded = std::make_shared<RecordedPolicy>();
    recorded->tensors = &expected.tensors;
    recorded->step_lines = &expected.steps;
    std::expected<void, std::string> served;
    std::thread server([&] {
        served = spc::nuplan_serve(sockets[1], kModel,
                                   [recorded](std::span<const float> row, bool details) { return (*recorded)(row, details); });
        ::close(sockets[1]);
    });
    auto receive = [&]() {
        auto text = spc::lb1_receive(sockets[0]);
        REQUIRE(text.has_value() && text->has_value());
        auto parsed = spc::json_parse(**text);
        REQUIRE(parsed.has_value());
        return *parsed;
    };
    CHECK_EQ(member(receive(), "type").string_value, std::string("config"));
    size_t step_index = 0;
    for (const spc::JsonValue &message : messages) {
        REQUIRE(spc::lb1_send(sockets[0], spc::json_write(message)).has_value());
        const spc::JsonValue reply = receive();
        const std::string type = member(message, "type").string_value;
        const std::string reply_type = member(reply, "type").string_value;
        if (type == "setup") {
            CHECK_EQ(reply_type, std::string("setup_done"));
            CHECK(!member(reply, "registration_needed").boolean_value);
        } else if (type == "init") {
            CHECK_EQ(reply_type, std::string("ready"));
        } else if (type == "step") {
            REQUIRE(reply_type == "command");
            const auto &line = expected.steps[step_index++];
            CHECK_EQ(member(reply, "accel").number_value, hex_double(line[5]));
            CHECK_EQ(member(reply, "steering_rate").number_value, hex_double(line[7]));
        } else {
            CHECK_EQ(reply_type, std::string("done"));
        }
    }
    server.join();
    ::close(sockets[0]);
    CHECK(served.has_value());
    CHECK_EQ(step_index, expected.steps.size());
    CHECK_EQ(recorded->row_mismatches, 0);
}

TEST_CASE(the_server_answers_an_error_and_ends) {
    int sockets[2];
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    std::expected<void, std::string> served;
    std::thread server([&] {
        served = spc::nuplan_serve(sockets[1], kModel);
        ::close(sockets[1]);
    });
    auto config = spc::lb1_receive(sockets[0]);
    REQUIRE(config.has_value() && config->has_value());
    REQUIRE(spc::lb1_send(sockets[0], R"({"type": "step", "iteration": 0})").has_value());
    auto reply = spc::lb1_receive(sockets[0]);
    REQUIRE(reply.has_value() && reply->has_value());
    auto parsed = spc::json_parse(**reply);
    REQUIRE(parsed.has_value());
    CHECK_EQ(member(*parsed, "type").string_value, std::string("error"));
    CHECK_EQ(member(*parsed, "message").string_value, std::string("'step' before the setup"));
    server.join();
    ::close(sockets[0]);
    CHECK(!served.has_value());
}

TEST_CASE(the_settings_are_checked_with_the_reference_planners_messages) {
    auto parse = [](const std::string &text) {
        auto json = spc::json_parse(text);
        REQUIRE(json.has_value());
        return spc::nuplan_settings_from_json(*json);
    };
    const std::string valid = R"({"city_bin_dir": "/bins", "bin_cache_dir": "/cache", "num_agents": 64,
        "sliding_goal_window": true, "startup_jerk_cap_seconds": 1.5, "startup_accel_jerk_cap_mps3": 2.0,
        "startup_brake_jerk_cap_mps3": 2.0, "vru_size_pad_m": 0.8, "bicycle_min_speed_mps": 0.0,
        "bicycle_center_accel_cap": true, "bicycle_center_accel_cap_margin": 0.95,
        "env_overrides": {"obs_slots_partners_n": 40, "stop_signs_enabled": false, "obs_lane_width_clip_min_m": 2.85},
        "obs_html_dir": "", "obs_html_max_steps": 800, "obs_html_render": false})";
    auto settings = parse(valid);
    REQUIRE(settings.has_value());
    CHECK_EQ(settings->env_overrides.size(), size_t{3});
    CHECK_EQ(settings->env_overrides[0].second, std::string("40"));
    CHECK_EQ(settings->env_overrides[1].second, std::string("false"));
    CHECK_EQ(settings->env_overrides[2].second, std::string("2.85"));
    auto replaced = [&](const std::string &from, const std::string &to) {
        std::string text = valid;
        text.replace(text.find(from), from.size(), to);
        return parse(text);
    };
    auto floor = replaced(R"("bicycle_min_speed_mps": 0.0)", R"("bicycle_min_speed_mps": 0.5)");
    REQUIRE(!floor);
    CHECK_EQ(floor.error(), std::string("bicycle_min_speed_mps must be within [-2.0, 0], got 0.5"));
    auto margin = replaced(R"("bicycle_center_accel_cap_margin": 0.95)", R"("bicycle_center_accel_cap_margin": 1.5)");
    REQUIRE(!margin);
    CHECK_EQ(margin.error(), std::string("bicycle_center_accel_cap_margin must be in (0, 1], got 1.5"));
    auto caps = replaced(R"("startup_brake_jerk_cap_mps3": 2.0)", R"("startup_brake_jerk_cap_mps3": -1.0)");
    REQUIRE(!caps);
    CHECK_EQ(caps.error(), std::string("startup_jerk_cap_seconds and the startup jerk caps must be >= 0"));
    auto pad = replaced(R"("vru_size_pad_m": 0.8)", R"("vru_size_pad_m": -0.1)");
    REQUIRE(!pad);
    CHECK_EQ(pad.error(), std::string("vru_size_pad_m must be >= 0"));
    CHECK(!replaced(R"("num_agents": 64)", R"("num_agents": "64")"));
    CHECK(!replaced(R"("city_bin_dir": "/bins")", R"("city_bin_dir": "")"));
    // the start-up caps: the env maps action < 0 onto [JERK_LONG[0], 0] = [-15, 0] m/s^3 and > 0 onto [0, 4]
    const auto [lo, hi] = spc::nuplan_startup_jerk_action_bounds(2.0, 2.0);
    CHECK_EQ(lo, -2.0 / 15.0);
    CHECK_EQ(hi, 0.5);
    const auto [open_lo, open_hi] = spc::nuplan_startup_jerk_action_bounds(0.0, 0.0);
    CHECK_EQ(open_lo, -1.0);
    CHECK_EQ(open_hi, 1.0);
}
