// The eval trace goldens of tests/golden/eval/trace_<case>.txt: the evaluation's loop (the reference's rl.py
// _run_eval_rollout) with scripted actions in place of the policy. Shared by the env-level parity test
// (test_eval_trace_parity), the eval module's tests (tests/eval/) and the replay golden (replay_rerun.txt, whose
// episodes have the same form).
//
// A file holds, in this order:
//   inputs        case, benchmark, overrides (the evaluation's command line), benchmark_env (key=value set in the
//                 loaded benchmark's env), scenario_offset, total_steps (the most steps the loop runs), action_seed
//                 (zlib.crc32 of the case name);
//   the setup     num_scenarios, train_seed, vec_seed, workers, the env lines (every env setting of the workers,
//                 sorted by key) and the window lines (each worker's scenarios): what eval_setup resolves from the
//                 inputs. Written by test_eval_config (tests/eval) in the golden update mode.
//   the outputs   agents_per_batch, the reset's and every step's CRC32 of each stream over all workers' rows, and
//                 every episode summary with every value. Written by test_eval_trace_parity in the golden update mode.
// The files were the Python reference's (tools/export_eval_goldens.py trace, removed 2026-11-25; git history).
#pragma once

#include "env/eval_worker.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/env/sim_env_config_text.hpp"
#include "tests/env/trace_golden.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace golden {

// SPC_REPO_ROOT/tests/golden/eval/<name>
inline std::string eval_golden_path(std::string_view name) {
    return std::string(SPC_REPO_ROOT) + "/tests/golden/eval/" + std::string(name);
}

// A recorded path under the repository's root, "${REPO_ROOT}/..." (the maps: "${REPO_ROOT}/maps/carla/..."), as a
// path under this checkout; any other text as it is.
inline std::string eval_portable_text(std::string_view text) {
    constexpr std::string_view placeholder = "${REPO_ROOT}";
    if (!text.starts_with(placeholder)) return std::string(text);
    return std::string(SPC_REPO_ROOT) + std::string(text.substr(placeholder.size()));
}

// The inverse, for writing a golden: a path under this checkout as "${REPO_ROOT}/...", so that the goldens hold no
// machine's absolute path; any other text as it is.
inline std::string eval_recorded_text(std::string_view text) {
    constexpr std::string_view root = SPC_REPO_ROOT;
    if (text != root && !(text.starts_with(root) && text.substr(root.size()).starts_with("/"))) return std::string(text);
    return "${REPO_ROOT}" + std::string(text.substr(root.size()));
}

struct EvalTraceStep {
    int step = 0;
    uint32_t observations = 0, rewards = 0, terminals = 0, truncations = 0;
};

// One episode summary as the reference's dict holds it: (key, type, value text) in insertion order. Values of type
// str are held as read through eval_portable_text (a map's path: under this checkout).
using EvalTraceField = FieldText;
struct EvalTraceEpisode {
    int step = 0;   // the step whose info list holds it
    int index = 0;  // its position in that list
    std::vector<EvalTraceField> fields;
};

struct EvalTraceCase {
    std::string name;
    std::string benchmark;
    std::vector<std::string> overrides;      // the command-line overrides of the reference's eval
    std::vector<std::string> benchmark_env;  // key=value set in the loaded benchmark's env
    int scenario_offset = 0;
    int num_scenarios = 0;
    uint64_t train_seed = 0, vec_seed = 0, action_seed = 0;
    int worker_count = 0;
    int total_steps = 0;
    int agents_per_batch = 0;
    SimEnvConfig env_config{};                   // the defaults with every golden env line applied
    std::vector<EvalTraceField> env_lines;       // as written, for the config builder's test
    std::optional<int> max_scenarios_per_batch;  // the env kwarg that is no SimEnvConfig field
    std::vector<spc::EvalWindow> windows;
    uint32_t reset_observations = 0;
    std::vector<EvalTraceStep> steps;
    std::vector<EvalTraceEpisode> episodes;
};

// require_outputs false: for the golden update mode, which reads the inputs of a file whose setup lines and outputs
// it is about to write (they may not fit each other then).
inline EvalTraceCase load_eval_trace_case(const std::string &name, bool require_outputs = true) {
    EvalTraceCase trace;
    trace.name = name;
    EvalTraceEpisode *episode = nullptr;
    for (const std::vector<std::string> &tokens : read_token_lines(eval_golden_path("trace_" + name + ".txt"))) {
        const std::string &tag = tokens[0];
        auto single = [&](size_t index) -> const std::string & {
            SPC_CHECK(tokens.size() > index, "short line '{}' in {}", tag, name);
            return tokens[index];
        };
        if (episode != nullptr && tag != "step" && tag != "episode" && tag != "end") {
            // a field of the episode above: "  <key> <type> <value>" (keys may equal header tags: agents_per_batch)
            SPC_CHECK(tokens.size() == 3, "bad episode field '{}' in {}", tag, name);
            episode->fields.push_back({tokens[0], tokens[1], eval_portable_text(tokens[2])});
        } else if (tag == "case") {
            SPC_CHECK(single(1) == name, "golden of case {} names {}", name, tokens[1]);
        } else if (tag == "benchmark") {
            trace.benchmark = single(1);
        } else if (tag == "overrides") {
            trace.overrides.assign(tokens.begin() + 1, tokens.end());
        } else if (tag == "benchmark_env") {
            trace.benchmark_env.assign(tokens.begin() + 1, tokens.end());
        } else if (tag == "scenario_offset") {
            trace.scenario_offset = parse_integer<int>(single(1));
        } else if (tag == "num_scenarios") {
            trace.num_scenarios = parse_integer<int>(single(1));
        } else if (tag == "train_seed") {
            trace.train_seed = parse_integer<uint64_t>(single(1));
        } else if (tag == "vec_seed") {
            trace.vec_seed = parse_integer<uint64_t>(single(1));
        } else if (tag == "action_seed") {
            trace.action_seed = parse_integer<uint64_t>(single(1));
        } else if (tag == "workers") {
            trace.worker_count = parse_integer<int>(single(1));
        } else if (tag == "total_steps") {
            trace.total_steps = parse_integer<int>(single(1));
        } else if (tag == "agents_per_batch") {
            trace.agents_per_batch = parse_integer<int>(single(1));
        } else if (tag == "env") {
            SPC_CHECK(tokens.size() == 4 || (tokens.size() == 3 && single(2) == "str"), "bad env line in {}", name);
            EvalTraceField field{tokens[1], tokens[2], tokens.size() == 4 ? eval_portable_text(tokens[3]) : std::string()};
            trace.env_lines.push_back(field);
            if (field.key == "eval_mode") {
                SPC_CHECK(field.value == "1" || field.value == "true", "golden env eval_mode {}", field.value);
            } else if (field.key == "max_scenarios_per_batch") {
                if (field.type != "null") trace.max_scenarios_per_batch = parse_integer<int>(field.value);
            } else {
                set_env_field(trace.env_config, field.key, field.type, field.value);
            }
        } else if (tag == "window") {
            SPC_CHECK(parse_integer<int>(single(1)) == static_cast<int>(trace.windows.size()), "windows out of order");
            trace.windows.push_back(spc::eval_window(parse_integer<int>(single(2)), parse_integer<int>(single(3))));
        } else if (tag == "reset") {
            trace.reset_observations = parse_integer<uint32_t>(single(2), 16);
        } else if (tag == "step") {
            episode = nullptr;
            SPC_CHECK(tokens.size() == 10, "bad step line in {}", name);
            trace.steps.push_back({.step = parse_integer<int>(tokens[1]),
                                   .observations = parse_integer<uint32_t>(tokens[3], 16),
                                   .rewards = parse_integer<uint32_t>(tokens[5], 16),
                                   .terminals = parse_integer<uint32_t>(tokens[7], 16),
                                   .truncations = parse_integer<uint32_t>(tokens[9], 16)});
        } else if (tag == "episode") {
            trace.episodes.push_back(
                {.step = parse_integer<int>(single(2)), .index = parse_integer<int>(single(4)), .fields = {}});
            episode = &trace.episodes.back();
        } else if (tag == "end") {
            episode = nullptr;
        } else {
            SPC_CHECK(false, "unexpected line '{}' in {}", tag, name);
        }
    }
    SPC_CHECK(!trace.benchmark.empty() && trace.worker_count > 0, "incomplete eval trace case {}", name);
    if (require_outputs) {
        SPC_CHECK(static_cast<int>(trace.windows.size()) == trace.worker_count && !trace.steps.empty()
                      && static_cast<int>(trace.episodes.size()) == trace.num_scenarios,
                  "incomplete eval trace case {}", name);
    }
    return trace;
}

// The comment line of a trace file that the update modes write.
inline std::string eval_trace_provenance_line(std::string_view name) {
    return std::format("# eval trace, case {}: the setup lines (num_scenarios, the seeds, workers, env, window) are "
                       "written by test_eval_config and the outputs (from agents_per_batch on) by "
                       "test_eval_trace_parity, in their golden update modes (tools/regenerate_goldens.sh); the "
                       "other lines are the case's inputs", name);
}

// What eval_setup resolves for a trace case, in the golden's terms: its setup lines.
struct EvalTraceSetup {
    int64_t num_scenarios = 0;
    uint64_t train_seed = 0, vec_seed = 0;
    int worker_count = 0;
    SimEnvConfig env_config{};                   // every worker's env (a map_dir under this checkout as it is)
    std::optional<int> max_scenarios_per_batch;
    std::vector<spc::EvalWindow> windows;
};

// The env lines of a trace: every env setting a worker gets, sorted by key as the reference's exporter wrote its
// kwargs: SimEnvConfig's fields, eval_mode (always on in an evaluation) and max_scenarios_per_batch.
inline std::vector<EvalTraceField> eval_trace_env_fields(const SimEnvConfig &env_config,
                                                         std::optional<int> max_scenarios_per_batch) {
    std::vector<EvalTraceField> fields = env_field_texts(env_config);
    fields.push_back({"eval_mode", "int", "1"});
    if (max_scenarios_per_batch.has_value()) {
        fields.push_back({"max_scenarios_per_batch", "int", std::to_string(*max_scenarios_per_batch)});
    } else {
        fields.push_back({"max_scenarios_per_batch", "null", "null"});
    }
    std::ranges::sort(fields, {}, &EvalTraceField::key);
    return fields;
}

// The text of a trace golden with new setup lines: num_scenarios, train_seed, vec_seed and workers replaced in
// place, the env lines and the window lines replaced as blocks where the first of each stood, the comment by the
// provenance line; every other line (the inputs, the outputs) stays as it is.
inline std::string eval_trace_text_with_setup(std::string_view golden_text, std::string_view name,
                                              const EvalTraceSetup &setup) {
    std::string text = eval_trace_provenance_line(name) + "\n";
    bool env_written = false, windows_written = false, in_outputs = false;
    for (const std::string &line : text_lines(golden_text)) {
        in_outputs = in_outputs || line.starts_with("agents_per_batch ");
        if (line.starts_with("#")) continue;
        if (in_outputs) {
            text += line + "\n";
        } else if (line.starts_with("num_scenarios ")) {
            text += std::format("num_scenarios {}\n", setup.num_scenarios);
        } else if (line.starts_with("train_seed ")) {
            text += std::format("train_seed {}\n", setup.train_seed);
        } else if (line.starts_with("vec_seed ")) {
            text += std::format("vec_seed {}\n", setup.vec_seed);
        } else if (line.starts_with("workers ")) {
            text += std::format("workers {}\n", setup.worker_count);
        } else if (line.starts_with("env ")) {
            if (env_written) continue;
            for (const EvalTraceField &field : eval_trace_env_fields(setup.env_config, setup.max_scenarios_per_batch)) {
                text += std::format("env {} {} {}\n", field.key, field.type,
                                    field.type == "str" ? eval_recorded_text(field.value) : field.value);
            }
            env_written = true;
        } else if (line.starts_with("window ")) {
            if (windows_written) continue;
            for (size_t worker = 0; worker < setup.windows.size(); ++worker) {
                text += std::format("window {} {} {}\n", worker, setup.windows[worker].starting_map,
                                    setup.windows[worker].num_eval_scenarios);
            }
            windows_written = true;
        } else {
            text += line + "\n";
        }
    }
    SPC_CHECK(env_written && windows_written && in_outputs, "the eval trace golden of case {} lacks env, window or "
              "agents_per_batch lines", name);
    return text;
}

// One episode as the golden's fields: the reference's summary dict in its key order (my_log's values, then
// my_episode_to_dict's own keys, env_slot, then what drive.py, the replay capture (has_replay, in a failure re-run)
// and rl.py add). The map's path is the worker's own (under this checkout).
inline std::vector<EvalTraceField> eval_episode_fields(const spc::EvalEpisode &episode,
                                                       const std::vector<std::string> &map_files, int agents_per_batch,
                                                       bool has_replay) {
    std::vector<EvalTraceField> fields;
    for (int key_idx = 0; key_idx < episode.values.count; ++key_idx) {
        fields.push_back({sim_log_key_name(key_idx), "float",
                          python_float_hex(static_cast<double>(episode.values.values[key_idx]))});
    }
    fields.push_back({"active_agent_count", "float", python_float_hex(static_cast<double>(episode.active_agent_count))});
    fields.push_back({"episode_timestep", "float", python_float_hex(static_cast<double>(episode.episode_timestep))});
    fields.push_back({"seed", "int", std::to_string(episode.seed)});
    fields.push_back({"map_name", "str", map_files.at(static_cast<size_t>(episode.map_index))});
    fields.push_back({"scenario_id", "str", episode.scenario_id});
    fields.push_back({"env_slot", "float", python_float_hex(static_cast<double>(episode.env_slot))});
    fields.push_back({"summary_type", "str", "evaluation_episode"});
    if (has_replay) fields.push_back({"has_replay", "int", "1"});
    fields.push_back({"agents_per_batch", "int", std::to_string(agents_per_batch)});
    return fields;
}

// The first difference between an episode's fields and the golden's as text; empty when they are equal: the same
// keys in the same order, every value's text equal (a float's text is its bits, python_float_hex), a map by its file
// name (the recording's folder is not compared).
inline std::string compare_episode_fields(const std::vector<EvalTraceField> &expected,
                                          const std::vector<EvalTraceField> &actual) {
    if (expected.size() != actual.size()) {
        return std::format("{} fields, the golden has {}", actual.size(), expected.size());
    }
    for (size_t field_idx = 0; field_idx < actual.size(); ++field_idx) {
        const EvalTraceField &ours = actual[field_idx];
        const EvalTraceField &theirs = expected[field_idx];
        if (ours.key != theirs.key) return std::format("field {} is {}, not {}", field_idx, ours.key, theirs.key);
        if (ours.type != theirs.type) return std::format("{} is of type {}, not {}", ours.key, ours.type, theirs.type);
        const bool same = ours.key == "map_name" ? std::filesystem::path(ours.value).filename()
                                                       == std::filesystem::path(theirs.value).filename()
                                                 : ours.value == theirs.value;
        if (!same) return std::format("{} = {}, the golden has {}", ours.key, ours.value, theirs.value);
    }
    return {};
}

// The golden's lines of one episode: "episode step <step> index <index>" and one indented line per field.
inline std::string eval_episode_lines(int step, int index, const std::vector<EvalTraceField> &fields) {
    std::string text = std::format("episode step {} index {}\n", step, index);
    for (const EvalTraceField &field : fields) {
        text += std::format("  {} {} {}\n", field.key, field.type,
                            field.type == "str" ? eval_recorded_text(field.value) : field.value);
    }
    return text;
}

// The benchmark's map_dir (maps/carla) resolves against this repository's root, also when the test's environment
// names another resource root.
inline void use_eval_resources() { setenv("SPC_RESOURCE_ROOT", SPC_REPO_ROOT, 1); }

// The scripted actions of step `step` for rows [first_row, first_row + row_count) of all workers' rows
// (trace_action of the case's action_seed, the step and the row).
inline void fill_eval_trace_actions(const EvalTraceCase &trace, int step, int first_row, int row_count,
                                    float *actions) {
    for (int row = 0; row < row_count; ++row) {
        for (int component = 0; component < 2; ++component) {
            actions[2 * row + component] = trace_action(trace.action_seed, static_cast<uint64_t>(step),
                                                        static_cast<uint64_t>(first_row + row), component);
        }
    }
}

}  // namespace golden
