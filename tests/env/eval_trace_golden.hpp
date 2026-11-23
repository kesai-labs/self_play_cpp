// The eval trace goldens of tests/golden/eval/ (tools/export_eval_goldens.py trace): the reference's eval loop
// (rl.py _run_eval_rollout) with scripted actions. Shared by the env-level parity test (test_eval_trace_parity) and
// the eval module's report test (tests/eval/).
#pragma once

#include "env/eval_worker.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/env/sim_env_config_text.hpp"
#include "tests/env/trace_golden.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace golden {

// SPC_REPO_ROOT/tests/golden/eval/<name>
inline std::string eval_golden_path(std::string_view name) {
    return std::string(SPC_REPO_ROOT) + "/tests/golden/eval/" + std::string(name);
}

// A recorded path under the exporting checkout's eval/ folder, "${EVAL_ROOT}/...", as a path under this checkout's
// (export_eval_goldens.py portable); any other text as it is.
inline std::string eval_portable_text(std::string_view text) {
    constexpr std::string_view placeholder = "${EVAL_ROOT}";
    if (!text.starts_with(placeholder)) return std::string(text);
    return std::string(SPC_REPO_ROOT) + "/eval" + std::string(text.substr(placeholder.size()));
}

struct EvalTraceStep {
    int step = 0;
    uint32_t observations = 0, rewards = 0, terminals = 0, truncations = 0;
};

// One episode summary as the reference's dict holds it: (key, type, value text) in insertion order.
struct EvalTraceField {
    std::string key, type, value;
};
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

inline EvalTraceCase load_eval_trace_case(const std::string &name) {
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
    SPC_CHECK(trace.worker_count > 0 && static_cast<int>(trace.windows.size()) == trace.worker_count
                  && !trace.steps.empty() && static_cast<int>(trace.episodes.size()) == trace.num_scenarios,
              "incomplete eval trace case {}", name);
    return trace;
}

// The reference's eval resolves the benchmark's map_dir against eval/ (its working directory).
inline void use_eval_resources() {
    setenv("SPC_RESOURCE_ROOT", (std::string(SPC_REPO_ROOT) + "/eval").c_str(), 1);
}

// The scripted actions of step `step` for all rows of all workers (export_eval_goldens.py: trace_actions(case_seed,
// step, 0, agents_per_batch)).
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
