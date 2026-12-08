#include "eval/eval_config.hpp"

#include "env/env_config.hpp"
#include "env/seed_chain.hpp"

#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>

namespace spc {

namespace {

// ---- the benchmark file

struct BenchmarkLine {
    int number = 0;
    int indent = 0;
    std::string_view body;  // without indentation, comment and trailing blanks; never empty
};

// A trailing comment: '#' at the start or after a blank, outside quotes (the rule of config/yaml_subset.cpp).
std::string_view strip_comment(std::string_view body) {
    char open_quote = 0;
    for (size_t index = 0; index < body.size(); ++index) {
        const char character = body[index];
        if (open_quote != 0) {
            if (character == '\\' && open_quote == '"') {
                ++index;
            } else if (character == open_quote) {
                open_quote = 0;
            }
        } else if (character == '"' || character == '\'') {
            open_quote = character;
        } else if (character == '#' && (index == 0 || body[index - 1] == ' ')) {
            return body.substr(0, index);
        }
    }
    return body;
}

std::vector<BenchmarkLine> split_lines(std::string_view text) {
    std::vector<BenchmarkLine> lines;
    int number = 0;
    while (!text.empty()) {
        const size_t end = text.find('\n');
        std::string_view line = text.substr(0, end);
        text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
        ++number;
        int indent = 0;
        while (static_cast<size_t>(indent) < line.size() && line[static_cast<size_t>(indent)] == ' ') ++indent;
        std::string_view body = strip_comment(line.substr(static_cast<size_t>(indent)));
        while (!body.empty() && (body.back() == ' ' || body.back() == '\r' || body.back() == '\t')) body.remove_suffix(1);
        if (!body.empty()) lines.push_back({number, indent, body});
    }
    return lines;
}

// "key: value" or "key:" (an opened mapping): the key and the value text (empty for a mapping).
std::expected<std::pair<std::string, std::string>, std::string> split_key_value(const BenchmarkLine &line,
                                                                                std::string_view body) {
    const size_t colon = body.find(':');
    if (colon == std::string_view::npos || colon == 0 || (colon + 1 < body.size() && body[colon + 1] != ' ')) {
        return std::unexpected(std::format("line {}: expected 'key: value', got '{}'", line.number, body));
    }
    std::string_view value = body.substr(colon + 1);
    while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
    if (value.starts_with('[') || value.starts_with('{') || value.starts_with('|') || value.starts_with('>')) {
        return std::unexpected(std::format("line {}: flow collections and block scalars are not supported", line.number));
    }
    return std::pair{std::string(body.substr(0, colon)), std::string(value)};
}

std::expected<int64_t, std::string> parse_integer_value(const BenchmarkLine &line, const std::string &key,
                                                        const std::string &text) {
    int64_t value = 0;
    if (!cfg::parse_scalar(value, text)) {
        return std::unexpected(std::format("line {}: {} must be an integer, got '{}'", line.number, key, text));
    }
    return value;
}

// ---- applying settings

std::string text_of(double value) { return cfg::format_scalar(value); }
std::string text_of(int value) { return cfg::format_scalar(value); }
std::string text_of(bool value) { return cfg::format_scalar(value); }
std::string text_of(const std::string &value) { return value; }

// One "env.<key>" setting on holder.env from text; the two Drive constructor keys that are not env settings are
// handled here (eval_mode: always on; max_scenarios_per_batch: kept on the side).
std::expected<void, std::string> apply_env_setting(TrainerConfig &holder, std::optional<int> &max_scenarios_per_batch,
                                                   std::string_view key, std::string_view value_text,
                                                   std::string_view source) {
    if (key == "eval_mode") {
        bool eval_mode = false;
        if (!cfg::parse_scalar(eval_mode, value_text) || !eval_mode) {
            return std::unexpected(std::format("{}: env.eval_mode must be true for an evaluation", source));
        }
        return {};
    }
    if (key == "max_scenarios_per_batch") {
        std::optional<int> value;
        if (!cfg::parse_scalar(value, value_text) || (value && *value < 1)) {
            return std::unexpected(std::format("{}: env.max_scenarios_per_batch must be null or positive", source));
        }
        max_scenarios_per_batch = value;
        return {};
    }
    const std::string path = "env." + std::string(key);
    cfg::SetResult result = cfg::set_by_path(holder, path, value_text);
    if (result.status == cfg::SetStatus::unknown_key) {
        return std::unexpected(std::format("{}: {} is not an env setting", source, path));
    }
    if (result.status == cfg::SetStatus::bad_value) {
        return std::unexpected(std::format("{}: {}={}: {}", source, path, value_text, result.message));
    }
    return {};
}

std::string_view override_path(std::string_view assignment) {
    return assignment.substr(0, assignment.find('='));
}

std::string_view override_value(std::string_view assignment) {
    const size_t equals = assignment.find('=');
    return equals == std::string_view::npos ? std::string_view{} : assignment.substr(equals + 1);
}

}  // namespace

std::expected<BenchmarkFile, std::string> parse_benchmark_file(std::string_view text, std::string_view source_name) {
    BenchmarkFile file;
    enum class Section { none, env, benchmarks } section = Section::none;
    bool in_benchmark_env = false;
    auto fail = [&](std::string message) {
        return std::unexpected(std::format("{}: {}", source_name, message));
    };
    for (const BenchmarkLine &line : split_lines(text)) {
        if (line.indent == 0) {
            auto key_value = split_key_value(line, line.body);
            if (!key_value) return fail(key_value.error());
            if (!key_value->second.empty()) return fail(std::format("line {}: unexpected top-level value", line.number));
            if (key_value->first == "env") {
                section = Section::env;
            } else if (key_value->first == "benchmarks") {
                section = Section::benchmarks;
            } else {
                return fail(std::format("line {}: unknown top-level key '{}'", line.number, key_value->first));
            }
            continue;
        }
        if (section == Section::env) {
            if (line.indent != 2) return fail(std::format("line {}: expected two spaces of indentation", line.number));
            auto key_value = split_key_value(line, line.body);
            if (!key_value || key_value->second.empty()) {
                return fail(key_value ? std::format("line {}: nested mappings are not supported here", line.number)
                                      : key_value.error());
            }
            file.env.push_back({key_value->first, key_value->second, line.number});
            continue;
        }
        if (section != Section::benchmarks) return fail(std::format("line {}: outside any section", line.number));
        std::string_view body = line.body;
        if (line.indent == 2) {
            if (!body.starts_with("- ")) return fail(std::format("line {}: expected '- name: ...'", line.number));
            file.benchmarks.push_back({});
            in_benchmark_env = false;
            body.remove_prefix(2);
        } else if (file.benchmarks.empty()) {
            return fail(std::format("line {}: a benchmark key before the first '- '", line.number));
        } else if (line.indent == 6) {
            if (!in_benchmark_env) return fail(std::format("line {}: unexpected indentation", line.number));
            auto key_value = split_key_value(line, body);
            if (!key_value || key_value->second.empty()) {
                return fail(key_value ? std::format("line {}: nested mappings are not supported here", line.number)
                                      : key_value.error());
            }
            file.benchmarks.back().env.push_back({key_value->first, key_value->second, line.number});
            continue;
        } else if (line.indent != 4) {
            return fail(std::format("line {}: unexpected indentation", line.number));
        }
        BenchmarkDefinition &benchmark = file.benchmarks.back();
        auto key_value = split_key_value(line, body);
        if (!key_value) return fail(key_value.error());
        const auto &[key, value] = *key_value;
        in_benchmark_env = false;
        if (key == "env" && value.empty()) {
            in_benchmark_env = true;
        } else if (key == "name") {
            benchmark.name = cfg::unquote(value);
        } else if (key == "seed" || key == "num_scenarios") {
            auto parsed = parse_integer_value(line, key, value);
            if (!parsed) return fail(parsed.error());
            (key == "seed" ? benchmark.seed : benchmark.num_scenarios) = *parsed;
        } else {
            return fail(std::format("line {}: unknown benchmark key '{}'", line.number, key));
        }
    }
    for (const BenchmarkDefinition &benchmark : file.benchmarks) {
        if (benchmark.name.empty() || benchmark.num_scenarios < 1) {
            return fail("every benchmark needs a name and a positive num_scenarios");
        }
    }
    return file;
}

std::expected<BenchmarkFile, std::string> load_benchmark_file(const std::string &path) {
    std::ifstream stream(path);
    if (!stream) return std::unexpected(std::format("cannot read the benchmark file {}", path));
    std::ostringstream text;
    text << stream.rdbuf();
    return parse_benchmark_file(text.str(), path);
}

std::expected<EvalArguments, std::string> eval_parse_arguments(std::span<const std::string> overrides) {
    EvalArguments arguments;
    for (const std::string &assignment : overrides) {
        if (assignment.find('=') == std::string::npos) {
            return std::unexpected(std::format("'{}' must be written as key=value", assignment));
        }
        const std::string_view path = override_path(assignment);
        if (path.starts_with("eval.")) {
            cfg::SetResult result = cfg::set_by_path(arguments.eval, path.substr(5), override_value(assignment));
            if (result.status == cfg::SetStatus::unknown_key) {
                return std::unexpected(std::format("unknown setting '{}'", path));
            }
            if (result.status == cfg::SetStatus::bad_value) {
                return std::unexpected(std::format("{}: {}", assignment, result.message));
            }
        } else if (ConfigResult result = config_apply_override(arguments.trainer, assignment); !result) {
            return std::unexpected(result.error());
        }
        arguments.overrides.push_back(assignment);
    }
    std::vector<std::string> violations;
    cfg::collect_constraint_violations(arguments.eval, "eval", violations);
    if (!violations.empty()) return std::unexpected(violations.front());
    return arguments;
}

std::vector<EvalShard> eval_plan_shards(int64_t total_scenarios, int shard_count) {
    std::vector<EvalShard> shards;
    const int64_t per_shard = total_scenarios / shard_count;
    const int64_t remainder = total_scenarios % shard_count;
    int64_t offset = 0;
    for (int shard = 0; shard < shard_count; ++shard) {
        const int64_t count = per_shard + (shard < remainder ? 1 : 0);
        shards.push_back({offset, count});
        offset += count;
    }
    return shards;
}

std::vector<EvalWindow> eval_plan_windows(int64_t num_scenarios, int worker_count, int64_t scenario_offset) {
    std::vector<EvalWindow> windows;
    const int64_t per_worker = num_scenarios / worker_count;
    const int64_t remainder = num_scenarios % worker_count;
    int64_t next = scenario_offset;
    for (int worker = 0; worker < worker_count; ++worker) {
        const int64_t count = per_worker + (worker < remainder ? 1 : 0);
        windows.push_back(eval_window(static_cast<int>(next), static_cast<int>(count)));
        next += count;
    }
    return windows;
}

std::string eval_resolve_run_dir(const std::string &model_path) {
    // os.path.abspath: absolute and normalised (".." resolved by text, links kept)
    const std::filesystem::path checkpoint_dir = std::filesystem::absolute(model_path).lexically_normal().parent_path();
    if (std::filesystem::is_regular_file(checkpoint_dir / "config.yaml")) return checkpoint_dir.string();
    return checkpoint_dir.parent_path().string();
}

std::expected<EvalSetup, std::string> eval_setup(const EvalArguments &arguments, std::string_view benchmark_name,
                                                 const BenchmarkFile &benchmark_file,
                                                 std::optional<int64_t> shard_num_scenarios,
                                                 std::optional<int> shard_scenario_offset) {
    const EvalConfig &eval = arguments.eval;
    if (eval.render_scenarios || eval.failure_replay_csv) {
        return std::unexpected(
            "spc_eval writes the replay pages of the episodes eval.render_filter selects, during the evaluation; "
            "eval.render_scenarios (pages of every scenario) and eval.failure_replay_csv (pages from an earlier "
            "evaluation's CSV) are not ported");
    }
    if (eval.capture_observations_agents != "all" && eval.capture_observations_agents != "infracting") {
        return std::unexpected(std::format("eval.capture_observations_agents must be one of ('all', 'infracting'), "
                                           "got '{}'", eval.capture_observations_agents));
    }
    if (eval.action_selection == EvalActionSelection::sample) {
        return std::unexpected("eval.action_selection: spc_eval implements mean (the reference's default) and mode");
    }
    EvalSetup setup;
    setup.benchmark_name = benchmark_name;
    setup.action_selection = eval.action_selection;
    if (!arguments.trainer.load_model_path) return std::unexpected("load_model_path=<run>/final_model.safetensors is required");
    setup.model_path = *arguments.trainer.load_model_path;
    if (!setup.model_path.ends_with(".safetensors")) {
        return std::unexpected(std::format(
            "load_model_path {}: spc_eval reads the trainer's safetensors model files", setup.model_path));
    }
    if (!std::filesystem::is_regular_file(setup.model_path)) {
        return std::unexpected(std::format("load_model_path {} is not a file", setup.model_path));
    }

    // 1. the run's own settings (config_full.yaml, else config.yaml: config_load_run_settings)
    setup.run_dir = eval_resolve_run_dir(setup.model_path);
    auto run_settings = config_load_run_settings(setup.run_dir);
    if (!run_settings) return std::unexpected(std::format("the run's settings: {}", run_settings.error()));
    setup.run_config = std::move(run_settings->config);
    setup.run_config_path = std::move(run_settings->path);
    TrainerConfig holder = arguments.trainer;  // the env being resolved lives in holder.env
    holder.env = setup.run_config.env;

    // 2. the benchmark file's env, then the benchmark's
    const BenchmarkDefinition *benchmark = nullptr;
    for (const BenchmarkDefinition &candidate : benchmark_file.benchmarks) {
        if (candidate.name == benchmark_name) benchmark = &candidate;
    }
    if (benchmark == nullptr) return std::unexpected(std::format("unknown benchmark '{}'", benchmark_name));
    for (const cfg::YamlEntry &entry : benchmark_file.env) {
        auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, entry.path, entry.value_text,
                                         std::format("benchmark file line {}", entry.line_number));
        if (!applied) return std::unexpected(applied.error());
    }
    for (const cfg::YamlEntry &entry : benchmark->env) {
        const bool map_dir_replaced = entry.path == "map_dir" && eval.map_dir;
        auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, entry.path,
                                         map_dir_replaced ? *eval.map_dir : entry.value_text,
                                         std::format("benchmark {} line {}", benchmark->name, entry.line_number));
        if (!applied) return std::unexpected(applied.error());
    }
    if (eval.map_dir) {  // load_benchmark_config sets it on every selected benchmark
        auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, "map_dir", *eval.map_dir, "eval.map_dir");
        if (!applied) return std::unexpected(applied.error());
    }
    {  // normalize_opengigaflow_benchmarks: the benchmark's map_dir as an absolute path (resolve_map_dir's root)
        const std::string absolute = std::filesystem::absolute(resolve_map_dir(holder.env)).lexically_normal().string();
        auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, "map_dir", cfg::format_scalar(absolute),
                                         "the benchmark's map_dir");
        if (!applied) return std::unexpected(applied.error());
    }

    // 3. the eval.* overrides that are set
    std::vector<std::pair<std::string_view, std::string>> eval_overrides;
    auto add = [&](std::string_view key, const auto &value) {
        if (value) eval_overrides.push_back({key, text_of(*value)});
    };
    add("reward_comfort", eval.reward_comfort);
    add("reward_lane_center", eval.reward_lane_center);
    add("goal_radius", eval.goal_radius);
    add("base_max_speed_mps", eval.base_max_speed_mps);
    add("goal_speed", eval.goal_speed);
    add("min_goal_spacing", eval.min_goal_spacing);
    add("max_goal_spacing", eval.max_goal_spacing);
    add("goal_regen_mode", eval.goal_regen_mode);
    add("goal_source", eval.goal_source);
    add("obs_slots_partners_n", eval.obs_slots_partners_n);
    add("disable_red_light_infractions", eval.disable_red_light_infractions);
    add("disable_stop_sign_infractions", eval.disable_stop_sign_infractions);
    for (const auto &[key, text] : eval_overrides) {
        auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, key, text, std::format("eval.{}", key));
        if (!applied) return std::unexpected(applied.error());
    }
    // a run with parking goals: no goal asks for a stop, every last one counts at any speed (sim/README.md "Parking goals")
    if (holder.env.parking_goal_share.has_value) holder.env.parking_goal_share.value = 0.0;
    if (eval.dt) {  // the same simulated duration: Python's int(round(length * dt / new_dt)), round half to even
        const double steps = std::nearbyint(static_cast<double>(holder.env.scenario_length) * holder.env.dt / *eval.dt);
        holder.env.scenario_length = std::max(1, static_cast<int>(steps));
        holder.env.dt = *eval.dt;
    }

    // 4. the agent rows of a worker
    holder.env.num_agents = eval.num_agents;
    setup.benchmark_num_scenarios = eval.num_scenarios ? *eval.num_scenarios : benchmark->num_scenarios;
    int64_t train_seed = benchmark->seed;
    int64_t vec_seed = benchmark->seed;

    // 5. the command line once more (env settings, the seeds, the scenario count)
    for (const std::string &assignment : arguments.overrides) {
        const std::string_view path = override_path(assignment);
        const std::string_view value = override_value(assignment);
        if (path.starts_with("env.")) {
            auto applied = apply_env_setting(holder, setup.max_scenarios_per_batch, path.substr(4), value,
                                             "the command line");
            if (!applied) return std::unexpected(applied.error());
        } else if (path == "train.seed" || path == "vec.seed") {
            int64_t seed = 0;
            if (!cfg::parse_scalar(seed, value)) return std::unexpected(std::format("{}: not a seed", assignment));
            (path == "train.seed" ? train_seed : vec_seed) = seed;
        } else if (path == "num_scenarios") {
            setup.benchmark_num_scenarios = arguments.trainer.num_scenarios;
        }
    }
    holder.env.num_agents = eval.num_agents;

    // 6. the shard, its seeds, the workers
    setup.num_scenarios = shard_num_scenarios ? *shard_num_scenarios : setup.benchmark_num_scenarios;
    setup.scenario_offset = shard_scenario_offset ? *shard_scenario_offset : eval.scenario_offset;
    if (setup.num_scenarios < 1) return std::unexpected("an evaluation needs at least one scenario");
    if (setup.scenario_offset != 0) {
        train_seed = (train_seed + setup.scenario_offset) % static_cast<int64_t>(kMaxCSeed + 1);
        vec_seed = (vec_seed + setup.scenario_offset) % static_cast<int64_t>(kMaxCSeed + 1);
    }
    if (train_seed < 0 || vec_seed < 0) return std::unexpected("the seeds must not be negative");
    setup.train_seed = static_cast<uint64_t>(train_seed);
    setup.vec_seed = static_cast<uint64_t>(vec_seed);
    holder.env.resample_frequency = holder.env.scenario_length;
    setup.env = holder.env;
    setup.worker_count = static_cast<int>(std::min<int64_t>(arguments.trainer.vec.num_envs, setup.num_scenarios));
    const cfg::AutoOr<int> &batch_size = arguments.trainer.vec.batch_size;
    setup.workers_per_batch = batch_size.is_auto ? setup.worker_count : std::min(batch_size.value, setup.worker_count);
    if (setup.workers_per_batch < 1 || setup.worker_count % setup.workers_per_batch != 0) {
        return std::unexpected(std::format("vec.batch_size {} must divide the {} workers of this evaluation",
                                           setup.workers_per_batch, setup.worker_count));
    }
    setup.windows = eval_plan_windows(setup.num_scenarios, setup.worker_count, setup.scenario_offset);
    if (std::string error = env_config_error(setup.env); !error.empty()) return std::unexpected(error);
    if (setup.env.simulation_mode != SIM_SIMULATION_MODE_GIGAFLOW || setup.env.eval_training_render) {
        return std::unexpected(std::format("benchmark {}: spc_eval runs the self-play benchmarks only (gigaflow "
                                           "simulation without eval_training_render)", benchmark_name));
    }
    if (eval.render_filter) {
        auto columns = eval_render_filter_columns(*eval.render_filter,
                                                  sim_log_key_count(setup.env.compute_eval_metrics ? 1 : 0));
        if (!columns) return std::unexpected(columns.error());
        setup.replay.render_filter_columns = std::move(*columns);
    }
    setup.replay.max_rendered_failures = eval.max_rendered_failures;
    setup.replay.capture_observations = eval.capture_observations;
    setup.replay.infracting_observations = eval.capture_observations_agents == "infracting";
    setup.replay.wave_size = eval.observation_replay_wave_size;
    setup.replay.writer_count = eval.observation_replay_writer_count;
    return setup;
}

std::vector<EvalReportRow> eval_select_failures(const EvalReplaySettings &settings, std::span<const EvalReportRow> rows) {
    if (settings.render_filter_columns.empty()) return {};
    std::vector<EvalReportRow> selected = eval_select_render_rows(rows, settings.render_filter_columns);
    if (settings.max_rendered_failures && selected.size() > static_cast<size_t>(*settings.max_rendered_failures)) {
        selected.resize(static_cast<size_t>(*settings.max_rendered_failures));  // DataFrame.head
    }
    return selected;
}

std::string eval_setup_to_yaml(const EvalSetup &setup) {
    std::string out;
    auto line = [&](std::string_view key, const std::string &value) { out += std::format("{}: {}\n", key, value); };
    line("benchmark", cfg::format_scalar(setup.benchmark_name));
    line("model", cfg::format_scalar(setup.model_path));
    line("run_config", cfg::format_scalar(setup.run_config_path));
    line("benchmark_num_scenarios", std::to_string(setup.benchmark_num_scenarios));
    line("num_scenarios", std::to_string(setup.num_scenarios));
    line("scenario_offset", std::to_string(setup.scenario_offset));
    line("train_seed", std::to_string(setup.train_seed));
    line("vec_seed", std::to_string(setup.vec_seed));
    line("workers", std::to_string(setup.worker_count));
    line("workers_per_batch", std::to_string(setup.workers_per_batch));
    line("max_scenarios_per_batch", setup.max_scenarios_per_batch ? std::to_string(*setup.max_scenarios_per_batch)
                                                                  : std::string("null"));
    line("action_selection", cfg::enum_to_text(setup.action_selection));
    std::string filter;
    for (const std::string &column : setup.replay.render_filter_columns) filter += (filter.empty() ? "" : ",") + column;
    line("render_filter", filter.empty() ? std::string("null") : cfg::format_scalar(filter));
    line("max_rendered_failures", setup.replay.max_rendered_failures
                                      ? std::to_string(*setup.replay.max_rendered_failures) : std::string("null"));
    line("capture_observations", setup.replay.capture_observations ? "true" : "false");
    line("capture_observations_agents", setup.replay.infracting_observations ? "infracting" : "all");
    line("observation_replay_wave_size", std::to_string(setup.replay.wave_size));
    out += "env:\n";
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(setup.env, "", key_values);
    for (const cfg::KeyValue &key_value : key_values) out += std::format("  {}: {}\n", key_value.path, key_value.value_text);
    out += "policy:\n";
    key_values.clear();
    cfg::collect_key_values(setup.run_config.policy, "", key_values);
    for (const cfg::KeyValue &key_value : key_values) out += std::format("  {}: {}\n", key_value.path, key_value.value_text);
    out += "extensions:\n";
    key_values.clear();
    cfg::collect_key_values(setup.run_config.extensions, "", key_values);
    for (const cfg::KeyValue &key_value : key_values) out += std::format("  {}: {}\n", key_value.path, key_value.value_text);
    return out;
}

}  // namespace spc
