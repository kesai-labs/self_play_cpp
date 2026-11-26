// spc_eval: the self-play evaluation of a trained run, without Python (src/eval/README.md).
//
//   spc_eval <benchmark> load_model_path=<run>/final_model.safetensors [section.key=value]...
//
// The command line of the reference's `python -m opengigaflow.rl eval <benchmark> ...`: the same benchmarks (the
// reference's benchmark file, now src/eval/benchmark.yaml: eval.benchmark_config), the same settings and defaults,
// the same scenarios. The benchmark file and the maps it names (maps/) are relative paths: they resolve against
// runtime.resource_root or $SPC_RESOURCE_ROOT when set, else against this repository's root
// (src/env/env_config.hpp, resolve_resource_path), from any working directory.
//
// Several GPUs: start one process per GPU (`srun --mpi=pmix -n <gpus> spc_eval ...`); rank k evaluates shard k of
// the reference's parallel_eval.py plan (its scenarios and its seed), rank 0 collects the episodes and writes the
// results, in the layout of the reference's tidied evaluation (parallel_eval.py, then tidy_selfplay_eval.py):
//   <run>/<eval.output_dir_name>/<benchmark>[_<eval.output_name>]/<eval.output_subdir or YYYYmmdd-HHMMSS>/
//       evaluation_summary.json, details/episode_metrics.csv, details/resolved_benchmark.yaml
// With eval.render_filter (the reference's job passes all_infractions) each rank then plays the episodes of its shard
// that the filter selects again and writes their replay pages (eval_render_failures), and rank 0 adds
//       details/selected_failures.csv, details/failure_episodes.csv, obs_html/<page>.html, obs_html/index.html
// Settings of this program that the reference does not have: vec.batch_size (auto: all workers step together, as
// in the reference; a divisor of the workers lets the GPU serve one batch while the others simulate),
// runtime.pin_workers (auto: pin the env workers when the rank's CPUs were bound to its GPU's socket, as the
// trainer does; SPC_NUMA_BIND=0 leaves the CPUs alone).
#include "comm/comm.hpp"
#include "eval/eval_config.hpp"
#include "eval/eval_replay.hpp"
#include "eval/eval_report.hpp"
#include "eval/eval_runner.hpp"
#include "io/file_util.hpp"
#include "ppo/numa_binding.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <format>
#include <iterator>
#include <print>
#include <string>
#include <vector>

namespace {

using namespace spc;

// ---- the episodes of a rank as bytes (comm_gather_bytes)

template <class Value>
void append_value(std::vector<uint8_t> &bytes, const Value &value) {
    const auto *begin = reinterpret_cast<const uint8_t *>(&value);
    bytes.insert(bytes.end(), begin, begin + sizeof(Value));
}

void append_text(std::vector<uint8_t> &bytes, const std::string &text) {
    append_value(bytes, static_cast<uint32_t>(text.size()));
    bytes.insert(bytes.end(), text.begin(), text.end());
}

void append_row(std::vector<uint8_t> &bytes, const EvalReportRow &row) {
    append_text(bytes, row.map_name);
    append_text(bytes, row.scenario_id);
    append_value(bytes, row.values.count);
    for (int key_idx = 0; key_idx < row.values.count; ++key_idx) append_value(bytes, row.values.values[key_idx]);
    append_value(bytes, row.active_agent_count);
    append_value(bytes, row.episode_timestep);
    append_value(bytes, row.seed);
    append_value(bytes, row.agents_per_batch);
}

// A shard's result: its episodes, then the re-runs of its failures with their pages.
std::vector<uint8_t> serialize_shard(const std::vector<EvalReportRow> &rows,
                                     const std::vector<EvalReplayEpisode> &rendered) {
    std::vector<uint8_t> bytes;
    append_value(bytes, static_cast<uint64_t>(rows.size()));
    for (const EvalReportRow &row : rows) append_row(bytes, row);
    append_value(bytes, static_cast<uint64_t>(rendered.size()));
    for (const EvalReplayEpisode &episode : rendered) {
        append_row(bytes, episode.row);
        append_text(bytes, episode.page_path);
    }
    return bytes;
}

struct ByteReader {
    const std::vector<uint8_t> &bytes;
    size_t position = 0;

    template <class Value>
    Value value() {
        SPC_CHECK(position + sizeof(Value) <= bytes.size(), "truncated episode data");
        Value result;
        std::memcpy(&result, bytes.data() + position, sizeof(Value));
        position += sizeof(Value);
        return result;
    }
    std::string text() {
        const uint32_t size = value<uint32_t>();
        SPC_CHECK(position + size <= bytes.size(), "truncated episode data");
        std::string result(reinterpret_cast<const char *>(bytes.data() + position), size);
        position += size;
        return result;
    }
};

EvalReportRow read_row(ByteReader &reader) {
    EvalReportRow row;
    row.map_name = reader.text();
    row.scenario_id = reader.text();
    row.values.count = reader.value<int>();
    SPC_CHECK(row.values.count >= 0 && row.values.count <= SIM_LOG_KEY_CAPACITY, "bad episode data");
    for (int key_idx = 0; key_idx < row.values.count; ++key_idx) row.values.values[key_idx] = reader.value<float>();
    row.active_agent_count = reader.value<float>();
    row.episode_timestep = reader.value<float>();
    row.seed = reader.value<uint64_t>();
    row.agents_per_batch = reader.value<int64_t>();
    return row;
}

struct ShardResult {
    std::vector<EvalReportRow> rows;
    std::vector<EvalReplayEpisode> rendered;
};

ShardResult deserialize_shard(const std::vector<uint8_t> &bytes) {
    ByteReader reader{bytes};
    ShardResult shard;
    const uint64_t row_count = reader.value<uint64_t>();
    for (uint64_t row = 0; row < row_count; ++row) shard.rows.push_back(read_row(reader));
    const uint64_t rendered_count = reader.value<uint64_t>();
    for (uint64_t episode = 0; episode < rendered_count; ++episode) {
        EvalReplayEpisode rendered;
        rendered.row = read_row(reader);
        rendered.page_path = reader.text();
        shard.rendered.push_back(std::move(rendered));
    }
    SPC_CHECK(reader.position == bytes.size(), "trailing bytes in a shard's result");
    return shard;
}

// Whether a re-run repeated its benchmark episode: the same numbers, bit for bit.
bool same_episode(const EvalReportRow &benchmark, const EvalReportRow &rerun) {
    if (benchmark.values.count != rerun.values.count) return false;
    for (int key_idx = 0; key_idx < benchmark.values.count; ++key_idx) {
        if (std::bit_cast<uint32_t>(benchmark.values.values[key_idx]) != std::bit_cast<uint32_t>(rerun.values.values[key_idx])) {
            return false;
        }
    }
    return std::bit_cast<uint32_t>(benchmark.active_agent_count) == std::bit_cast<uint32_t>(rerun.active_agent_count)
           && std::bit_cast<uint32_t>(benchmark.episode_timestep) == std::bit_cast<uint32_t>(rerun.episode_timestep);
}

std::string time_stamp() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char text[32];
    std::strftime(text, sizeof text, "%Y%m%d-%H%M%S", &local);  // parallel_eval.py's stamp
    return text;
}

double metric(const std::vector<EvalMetricMean> &means, std::string_view key) {
    for (const EvalMetricMean &mean : means) {
        if (mean.key == key) return mean.value;
    }
    return std::nan("");
}

}  // namespace

int main(int argc, char **argv) {
    Comm comm;
    comm_init(comm, &argc, &argv);
    const bool is_root = comm_is_root(comm);
    if (argc < 2 || std::strchr(argv[1], '=') != nullptr) {
        comm_abort(comm, "usage: spc_eval <benchmark> load_model_path=<run>/final_model.safetensors [section.key=value]...");
    }
    const std::string benchmark_name = argv[1];
    std::vector<std::string> overrides(argv + 2, argv + argc);
    std::expected<EvalArguments, std::string> arguments = eval_parse_arguments(overrides);
    if (!arguments) comm_abort(comm, arguments.error());
    set_resource_root(arguments->trainer.runtime.resource_root);
    const std::string benchmark_path = resolve_resource_path(arguments->eval.benchmark_config);
    std::expected<BenchmarkFile, std::string> benchmark_file = load_benchmark_file(benchmark_path);
    if (!benchmark_file) comm_abort(comm, benchmark_file.error());

    // the whole evaluation, then this rank's shard of it (parallel_eval.py: plan_shards over the processes)
    std::expected<EvalSetup, std::string> whole = eval_setup(*arguments, benchmark_name, *benchmark_file, std::nullopt,
                                                             std::nullopt);
    if (!whole) comm_abort(comm, whole.error());
    std::expected<EvalSetup, std::string> setup = whole;
    if (comm.world_size > 1) {
        if (arguments->eval.scenario_offset != 0) {
            comm_abort(comm, "eval.scenario_offset is set by the ranks of a multi-GPU evaluation; leave it at 0");
        }
        if (whole->num_scenarios < comm.world_size) {
            comm_abort(comm, std::format("{} scenarios cannot fill {} ranks", whole->num_scenarios, comm.world_size));
        }
        const EvalShard shard = eval_plan_shards(whole->num_scenarios, comm.world_size)[static_cast<size_t>(comm.rank)];
        setup = eval_setup(*arguments, benchmark_name, *benchmark_file, shard.num_scenarios,
                           static_cast<int>(shard.scenario_offset));
        if (!setup) comm_abort(comm, setup.error());
    }

    // the results folder: chosen and created by rank 0 before anything runs, so a clash ends the job at once
    const std::string benchmark_folder = arguments->eval.output_name
                                             ? benchmark_name + "_" + *arguments->eval.output_name
                                             : benchmark_name;
    const std::string results_dir = std::format("{}/{}/{}/{}", whole->run_dir, arguments->eval.output_dir_name,
                                                benchmark_folder,
                                                arguments->eval.output_subdir ? *arguments->eval.output_subdir : time_stamp());
    const bool render_failures = !whole->replay.render_filter_columns.empty();
    const std::string pages_dir = results_dir + "/obs_html";
    if (is_root) {
        std::expected<void, std::string> created = eval_create_results_directory(results_dir);
        if (created && render_failures) created = create_directories(pages_dir);
        if (!created) comm_abort(comm, created.error());
    }
    (void) comm_allreduce_sum_i64(comm, 0);  // every rank waits for the folder

    // rank k of a node uses GPU k, as the trainer does
    int visible_device_count = 0;
    SPC_CUDA(cudaGetDeviceCount(&visible_device_count));
    if (visible_device_count < 1) comm_abort(comm, "no GPU visible");
    const int device_index = comm.local_rank % visible_device_count;
    gpu::Device device;
    gpu::device_open(device, device_index, {.blocking_sync = true});
    Policy policy;
    try {
        eval_load_policy(device, policy, *setup);
    } catch (const EvalError &error) {
        comm_abort(comm, error.what());
    }
    // the CPUs of the GPU's socket, shared with the node's other ranks there (as the trainer binds its ranks); the
    // env workers are pinned inside them when that worked (runtime.pin_workers auto, the trainer's rule)
    const bool cpus_bound = bind_process_to_gpu_numa_node(device_index, std::min(comm.local_size, visible_device_count));
    const bool pin_workers = arguments->trainer.runtime.pin_workers.is_auto ? cpus_bound
                                                                            : arguments->trainer.runtime.pin_workers.value;
    if (is_root) {
        std::println("spc_eval {}: model {}, {} scenarios on {} rank(s), {} env workers of {} agents per rank in "
                     "batches of {}, action selection {}, results {}",
                     benchmark_name, setup->model_path, whole->num_scenarios, comm.world_size, setup->worker_count,
                     setup->env.num_agents, setup->workers_per_batch, cfg::enum_to_text(setup->action_selection),
                     results_dir);
    }
    std::println("rank {}: GPU {}, scenarios [{}, {}), seeds {} / {}", comm.rank, device_index, setup->scenario_offset,
                 setup->scenario_offset + setup->num_scenarios, setup->train_seed, setup->vec_seed);
    std::fflush(stdout);

    int64_t next_report = 0;
    const auto progress = [&](int64_t done, int64_t expected) {
        if (done < next_report && done < expected) return;
        next_report = done + std::max<int64_t>(1, expected / 10);
        std::println("rank {}: {} of {} scenarios done", comm.rank, done, expected);
        std::fflush(stdout);
    };
    EvalRunResult result;
    try {
        result = eval_run(device, policy, *setup, pin_workers, progress);
    } catch (const std::exception &error) {  // EvalError, EnvError
        comm_abort(comm, std::format("rank {}: {}", comm.rank, error.what()));
    }
    std::println("rank {}: {} steps in {:.1f} s ({:.2f} M agent steps per second; waiting for the workers {:.1f} s, "
                 "for the GPU {:.1f} s)",
                 comm.rank, result.stats.steps, result.stats.seconds,
                 static_cast<double>(result.stats.agent_steps) / std::max(result.stats.seconds, 1e-9) / 1e6,
                 result.stats.env_wait_seconds, result.stats.gpu_seconds);

    // the replay pages of this shard's failed episodes (rl.py: after the shard's evaluation, in the same process)
    std::vector<EvalReplayEpisode> rendered;
    if (render_failures) {
        const std::vector<EvalReportRow> selected = eval_select_failures(setup->replay, result.rows);
        const size_t filtered = eval_select_render_rows(result.rows, setup->replay.render_filter_columns).size();
        if (filtered > selected.size()) {
            std::println("rank {}: {} episodes selected by the render filter, the first {} of them played again for "
                         "their pages (eval.max_rendered_failures)",
                         comm.rank, filtered, selected.size());
        } else {
            std::println("rank {}: {} episodes selected by the render filter, playing them again for their pages",
                         comm.rank, selected.size());
        }
        std::fflush(stdout);
        try {
            rendered = eval_render_failures(device, policy, *setup, selected, pages_dir, pin_workers);
        } catch (const std::exception &error) {  // EvalError, EnvError
            comm_abort(comm, std::format("rank {}: {}", comm.rank, error.what()));
        }
        // the re-runs are meant to repeat the benchmark's episodes exactly (eval_runner.hpp); say so when one did not
        size_t repeated = 0;
        for (const EvalReplayEpisode &episode : rendered) {
            const auto original = std::ranges::find_if(selected, [&](const EvalReportRow &row) {
                return row.map_name == episode.row.map_name && row.seed == episode.row.seed;
            });
            if (original != selected.end() && same_episode(*original, episode.row)) {
                ++repeated;
            } else {
                std::println("rank {}: the re-run of {} seed {} differs from its benchmark episode (its page shows "
                             "the re-run)", comm.rank, episode.row.map_name, episode.row.seed);
            }
        }
        std::println("rank {}: {} of {} re-runs repeated their benchmark episode exactly", comm.rank, repeated,
                     rendered.size());
        std::fflush(stdout);
    }

    const std::vector<std::vector<uint8_t>> gathered = comm_gather_bytes(comm, serialize_shard(result.rows, rendered));
    int exit_code = 0;
    if (is_root) {
        std::vector<EvalReportRow> rows;
        EvalFailureTables failures;
        std::vector<EvalGalleryPage> pages;
        for (size_t shard = 0; shard < gathered.size(); ++shard) {
            ShardResult shard_result = deserialize_shard(gathered[shard]);
            const std::string shard_name = std::format("shard{:02d}", shard);  // parallel_eval.py's shard folders
            for (const EvalReportRow &row : eval_select_failures(whole->replay, shard_result.rows)) {
                failures.selected.push_back({shard_name, row, {}});
            }
            for (EvalReplayEpisode &episode : shard_result.rendered) {
                pages.push_back({std::filesystem::path(episode.page_path).filename().string(),
                                 eval_page_metrics(episode.row)});
                failures.rendered.push_back({shard_name, std::move(episode.row), std::move(episode.page_path)});
            }
            rows.insert(rows.end(), std::make_move_iterator(shard_result.rows.begin()),
                        std::make_move_iterator(shard_result.rows.end()));
        }
        // the gallery first: evaluation_summary.json, written last, marks a finished evaluation
        std::expected<void, std::string> written;
        if (render_failures && !pages.empty()) {
            written = eval_write_gallery_index(pages_dir, pages);
        } else if (render_failures) {
            std::error_code error;
            std::filesystem::remove(pages_dir, error);  // empty: the reference has no obs_html/ without pages
        }
        if (written) {
            written = eval_write_results(results_dir, rows, whole->num_scenarios, eval_setup_to_yaml(*whole),
                                         render_failures ? &failures : nullptr);
        }
        if (!written) {
            std::println(stderr, "spc_eval: {}", written.error());
            exit_code = 1;
        } else {
            const std::vector<EvalMetricMean> means = eval_metric_means(rows);
            std::println("spc_eval {}: {} episodes, score {:.6f}, collision rate {:.3g}, off-road rate {:.3g}, "
                         "{:.0f} km per infraction ({} infractions), {} replay pages, results in {}",
                         benchmark_name, rows.size(), metric(means, "score"), metric(means, "collision_rate"),
                         metric(means, "offroad_rate"), metric(means, "avg_distance_per_infraction") / 1000.0,
                         metric(means, "total_infractions"), pages.size(), results_dir);
        }
    }
    gpu::device_close(device);
    comm_finalize(comm);
    return exit_code;
}
