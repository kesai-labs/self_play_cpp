// Bitwise parity of the eval workers with the eval traces (tests/golden/eval/trace_<case>.txt: the reference's eval
// loop, rl.py _run_eval_rollout, with scripted actions; eval_trace_golden.hpp): per step the CRC32 of the
// observations, rewards, terminals and truncations of all workers, and every episode summary with every value, in the
// order the reference lists them. Run three ways: EvalWorker on this thread (the protocol of vector.py by hand), and
// the threaded EvalPool with one batch (the reference's layout) and with one batch per worker.
// Golden update mode: the first test case of a case in the process writes the case's outputs (agents_per_batch, the
// reset, step and episode lines) from the EvalWorker run, under the header the file has (test_eval_config writes its
// setup lines before, CTest DEPENDS); every test case then compares with the file, so the pool is checked against
// what the workers wrote.
#include "env/eval_pool.hpp"
#include "env/eval_worker.hpp"
#include "env/seed_chain.hpp"
#include "tests/env/crc32.hpp"
#include "tests/env/eval_trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <print>
#include <set>

namespace {

using golden::EvalTraceCase;
using golden::EvalTraceEpisode;
using golden::EvalTraceStep;

// What one run produced, in the golden's terms.
struct EvalRunReport {
    int agents_per_batch = 0;  // the rows of all workers
    uint32_t reset_observations = 0;
    std::vector<EvalTraceStep> steps;
    std::vector<std::pair<int, spc::EvalEpisode>> episodes;  // (step, episode) in list order
    std::vector<std::string> map_files;
};

std::string compare_episode(const EvalTraceEpisode &expected, int step, int index, const spc::EvalEpisode &episode,
                            const EvalRunReport &report) {
    if (expected.step != step || expected.index != index) {
        return std::format("episode {} of step {} where the golden has episode {} of step {}", index, step,
                           expected.index, expected.step);
    }
    return golden::compare_episode_fields(
        expected.fields, golden::eval_episode_fields(episode, report.map_files, report.agents_per_batch, false));
}

// The golden's text with the outputs of a run: its lines before the agents_per_batch line stay (the inputs and the
// setup lines), then come agents_per_batch, the reset's and every step's checksums with the step's episodes after it,
// and the end line.
std::string trace_text_with_outputs(std::string_view golden_text, const std::string &name, const EvalRunReport &report) {
    std::string text = golden::eval_trace_provenance_line(name) + "\n";
    bool header_ended = false;
    for (const std::string &line : golden::text_lines(golden_text)) {
        header_ended = line.starts_with("agents_per_batch ");
        if (header_ended) break;
        if (!line.starts_with("#")) text += line + "\n";
    }
    SPC_CHECK(header_ended, "the eval trace golden of case {} has no agents_per_batch line", name);
    text += std::format("agents_per_batch {}\n", report.agents_per_batch);
    text += std::format("reset obs {:08x}\n", report.reset_observations);
    size_t episode_idx = 0;
    for (const EvalTraceStep &step : report.steps) {
        text += std::format("step {} obs {:08x} rew {:08x} term {:08x} trunc {:08x}\n", step.step, step.observations,
                            step.rewards, step.terminals, step.truncations);
        for (int index = 0; episode_idx < report.episodes.size() && report.episodes[episode_idx].first == step.step;
             ++episode_idx, ++index) {
            text += golden::eval_episode_lines(
                step.step, index, golden::eval_episode_fields(report.episodes[episode_idx].second, report.map_files,
                                                              report.agents_per_batch, false));
        }
    }
    SPC_CHECK(episode_idx == report.episodes.size(), "episodes of case {} outside its steps", name);
    return text + "end\n";
}

void check_report(const EvalTraceCase &trace, const EvalRunReport &report, const char *path_name) {
    CHECK_EQ(report.agents_per_batch, trace.agents_per_batch);
    CHECK_EQ(report.reset_observations, trace.reset_observations);
    REQUIRE(report.steps.size() == trace.steps.size());
    for (size_t step_idx = 0; step_idx < trace.steps.size(); ++step_idx) {
        const EvalTraceStep &expected = trace.steps[step_idx];
        const EvalTraceStep &actual = report.steps[step_idx];
        if (expected.observations != actual.observations || expected.rewards != actual.rewards
            || expected.terminals != actual.terminals || expected.truncations != actual.truncations) {
            CHECK(false);
            std::print(stderr, "  {} {}: step {} differs: obs {:08x}/{:08x} rew {:08x}/{:08x} term {:08x}/{:08x} "
                       "trunc {:08x}/{:08x} (ours/golden)\n", path_name, trace.name, expected.step,
                       actual.observations, expected.observations, actual.rewards, expected.rewards, actual.terminals,
                       expected.terminals, actual.truncations, expected.truncations);
            return;
        }
    }
    REQUIRE(report.episodes.size() == trace.episodes.size());
    int previous_step = -1;
    int index = 0;
    for (size_t episode_idx = 0; episode_idx < trace.episodes.size(); ++episode_idx) {
        const auto &[step, episode] = report.episodes[episode_idx];
        index = step == previous_step ? index + 1 : 0;
        previous_step = step;
        std::string difference = compare_episode(trace.episodes[episode_idx], step, index, episode, report);
        if (!difference.empty()) {
            CHECK(false);
            std::print(stderr, "  {} {}: episode {}: {}\n", path_name, trace.name, episode_idx, difference);
            return;
        }
    }
}

// Every worker's rows in one set of arrays, worker after worker, as vector.py's shared buffers.
struct WorkerArrays {
    int rows_per_worker = 0;
    int row_floats = 0;
    std::vector<float> observations, actions, rewards;
    std::vector<uint8_t> terminals, truncations, masks;

    SimAgentBuffers rows_of(int worker) {
        const size_t first = static_cast<size_t>(worker) * static_cast<size_t>(rows_per_worker);
        return {observations.data() + first * static_cast<size_t>(row_floats), actions.data() + first * 2,
                rewards.data() + first, terminals.data() + first, truncations.data() + first, masks.data() + first};
    }
};

template <class Element>
uint32_t crc_of(const std::vector<Element> &values) {
    return golden::crc32_zlib(values.data(), values.size() * sizeof(Element));
}

EvalRunReport run_with_eval_workers(const EvalTraceCase &trace) {
    golden::use_eval_resources();
    const std::vector<std::string> map_files = spc::list_map_files(trace.env_config);
    const int worker_count = trace.worker_count;
    const size_t rows = static_cast<size_t>(worker_count) * static_cast<size_t>(trace.env_config.num_agents);
    REQUIRE(static_cast<int>(trace.windows.size()) == worker_count);
    WorkerArrays arrays;
    arrays.rows_per_worker = trace.env_config.num_agents;
    arrays.row_floats = spc::observation_layout(trace.env_config).row_float_count;
    arrays.observations.assign(rows * static_cast<size_t>(arrays.row_floats), 0.0f);
    arrays.actions.assign(rows * 2, 0.0f);
    arrays.rewards.assign(rows, 0.0f);
    arrays.terminals.assign(rows, 0);
    arrays.truncations.assign(rows, 0);
    arrays.masks.assign(rows, 1);

    const std::vector<std::optional<uint64_t>> creation_seeds = spc::spawn_child_seeds(trace.vec_seed, worker_count);
    const std::vector<std::optional<uint64_t>> reset_seeds = spc::spawn_child_seeds(trace.train_seed, worker_count);
    std::vector<spc::EvalWorker *> workers;
    for (int worker = 0; worker < worker_count; ++worker) {
        workers.push_back(spc::eval_worker_create(trace.env_config, map_files,
                                                  trace.windows[static_cast<size_t>(worker)],
                                                  trace.max_scenarios_per_batch,
                                                  *creation_seeds[static_cast<size_t>(worker)], arrays.rows_of(worker)));
    }
    for (int worker = 0; worker < worker_count; ++worker) {
        spc::eval_worker_reset(*workers[static_cast<size_t>(worker)], reset_seeds[static_cast<size_t>(worker)]);
    }
    EvalRunReport report;
    report.agents_per_batch = static_cast<int>(rows);
    report.map_files = map_files;
    report.reset_observations = crc_of(arrays.observations);
    std::vector<spc::EvalEpisode> step_episodes;
    for (int step = 0; step < trace.total_steps && static_cast<int>(report.episodes.size()) < trace.num_scenarios;
         ++step) {
        golden::fill_eval_trace_actions(trace, step, 0, static_cast<int>(rows), arrays.actions.data());
        step_episodes.clear();
        for (spc::EvalWorker *worker : workers) spc::eval_worker_step(*worker, step_episodes);
        report.steps.push_back({.step = step,
                                .observations = crc_of(arrays.observations),
                                .rewards = crc_of(arrays.rewards),
                                .terminals = crc_of(arrays.terminals),
                                .truncations = crc_of(arrays.truncations)});
        for (const spc::EvalEpisode &episode : step_episodes) report.episodes.push_back({step, episode});
    }
    for (spc::EvalWorker *worker : workers) spc::eval_worker_destroy(worker);
    return report;
}

EvalRunReport run_with_eval_pool(const EvalTraceCase &trace, int workers_per_batch) {
    golden::use_eval_resources();
    spc::EvalPool *pool = spc::eval_pool_create(trace.env_config,
                                                {.windows = trace.windows,
                                                 .max_scenarios_per_batch = trace.max_scenarios_per_batch,
                                                 .seed = trace.vec_seed,
                                                 .workers_per_batch = workers_per_batch,
                                                 .pin_workers = false});
    const int batch_count = spc::eval_pool_batch_count(pool);
    const int batch_rows = spc::eval_pool_batch_agent_count(pool);
    const size_t rows = static_cast<size_t>(batch_count) * static_cast<size_t>(batch_rows);
    const size_t row_floats = static_cast<size_t>(spc::eval_pool_observation_layout(pool).row_float_count);
    EvalRunReport report;
    report.agents_per_batch = static_cast<int>(rows);
    report.map_files = spc::eval_pool_map_files(pool);
    std::vector<float> rewards(rows);
    std::vector<uint8_t> terminals(rows), truncations(rows);
    std::vector<float> actions(static_cast<size_t>(batch_rows) * 2);
    auto receive_all = [&](std::vector<spc::EvalEpisode> &episodes) {
        for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
            spc::EvalBatch batch = spc::eval_pool_recv(pool, batch_index);
            const size_t first = static_cast<size_t>(batch.first_agent_row);
            std::memcpy(rewards.data() + first, batch.rewards, static_cast<size_t>(batch_rows) * sizeof(float));
            std::memcpy(terminals.data() + first, batch.terminals, static_cast<size_t>(batch_rows));
            std::memcpy(truncations.data() + first, batch.truncations, static_cast<size_t>(batch_rows));
            episodes.insert(episodes.end(), batch.episodes.begin(), batch.episodes.end());
        }
    };
    const std::span<float> observations = spc::eval_pool_observation_buffer(pool).first(rows * row_floats);

    spc::eval_pool_reset(pool, trace.train_seed);
    std::vector<spc::EvalEpisode> step_episodes;
    receive_all(step_episodes);
    CHECK(step_episodes.empty());
    report.reset_observations = golden::crc32_zlib(observations.data(), observations.size_bytes());
    for (int step = 0; step < trace.total_steps && static_cast<int>(report.episodes.size()) < trace.num_scenarios;
         ++step) {
        for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
            golden::fill_eval_trace_actions(trace, step, batch_index * batch_rows, batch_rows, actions.data());
            spc::eval_pool_send(pool, batch_index, actions.data());
        }
        step_episodes.clear();
        receive_all(step_episodes);
        report.steps.push_back({.step = step,
                                .observations = golden::crc32_zlib(observations.data(), observations.size_bytes()),
                                .rewards = crc_of(rewards),
                                .terminals = crc_of(terminals),
                                .truncations = crc_of(truncations)});
        for (const spc::EvalEpisode &episode : step_episodes) report.episodes.push_back({step, episode});
    }
    spc::eval_pool_destroy(pool);
    return report;
}

// Golden update mode: writes the case's outputs anew from the EvalWorker run, once per process.
void update_trace_golden_once(const std::string &name) {
    static std::set<std::string> written_cases;
    if (!written_cases.insert(name).second) return;
    const EvalTraceCase trace = golden::load_eval_trace_case(name, false);
    const EvalRunReport report = run_with_eval_workers(trace);
    const std::string path = golden::eval_golden_path("trace_" + name + ".txt");
    test::write_golden_file(path, trace_text_with_outputs(golden::read_golden_file(path), name, report));
}

void check_case(const std::string &name, int path) {
    if (test::updating_goldens()) update_trace_golden_once(name);
    const EvalTraceCase trace = golden::load_eval_trace_case(name);
    if (path == 0) {
        check_report(trace, run_with_eval_workers(trace), "eval workers");
    } else if (path == 1) {
        check_report(trace, run_with_eval_pool(trace, trace.worker_count), "eval pool, one batch");
    } else {
        check_report(trace, run_with_eval_pool(trace, 1), "eval pool, a batch per worker");
    }
}

}  // namespace

TEST_CASE(selfplay_small_eval_workers) { check_case("selfplay_small", 0); }
TEST_CASE(selfplay_small_eval_pool_one_batch) { check_case("selfplay_small", 1); }
TEST_CASE(selfplay_small_eval_pool_batch_per_worker) { check_case("selfplay_small", 2); }
TEST_CASE(selfplay_offset_capped_eval_workers) { check_case("selfplay_offset_capped", 0); }
TEST_CASE(selfplay_offset_capped_eval_pool_one_batch) { check_case("selfplay_offset_capped", 1); }
TEST_CASE(selfplay_offset_capped_eval_pool_batch_per_worker) { check_case("selfplay_offset_capped", 2); }

// Windows that leave a gap, overlap, are empty or do not split into whole batches are refused before any worker
// starts (they would evaluate scenarios twice or not at all).
TEST_CASE(eval_pool_refuses_bad_windows) {
    const EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    golden::use_eval_resources();
    auto refused = [&](std::vector<spc::EvalWindow> windows, int workers_per_batch) {
        try {
            spc::EvalPool *pool = spc::eval_pool_create(
                trace.env_config, {.windows = std::move(windows),
                                    .max_scenarios_per_batch = std::nullopt,
                                    .seed = 1,
                                    .workers_per_batch = workers_per_batch,
                                    .pin_workers = false});
            spc::eval_pool_destroy(pool);
        } catch (const spc::EnvError &) {
            return true;
        }
        return false;
    };
    using spc::eval_window;
    CHECK(refused({eval_window(0, 2), eval_window(3, 2)}, 1));   // a gap
    CHECK(refused({eval_window(0, 2), eval_window(1, 2)}, 1));   // an overlap
    CHECK(refused({eval_window(0, 0)}, 1));                      // empty
    CHECK(refused({eval_window(0, 2), eval_window(2, 2)}, 3));   // the batch size does not divide the workers
    CHECK(!refused({eval_window(0, 2), eval_window(2, 2)}, 2));  // fine
}

// The reference's eval loop refuses non-finite observations (_require_finite_eval_batch). A NaN action makes the
// dynamics of its agent non-finite, and the worker then refuses the observations of the step, naming the scenarios.
TEST_CASE(non_finite_observations_are_refused) {
    const EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    golden::use_eval_resources();
    const std::vector<std::string> map_files = spc::list_map_files(trace.env_config);
    WorkerArrays arrays;
    const size_t rows = static_cast<size_t>(trace.env_config.num_agents);
    arrays.rows_per_worker = trace.env_config.num_agents;
    arrays.row_floats = spc::observation_layout(trace.env_config).row_float_count;
    arrays.observations.assign(rows * static_cast<size_t>(arrays.row_floats), 0.0f);
    arrays.actions.assign(rows * 2, 0.0f);
    arrays.rewards.assign(rows, 0.0f);
    arrays.terminals.assign(rows, 0);
    arrays.truncations.assign(rows, 0);
    arrays.masks.assign(rows, 1);
    spc::EvalWorker *worker = spc::eval_worker_create(trace.env_config, map_files, trace.windows[0],
                                                      trace.max_scenarios_per_batch, 1, arrays.rows_of(0));
    spc::eval_worker_reset(*worker, 2);
    std::vector<spc::EvalEpisode> episodes;
    spc::eval_worker_step(*worker, episodes);  // finite actions: fine
    arrays.actions[0] = std::nanf("");
    std::string error;
    try {
        for (int step = 0; step < 5 && error.empty(); ++step) spc::eval_worker_step(*worker, episodes);
    } catch (const spc::EnvError &caught) {
        error = caught.what();
    }
    CHECK(error.find("non-finite observations") != std::string::npos);
    spc::eval_worker_destroy(worker);
}

