// The evaluation loop on the GPU (src/eval/eval_runner.hpp) end to end, on a run directory with a freshly initialised
// policy of the reference's design and the settings of the eval trace selfplay_small (13 scenarios, 3 workers of 128
// agents, 40 steps):
//   - the episodes are the reference's scenarios, in the reference's order (map and seed of every row equal the
//     trace golden's, which the reference's eval loop produced with the same settings);
//   - the same settings give the same bits again; more env batches give the same scenarios;
//   - the results folder holds the files the wandb report and the tidied Python layout have, and is never reused;
//   - the action table is the reference policy's (tests/golden/eval/eval_actions.safetensors);
//   - the pool winners of the replay pages agree with a plain model of ocean/torch.py pool_slot_counts;
//   - the failure pass plays selected episodes again bit for bit (with and without observations, in waves) and
//     writes their pages.
#include "eval/eval_config.hpp"
#include "eval/eval_report.hpp"
#include "eval/eval_runner.hpp"
#include "io/safetensors.hpp"
#include "policy/policy_init.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/policy_config.hpp"
#include "tests/env/eval_trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <sstream>
#include <unistd.h>

namespace {

using namespace spc;

// A run directory as the trainer leaves it, with a policy initialised from a seed (the reference's design).
std::string make_run_dir() {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/run";
    if (std::filesystem::exists(run_dir + "/final_model.safetensors")) return run_dir;
    std::filesystem::create_directories(run_dir);
    TrainerConfig config;
    config_set_reference_design(config);  // the design of the trace goldens (the defaults until 2026-12-01)
    config_set_reference_data(config);    // and their cars (the defaults until 2026-12-13)
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(config, true);
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(config, false);
    const ParamLayout layout = param_layout(trainer_policy_shape(config, observation_layout(config.env)));
    auto model = checkpoint_save_model(run_dir, layout, policy_init_params(layout, 7), 0);
    SPC_CHECK(model.has_value(), "{}", model.error());
    auto copied = checkpoint_copy_file(*model, run_dir + "/final_model.safetensors");
    SPC_CHECK(copied.has_value(), "{}", copied.error());
    return run_dir;
}

EvalSetup trace_setup(const golden::EvalTraceCase &trace, const std::string &run_dir,
                      std::vector<std::string> extra_overrides = {}) {
    std::vector<std::string> overrides = trace.overrides;
    overrides.push_back("load_model_path=" + run_dir + "/final_model.safetensors");
    overrides.insert(overrides.end(), extra_overrides.begin(), extra_overrides.end());
    auto arguments = eval_parse_arguments(overrides);
    SPC_CHECK(arguments.has_value(), "{}", arguments.error());
    auto file = load_benchmark_file(std::string(SPC_REPO_ROOT) + "/src/eval/benchmark.yaml");
    SPC_CHECK(file.has_value(), "{}", file.error());
    golden::use_eval_resources();
    auto setup = eval_setup(*arguments, trace.benchmark, *file, std::nullopt, std::nullopt);
    SPC_CHECK(setup.has_value(), "{}", setup.error());
    return *setup;
}

bool same_bits(const std::vector<EvalReportRow> &a, const std::vector<EvalReportRow> &b) {
    if (a.size() != b.size()) return false;
    for (size_t row = 0; row < a.size(); ++row) {
        if (a[row].seed != b[row].seed || a[row].map_name != b[row].map_name || a[row].values.count != b[row].values.count) {
            return false;
        }
        for (int key = 0; key < a[row].values.count; ++key) {
            if (std::bit_cast<uint32_t>(a[row].values.values[key]) != std::bit_cast<uint32_t>(b[row].values.values[key])) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

TEST_CASE(the_episodes_are_the_references_scenarios_and_repeat_bit_for_bit) {
    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    const std::string run_dir = make_run_dir();
    const EvalSetup setup = trace_setup(trace, run_dir);
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    int64_t last_progress = 0;
    const EvalRunResult first = eval_run(device, policy, setup, false, [&](int64_t done, int64_t expected) {
        CHECK(done > last_progress && done <= expected);
        last_progress = done;
    });
    CHECK_EQ(last_progress, (int64_t) trace.num_scenarios);
    REQUIRE(first.rows.size() == trace.episodes.size());
    for (size_t row = 0; row < first.rows.size(); ++row) {
        std::string map_name, seed;
        for (const golden::EvalTraceField &field : trace.episodes[row].fields) {
            if (field.key == "map_name") map_name = eval_map_name(field.value);
            if (field.key == "seed") seed = field.value;
        }
        CHECK_EQ(first.rows[row].map_name, map_name);
        CHECK_EQ(std::to_string(first.rows[row].seed), seed);
        CHECK_EQ(first.rows[row].agents_per_batch, (int64_t) trace.agents_per_batch);
        CHECK_EQ(first.rows[row].episode_timestep, 40.0f);
    }
    const EvalRunResult again = eval_run(device, policy, setup, false, {});
    CHECK(same_bits(first.rows, again.rows));
    // one env batch per worker: the same scenarios in the same order (the actions may differ in the last bits, as
    // cuBLAS picks its kernels by the row count)
    const EvalSetup batched = trace_setup(trace, run_dir, {"vec.batch_size=1"});
    CHECK_EQ(batched.workers_per_batch, 1);
    const EvalRunResult per_worker = eval_run(device, policy, batched, false, {});
    REQUIRE(per_worker.rows.size() == first.rows.size());
    for (size_t row = 0; row < first.rows.size(); ++row) {
        CHECK(per_worker.rows[row].seed == first.rows[row].seed && per_worker.rows[row].map_name == first.rows[row].map_name);
    }

    // the results folder
    const std::string results = std::string(SPC_TEST_OUTPUT_DIR) + "/results_" + std::to_string(getpid());
    REQUIRE(eval_create_results_directory(results).has_value());
    CHECK(!eval_create_results_directory(results).has_value());  // never reused
    REQUIRE(eval_write_results(results, first.rows, setup.num_scenarios, eval_setup_to_yaml(setup), nullptr)
                .has_value());
    for (const char *file : {"/evaluation_summary.json", "/details/episode_metrics.csv",
                             "/details/resolved_benchmark.yaml"}) {
        CHECK(std::filesystem::is_regular_file(results + file));
    }
    CHECK(!std::filesystem::exists(results + "/details/selected_failures.csv"));  // no render filter, no tables
    std::ifstream summary(results + "/evaluation_summary.json");
    std::ostringstream summary_text;
    summary_text << summary.rdbuf();
    CHECK_EQ(summary_text.str(), eval_summary_json(first.rows, setup.num_scenarios));
    gpu::device_close(device);
}

TEST_CASE(the_action_table_is_the_reference_policys) {
    auto golden_file = safetensors_read(std::string(SPC_REPO_ROOT) + "/tests/golden/eval/eval_actions.safetensors");
    REQUIRE(golden_file.has_value());
    std::span<const float> physical =
        tensor_entry_as_span<float>(*golden_file->find("action_table_physical"), "F32");
    SimEnvConfig env{};
    const SpcEvalActionTable table = eval_action_table(env);
    CHECK_EQ(table.class_count, SPC_EVAL_ACTION_CLASSES);
    REQUIRE(physical.size() == 2 * SPC_EVAL_ACTION_CLASSES);
    for (int k = 0; k < SPC_EVAL_ACTION_CLASSES; ++k) {
        CHECK_EQ(table.physical[k][0], physical[2 * k]);
        CHECK_EQ(table.physical[k][1], physical[2 * k + 1]);
        // ocean/torch.py action_table, in float32
        const float jerk = physical[2 * k];
        const float expected_long = jerk < 0.0f ? jerk / table.long_negative_scale : jerk / table.long_positive_scale;
        CHECK_EQ(table.normalized[k][0], expected_long);
        CHECK_EQ(table.normalized[k][1], physical[2 * k + 1] / table.lateral_scale);
    }
    CHECK_EQ(table.long_negative_scale, 15.0f);
    CHECK_EQ(table.long_positive_scale, 4.0f);
    CHECK_EQ(table.lateral_scale, 4.0f);
    // a run with env.swerve_jerk_mps3 (ours): four classes more, the lateral scale is theirs
    env.swerve_jerk_mps3 = {true, 15.0};
    const SpcEvalActionTable with_swerves = eval_action_table(env);
    CHECK_EQ(with_swerves.class_count, SPC_EVAL_ACTION_CLASSES_MAX);
    CHECK_EQ(with_swerves.lateral_scale, 15.0f);
    CHECK_EQ(with_swerves.physical[0][1], -4.0f);
    CHECK_EQ(with_swerves.physical[15][1], 15.0f);
    CHECK_EQ(with_swerves.normalized[12][0], -1.0f);
    CHECK_EQ(with_swerves.normalized[12][1], -1.0f);
}

namespace {

// ocean/torch.py _one_hot_traffic_controls and the slot blocks of _slot_observations: feature `feature` of slot `slot`
// as the reference's encoder receives it (continuous features, then the type's and the state's one-hot vectors).
double reference_feature(const SpcObsBlock &obs, const float *row, int slot, int feature) {
    const float *slot_values = row + obs.column_offset + slot * obs.raw_feature_count;
    const int continuous = obs.one_hot_type_count > 0 ? obs.raw_feature_count - 2 : obs.raw_feature_count;
    if (feature < continuous) return slot_values[feature];
    if (feature < continuous + obs.one_hot_type_count) {
        return static_cast<int64_t>(slot_values[continuous]) == feature - continuous ? 1.0 : 0.0;
    }
    return static_cast<int64_t>(slot_values[continuous + 1]) == feature - continuous - obs.one_hot_type_count ? 1.0
                                                                                                                : 0.0;
}

}  // namespace

// The pool winners against pool_slot_counts computed plainly in double precision: the same counts in every row
// where no feature has two slots within 1e-4 of its maximum (there the float32 sums may pick either), which are
// most rows.
TEST_CASE(pool_winners_match_a_plain_model) {
    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    const EvalSetup setup = trace_setup(trace, make_run_dir());
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    const std::vector<float> params = gpu::device_download(device, policy.params,
                                                           static_cast<size_t>(policy.layout.total_count));
    const int rows = 96;
    const int row_floats = policy.shape.observation.row_float_count;
    std::vector<float> observations(static_cast<size_t>(rows) * row_floats);
    uint64_t state = 12345;
    auto next_unit = [&] {  // splitmix64 to [-3, 3)
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return static_cast<float>(static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-53 * 6.0 - 3.0);
    };
    for (float &value : observations) value = next_unit();
    for (const EncoderShape &encoder : policy.shape.encoders) {  // valid type and state indices for the one-hot blocks
        if (encoder.obs.one_hot_type_count == 0) continue;
        for (int row = 0; row < rows; ++row) {
            for (int slot = 0; slot < encoder.obs.slot_count; ++slot) {
                float *slot_values = observations.data() + static_cast<size_t>(row) * row_floats
                                     + encoder.obs.column_offset + slot * encoder.obs.raw_feature_count;
                const int continuous = encoder.obs.raw_feature_count - 2;
                slot_values[continuous] = static_cast<float>((row + slot) % encoder.obs.one_hot_type_count);
                slot_values[continuous + 1] = static_cast<float>((row * 3 + slot) % encoder.obs.one_hot_state_count);
            }
        }
    }
    float *device_rows = gpu::device_alloc<float>(device, observations.size(), "test.rows");
    gpu::device_upload(device, device_rows, std::span<const float>(observations));
    size_t slot_floats = 0;
    for (const EncoderShape &encoder : policy.shape.encoders) {
        slot_floats = std::max(slot_floats, static_cast<size_t>(rows) * encoder.obs.slot_count
                                                * std::max(encoder.width, encoder.obs.feature_count));
    }
    const EvalPoolBuffers buffers{.features = gpu::device_alloc<float>(device, slot_floats, "test.features"),
                                  .hidden = gpu::device_alloc<float>(device, slot_floats, "test.hidden"),
                                  .encoded = gpu::device_alloc<float>(device, slot_floats, "test.encoded"),
                                  .counts = gpu::device_alloc<int16_t>(device, slot_floats, "test.counts")};
    int encoders_checked = 0;
    for (size_t encoder_idx = 0; encoder_idx < policy.shape.encoders.size(); ++encoder_idx) {
        const EncoderShape &encoder = policy.shape.encoders[encoder_idx];
        if (encoder.obs.count_column < 0) continue;  // ego and context: no pool
        ++encoders_checked;
        eval_pool_winner_counts(device, policy, encoder_idx, device_rows, rows, buffers);
        const std::vector<int16_t> counts = gpu::device_download(device, buffers.counts,
                                                                 static_cast<size_t>(rows) * encoder.obs.slot_count);
        const EncoderParamOffsets &offsets = policy.layout.networks[0].encoders[encoder_idx];
        const int slots = encoder.obs.slot_count, width = encoder.width, features = encoder.obs.feature_count;
        int compared = 0;
        for (int row = 0; row < rows; ++row) {
            const float *row_values = observations.data() + static_cast<size_t>(row) * row_floats;
            std::vector<double> encoded(static_cast<size_t>(slots) * width);
            for (int slot = 0; slot < slots; ++slot) {
                std::vector<double> hidden(static_cast<size_t>(width));
                for (int d = 0; d < width; ++d) {
                    double sum = params[static_cast<size_t>(offsets.b1 + d)];
                    for (int f = 0; f < features; ++f) {
                        sum += params[static_cast<size_t>(offsets.w1 + d * features + f)]
                               * reference_feature(encoder.obs, row_values, slot, f);
                    }
                    hidden[static_cast<size_t>(d)] = sum;
                }
                double mean = 0.0, square = 0.0;
                for (double value : hidden) mean += value / width;
                for (double value : hidden) square += (offsets.beta >= 0 ? (value - mean) * (value - mean) : value * value) / width;
                if (offsets.beta < 0) mean = 0.0;  // RMSNorm
                for (int d = 0; d < width; ++d) {
                    const double normed = (hidden[static_cast<size_t>(d)] - mean) / std::sqrt(square + 1e-5)
                                              * params[static_cast<size_t>(offsets.gamma + d)]
                                          + (offsets.beta >= 0 ? params[static_cast<size_t>(offsets.beta + d)] : 0.0);
                    hidden[static_cast<size_t>(d)] = std::max(normed, 0.0);
                }
                for (int d = 0; d < width; ++d) {
                    double sum = params[static_cast<size_t>(offsets.b2 + d)];
                    for (int k = 0; k < width; ++k) {
                        sum += params[static_cast<size_t>(offsets.w2 + d * width + k)] * hidden[static_cast<size_t>(k)];
                    }
                    encoded[static_cast<size_t>(slot) * width + d] = sum;
                }
            }
            std::vector<int16_t> expected(static_cast<size_t>(slots), 0);
            bool near_tie = false;
            for (int d = 0; d < width; ++d) {
                int best = 0;
                for (int slot = 1; slot < slots; ++slot) {
                    if (encoded[static_cast<size_t>(slot) * width + d] > encoded[static_cast<size_t>(best) * width + d]) {
                        best = slot;
                    }
                }
                for (int slot = 0; slot < slots; ++slot) {
                    const double gap = encoded[static_cast<size_t>(best) * width + d]
                                       - encoded[static_cast<size_t>(slot) * width + d];
                    near_tie = near_tie || (slot != best && gap < 1e-4);
                }
                ++expected[static_cast<size_t>(best)];
            }
            if (near_tie) continue;
            ++compared;
            for (int slot = 0; slot < slots; ++slot) {
                CHECK_EQ(counts[static_cast<size_t>(row) * slots + slot], expected[static_cast<size_t>(slot)]);
            }
        }
        std::println("  {}: {} slots of {} features, {} of {} rows without a near tie", encoder.name, slots, width,
                     compared, rows);
        CHECK(compared >= rows * 3 / 4);  // 256 features over 40 slots: a near tie in some rows
    }
    CHECK_EQ(encoders_checked, 4);  // partner, lane, boundary, traffic control
    gpu::device_close(device);
}

// The failure pass on five episodes of the trace (render filter "seed": every episode, max_rendered_failures 5): the
// re-runs repeat the benchmark's episodes bit for bit, without observations (all five at once in the benchmark's rows)
// and with them (one scenario of max_agents_per_env agents per worker, in waves of three: the three workers), and
// each writes its page under the reference's name.
TEST_CASE(failure_reruns_repeat_their_episodes_and_write_pages) {
    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    const EvalSetup setup = trace_setup(trace, make_run_dir(), {"eval.render_filter=seed", "eval.max_rendered_failures=5"});
    REQUIRE(setup.replay.render_filter_columns == std::vector<std::string>{"seed"});
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    const EvalRunResult benchmark = eval_run(device, policy, setup, false, {});
    const std::vector<EvalReportRow> selected = eval_select_failures(setup.replay, benchmark.rows);
    REQUIRE(selected.size() == 5);
    std::ifstream golden_page(std::string(SPC_REPO_ROOT) + "/tests/golden/eval/replay_page_tiny.html");
    std::string page_start(64, '\0');
    golden_page.read(page_start.data(), static_cast<std::streamsize>(page_start.size()));
    uintmax_t bytes_without = 0, bytes_with = 0;
    for (bool observations : {false, true}) {
        EvalSetup replay_setup = setup;
        replay_setup.replay.capture_observations = observations;
        const std::string pages_dir = std::format("{}/pages_{}{}", SPC_TEST_OUTPUT_DIR, getpid(),
                                                  observations ? "_observations" : "");
        std::filesystem::create_directories(pages_dir);
        const std::vector<EvalReplayEpisode> rendered =
            eval_render_failures(device, policy, replay_setup, selected, pages_dir, false);
        REQUIRE(rendered.size() == selected.size());
        for (size_t episode = 0; episode < rendered.size(); ++episode) {
            const EvalReportRow &rerun = rendered[episode].row;
            const auto original = std::ranges::find_if(selected, [&](const EvalReportRow &row) {
                return row.map_name == rerun.map_name && row.seed == rerun.seed;
            });
            REQUIRE(original != selected.end());
            CHECK(same_bits({*original}, {rerun}));
            CHECK_EQ(std::bit_cast<uint32_t>(rerun.active_agent_count), std::bit_cast<uint32_t>(original->active_agent_count));
            CHECK_EQ(rerun.episode_timestep, original->episode_timestep);
            CHECK_EQ(rerun.agents_per_batch, original->agents_per_batch);
            const std::filesystem::path page = rendered[episode].page_path;
            CHECK_EQ(page.filename().string(), std::format("{}__seed_{}__episode_{:06d}.html", rerun.map_name,
                                                           rerun.seed, episode));
            REQUIRE(std::filesystem::is_regular_file(page));
            std::ifstream page_file(page);
            std::string start(page_start.size(), '\0');
            page_file.read(start.data(), static_cast<std::streamsize>(start.size()));
            CHECK_EQ(start, page_start);
            (observations ? bytes_with : bytes_without) += std::filesystem::file_size(page);
        }
    }
    CHECK(bytes_with > 2 * bytes_without);  // the observations and pool winners
    gpu::device_close(device);
}

// A run trained with the FP8 emulation (extensions.fp8_emulation) is evaluated without it: its settings load, and
// the policy computes with bf16 products, as the Python evaluations do (src/ppo/policy_config.hpp).
TEST_CASE(a_run_trained_with_the_fp8_emulation_is_evaluated_without_it) {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/run_fp8";
    std::filesystem::remove_all(run_dir);
    std::filesystem::create_directories(run_dir);
    TrainerConfig config;
    config_set_reference_design(config);  // then the ReLU trunk and bf16 heads, which the emulation needs
    config.policy.backbone_activation = Activation::relu;
    config.policy.fp32_heads = false;
    config.train.tf32 = true;
    config.extensions.fp8_emulation = Fp8EmulationKind::all;
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(config, true);
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(config, false);
    const ParamLayout layout = param_layout(trainer_policy_shape(config, observation_layout(config.env)));
    auto model = checkpoint_save_model(run_dir, layout, policy_init_params(layout, 7), 0);
    REQUIRE(model.has_value());
    REQUIRE(checkpoint_copy_file(*model, run_dir + "/final_model.safetensors").has_value());

    const EvalSetup setup = trace_setup(golden::load_eval_trace_case("selfplay_small"), run_dir);
    CHECK(setup.run_config.extensions.fp8_emulation == Fp8EmulationKind::all);
    CHECK(trainer_fp8_options(setup.run_config).emulation == Fp8Emulation::all);  // what the trainer would apply
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    CHECK(policy.fp8.emulation == Fp8Emulation::disabled);
    for (const NetworkWeights &weights : policy.weights) {
        for (const SpcSlotEncoderWeights &encoder : weights.encoders) CHECK_EQ(encoder.fp8_normed, 0);
    }
    gpu::device_close(device);
}

// A run trained with the CaRL reward (env.reward_mode carl, sim/README.md "CaRL reward mode": one network, the value
// head's own observation columns, policy/policy.hpp "Value-head-only inputs") is evaluated: the evaluation's env keeps
// the reward mode, so its rows carry those columns and the policy loads with the run's extra weight; the episodes are
// the benchmark's scenarios, and each reports the evaluation's keys and the four CaRL shares.
TEST_CASE(a_run_trained_with_the_carl_reward_is_evaluated) {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/run_carl";
    std::filesystem::remove_all(run_dir);
    std::filesystem::create_directories(run_dir);
    TrainerConfig config;
    config.policy.backbone_activation = Activation::relu;
    config.policy.fp32_heads = false;
    config.extensions.encoder_norm = EncoderNormKind::rms_norm;
    config.extensions.shared_network = true;
    config.env.reward_mode = SIM_REWARD_MODE_CARL;
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(config, true);
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(config, false);
    const ParamLayout layout = param_layout(trainer_policy_shape(config, observation_layout(config.env)));
    REQUIRE(std::ranges::any_of(layout.tensors, [](const ParamTensor &tensor) {
        return tensor.name.ends_with("critic_head.value_inputs.weight");
    }));
    auto model = checkpoint_save_model(run_dir, layout, policy_init_params(layout, 7), 0);
    REQUIRE(model.has_value());
    REQUIRE(checkpoint_copy_file(*model, run_dir + "/final_model.safetensors").has_value());

    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    const EvalSetup setup = trace_setup(trace, run_dir);
    CHECK(setup.env.reward_mode == SIM_REWARD_MODE_CARL);
    CHECK_EQ(observation_layout(setup.env).critic_feature_count, 9);
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    CHECK_EQ(policy.shape.observation.critic_feature_count, 9);
    const EvalRunResult result = eval_run(device, policy, setup, false, {});
    REQUIRE(result.rows.size() == trace.episodes.size());
    for (size_t row = 0; row < result.rows.size(); ++row) {
        const SimLogValues &values = result.rows[row].values;
        const int carl_key_count = 44;  // the evaluation's keys and the CaRL mode's four; human_pose_reward's two not
        REQUIRE(values.count == carl_key_count);
        for (int key = carl_key_count - 12; key < carl_key_count - 4; ++key) {
            CHECK(!std::isnan(values.values[key]));  // the evaluation's keys
        }
        for (int key = carl_key_count - 4; key < carl_key_count; ++key) {
            CHECK(std::string_view(sim_log_key_name(key)).starts_with("carl/"));
            CHECK(values.values[key] >= 0.0f && values.values[key] <= 1.0f);
        }
        for (const golden::EvalTraceField &field : trace.episodes[row].fields) {
            if (field.key == "seed") CHECK_EQ(std::to_string(result.rows[row].seed), field.value);
            if (field.key == "map_name") CHECK_EQ(result.rows[row].map_name, eval_map_name(field.value));
        }
    }
    const std::string results = std::string(SPC_TEST_OUTPUT_DIR) + "/results_carl_" + std::to_string(getpid());
    REQUIRE(eval_create_results_directory(results).has_value());
    REQUIRE(eval_write_results(results, result.rows, setup.num_scenarios, eval_setup_to_yaml(setup), nullptr)
                .has_value());
    std::ifstream csv(results + "/details/episode_metrics.csv");
    std::string header;
    std::getline(csv, header);
    CHECK(header.find("carl/reverse_share") != std::string::npos);
    gpu::device_close(device);
}

// A run trained with the reward at the human's pose (env.human_pose_reward, sim/README.md "The human's pose in log
// replay") is evaluated like any other: the evaluation's env keeps the option, so its rows carry the value head's
// seven columns (all 0: a self-play agent has no logged pose) and the policy loads with the run's extra weight. The
// benchmark's episodes report the evaluation's keys; the option's two keys, and the CaRL mode's four in front of them,
// are "no metric" in every episode, and the results are written all the same.
TEST_CASE(a_run_trained_with_the_human_pose_reward_is_evaluated) {
    const std::string run_dir = std::string(SPC_TEST_OUTPUT_DIR) + "/run_human_pose";
    std::filesystem::remove_all(run_dir);
    std::filesystem::create_directories(run_dir);
    TrainerConfig config;
    config.policy.backbone_activation = Activation::relu;
    config.policy.fp32_heads = false;
    config.extensions.encoder_norm = EncoderNormKind::rms_norm;
    config.extensions.shared_network = true;
    config.env.human_pose_reward = 0.0025;
    REQUIRE(config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_POSE);
    std::ofstream(run_dir + "/config_full.yaml") << config_to_yaml(config, true);
    std::ofstream(run_dir + "/config.yaml") << config_to_yaml(config, false);
    const ParamLayout layout = param_layout(trainer_policy_shape(config, observation_layout(config.env)));
    const auto weight = std::ranges::find_if(layout.tensors, [](const ParamTensor &tensor) {
        return tensor.name.ends_with("critic_head.value_inputs.weight");
    });
    REQUIRE(weight != layout.tensors.end());
    CHECK(weight->shape == (std::vector<int64_t>{256, 8}));
    // a weight that is not 0, so that the columns would count if they were not 0
    std::vector<float> params = policy_init_params(layout, 7);
    for (int64_t i = 0; i < weight->element_count; ++i) params[static_cast<size_t>(weight->offset + i)] = 0.25f;
    auto model = checkpoint_save_model(run_dir, layout, params, 0);
    REQUIRE(model.has_value());
    REQUIRE(checkpoint_copy_file(*model, run_dir + "/final_model.safetensors").has_value());

    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    const EvalSetup setup = trace_setup(trace, run_dir);
    CHECK_EQ(setup.env.human_pose_reward, 0.0025);
    CHECK_EQ(observation_layout(setup.env).critic_feature_count, 7);
    gpu::Device device;
    gpu::device_open(device, 0);
    Policy policy;
    eval_load_policy(device, policy, setup);
    CHECK_EQ(policy.shape.observation.critic_feature_count, 7);
    const EvalRunResult result = eval_run(device, policy, setup, false, {});
    REQUIRE(result.rows.size() == trace.episodes.size());
    for (size_t row = 0; row < result.rows.size(); ++row) {
        const SimLogValues &values = result.rows[row].values;
        REQUIRE(values.count == SIM_LOG_KEY_CAPACITY);
        for (int key = SIM_LOG_KEY_CAPACITY - 14; key < SIM_LOG_KEY_CAPACITY - 6; ++key) {
            CHECK(!std::isnan(values.values[key]));  // the evaluation's keys
        }
        for (int key = SIM_LOG_KEY_CAPACITY - 6; key < SIM_LOG_KEY_CAPACITY; ++key) {
            CHECK(std::isnan(values.values[key]));  // the CaRL mode's shares, and the option's keys in self-play
        }
        CHECK(std::string_view(sim_log_key_name(SIM_LOG_KEY_CAPACITY - 1)) == "human_pose_share");
        for (const golden::EvalTraceField &field : trace.episodes[row].fields) {
            if (field.key == "seed") CHECK_EQ(std::to_string(result.rows[row].seed), field.value);
            if (field.key == "map_name") CHECK_EQ(result.rows[row].map_name, eval_map_name(field.value));
        }
    }
    const std::string results = std::string(SPC_TEST_OUTPUT_DIR) + "/results_human_pose_" + std::to_string(getpid());
    REQUIRE(eval_create_results_directory(results).has_value());
    REQUIRE(eval_write_results(results, result.rows, setup.num_scenarios, eval_setup_to_yaml(setup), nullptr)
                .has_value());
    std::ifstream csv(results + "/details/episode_metrics.csv");
    std::string header, first_row;
    std::getline(csv, header);
    std::getline(csv, first_row);
    CHECK(header.find("human_pose_share") != std::string::npos);
    CHECK(!first_row.empty());
    gpu::device_close(device);
}

