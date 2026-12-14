// The trainer end to end on a tiny configuration with the real simulator: the run directory it writes, bit-exact
// reproducibility of a run (worker threads, GPU reductions and random draws included), and resuming.
#include "comm/comm.hpp"
#include "env/cpu_topology.hpp"
#include "io/safetensors.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/policy_config.hpp"
#include "ppo/trainer.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/fake_wandb_server.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/wait.h>

namespace {

using namespace spc;
namespace fs = std::filesystem;

// 2 workers x 64 agents x 16 steps = 2048 transitions per epoch, minibatches of 512, a 64-wide policy, the eight
// evaluation maps (the 128 training maps take half a minute to load).
constexpr const char *TINY_OVERRIDES[] = {
    "vec.num_envs=2", "env.num_agents=64", "env.map_dir=maps/carla", "env.num_maps=8",
    "env.scenario_length=40", "env.init_step_min_horizon=20", "train.bptt_horizon=16",
    "train.minibatch_size=512", "train.max_minibatch_size=512", "train.checkpoint_interval=2",
    "policy.ego_input_size=64", "policy.partner_input_size=64", "policy.lane_input_size=64",
    "policy.boundary_input_size=64", "policy.traffic_control_input_size=64", "policy.context_input_size=64",
    "policy.backbone_hidden_size=64", "policy.actor_hidden_size=64", "policy.critic_hidden_size=64",
    "runtime.measure_tensor_core_peak=false", "runtime.pin_workers=false", "tb=true",
};

// The reference's design as overrides: config_set_reference_design's seven keys (the defaults are the best
// configuration since 2026-12-01). The tests walk from it to this trainer's design options, as the defaults did before;
// the binary gets it on its command line (run_trainer_binary). the_defaults_train_the_best_configuration_... checks
// that the two agree.
constexpr const char *REFERENCE_DESIGN_OVERRIDES[] = {
    "policy.backbone_activation=gelu", "policy.fp32_heads=true",         "train.tf32=false",
    "extensions.encoder_norm=layer_norm", "extensions.shared_network=false", "extensions.fp8_emulation=disabled",
    "extensions.fp8_kernels=emulated",
};

// The reference's training data and world as overrides: config_set_reference_data's fifteen keys, self-play only, red
// lights by the reference's check, its cars and its wrecks, the critic's whole value at a truncation. The defaults train with log replay since 2026-12-07, which
// needs a scenario store: test_trainer_log_replay.cpp trains them with one.
constexpr const char *REFERENCE_DATA_OVERRIDES[] = {
    "extensions.log_replay=false",            "extensions.red_light_rule=lines",      "env.brake_limit_random_max_mps2=null",
    "env.accel_scale_random_max=null",        "env.wreck_clear_share=0",              "env.steer_limit_random_max_rad=null",
    "env.lateral_limit_random_max_mps2=null", "env.grip_circle=false",                "env.rear_axle_random_max_ratio=null",
    "env.understeer_random_max_s2pm2=null",   "env.steer_lag_random_max_s=null",      "env.accel_lag_random_max_s=null",
    "env.steer_offset_random_max_rad=null",   "env.obs_measured_motion=false",        "extensions.truncation_value_max=null",
};

// The tiny configuration with the reference's design and training data (and Muon, the trainer's only optimizer).
TrainerConfig tiny_config(const std::string &data_dir) {
    TrainerConfig config;
    config_set_reference_design(config);
    config_set_reference_data(config);
    for (const char *override_text : TINY_OVERRIDES) {
        ConfigResult result = config_apply_override(config, override_text);
        if (!result) test::note(result.error());
        REQUIRE(result.has_value());
    }
    config.train.data_dir = data_dir;
    config.run_name = fs::path(data_dir).filename().string();
    REQUIRE(config_validate(config).has_value());
    return config;
}

std::string fresh_dir(const char *name) {
    fs::path path = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / name;
    fs::remove_all(path);
    return path.string();
}

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

int line_count(const std::string &text) { return (int) std::count(text.begin(), text.end(), '\n'); }

void run(TrainerConfig config, int epochs) {
    // maps are addressed relative to this repository (maps/carla)
    setenv("SPC_RESOURCE_ROOT", SPC_REPO_ROOT, 1);
    config.train.stop_after_epochs = epochs;
    Comm comm;
    CHECK_EQ(trainer_run(config, comm), 0);
}

#ifdef SPC_TRAIN_BINARY
struct BinaryRun {
    int exit_code;
    std::string output;
};

// Starts the trainer binary on the tiny configuration for one epoch: for runs that must end with an error, which
// ends the process. extra_overrides: further "section.key=value" arguments. reference_design: the reference's design
// and training data first (as tiny_config), else the defaults' (the best configuration) without log replay.
BinaryRun run_trainer_binary(const std::string &data_dir, const std::string &extra_overrides,
                             bool reference_design = true) {
    std::string command = std::format("SPC_RESOURCE_ROOT='{}' '{}' train", SPC_REPO_ROOT, SPC_TRAIN_BINARY);
    if (reference_design) {
        for (const char *override_text : REFERENCE_DESIGN_OVERRIDES) command += std::format(" {}", override_text);
        for (const char *override_text : REFERENCE_DATA_OVERRIDES) command += std::format(" {}", override_text);
    } else {
        command += " extensions.log_replay=false";
    }
    for (const char *override_text : TINY_OVERRIDES) command += std::format(" {}", override_text);
    const std::string log_path = data_dir + "_binary.log";
    command += std::format(" train.data_dir='{}' run_name={} train.stop_after_epochs=1 {} > '{}' 2>&1", data_dir,
                           fs::path(data_dir).filename().string(), extra_overrides, log_path);
    const int status = std::system(command.c_str());
    return BinaryRun{WIFEXITED(status) ? WEXITSTATUS(status) : -1, read_file(log_path)};
}
#endif

std::string metadata_value(const SafetensorsFile &file, std::string_view key) {
    for (const auto &[metadata_key, value] : file.metadata) {
        if (metadata_key == key) return value;
    }
    return {};
}

}  // namespace

// tests/unit_tests/test_model_flop_utilization.py: test_flop_windows_pool_over_ranks_by_peak_rate and
// test_no_flop_window_without_a_gpu_peak_or_new_agent_steps, with the reference's numbers.
TEST_CASE(flop_windows_pool_over_ranks_by_peak_rate) {
    const PolicyFlops flops{.forward = 2.0, .forward_and_backward = 6.0, .forward_fp8 = 0.0, .forward_and_backward_fp8 = 0.0};
    const TensorCorePeaks peaks{.bf16 = 100.0, .fp8 = 0.0};
    // 20 new agent steps, 5 trained transitions, peak 100 FLOP/s; 1.0 s of rollout and 0.5 s of update in 2 s
    FlopWindow window = trainer_flop_window(20, 5, flops, peaks, 2.0, 1.0, 0.5);
    CHECK_EQ(window.model, 70.0);
    CHECK_EQ(window.peak, 200.0);
    CHECK_EQ(window.rollout_model, 40.0);
    CHECK_EQ(window.rollout_peak, 100.0);
    CHECK_EQ(window.train_model, 30.0);
    CHECK_EQ(window.train_peak, 50.0);
    // a second rank that did the same work on a GPU that spent longer in its rollout
    FlopWindow slower_rank = trainer_flop_window(20, 5, flops, peaks, 2.0, 1.5, 0.5);
    CHECK_EQ(100.0 * (window.model + slower_rank.model) / (window.peak + slower_rank.peak), 35.0);
    CHECK_EQ(100.0 * (window.rollout_model + slower_rank.rollout_model) / (window.rollout_peak + slower_rank.rollout_peak), 32.0);
    CHECK_EQ(100.0 * (window.train_model + slower_rank.train_model) / (window.train_peak + slower_rank.train_peak), 60.0);

    // no window without a measured peak or without new agent steps
    for (FlopWindow empty : {trainer_flop_window(20, 5, flops, TensorCorePeaks{.bf16 = 0.0, .fp8 = 0.0}, 2.0, 1.0, 0.5),
                             trainer_flop_window(0, 5, flops, peaks, 2.0, 1.0, 0.5)}) {
        CHECK_EQ(empty.model, 0.0);
        CHECK_EQ(empty.peak, 0.0);
        CHECK_EQ(empty.rollout_peak, 0.0);
        CHECK_EQ(empty.train_peak, 0.0);
    }
}

// FP8 products count against the FP8 peak (this trainer's, extensions.fp8_kernels: native): with half of each count
// in FP8 at twice the bf16 rate, a transition's forward pass weighs 1 + 0.5 bf16-peak FLOPs instead of 2.
TEST_CASE(fp8_products_count_against_the_fp8_peak) {
    const PolicyFlops mixed{.forward = 2.0, .forward_and_backward = 6.0, .forward_fp8 = 1.0, .forward_and_backward_fp8 = 3.0};
    const TensorCorePeaks peaks{.bf16 = 100.0, .fp8 = 200.0};
    FlopWindow window = trainer_flop_window(20, 5, mixed, peaks, 2.0, 1.0, 0.5);
    CHECK_EQ(window.rollout_model, 20 * 1.5);
    CHECK_EQ(window.train_model, 5 * 4.5);
    CHECK_EQ(window.model, 52.5);
    CHECK_EQ(window.peak, 200.0);  // the bf16 peak's time: the FP8 work was converted into it
    CHECK_EQ(100.0 * window.model / window.peak, 26.25);
    // all of it in FP8: the MFU against the FP8 peak alone
    const PolicyFlops all_fp8{.forward = 2.0, .forward_and_backward = 6.0, .forward_fp8 = 2.0, .forward_and_backward_fp8 = 6.0};
    FlopWindow fp8_only = trainer_flop_window(20, 5, all_fp8, peaks, 2.0, 1.0, 0.5);
    CHECK_EQ(100.0 * fp8_only.model / fp8_only.peak, 100.0 * (20 * 2.0 + 5 * 6.0) / (200.0 * 2.0));
    // without FP8 products the FP8 peak changes nothing
    const PolicyFlops bf16_only{.forward = 2.0, .forward_and_backward = 6.0, .forward_fp8 = 0.0, .forward_and_backward_fp8 = 0.0};
    CHECK_EQ(trainer_flop_window(20, 5, bf16_only, peaks, 2.0, 1.0, 0.5).model, 70.0);
    // FP4 products (an NVFP4 trunk) count against the FP4 peak: of the forward's 2 FLOPs one in FP4 at four times the
    // bf16 rate, of forward + backward's 6 two in FP4 and one in FP8
    const PolicyFlops with_fp4{.forward = 2.0, .forward_and_backward = 6.0, .forward_fp8 = 0.0, .forward_and_backward_fp8 = 1.0,
                               .forward_fp4 = 1.0, .forward_and_backward_fp4 = 2.0};
    const TensorCorePeaks three_peaks{.bf16 = 100.0, .fp8 = 200.0, .fp4 = 400.0};
    FlopWindow fp4_window = trainer_flop_window(20, 5, with_fp4, three_peaks, 2.0, 1.0, 0.5);
    CHECK_EQ(fp4_window.rollout_model, 20 * (1.0 + 0.25));
    CHECK_EQ(fp4_window.train_model, 5 * (3.0 + 0.5 + 0.5));
    CHECK_EQ(fp4_window.peak, 200.0);
}

TEST_CASE(the_automatic_env_batch_of_the_collectors_is_about_16384_agents_and_at_least_two_batches) {
    auto batch_of = [](const char *workers, const char *agents, const char *batch) {
        TrainerConfig config;
        CHECK(config.runtime.collection == Collection::collectors);  // the default
        for (std::string text : {std::string("vec.num_envs=") + workers, std::string("env.num_agents=") + agents,
                                 std::string("vec.batch_size=") + batch}) {
            REQUIRE(config_apply_override(config, text).has_value());
        }
        // cores and pinning do not enter the collectors' rule
        CHECK_EQ(trainer_workers_per_batch(config, true, 1), trainer_workers_per_batch(config, false, 0));
        return trainer_workers_per_batch(config, false, 0);
    };
    CHECK_EQ(batch_of("128", "1024", "auto"), 16);  // run 85: 8 batches of 16,384 agents
    CHECK_EQ(batch_of("64", "1024", "auto"), 16);   // production: 4 batches
    CHECK_EQ(batch_of("16", "1024", "auto"), 8);    // the dev PC: two batches, not one of 16
    CHECK_EQ(batch_of("128", "512", "auto"), 32);
    CHECK_EQ(batch_of("128", "4096", "auto"), 4);
    CHECK_EQ(batch_of("128", "65536", "auto"), 1);  // one worker is already more than the target
    CHECK_EQ(batch_of("6", "1024", "auto"), 3);
    CHECK_EQ(batch_of("10", "2048", "auto"), 5);    // 8 does not divide 10: the next smaller divisor of the workers
    CHECK_EQ(batch_of("1", "1024", "auto"), 1);
    CHECK_EQ(batch_of("2", "12", "auto"), 1);
    CHECK_EQ(batch_of("64", "1024", "32"), 32);     // an explicit value is taken as it is
}

TEST_CASE(the_automatic_env_batch_of_the_driver_is_a_quarter_of_the_workers_for_large_batches_or_few_cores) {
    auto batch_of = [](const char *workers, const char *agents, const char *batch, bool pinned, int cores) {
        TrainerConfig config;
        config.runtime.collection = Collection::driver;
        for (std::string text : {std::string("vec.num_envs=") + workers, std::string("env.num_agents=") + agents,
                                 std::string("vec.batch_size=") + batch}) {
            REQUIRE(config_apply_override(config, text).has_value());
        }
        return trainer_workers_per_batch(config, pinned, cores);
    };
    // production: 64 workers of 1,024 agents; a quarter is 16,384 agents
    CHECK_EQ(batch_of("64", "1024", "auto", true, 32), 16);
    CHECK_EQ(batch_of("64", "1024", "auto", false, 0), 16);
    // the dev PC's 16 workers: a quarter would be 4,096 agents, so half unless cores are short
    CHECK_EQ(batch_of("16", "1024", "auto", false, 0), 8);
    CHECK_EQ(batch_of("16", "1024", "auto", true, 8), 8);
    CHECK_EQ(batch_of("16", "1024", "auto", true, 7), 4);
    // worker counts that four does not divide keep the reference's half; one worker is its own batch
    CHECK_EQ(batch_of("6", "1024", "auto", true, 1), 3);
    CHECK_EQ(batch_of("1", "1024", "auto", false, 0), 1);
    // an explicit value is taken as it is
    CHECK_EQ(batch_of("64", "1024", "32", true, 2), 32);
}

TEST_CASE(a_run_writes_its_directory_and_is_reproducible_bit_for_bit) {
    std::string first_dir = fresh_dir("trainer_first"), second_dir = fresh_dir("trainer_second");
    run(tiny_config(first_dir), 3);
    run(tiny_config(second_dir), 3);

    for (const char *name : {"config.yaml", "config_full.yaml", "metrics.jsonl", "trainer_state.safetensors",
                             "final_model.safetensors", "models/model_opengigaflow_000003.safetensors"}) {
        if (!fs::exists(first_dir + "/" + name)) test::note(std::format("missing {}", name));
        CHECK(fs::exists(first_dir + "/" + name));
    }
    // the epoch-2 checkpoint was replaced by the final one
    CHECK(!fs::exists(first_dir + "/models/model_opengigaflow_000002.safetensors"));
    bool has_event_file = false;
    for (const fs::directory_entry &entry : fs::directory_iterator(first_dir)) {
        has_event_file |= entry.path().filename().string().starts_with("events.out.tfevents.");
    }
    CHECK(has_event_file);

    // one metrics line per epoch, with the reference's metric names, CaRL's discounted_returns and our value_mean
    std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *key : {"\"SPS\"", "\"learning_rate\"", "\"losses/policy_loss\"", "\"losses/value_loss\"",
                            "\"losses/entropy\"", "\"losses/approx_kl\"", "\"losses/clipfrac\"",
                            "\"losses/explained_variance\"", "\"losses/masked_fraction\"", "\"losses/ema_max\"",
                            "\"losses/kept_fraction\"", "\"losses/actor_grad_norm\"", "\"losses/critic_grad_norm\"",
                            "\"losses/discounted_returns\"", "\"losses/value_mean\""}) {
        if (metrics.find(key) == std::string::npos) test::note(std::format("metrics.jsonl has no {}", key));
        CHECK(metrics.find(key) != std::string::npos);
    }

    // the saved config is one the reference can read (no runtime section) and loads back unchanged
    std::string saved_yaml = read_file(first_dir + "/config.yaml");
    CHECK(saved_yaml.find("runtime:") == std::string::npos);
    TrainerConfig reloaded;
    REQUIRE(config_load_yaml_file(reloaded, first_dir + "/config.yaml").has_value());
    CHECK_EQ(reloaded.vec.num_envs, 2);
    CHECK_EQ(reloaded.policy.backbone_hidden_size, 64);
    CHECK_EQ(config_to_yaml(reloaded, false), saved_yaml);

    // counters of the trainer state
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "3");
    CHECK_EQ(metadata_value(*state, "global_step"), std::to_string(3 * 2 * 64 * 16));
    CHECK_EQ(metadata_value(*state, "state_version"), TRAINER_STATE_VERSION);

    // same seed, same machine: the second run's final model has identical bytes
    std::string first_model = read_file(first_dir + "/final_model.safetensors");
    std::string second_model = read_file(second_dir + "/final_model.safetensors");
    CHECK(first_model.size() > 100000);
    CHECK(first_model == second_model);
    // and training changed the model: it is not the initial one of another seed's run
    TrainerConfig other_seed = tiny_config(fresh_dir("trainer_other_seed"));
    other_seed.train.seed = 43;
    run(other_seed, 1);
    CHECK(read_file(other_seed.train.data_dir + "/final_model.safetensors") != first_model);
}

// Both collection modes collect the same data: collectors (every env batch on its own thread and CUDA streams)
// and the driver that serves the batches in turn. With the same batch size the forward passes have the same
// shape and the draws are keyed by agent and step: the trained models are identical byte for byte, however the
// threads were scheduled.
TEST_CASE(every_collection_mode_trains_the_same_model) {
    struct Variant {
        const char *name;
        Collection collection;
        std::vector<const char *> overrides;
    };
    const std::vector<Variant> variants = {
        {"trainer_driver", Collection::driver, {}},
        {"trainer_collectors", Collection::collectors, {}},
        // another schedule of the GPU: one batch at a time, no batch ahead of the others
        {"trainer_collectors_strict", Collection::collectors, {"runtime.collector_gpu_slots=1", "runtime.collector_lead_steps=0"}},
        // batches that may run far ahead of each other
        {"trainer_collectors_free", Collection::collectors, {"runtime.collector_gpu_slots=4", "runtime.collector_lead_steps=8"}},
        // a profiled epoch serves the batches one after the other
        {"trainer_collectors_profiled", Collection::collectors, {"runtime.profile_interval_epochs=1"}},
    };
    for (const char *workers_per_batch : {"1", "2"}) {
        std::vector<std::string> models;
        for (const Variant &variant : variants) {
            TrainerConfig config = tiny_config(fresh_dir(variant.name));
            REQUIRE(config_apply_override(config, "vec.num_envs=4").has_value());
            REQUIRE(config_apply_override(config, std::string("vec.batch_size=") + workers_per_batch).has_value());
            config.runtime.collection = variant.collection;
            for (const char *text : variant.overrides) REQUIRE(config_apply_override(config, text).has_value());
            REQUIRE(config_validate(config).has_value());
            run(config, 3);
            models.push_back(read_file(config.train.data_dir + "/final_model.safetensors"));
            CHECK(models.back().size() > 100000);
            // the utilisation metrics of the rollout are logged in every mode
            std::string metrics = read_file(config.train.data_dir + "/metrics.jsonl");
            CHECK(metrics.find("\"profile/rollout_cpu_utilization\"") != std::string::npos);
            CHECK(metrics.find("\"profile/rollout_gpu_busy_fraction\"") != std::string::npos);
            // one rank: it is the slowest and the fastest, with the mean's time
            for (const char *line_start = metrics.c_str(); *line_start != '\0';) {
                const std::string line(line_start, std::strcspn(line_start, "\n"));
                line_start += line.size() + (line_start[line.size()] == '\n' ? 1 : 0);
                auto number = [&](const char *key) {
                    const size_t at = line.find(std::string("\"") + key + "\":");
                    REQUIRE(at != std::string::npos);
                    return std::stod(line.substr(at + std::strlen(key) + 3));
                };
                CHECK_EQ(number("profile/rollout_slowest_rank"), 0.0);
                CHECK(std::fabs(number("profile/rollout_seconds_fastest_rank") - number("profile/rollout_seconds_slowest_rank")) < 1e-9);
                CHECK(std::fabs(number("profile/rollout_seconds") - number("profile/rollout_seconds_slowest_rank")) < 2e-6);
            }
        }
        for (size_t variant_idx = 1; variant_idx < variants.size(); ++variant_idx) {
            if (models[variant_idx] != models[0]) {
                test::note(std::format("batch size {}: {} differs from the driver", workers_per_batch, variants[variant_idx].name));
            }
            CHECK(models[variant_idx] == models[0]);
        }
    }
}

// Not in the reference (runtime.worker_executors, on by default): with pinned workers, executor threads, one per
// hardware thread, run the workers' steps instead of one thread per worker. The collected data is the same, so the
// trained model is the same byte for byte, with the collectors and with the driver.
TEST_CASE(worker_executors_train_the_model_of_worker_threads) {
    for (Collection collection : {Collection::collectors, Collection::driver}) {
        std::vector<std::string> models;
        for (bool executors : {false, true}) {
            TrainerConfig config = tiny_config(fresh_dir(executors ? "trainer_worker_executors" : "trainer_worker_threads"));
            REQUIRE(config_apply_override(config, "vec.num_envs=4").has_value());
            REQUIRE(config_apply_override(config, "vec.batch_size=2").has_value());
            REQUIRE(config_apply_override(config, "runtime.pin_workers=true").has_value());
            config.runtime.collection = collection;
            if (!executors) REQUIRE(config_apply_override(config, "runtime.worker_executors=false").has_value());
            CHECK_EQ(config.runtime.worker_executors, executors);  // executors are the default
            REQUIRE(config_validate(config).has_value());
            run(config, 3);
            models.push_back(read_file(config.train.data_dir + "/final_model.safetensors"));
            CHECK(models.back().size() > 100000);
        }
        CHECK(models[0] == models[1]);
    }
}

// runtime.deterministic: pinned workers take their places cache domain after cache domain, and the model is the one
// of a run whose workers are not pinned, whatever the CPUs are. Without it the maps follow the cache domains, and the
// pinned default trains another model wherever that deals the maps to other workers than the worker index does.
TEST_CASE(deterministic_trains_the_model_of_unpinned_workers) {
    constexpr int WORKERS = 4;
    struct Variant {
        const char *name;
        std::vector<const char *> overrides;
    };
    const Variant variants[] = {
        {"trainer_unpinned", {"runtime.pin_workers=false"}},
        {"trainer_deterministic", {"runtime.pin_workers=true", "runtime.deterministic=true"}},
        {"trainer_deterministic_threads",
         {"runtime.pin_workers=true", "runtime.deterministic=true", "runtime.worker_executors=false"}},
        {"trainer_pinned_default", {"runtime.pin_workers=true"}},
    };
    std::vector<std::string> models;
    int map_count = 0;
    for (const Variant &variant : variants) {
        TrainerConfig config = tiny_config(fresh_dir(variant.name));
        REQUIRE(config_apply_override(config, std::format("vec.num_envs={}", WORKERS)).has_value());
        REQUIRE(config_apply_override(config, "vec.batch_size=2").has_value());
        for (const char *override_text : variant.overrides) REQUIRE(config_apply_override(config, override_text).has_value());
        REQUIRE(config.runtime.dedicated_maps);
        REQUIRE(config_validate(config).has_value());
        map_count = config.env.num_maps;
        run(config, 3);
        models.push_back(read_file(config.train.data_dir + "/final_model.safetensors"));
        CHECK(models.back().size() > 100000);
    }
    CHECK(models[1] == models[0]);
    CHECK(models[2] == models[0]);

    // The pinned default: its pool deals the maps to the workers in the order of their cache domains
    // (dedicated_map_shares on the plan's shares, env_pool_create), and in the reference's places neighbouring
    // workers sit in different domains. That is the deal of an unpinned pool only where the domains' order is the
    // workers' own: on one domain, and with a domain per worker (these four workers on a cluster node, whose NUMA
    // node has fifteen domains). On two domains (the dev PC) workers 0 and 2 share the first one and get the maps
    // that workers 0 and 1 have without pinning: another model.
    // The trainer binds the thread that runs it to its GPU's NUMA node and leaves it bound
    // (bind_process_to_gpu_numa_node), so the CPUs read here are the ones every pool above was planned on.
    const WorkerPinningPlan plan = plan_worker_pinning(read_cpu_cores(current_thread_affinity()), WORKERS,
                                                       DriverCore::shared, WorkerAffinity::cache_domain);
    const std::vector<CacheDomainShare> pinned_deal = dedicated_map_shares(plan.worker_shares, WORKERS, map_count, 0, 1);
    const std::vector<CacheDomainShare> unpinned_deal = dedicated_map_shares({}, WORKERS, map_count, 0, 1);
    bool same_deal = true;
    std::string pinned_text;
    for (size_t worker = 0; worker < (size_t) WORKERS; ++worker) {
        same_deal &= pinned_deal[worker].start == unpinned_deal[worker].start
                     && pinned_deal[worker].end == unpinned_deal[worker].end;
        pinned_text += std::format("{}{:.0f}", worker == 0 ? "" : ", ", std::floor(pinned_deal[worker].start * map_count));
    }
    std::set<std::string> domains;
    for (const CpuCore &core : read_cpu_cores(current_thread_affinity())) domains.insert(core.cache_domain);
    test::note(std::format("{} cache domains: the pinned default gives workers 0 to {} the maps from position {} on, {}",
                           domains.size(), WORKERS - 1, pinned_text,
                           same_deal ? "as without pinning: the same model" : "not as without pinning: another model"));
    CHECK_EQ(models[3] == models[0], same_deal);
}

// The simulator peak is measured with an env pool of its own before the trainer creates its pool: the training
// must not notice it.
TEST_CASE(measuring_the_simulator_peak_logs_the_utilisation_and_leaves_the_model_unchanged) {
    std::string models[2];
    const char *names[2] = {"trainer_without_peak", "trainer_with_peak"};
    for (int variant = 0; variant < 2; ++variant) {
        TrainerConfig config = tiny_config(fresh_dir(names[variant]));
        if (variant == 1) REQUIRE(config_apply_override(config, "runtime.measure_simulator_peak_seconds=0.2").has_value());
        REQUIRE(config_validate(config).has_value());
        run(config, 2);
        models[variant] = read_file(config.train.data_dir + "/final_model.safetensors");
        CHECK(models[variant].size() > 100000);
        const std::string metrics = read_file(config.train.data_dir + "/metrics.jsonl");
        const size_t at = metrics.find("\"profile/rollout_simulator_utilization\":");
        CHECK_EQ(at != std::string::npos, variant == 1);
        if (at != std::string::npos) {
            // a rollout cannot deliver much more than the free-running simulator (the two are short measurements
            // on a shared machine, so the bound is loose), and it delivers something
            const double utilization = std::stod(metrics.substr(at + std::strlen("\"profile/rollout_simulator_utilization\":")));
            CHECK(utilization > 0.0);
            CHECK(utilization < 3.0);
        }
    }
    CHECK(models[1] == models[0]);
    TrainerConfig config = tiny_config(fresh_dir("trainer_negative_peak_seconds"));
    CHECK(!config_apply_override(config, "runtime.measure_simulator_peak_seconds=-1").has_value()
          || !config_validate(config).has_value());
}

TEST_CASE(a_relaunched_run_resumes_from_its_trainer_state) {
    std::string dir = fresh_dir("trainer_resume");
    run(tiny_config(dir), 2);
    auto before = safetensors_read(dir + "/trainer_state.safetensors");
    REQUIRE(before.has_value());
    CHECK_EQ(metadata_value(*before, "epoch"), "2");
    std::string optimizer_steps_before = metadata_value(*before, "optimizer_step_count");
    std::string model_before = read_file(dir + "/final_model.safetensors");

    run(tiny_config(dir), 1);  // same directory: continues at epoch 2 and stops after one more epoch
    auto after = safetensors_read(dir + "/trainer_state.safetensors");
    REQUIRE(after.has_value());
    CHECK_EQ(metadata_value(*after, "epoch"), "3");
    CHECK_EQ(metadata_value(*after, "global_step"), std::to_string(3 * 2 * 64 * 16));
    CHECK(std::stoll(metadata_value(*after, "optimizer_step_count")) > std::stoll(optimizer_steps_before));
    CHECK(fs::exists(dir + "/models/model_opengigaflow_000003.safetensors"));
    CHECK(!fs::exists(dir + "/models/model_opengigaflow_000002.safetensors"));
    CHECK_EQ(line_count(read_file(dir + "/metrics.jsonl")), 3);  // appended to, not overwritten
    CHECK(read_file(dir + "/final_model.safetensors") != model_before);
}

// The mark of a finished run (TRAINING_FINISHED_FILE_NAME, trainer.hpp), by which tools/cluster_train.sbatch decides
// to evaluate: a run stopped before its last step exits 0 too and has none; one that reached it has it; a run that
// starts in the directory again, here with a larger total, removes it until it reaches its own last step.
TEST_CASE(only_a_run_that_reached_its_last_step_leaves_the_mark_of_a_finished_run) {
    const std::string dir = fresh_dir("trainer_finished_mark");
    const std::string mark = dir + "/" + TRAINING_FINISHED_FILE_NAME;
    constexpr int64_t epoch_steps = 2 * 64 * 16;  // 2 workers x 64 agents x 16 steps
    TrainerConfig config = tiny_config(dir);
    config.train.total_timesteps = 3 * epoch_steps;
    run(config, 2);  // stop_after_epochs ends it at epoch 2 of 3
    CHECK(fs::exists(dir + "/final_model.safetensors"));
    CHECK(!fs::exists(mark));
    run(config, 5);  // resumes at epoch 2 and reaches the last step at epoch 3, before stop_after_epochs
    REQUIRE(fs::exists(mark));
    const std::string mark_text = read_file(mark);
    CHECK_EQ(mark_text, std::format("epoch 3, global step {} of {} (rank 0), final model final_model.safetensors\n",
                                    3 * epoch_steps, 3 * epoch_steps));
    // started again when finished (a job requeued while it evaluates): no epoch, the same model, the mark again
    const std::string final_model = read_file(dir + "/final_model.safetensors");
    run(config, 5);
    CHECK_EQ(read_file(mark), mark_text);
    CHECK(read_file(dir + "/final_model.safetensors") == final_model);
    CHECK_EQ(line_count(read_file(dir + "/metrics.jsonl")), 3);
    config.train.total_timesteps = 5 * epoch_steps;
    run(config, 1);  // epoch 4 of 5
    CHECK(!fs::exists(mark));
}

// The second network design (ReLU trunk, RMSNorm encoders) through the whole trainer: it trains, is reproducible
// bit for bit, resumes, and its files cannot be continued with another design.
TEST_CASE(the_second_network_design_trains_reproducibly_and_keeps_its_design) {
    auto second_design = [](const std::string &dir) {
        TrainerConfig config = tiny_config(dir);
        REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
        REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
        REQUIRE(config_validate(config).has_value());
        return config;
    };
    std::string first_dir = fresh_dir("trainer_design2_first"), second_dir = fresh_dir("trainer_design2_second");
    run(second_design(first_dir), 3);
    run(second_design(second_dir), 3);
    const std::string first_model = read_file(first_dir + "/final_model.safetensors");
    CHECK(first_model.size() > 100000);
    CHECK(first_model == read_file(second_dir + "/final_model.safetensors"));

    // the losses are finite and the model moved away from its initial weights
    const std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
        if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("metrics.jsonl has a '{}'", not_a_number));
        CHECK(metrics.find(not_a_number) == std::string::npos);
    }
    CHECK(metrics.find("\"losses/policy_loss\":") != std::string::npos);
    TrainerConfig one_epoch = second_design(fresh_dir("trainer_design2_one_epoch"));
    run(one_epoch, 1);
    CHECK(read_file(one_epoch.train.data_dir + "/final_model.safetensors") != first_model);

    // the model file: no norm biases, and the design in the metadata; the full config names both keys, the
    // reference's config only its own
    auto model = safetensors_read(first_dir + "/final_model.safetensors");
    REQUIRE(model.has_value());
    CHECK_EQ(metadata_value(*model, "design.trunk_activation"), "relu");
    CHECK_EQ(metadata_value(*model, "design.encoder_norm"), "rms_norm");
    CHECK(model->find("actor_backbone.lane_encoder.1.weight") != nullptr);
    CHECK(model->find("actor_backbone.lane_encoder.1.bias") == nullptr);
    CHECK(read_file(first_dir + "/config_full.yaml").find("encoder_norm: rms_norm") != std::string::npos);
    const std::string reference_yaml = read_file(first_dir + "/config.yaml");
    CHECK(reference_yaml.find("backbone_activation: relu") != std::string::npos);
    CHECK(reference_yaml.find("extensions:") == std::string::npos);

    // a relaunch with the same design continues the run
    run(second_design(first_dir), 1);
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");

#ifdef SPC_TRAIN_BINARY
    // Refused, each with a message that names the design: a relaunch with the reference design in the same
    // directory; the reference design started from this design's model; and a GELU trunk started from a ReLU
    // trunk's model, whose tensors are the same.
    auto refused = [](const BinaryRun &binary_run, std::string_view design_key) {
        const bool names_the_design = binary_run.output.find(design_key) != std::string::npos;
        if (binary_run.exit_code == 0 || !names_the_design) test::note(binary_run.output);
        return binary_run.exit_code != 0 && names_the_design;
    };
    CHECK(refused(run_trainer_binary(first_dir, ""), "design."));
    CHECK(refused(run_trainer_binary(fresh_dir("trainer_design2_wrong_start"),
                                     std::format("load_model_path='{}/final_model.safetensors'", first_dir)),
                  "design."));
    TrainerConfig relu_only = tiny_config(fresh_dir("trainer_relu_only"));
    REQUIRE(config_apply_override(relu_only, "policy.backbone_activation=relu").has_value());
    run(relu_only, 1);
    CHECK(refused(run_trainer_binary(fresh_dir("trainer_gelu_from_relu"),
                                     std::format("load_model_path='{}/final_model.safetensors'", relu_only.train.data_dir)),
                  "design.trunk_activation"));
    // and the directory of the refused relaunch still holds the run of the second design
    auto untouched = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(untouched.has_value());
    CHECK_EQ(metadata_value(*untouched, "epoch"), "4");
    CHECK_EQ(metadata_value(*untouched, "design.encoder_norm"), "rms_norm");
#endif
}

// bf16 heads (policy.fp32_heads=false) on top of the second design through the whole trainer: it trains, is
// reproducible bit for bit, differs from the float32 heads, resumes, and cannot be continued with float32 heads.
TEST_CASE(bf16_heads_train_reproducibly_and_keep_their_precision) {
    auto bf16_heads = [](const std::string &dir, bool fp32_heads = false) {
        TrainerConfig config = tiny_config(dir);
        REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
        REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
        REQUIRE(config_apply_override(config, fp32_heads ? "policy.fp32_heads=true" : "policy.fp32_heads=false").has_value());
        // the reference's rule: bf16 heads go with train.tf32=true (config_validate)
        REQUIRE(config_apply_override(config, fp32_heads ? "train.tf32=false" : "train.tf32=true").has_value());
        REQUIRE(config_validate(config).has_value());
        return config;
    };
    std::string first_dir = fresh_dir("trainer_bf16_heads_first"), second_dir = fresh_dir("trainer_bf16_heads_second");
    run(bf16_heads(first_dir), 3);
    run(bf16_heads(second_dir), 3);
    const std::string first_model = read_file(first_dir + "/final_model.safetensors");
    CHECK(first_model.size() > 100000);
    CHECK(first_model == read_file(second_dir + "/final_model.safetensors"));

    const std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
        if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("metrics.jsonl has a '{}'", not_a_number));
        CHECK(metrics.find(not_a_number) == std::string::npos);
    }
    CHECK(metrics.find("\"losses/policy_loss\":") != std::string::npos);

    // the same run with float32 heads gives another model (the heads' rounding is part of every step), with the
    // same tensors
    std::string float32_dir = fresh_dir("trainer_bf16_heads_float32");
    run(bf16_heads(float32_dir, true), 3);
    auto model = safetensors_read(first_dir + "/final_model.safetensors");
    auto float32_model = safetensors_read(float32_dir + "/final_model.safetensors");
    REQUIRE(model.has_value() && float32_model.has_value());
    CHECK(first_model != read_file(float32_dir + "/final_model.safetensors"));
    CHECK_EQ(model->tensors.size(), float32_model->tensors.size());
    CHECK_EQ(metadata_value(*model, "design.head_precision"), "bfloat16");
    CHECK_EQ(metadata_value(*float32_model, "design.head_precision"), "float32");
    // the reference's own key: it is in the config.yaml an evaluation reads
    CHECK(read_file(first_dir + "/config.yaml").find("fp32_heads: false") != std::string::npos);

    // a relaunch with the same setting continues the run
    run(bf16_heads(first_dir), 1);
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");
    CHECK_EQ(metadata_value(*state, "design.head_precision"), "bfloat16");

#ifdef SPC_TRAIN_BINARY
    // refused with a message that names the setting: a relaunch of that directory with float32 heads
    const BinaryRun relaunch = run_trainer_binary(
        first_dir, "policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=true");
    const bool refused = relaunch.exit_code != 0 && relaunch.output.find("design.head_precision") != std::string::npos;
    if (!refused) test::note(relaunch.output);
    CHECK(refused);
#endif
}

// The defaults (since 2026-12-01 the best configuration: the second design with bf16 heads and one shared network,
// native FP8, Muon) through the whole trainer: a run trains reproducibly, writes its design and settings, keeps
// Muon's momentum in the first moments of the hidden matrices (their second moments zero), records its optimizer and
// continues on a relaunch. The trainer state of an AdamW run (the setting extensions.optimizer=adamw until
// 2026-12-01) is refused, and REFERENCE_DESIGN_OVERRIDES are config_set_reference_design's design.
TEST_CASE(the_defaults_train_the_best_configuration_with_muon_reproducibly) {
    {
        TrainerConfig by_overrides, by_call;
        for (const char *override_text : REFERENCE_DESIGN_OVERRIDES) {
            REQUIRE(config_apply_override(by_overrides, override_text).has_value());
        }
        config_set_reference_design(by_call);
        CHECK(config_to_yaml(by_overrides, true) == config_to_yaml(by_call, true));
        for (const char *override_text : REFERENCE_DATA_OVERRIDES) {
            REQUIRE(config_apply_override(by_overrides, override_text).has_value());
        }
        config_set_reference_data(by_call);
        CHECK(config_to_yaml(by_overrides, true) == config_to_yaml(by_call, true));
    }
    // the defaults without log replay, which needs a store (test_trainer_log_replay.cpp trains them with it), so with
    // red lights by lane
    auto defaults = [](const std::string &dir) {
        TrainerConfig config;
        config.extensions.log_replay = false;
        for (const char *override_text : TINY_OVERRIDES) {
            REQUIRE(config_apply_override(config, override_text).has_value());
        }
        config.train.data_dir = dir;
        config.run_name = fs::path(dir).filename().string();
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        return config;
    };
    const std::string first_dir = fresh_dir("trainer_defaults_first");
    const std::string second_dir = fresh_dir("trainer_defaults_second");
    run(defaults(first_dir), 3);
    run(defaults(second_dir), 3);
    const std::string first_model = read_file(first_dir + "/final_model.safetensors");
    CHECK(first_model.size() > 100000);
    CHECK(first_model == read_file(second_dir + "/final_model.safetensors"));
    const std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
        if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("metrics.jsonl has a '{}'", not_a_number));
        CHECK(metrics.find(not_a_number) == std::string::npos);
    }
    CHECK(metrics.find("\"losses/policy_loss\":") != std::string::npos);

    // the design in the model file; the settings in config_full.yaml, which has no optimizer setting any more
    auto model = safetensors_read(first_dir + "/final_model.safetensors");
    REQUIRE(model.has_value());
    CHECK_EQ(metadata_value(*model, "design.trunk_activation"), "relu");
    CHECK_EQ(metadata_value(*model, "design.encoder_norm"), "rms_norm");
    CHECK_EQ(metadata_value(*model, "design.head_precision"), "bfloat16");
    CHECK_EQ(metadata_value(*model, "design.shared_network"), "true");
    const std::string full_yaml = read_file(first_dir + "/config_full.yaml");
    CHECK(full_yaml.find("  shared_network: true\n  fp8_emulation: all\n  fp8_gradient_format: e5m2\n"
                         "  fp8_kernels: native\n  fp8_scaling: tensor_sticky\n  muon_momentum: 0.98\n")
          != std::string::npos);
    CHECK(full_yaml.find("optimizer") == std::string::npos);

    // Muon's momentum in the first moments of the hidden matrices, their second moments zero
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "optimizer"), "muon");
    for (const char *name : {"actor_backbone.backbone.1.weight", "critic_head.0.weight", "actor_backbone.lane_encoder.3.weight"}) {
        const TensorEntry *first = state->find(std::string("adam_first_moment/") + name);
        const TensorEntry *second = state->find(std::string("adam_second_moment/") + name);
        REQUIRE(first != nullptr && second != nullptr);
        std::span<const float> momentum = tensor_entry_as_span<float>(*first, "F32");
        std::span<const float> second_moment = tensor_entry_as_span<float>(*second, "F32");
        CHECK(std::any_of(momentum.begin(), momentum.end(), [](float value) { return value != 0.0f; }));
        CHECK(std::all_of(second_moment.begin(), second_moment.end(), [](float value) { return value == 0.0f; }));
    }

    // a relaunch continues the run
    run(defaults(first_dir), 1);
    state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");
#ifdef SPC_TRAIN_BINARY
    // the trainer state of an AdamW run (this one, recorded as AdamW's) is refused with a message that names both
    // optimizers, and stays as it was
    const std::string adamw_dir = fresh_dir("trainer_defaults_adamw_state");
    fs::create_directories(adamw_dir);
    std::vector<std::pair<std::string, std::string>> adamw_metadata;
    for (std::pair<std::string, std::string> entry : state->metadata) {
        if (entry.first == "optimizer") entry.second = "adamw";
        adamw_metadata.push_back(std::move(entry));
    }
    REQUIRE(safetensors_write(adamw_dir + "/trainer_state.safetensors", state->tensors, adamw_metadata).has_value());
    const BinaryRun relaunch = run_trainer_binary(adamw_dir, "", false);
    const bool refused = relaunch.exit_code != 0 &&
                         relaunch.output.find("holds the state of the optimizer adamw, not muon") != std::string::npos;
    if (!refused) test::note(relaunch.output);
    CHECK(refused);
    auto untouched = safetensors_read(adamw_dir + "/trainer_state.safetensors");
    REQUIRE(untouched.has_value());
    CHECK_EQ(metadata_value(*untouched, "epoch"), "4");
    CHECK_EQ(metadata_value(*untouched, "optimizer"), "adamw");
#endif
}

// One backbone for actor and critic (extensions.shared_network=true) on top of the second design with bf16 heads,
// through the whole trainer: it trains, is reproducible bit for bit, writes its one backbone once, resumes, starts a
// new run from its model file, and is not exchanged with a run of two backbones.
TEST_CASE(a_shared_network_trains_reproducibly_and_keeps_its_one_backbone) {
    auto bf16_heads = [](const std::string &dir, bool shared_network = true) {
        TrainerConfig config = tiny_config(dir);
        REQUIRE(config_apply_override(config, "policy.backbone_activation=relu").has_value());
        REQUIRE(config_apply_override(config, "extensions.encoder_norm=rms_norm").has_value());
        REQUIRE(config_apply_override(config, "policy.fp32_heads=false").has_value());
        REQUIRE(config_apply_override(config, "train.tf32=true").has_value());
        if (shared_network) REQUIRE(config_apply_override(config, "extensions.shared_network=true").has_value());
        REQUIRE(config_validate(config).has_value());
        return config;
    };
    std::string first_dir = fresh_dir("trainer_shared_first"), second_dir = fresh_dir("trainer_shared_second");
    run(bf16_heads(first_dir), 3);
    run(bf16_heads(second_dir), 3);
    const std::string first_model = read_file(first_dir + "/final_model.safetensors");
    CHECK(first_model.size() > 100000);
    CHECK(first_model == read_file(second_dir + "/final_model.safetensors"));

    const std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
        if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("metrics.jsonl has a '{}'", not_a_number));
        CHECK(metrics.find(not_a_number) == std::string::npos);
    }
    CHECK(metrics.find("\"losses/policy_loss\":") != std::string::npos);
    CHECK(metrics.find("\"losses/value_loss\":") != std::string::npos);

    // the same run with two networks: another model, and the critic's backbone on top of the shared run's tensors
    std::string two_dir = fresh_dir("trainer_shared_two_networks");
    run(bf16_heads(two_dir, false), 3);
    auto model = safetensors_read(first_dir + "/final_model.safetensors");
    auto two_model = safetensors_read(two_dir + "/final_model.safetensors");
    REQUIRE(model.has_value() && two_model.has_value());
    CHECK(first_model != read_file(two_dir + "/final_model.safetensors"));
    size_t critic_backbone_tensors = 0;
    for (const TensorEntry &entry : two_model->tensors) critic_backbone_tensors += entry.name.starts_with("critic_backbone.");
    CHECK(critic_backbone_tensors > 0);
    CHECK_EQ(model->tensors.size() + critic_backbone_tensors, two_model->tensors.size());
    for (const TensorEntry &entry : model->tensors) {
        CHECK(!entry.name.starts_with("critic_backbone."));
        CHECK(two_model->find(entry.name) != nullptr);
    }
    CHECK_EQ(metadata_value(*model, "design.shared_network"), "true");
    CHECK_EQ(metadata_value(*two_model, "design.shared_network"), "false");
    // the setting is this trainer's own: config_full.yaml has it, config.yaml (the reference's keys) does not
    CHECK(read_file(first_dir + "/config_full.yaml").find("  shared_network: true\n") != std::string::npos);
    CHECK(read_file(two_dir + "/config_full.yaml").find("  shared_network: false\n") != std::string::npos);
    CHECK(read_file(first_dir + "/config.yaml").find("shared_network") == std::string::npos);

    // a relaunch with the same setting continues the run
    run(bf16_heads(first_dir), 1);
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");
    CHECK_EQ(metadata_value(*state, "design.shared_network"), "true");
    for (const TensorEntry &entry : state->tensors) CHECK(entry.name.find("critic_backbone.") == std::string::npos);
    CHECK(read_file(first_dir + "/final_model.safetensors") != first_model);

    // its model file starts a new shared run, with the optimiser state next to it
    std::string from_model_dir = fresh_dir("trainer_shared_from_model");
    TrainerConfig from_model = bf16_heads(from_model_dir);
    from_model.load_model_path = first_dir + "/models/model_opengigaflow_000004.safetensors";
    run(from_model, 1);
    auto from_model_state = safetensors_read(from_model_dir + "/trainer_state.safetensors");
    REQUIRE(from_model_state.has_value());
    CHECK_EQ(metadata_value(*from_model_state, "epoch"), "5");

#ifdef SPC_TRAIN_BINARY
    const std::string design = "policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=false "
                               "train.tf32=true";
    // refused with a message that names the setting: a relaunch of the shared run's directory with two networks,
    auto refused = [](const BinaryRun &binary_run) {
        const bool refused = binary_run.exit_code != 0 && binary_run.output.find("design.shared_network") != std::string::npos
                             && binary_run.output.find("extensions.shared_network") != std::string::npos;
        if (!refused) test::note(binary_run.output);
        return refused;
    };
    CHECK(refused(run_trainer_binary(first_dir, design)));
    // ... a relaunch of the two-network run's directory as a shared network,
    CHECK(refused(run_trainer_binary(two_dir, design + " extensions.shared_network=true")));
    // ... and a new shared run from the model file of the run with two networks
    std::string mixed_dir = fresh_dir("trainer_shared_from_two_networks");
    CHECK(refused(run_trainer_binary(
        mixed_dir, std::format("{} extensions.shared_network=true load_model_path='{}/models/model_opengigaflow_000003.safetensors'",
                               design, two_dir))));
    // the refused relaunches left the run directories as they were
    auto untouched = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(untouched.has_value());
    CHECK_EQ(metadata_value(*untouched, "epoch"), "4");
    CHECK_EQ(metadata_value(*untouched, "design.shared_network"), "true");
#endif
}

// The FP8 emulation (extensions.fp8_emulation) through the whole trainer, on the shared second design with bf16
// heads: every mode trains, is reproducible bit for bit, and gives another model than the others; the setting is in
// config_full.yaml only; and because it changes how the passes compute and not which tensors there are, a run
// resumes with another mode and a model file loads into a run without the emulation.
TEST_CASE(the_fp8_emulation_trains_reproducibly_in_every_mode_and_keeps_the_model_format) {
    auto fastest_design = [](const std::string &dir, const char *emulation, const char *gradient_format = "e5m2") {
        TrainerConfig config = tiny_config(dir);
        for (const char *assignment : {"policy.backbone_activation=relu", "extensions.encoder_norm=rms_norm",
                                       "policy.fp32_heads=false", "train.tf32=true", "extensions.shared_network=true"}) {
            REQUIRE(config_apply_override(config, assignment).has_value());
        }
        REQUIRE(config_apply_override(config, std::format("extensions.fp8_emulation={}", emulation)).has_value());
        REQUIRE(config_apply_override(config, std::format("extensions.fp8_gradient_format={}", gradient_format)).has_value());
        REQUIRE(config_validate(config).has_value());
        return config;
    };
    struct Mode {
        const char *emulation, *gradient_format;
    };
    std::vector<std::string> models;
    std::string all_dir;
    for (const Mode &mode : {Mode{"disabled", "e5m2"}, Mode{"forward", "e5m2"}, Mode{"all", "e5m2"}, Mode{"all", "e4m3"}}) {
        const std::string name = std::format("trainer_fp8emu_{}_{}", mode.emulation, mode.gradient_format);
        const std::string first_dir = fresh_dir((name + "_first").c_str()), second_dir = fresh_dir((name + "_second").c_str());
        run(fastest_design(first_dir, mode.emulation, mode.gradient_format), 3);
        run(fastest_design(second_dir, mode.emulation, mode.gradient_format), 3);
        const std::string model = read_file(first_dir + "/final_model.safetensors");
        CHECK(model.size() > 100000);
        CHECK(model == read_file(second_dir + "/final_model.safetensors"));
        const std::string metrics = read_file(first_dir + "/metrics.jsonl");
        CHECK_EQ(line_count(metrics), 3);
        for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
            if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("{}: metrics.jsonl has a '{}'", name, not_a_number));
            CHECK(metrics.find(not_a_number) == std::string::npos);
        }
        // this trainer's own setting: config_full.yaml has it, config.yaml (the reference's keys) does not
        CHECK(read_file(first_dir + "/config_full.yaml")
                  .find(std::format("  fp8_emulation: {}\n  fp8_gradient_format: {}\n", mode.emulation, mode.gradient_format))
              != std::string::npos);
        CHECK(read_file(first_dir + "/config.yaml").find("fp8_emulation") == std::string::npos);
        CHECK(read_file(first_dir + "/config.yaml").find("fp8_gradient_format") == std::string::npos);
        for (const std::string &other : models) CHECK(model != other);  // every mode trains another model
        models.push_back(model);
        if (std::string_view(mode.emulation) == "all" && std::string_view(mode.gradient_format) == "e5m2") all_dir = first_dir;
    }
    // the gradient format without the emulation changes nothing
    {
        const std::string dir = fresh_dir("trainer_fp8emu_disabled_e4m3");
        run(fastest_design(dir, "disabled", "e4m3"), 3);
        CHECK(read_file(dir + "/final_model.safetensors") == models[0]);
    }
    // The scales (extensions.fp8_scaling). All runs above had the default, tensor_sticky, which is tensor wherever no
    // native trunk runs: the emulation with tensor trains the same model.
    {
        const std::string dir = fresh_dir("trainer_fp8emu_all_e5m2_tensor");
        TrainerConfig tensor = fastest_design(dir, "all");
        CHECK(tensor.extensions.fp8_scaling == Fp8ScalingKind::tensor_sticky);
        REQUIRE(config_apply_override(tensor, "extensions.fp8_scaling=tensor").has_value());
        REQUIRE(config_validate(tensor).has_value());
        run(tensor, 3);
        CHECK(read_file(dir + "/final_model.safetensors") == models[2]);
    }
    // native FP8 (extensions.fp8_kernels=native) on the FP8 tensor cores. With fp8_scaling=tensor it computes the
    // emulation's numbers: at these sizes every native product gives the emulation's bits
    // (tests/policy/test_fp8_emulation.cpp), so the run trains the emulated run's model bit for bit, "forward" with
    // the encoders' forward product native, "all" with the trunk too. The default scaling changes the native trunk's
    // gradient products only (their scales may stay, tests/gpu/test_fp8_native.cpp): "forward" has none and still
    // trains the emulated run's model; "all" trains reproducibly, and its model is the emulated run's only as long
    // as no gradient value lay at the small end of its scale, which this test does not ask for.
    for (const char *emulation : {"forward", "all"}) {
        const bool native_trunk = std::string_view(emulation) == "all";
        const std::string &emulated_model = native_trunk ? models[2] : models[1];
        for (const char *scaling : {"tensor", "tensor_sticky"}) {
            const std::string native_dir = fresh_dir(std::format("trainer_fp8emu_native_{}_{}", emulation, scaling).c_str());
            auto native_config = [&](const std::string &dir) {
                TrainerConfig native = fastest_design(dir, emulation);
                REQUIRE(config_apply_override(native, "extensions.fp8_kernels=native").has_value());
                // tensor_sticky is the default: only tensor is set
                if (std::string_view(scaling) == "tensor") {
                    REQUIRE(config_apply_override(native, "extensions.fp8_scaling=tensor").has_value());
                }
                REQUIRE(config_validate(native).has_value());
                return native;
            };
            const TrainerConfig native = native_config(native_dir);
            const bool sticky = std::string_view(scaling) == "tensor_sticky";
            CHECK_EQ(trainer_fp8_options(native).sticky_gradient_scale, sticky && native_trunk);
            run(native, 3);
            const std::string native_model = read_file(native_dir + "/final_model.safetensors");
            CHECK(native_model.size() > 100000);
            CHECK(read_file(native_dir + "/config_full.yaml")
                      .find(std::format("  fp8_kernels: native\n  fp8_scaling: {}\n", scaling))
                  != std::string::npos);
            if (!(sticky && native_trunk)) {
                CHECK(native_model == emulated_model);
                continue;
            }
            const std::string second_dir = fresh_dir("trainer_fp8emu_native_all_tensor_sticky_second");
            run(native_config(second_dir), 3);
            CHECK(read_file(second_dir + "/final_model.safetensors") == native_model);
            const std::string metrics = read_file(native_dir + "/metrics.jsonl");
            CHECK_EQ(line_count(metrics), 3);
            for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
                CHECK(metrics.find(not_a_number) == std::string::npos);
            }
        }
    }
    // The model file holds the float32 master weights and the design, nothing of the emulation: the tensors of the
    // run without it, and it starts a run without the emulation.
    auto model = safetensors_read(all_dir + "/final_model.safetensors");
    REQUIRE(model.has_value());
    for (const auto &[key, value] : model->metadata) CHECK(key.find("fp8") == std::string::npos);
    CHECK_EQ(metadata_value(*model, "design.shared_network"), "true");
    const std::string from_model_dir = fresh_dir("trainer_fp8emu_from_model");
    TrainerConfig from_model = fastest_design(from_model_dir, "disabled");
    from_model.load_model_path = all_dir + "/models/model_opengigaflow_000003.safetensors";
    run(from_model, 1);
    auto from_model_state = safetensors_read(from_model_dir + "/trainer_state.safetensors");
    REQUIRE(from_model_state.has_value());
    CHECK_EQ(metadata_value(*from_model_state, "epoch"), "4");
    // a relaunch of the run's directory with another mode continues it
    run(fastest_design(all_dir, "forward"), 1);
    auto state = safetensors_read(all_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");
}

// extensions.* as the policy's FP8 options (ppo/policy_config.hpp). extensions.fp8_scaling=tensor_sticky, the default,
// lets gradient scales stay only where the products it is about exist, with a native trunk (fp8_kernels=native and
// fp8_emulation=all); with every other setting the options are those of tensor.
TEST_CASE(the_default_fp8_scaling_lets_gradient_scales_stay_with_a_native_trunk_only) {
    struct Setting {
        const char *emulation, *kernels, *scaling;  // scaling nullptr: the default
        bool sticky, block;
    };
    for (const Setting &setting :
         {Setting{"disabled", "emulated", nullptr, false, false}, Setting{"forward", "emulated", nullptr, false, false},
          Setting{"all", "emulated", nullptr, false, false}, Setting{"forward", "native", nullptr, false, false},
          Setting{"all", "native", nullptr, true, false}, Setting{"all", "native", "tensor_sticky", true, false},
          Setting{"all", "native", "tensor", false, false}, Setting{"all", "emulated", "tensor", false, false},
          Setting{"all", "native", "block", false, true}}) {
        TrainerConfig config;
        REQUIRE(config_apply_override(config, std::format("extensions.fp8_emulation={}", setting.emulation)).has_value());
        REQUIRE(config_apply_override(config, std::format("extensions.fp8_kernels={}", setting.kernels)).has_value());
        if (setting.scaling != nullptr) {
            REQUIRE(config_apply_override(config, std::format("extensions.fp8_scaling={}", setting.scaling)).has_value());
        }
        const Fp8Options options = trainer_fp8_options(config);
        test::note(std::format("fp8_emulation={} fp8_kernels={} fp8_scaling={}", setting.emulation, setting.kernels,
                               setting.scaling != nullptr ? setting.scaling : "(default)"));
        CHECK_EQ(options.sticky_gradient_scale, setting.sticky);
        CHECK_EQ(options.block_scaling, setting.block);
        CHECK(!options.nvfp4_trunk);
        CHECK_EQ(options.native, std::string_view(setting.kernels) == "native");
        CHECK_EQ(fp8_emulation_name(options.emulation), std::string_view(setting.emulation));
    }
    // nvfp4: the NVFP4 trunk, and neither of the two FP8 scalings' options
    TrainerConfig nvfp4;
    for (const char *assignment : {"extensions.fp8_emulation=all", "extensions.fp8_kernels=native", "extensions.fp8_scaling=nvfp4"}) {
        REQUIRE(config_apply_override(nvfp4, assignment).has_value());
    }
    const Fp8Options nvfp4_options = trainer_fp8_options(nvfp4);
    CHECK(nvfp4_options.nvfp4_trunk);
    CHECK(nvfp4_options.native);
    CHECK(!nvfp4_options.sticky_gradient_scale);
    CHECK(!nvfp4_options.block_scaling);
}

// extensions.fp8_scaling=nvfp4 through the whole trainer (the trunk's forward products and input gradients on 4-bit
// operands, PLAN.md 2026-11-25): it trains, a seed gives the same model every time (the gradients' stochastic
// rounding is a hash of position and pass count), the metrics are numbers, the setting is in config_full.yaml, and
// the model is another one than the per-tensor FP8 run's. The tiny configuration with a hidden width of 128: the
// products' k steps are 128 values.
TEST_CASE(the_nvfp4_trunk_trains_reproducibly) {
    auto nvfp4_design = [](const std::string &dir, const char *scaling) {
        TrainerConfig config = tiny_config(dir);
        for (const char *assignment : {"policy.backbone_activation=relu", "extensions.encoder_norm=rms_norm",
                                       "policy.fp32_heads=false", "train.tf32=true", "extensions.shared_network=true",
                                       "policy.backbone_hidden_size=128", "extensions.fp8_emulation=all",
                                       "extensions.fp8_kernels=native"}) {
            REQUIRE(config_apply_override(config, assignment).has_value());
        }
        REQUIRE(config_apply_override(config, std::format("extensions.fp8_scaling={}", scaling)).has_value());
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        return config;
    };
    const std::string first_dir = fresh_dir("trainer_nvfp4_first"), second_dir = fresh_dir("trainer_nvfp4_second");
    run(nvfp4_design(first_dir, "nvfp4"), 3);
    run(nvfp4_design(second_dir, "nvfp4"), 3);
    const std::string model = read_file(first_dir + "/final_model.safetensors");
    CHECK(model.size() > 100000);
    CHECK(model == read_file(second_dir + "/final_model.safetensors"));
    const std::string metrics = read_file(first_dir + "/metrics.jsonl");
    CHECK_EQ(line_count(metrics), 3);
    for (const char *not_a_number : {":nan", ":-nan", ":inf", ":-inf", ":NaN", ":Infinity", ":-Infinity", ":null"}) {
        if (metrics.find(not_a_number) != std::string::npos) test::note(std::format("metrics.jsonl has a '{}'", not_a_number));
        CHECK(metrics.find(not_a_number) == std::string::npos);
    }
    CHECK(read_file(first_dir + "/config_full.yaml").find("  fp8_kernels: native\n  fp8_scaling: nvfp4\n") != std::string::npos);
    CHECK(read_file(first_dir + "/config.yaml").find("fp8_scaling") == std::string::npos);
    const std::string tensor_dir = fresh_dir("trainer_nvfp4_tensor");
    run(nvfp4_design(tensor_dir, "tensor"), 3);
    CHECK(read_file(tensor_dir + "/final_model.safetensors") != model);
    // a relaunch of the run's directory with the per-tensor FP8 recipe continues it: the setting changes how the
    // passes compute, not which tensors there are
    run(nvfp4_design(first_dir, "tensor"), 1);
    auto state = safetensors_read(first_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "4");
}

#ifdef SPC_TRAIN_BINARY
// What a run says about the two settings that are on by default (the lines an agent reads in a job's log to know
// what ran): with pinned workers the rank's plan line names the executors and the run ends with their help count,
// without pinned workers the rank says that every worker has its own thread; a native FP8 run names its scales.
TEST_CASE(a_run_says_whether_executors_run_its_workers_and_which_fp8_scales_it_uses) {
    const char *executor_text = "; an executor thread per hardware thread runs the workers' steps";
    const char *help_text = " % of the worker steps ran on an executor of another cache domain";
    const char *unpinned_text = "rank 0: the env workers are not pinned, so each of the 2 runs on a thread of its own";
    auto finished = [](const BinaryRun &binary_run) {
        if (binary_run.exit_code != 0) test::note(binary_run.output);
        return binary_run.exit_code == 0;
    };
    auto has = [](const BinaryRun &binary_run, std::string_view text) {
        return binary_run.output.find(text) != std::string::npos;
    };
    // the tiny configuration does not pin its workers
    const BinaryRun unpinned = run_trainer_binary(fresh_dir("trainer_says_unpinned"), "");
    REQUIRE(finished(unpinned));
    CHECK(has(unpinned, unpinned_text));
    CHECK(!has(unpinned, executor_text));
    CHECK(!has(unpinned, help_text));
    const BinaryRun unpinned_threads = run_trainer_binary(fresh_dir("trainer_says_unpinned_threads"),
                                                          "runtime.worker_executors=false");
    REQUIRE(finished(unpinned_threads));
    CHECK(!has(unpinned_threads, unpinned_text));  // nothing was asked for that the rank does not do
    const BinaryRun pinned = run_trainer_binary(fresh_dir("trainer_says_executors"), "runtime.pin_workers=true");
    REQUIRE(finished(pinned));
    CHECK(has(pinned, "rank 0: 2 workers on "));
    CHECK(has(pinned, executor_text));
    CHECK(has(pinned, help_text));
    CHECK(!has(pinned, unpinned_text));
    const BinaryRun pinned_threads = run_trainer_binary(fresh_dir("trainer_says_threads"),
                                                        "runtime.pin_workers=true runtime.worker_executors=false");
    REQUIRE(finished(pinned_threads));
    CHECK(has(pinned_threads, "rank 0: 2 workers on "));
    CHECK(!has(pinned_threads, executor_text));
    CHECK(!has(pinned_threads, help_text));

    const std::string fp8_design = "policy.backbone_activation=relu extensions.encoder_norm=rms_norm policy.fp32_heads=false "
                                   "train.tf32=true extensions.shared_network=true extensions.fp8_emulation=all";
    const char *sticky_text = "FP8 scales: one per tensor; the trunk's gradient scales stay while they are at most two "
                              "binades larger than needed (other numbers than the emulation's)\n";
    const char *tensor_text = "FP8 scales: one per tensor\n";
    const BinaryRun native = run_trainer_binary(fresh_dir("trainer_says_sticky"), fp8_design + " extensions.fp8_kernels=native");
    REQUIRE(finished(native));
    CHECK(has(native, sticky_text));
    const BinaryRun native_tensor = run_trainer_binary(
        fresh_dir("trainer_says_tensor"), fp8_design + " extensions.fp8_kernels=native extensions.fp8_scaling=tensor");
    REQUIRE(finished(native_tensor));
    CHECK(has(native_tensor, tensor_text));
    const BinaryRun emulated = run_trainer_binary(fresh_dir("trainer_says_emulated_scales"), fp8_design);
    REQUIRE(finished(emulated));
    CHECK(has(emulated, tensor_text));  // the default is tensor where no native trunk runs
    const BinaryRun nvfp4 = run_trainer_binary(
        fresh_dir("trainer_says_nvfp4"),
        fp8_design + " extensions.fp8_kernels=native extensions.fp8_scaling=nvfp4 policy.backbone_hidden_size=128");
    REQUIRE(finished(nvfp4));
    CHECK(has(nvfp4, "FP8 scales: one per tensor; the trunk's forward products and input gradients read NVFP4 operands"));
    // widths the NVFP4 products cannot take are refused with the setting's name (the tiny hidden width of 64)
    const BinaryRun narrow = run_trainer_binary(fresh_dir("trainer_says_nvfp4_narrow"),
                                                fp8_design + " extensions.fp8_kernels=native extensions.fp8_scaling=nvfp4");
    CHECK(narrow.exit_code != 0);
    CHECK(has(narrow, "extensions.fp8_scaling: nvfp4 is implemented for"));
}
#endif

// extensions.truncation_value_max reaches the rollout: a bound that no value reaches trains the model of a run
// without one to the bit, and a bound below the values that the truncations pay trains another one. The bound is an
// upper one, and the tiny configuration's values are below 0 (an untrained policy's penalties): these runs keep only
// the goal's reward and a large velocity bonus, without the drawn coefficients, so that their values are above 0.
// Episodes of 40 steps end by truncation in every rollout of 16 steps.
TEST_CASE(a_bound_on_the_value_paid_at_a_truncation_reaches_the_rollout) {
    auto trained = [](const char *name, std::optional<double> bound) {
        TrainerConfig config = tiny_config(fresh_dir(name));
        for (const char *override_text :
             {"env.reward_randomization=false", "env.reward_collision=0", "env.reward_offroad=0", "env.reward_stop_line=0",
              "env.reward_comfort=0", "env.reward_lane_align=0", "env.reward_lane_center=0", "env.reward_reverse=0",
              "env.reward_timestep=0", "env.reward_overspeed=0", "env.reward_velocity=1"}) {
            REQUIRE(config_apply_override(config, override_text).has_value());
        }
        config.extensions.truncation_value_max = bound;
        ConfigResult valid = config_validate(config);
        if (!valid) test::note(valid.error());
        REQUIRE(valid.has_value());
        run(config, 6);
        return config.train.data_dir;
    };
    const std::string free_dir = trained("trainer_truncation_free", std::nullopt);
    const std::string free_model = read_file(free_dir + "/final_model.safetensors");
    CHECK(free_model.size() > 100000);
    // the precondition: the critic's mean value of the last rollout is above 0, so truncations pay values above 0
    const std::string metrics = read_file(free_dir + "/metrics.jsonl");
    const char *value_key = "\"losses/value_mean\":";
    const size_t value_at = metrics.rfind(value_key);
    REQUIRE(value_at != std::string::npos);
    const double value_mean = std::stod(metrics.substr(value_at + std::strlen(value_key)));
    if (!(value_mean > 0.0)) test::note(std::format("the last rollout's mean value is {}", value_mean));
    CHECK(value_mean > 0.0);
    CHECK(read_file(trained("trainer_truncation_wide", 1.0e6) + "/final_model.safetensors") == free_model);
    CHECK(read_file(trained("trainer_truncation_tight", 1.0e-6) + "/final_model.safetensors") != free_model);
}

#ifdef SPC_TRAIN_BINARY
// A run says at its start what a truncation pays at most, 30 by default (since 2026-12-14), with the warning when the rewards
// are not the ones 30 was chosen for. With null it pays the critic's whole value and says nothing.
TEST_CASE(a_run_says_its_bound_on_the_value_paid_at_a_truncation) {
    const char *bound_text = "truncations: a truncated step pays at most a value of 30 (extensions.truncation_value_max, "
                             "a number in units of reward)";
    const BinaryRun plain = run_trainer_binary(fresh_dir("trainer_says_no_bound"), "");  // the reference's settings: null
    if (plain.exit_code != 0) test::note(plain.output);
    REQUIRE(plain.exit_code == 0);
    CHECK(plain.output.find("truncations:") == std::string::npos);
    const BinaryRun bounded = run_trainer_binary(fresh_dir("trainer_says_bound"), "", false);  // the defaults
    if (bounded.exit_code != 0) test::note(bounded.output);
    REQUIRE(bounded.exit_code == 0);
    CHECK(bounded.output.find(std::string(bound_text) + "\n") != std::string::npos);
    const BinaryRun scaled = run_trainer_binary(fresh_dir("trainer_says_bound_warning"), "env.reward_goal=3", false);
    if (scaled.exit_code != 0) test::note(scaled.output);
    REQUIRE(scaled.exit_code == 0);
    CHECK(scaled.output.find(std::string(bound_text) + "; WARNING: 30 was chosen for env.reward_goal=1,") != std::string::npos);
    CHECK(scaled.output.find("and this run has env.reward_goal=3: check") != std::string::npos);
}
#endif

TEST_CASE(a_model_file_starts_a_new_run_from_its_weights) {
    std::string source_dir = fresh_dir("trainer_source");
    run(tiny_config(source_dir), 1);
    std::string target_dir = fresh_dir("trainer_from_model");
    TrainerConfig config = tiny_config(target_dir);
    config.load_model_path = source_dir + "/models/model_opengigaflow_000001.safetensors";
    run(config, 1);
    // the optimiser state next to the model was picked up: the new run continues at epoch 1
    auto state = safetensors_read(target_dir + "/trainer_state.safetensors");
    REQUIRE(state.has_value());
    CHECK_EQ(metadata_value(*state, "epoch"), "2");
}

#ifdef SPC_WANDB_PROGRAM_FOR_TESTS
namespace {

// Points the uploader the trainer starts at the in-memory wandb server of the test.
void point_wandb_at(wandb_test::FakeWandb &fake, const char *entity) {
    setenv("WANDB_BASE_URL", fake.server.base_url().c_str(), 1);
    setenv("WANDB_ENTITY", entity, 1);
    setenv("WANDB_API_KEY", fake.valid_key.c_str(), 1);
    for (const char *name : {"WANDB_API_KEY_FILE", "WANDB_PROJECT", "NETRC"}) unsetenv(name);
}

int64_t step_of(const std::string &history_line) {
    return json_find(json_parse(history_line).value(), "_step")->integer_value;
}

}  // namespace

// wandb=true: the trainer starts spc_wandb, which sends the lines of metrics.jsonl while the trainer runs and is
// told at the end how the run ended (src/wandb/follower.hpp). The training itself must not change by a bit.
TEST_CASE(a_run_with_wandb_reaches_the_server_and_a_relaunch_continues_it) {
    wandb_test::FakeWandb fake;
    point_wandb_at(fake, "team");
    setenv("SPC_WANDB_PROGRAM", SPC_WANDB_PROGRAM_FOR_TESTS, 1);
    std::string dir = fresh_dir("trainer_wandb"), plain_dir = fresh_dir("trainer_without_wandb");
    TrainerConfig config = tiny_config(dir);
    config.wandb = true;
    config.wandb_project = "proj";
    config.wandb_group = "grp";
    config.tag = "tiny";
    run(config, 2);
    run(tiny_config(plain_dir), 2);
    CHECK(read_file(dir + "/final_model.safetensors") == read_file(plain_dir + "/final_model.safetensors"));

    wandb_test::FakeRun stored = fake.run("team/proj/trainer_wandb");
    REQUIRE(stored.history.size() == 2u);
    CHECK_EQ(step_of(stored.history[0]), 2 * 64 * 16);
    CHECK_EQ(step_of(stored.history[1]), 2 * 2 * 64 * 16);
    // every metric of the file's line is in the history line
    JsonValue file_line = json_parse(read_file(dir + "/metrics.jsonl").substr(0, read_file(dir + "/metrics.jsonl").find('\n'))).value();
    JsonValue history_line = json_parse(stored.history[0]).value();
    int compared = 0;
    for (const JsonMember &member : file_line.object_members) {
        if (member.key == "step" || member.key == "wall_time" || member.value.kind == JsonKind::null) continue;
        const JsonValue *sent = json_find(history_line, member.key);
        REQUIRE(sent != nullptr);
        CHECK(json_equal(*sent, member.value));
        ++compared;
    }
    CHECK(compared > 20);
    CHECK(json_equal(*json_find(history_line, "_timestamp"), *json_find(file_line, "wall_time")));
    // stopped by train.stop_after_epochs, far from train.total_timesteps: the run can go on
    CHECK_EQ(stored.state, "preempting");
    CHECK_EQ(stored.display_name, "trainer_wandb");
    CHECK_EQ(stored.group, "grp");
    CHECK_EQ(stored.tags, (std::vector<std::string>{"tiny"}));
    CHECK(stored.config_json.find("\"wandb\":{\"value\":true}") != std::string::npos);
    CHECK(stored.config_json.find("\"run_name\":{\"value\":\"trainer_wandb\"}") != std::string::npos);
    CHECK(stored.config_json.find("\"train\":{\"value\":{") != std::string::npos);
    CHECK_EQ(stored.upserts, 1);

    // the same folder again: the trainer resumes, and so does the run on the server
    run(config, 1);
    stored = fake.run("team/proj/trainer_wandb");
    REQUIRE(stored.history.size() == 3u);
    CHECK_EQ(step_of(stored.history[2]), 3 * 2 * 64 * 16);
    CHECK_EQ(stored.upserts, 2);
    CHECK_EQ(stored.state, "preempting");
    unsetenv("SPC_WANDB_PROGRAM");
}

#ifdef SPC_TRAIN_BINARY
// wandb never stops a training (user, 2026-11-23; the reference stops in wandb.init): a run whose upload cannot
// start (here: a team the key cannot write to) trains without it and says so with the server's reason, and its
// lines go up with a later upload of the folder (here: the next launch's follower, which sends the file from its
// start). Also: without SPC_WANDB_PROGRAM the trainer finds spc_wandb next to itself.
TEST_CASE(a_run_whose_wandb_upload_cannot_start_trains_without_it) {
    wandb_test::FakeWandb fake;
    point_wandb_at(fake, "emerge");  // a team the key cannot write to
    unsetenv("SPC_WANDB_PROGRAM");
    std::string dir = fresh_dir("trainer_wandb_refused");
    BinaryRun refused = run_trainer_binary(dir, "wandb=true wandb_project=proj");
    const std::string warning = "wandb: wandb emerge/proj/trainer_wandb_refused: UpsertBucket: HTTP 403";
    if (refused.exit_code != 0 || refused.output.find(warning) == std::string::npos) {
        test::note(refused.output.substr(refused.output.size() > 1500 ? refused.output.size() - 1500 : 0));
    }
    CHECK_EQ(refused.exit_code, 0);
    CHECK(refused.output.find(warning) != std::string::npos);
    CHECK(refused.output.find("the run trains without the upload (send it later with: spc_wandb upload " + dir + ")") !=
          std::string::npos);
    CHECK(fs::exists(dir + "/final_model.safetensors"));
    CHECK_EQ(line_count(read_file(dir + "/metrics.jsonl")), 1);
    CHECK_EQ(fake.run("emerge/proj/trainer_wandb_refused").state, "absent");

    // with a team it can write to, the same command resumes, trains one more epoch and uploads both lines
    point_wandb_at(fake, "team");
    BinaryRun accepted = run_trainer_binary(dir, "wandb=true wandb_project=proj");
    if (accepted.exit_code != 0) test::note(accepted.output.substr(accepted.output.size() > 1500 ? accepted.output.size() - 1500 : 0));
    CHECK_EQ(accepted.exit_code, 0);
    CHECK(accepted.output.find("wandb: the run is on the server, reported as stopped") != std::string::npos);
    CHECK_EQ(line_count(read_file(dir + "/metrics.jsonl")), 2);
    CHECK_EQ(fake.run("team/proj/trainer_wandb_refused").history.size(), 2u);
}
#endif
#endif
