// The trainer's configuration: one struct per section of the reference's opengigaflow.yaml, plus `runtime` for
// settings that exist only in this C++ trainer. Each parameter is declared once, here (the env section in
// sim/sim_env_config.h, which the simulator shares). Names, order and defaults equal the reference YAML
// (PufferDrive/opengigaflow/config/opengigaflow.yaml); tests/config/test_trainer_config.cpp asserts that.
//
// Parameters the reference has but this trainer cannot honour are still declared, so reference config files load;
// config_validate() rejects values this trainer does not implement instead of silently ignoring them.
#pragma once

#include "config/reflect.hpp"
#include "sim/sim_env_config.h"

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace spc {

enum class VectorBackend { Serial, Multiprocessing };
enum class Activation { relu, tanh, gelu };
enum class ActionType { discrete, continuous };
enum class Precision { float32, bfloat16 };
enum class RolloutDtype { float32, float16 };
enum class PolicyName { Drive };

struct VecConfig {
    // Kept for file compatibility. This trainer always runs one simulator worker thread per env worker.
    VectorBackend backend = VectorBackend::Multiprocessing;
    // Simulator workers per GPU rank; each owns env.num_agents agents.
    [[=cfg::positive]] int num_envs = 128;
    // The reference requires num_workers == num_envs ("auto").
    cfg::AutoOr<int> num_workers = cfg::AutoOr<int>::automatic();
    // Workers stepped together while the GPU serves the other workers; auto = max(num_envs / 2, 1).
    cfg::AutoOr<int> batch_size = cfg::AutoOr<int>::automatic();
    // Seed of the env creation streams (maps, agent split). null draws a seed from the clock.
    [[=cfg::nonnegative]] std::optional<int64_t> seed = 42;
};

struct PolicyConfig {
    // Encoder widths (each encoder is Linear -> LayerNorm -> ReLU -> Linear at this width).
    [[=cfg::positive]] int ego_input_size = 128;
    [[=cfg::positive]] int partner_input_size = 256;
    [[=cfg::positive]] int lane_input_size = 256;
    [[=cfg::positive]] int boundary_input_size = 256;
    [[=cfg::positive]] int traffic_control_input_size = 128;
    [[=cfg::positive]] int context_input_size = 128;
    Activation encoder_activation = Activation::relu;
    bool encoder_layer_norm = true;
    // Backbone MLP; the actor and the critic each own one of this shape.
    [[=cfg::positive]] int backbone_hidden_size = 1024;
    [[=cfg::nonnegative]] int backbone_num_layers = 3;
    Activation backbone_activation = Activation::gelu;
    bool backbone_layer_norm = false;
    [[=cfg::positive]] int actor_hidden_size = 256;
    [[=cfg::nonnegative]] int actor_num_layers = 1;
    bool actor_head_layer_norm = false;
    [[=cfg::positive]] int critic_hidden_size = 256;
    [[=cfg::nonnegative]] int critic_num_layers = 1;
    bool critic_head_layer_norm = false;
    // Heads compute in float32 while the backbones compute in bfloat16.
    bool fp32_heads = true;
    // Fused CUDA kernels for the per-slot encoders and their max-pool.
    bool fused_slot_encoder = true;
    ActionType action_type = ActionType::discrete;
};

struct TrainConfig {
    // Seed of action sampling and minibatch permutations (also reseeds the envs at start). null draws from the clock.
    std::optional<int64_t> seed = 42;
    // File name of the final model copy in data_dir. This trainer writes safetensors and swaps the extension.
    [[=cfg::nonempty]] std::string final_model_name = "final_model.pt";
    bool torch_deterministic = false;
    std::string device = "cuda";
    // Cosine annealing of the learning rate to 0 over total_timesteps / batch_size epochs.
    bool anneal_lr = true;
    Precision precision = Precision::bfloat16;
    bool tf32 = false;
    RolloutDtype rollout_dtype = RolloutDtype::float16;
    // Agent steps to train for, summed over all ranks.
    [[=cfg::positive]] int64_t total_timesteps = 1000000000000;
    [[=cfg::nonnegative]] double learning_rate = 0.0005;
    [[=cfg::probability]] double gamma = 0.999;
    [[=cfg::probability]] double gae_lambda = 0.95;
    [[=cfg::positive]] int update_epochs = 3;
    [[=cfg::nonnegative]] double clip_coef = 0.2;
    [[=cfg::nonnegative]] double vf_coef = 0.5;
    [[=cfg::nonnegative]] std::optional<double> vf_clip_coef;
    [[=cfg::positive]] double max_grad_norm = 0.5;
    // Clip the actor's and the critic's gradient norms separately.
    bool separate_grad_clip = true;
    bool normalize_rewards = false;
    [[=cfg::nonnegative]] double ent_coef = 0.01;
    // Linearly anneal ent_coef to ent_coef_final over the last (1 - start_frac) of training.
    bool ent_coef_anneal = false;
    [[=cfg::nonnegative]] double ent_coef_final = 0.001;
    [[=cfg::probability]] double ent_coef_anneal_start_frac = 0.75;
    // Truncated (not terminated) steps add gamma * V(observation) to the reward.
    bool use_value_bootstrapping = true;
    [[=cfg::probability]] double adam_beta1 = 0.9;
    [[=cfg::probability]] double adam_beta2 = 0.999;
    [[=cfg::positive]] double adam_eps = 1.0e-08;
    [[=cfg::nonnegative]] double adam_weight_decay = 0.01;
    [[=cfg::nonempty]] std::string data_dir = "experiments";
    std::optional<std::string> resume_state_path;
    // Save a checkpoint every this many epochs.
    [[=cfg::positive]] int checkpoint_interval = 50;
    // Transitions per rank and epoch; auto = vec.num_envs * env.num_agents * bptt_horizon.
    cfg::AutoOr<int64_t> batch_size = cfg::AutoOr<int64_t>::automatic();
    [[=cfg::positive]] std::optional<int64_t> min_batch_size;
    // Transitions per optimiser step.
    [[=cfg::positive]] int64_t minibatch_size = 393216;
    // Above this size a minibatch is split into pieces whose gradients are accumulated (each piece normalises its
    // own advantages, as in the reference).
    [[=cfg::positive]] int64_t max_minibatch_size = 393216;
    // Skip each PPO epoch's leftover minibatch unless it is the only one.
    bool discard_partial_minibatch = true;
    // Steps per rollout segment.
    cfg::AutoOr<int> bptt_horizon = cfg::AutoOr<int>::of(128);
    bool compile = true;
    [[=cfg::nonempty]] std::string compile_mode = "default";
    bool compile_fullgraph = false;
    // Drop transitions whose |advantage| is below adv_filter_threshold_scale * EMA of the batch maximum.
    bool adv_filter_enabled = true;
    [[=cfg::probability]] double adv_filter_ewma_beta = 0.25;
    [[=cfg::nonnegative]] double adv_filter_threshold_scale = 0.01;
    [[=cfg::probability]] double adv_filter_leak_fraction = 0.0;
    // Keep the top |advantage| transitions that fill exactly this many minibatches instead of thresholding.
    [[=cfg::positive]] std::optional<int> adv_filter_fixed_minibatch_count;
    bool render = false;
    [[=cfg::positive]] int render_interval = 1000;
    [[=cfg::positive]] std::optional<int> render_num_maps;
    // Stop after this many epochs in this process; null runs to total_timesteps.
    [[=cfg::positive]] std::optional<int> stop_after_epochs;
};

// Settings of this C++ trainer that the reference does not have. They change speed and memory use, never the
// training semantics.
struct RuntimeConfig {
    // Rows per forward/backward pass inside one minibatch of the PPO update. The gradient of a minibatch is the sum
    // over its chunks, so this only trades GPU memory against launch overhead. auto sizes it from free GPU memory.
    cfg::AutoOr<int> update_chunk_rows = cfg::AutoOr<int>::automatic();
    // Pin simulator threads to cores as the reference pins its worker processes. auto = pin when the GPU's NUMA
    // node is known (the reference's rule).
    cfg::AutoOr<bool> pin_workers = cfg::AutoOr<bool>::automatic();
    // Directory that a relative env.map_dir is resolved against; empty = the current directory.
    std::string resource_root = "";
    // Measure the GPU's tensor-core peak at start-up (needed for the MFU metrics; takes about a second).
    bool measure_tensor_core_peak = true;
};

struct TrainerConfig {
    // Policy weights (safetensors) to start from; null initialises a new policy.
    std::optional<std::string> load_model_path;
    [[=cfg::positive]] int num_scenarios = 3;
    bool wandb = false;
    [[=cfg::nonempty]] std::string wandb_project = "opengigaflow";
    [[=cfg::nonempty]] std::string wandb_group = "debug";
    // Unique run identifier; relaunching with the same run_name and train.data_dir resumes that run.
    [[=cfg::nonempty]] std::string run_name = "default_run";
    // Write TensorBoard event files into train.data_dir.
    bool tb = false;
    std::optional<std::string> tag;
    PolicyName policy_name = PolicyName::Drive;
    VecConfig vec;
    SimEnvConfig env;
    PolicyConfig policy;
    TrainConfig train;
    RuntimeConfig runtime;
};

using ConfigResult = std::expected<void, std::string>;

// Applies YAML text in the reference's file format on top of config. Unknown keys are errors. The sections `eval`
// and `git` and the key `no_model_upload` belong to the Python tooling: they are accepted and ignored.
ConfigResult config_load_yaml_text(TrainerConfig &config, std::string_view text, std::string_view source_name);
ConfigResult config_load_yaml_file(TrainerConfig &config, const std::string &path);

// Applies one command-line override of the form "section.key=value" or "key=value".
ConfigResult config_apply_override(TrainerConfig &config, std::string_view assignment);

// Checks every annotated constraint, the cross-field rules of the reference (config_schema.py) and the limits of
// this trainer. The error text lists every violation, one per line.
ConfigResult config_validate(const TrainerConfig &config);

// The whole configuration as YAML that config_load_yaml_text reads back. With include_runtime false the output has
// only keys the reference knows, so the Python tooling can load it (config.yaml next to a checkpoint).
std::string config_to_yaml(const TrainerConfig &config, bool include_runtime);

// Sizes the reference derives at start-up (rl.py PPOTrainer.__init__, vector.make and train()).
struct ResolvedSizes {
    int worker_count;                   // vec.num_envs
    int workers_per_batch;              // vec.batch_size, auto = max(num_envs / 2, 1)
    int agents_per_worker;              // env.num_agents
    int64_t total_agents;               // worker_count * agents_per_worker = rollout segments
    int horizon;                        // train.bptt_horizon (derived from batch_size when auto)
    int64_t batch_size;                 // transitions per rank and epoch = total_agents * horizon
    int64_t minibatch_size;             // min(train.minibatch_size, train.max_minibatch_size)
    int accumulate_minibatches;         // max(1, train.minibatch_size / train.max_minibatch_size)
    int64_t optimizer_batch_size;       // minibatch_size * accumulate_minibatches
    int64_t rank_total_timesteps;       // train.total_timesteps / world_size
    int64_t schedule_epochs;            // cosine schedule length = rank_total_timesteps / batch_size
};
// config must have passed config_validate.
ResolvedSizes config_resolve_sizes(const TrainerConfig &config, int world_size);

}  // namespace spc
