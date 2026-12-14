// The trainer's configuration: one struct per section of the reference's opengigaflow.yaml, plus `runtime` and
// `extensions` for settings that exist only in this C++ trainer. Each parameter is declared once, here (the env
// section in sim/sim_env_config.h, which the simulator shares). Names and order equal the reference YAML
// (PufferDrive/opengigaflow/config/opengigaflow.yaml), and so do the defaults except the design's, the sample
// budget and the training data: since 2026-12-01 (the user: "Make the best config the default") they give this
// trainer's best configuration, the one of run k_0109_3000 (AGENTS.md section 4.3): ReLU trunk, RMSNorm encoders, bf16
// heads, one shared network, native FP8 and Muon; since 2026-12-04 with 300 B samples instead of 1 T, run
// k_0117_3000's; since 2026-12-07 with log replay on the nuPlan train split and red lights counted by lane, run
// k_0127_1000's (the user: "make k_0127_1000 the new default values"); since 2026-12-13 with run k_0163_1000's cars and
// wrecks, since 2026-12-14 also with the car of run k_0168_1000 (config_default_env) and with at most a value of 30 paid
// at a truncation (extensions.truncation_value_max). config_set_reference_design() gives the reference's model and
// config_set_reference_data() its training data and world; the reference's recipe also needs
// train.total_timesteps=1000000000000. The golden files of tests/golden/config pin every default.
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
enum class EncoderNormKind { layer_norm, rms_norm };
enum class Fp8EmulationKind { disabled, forward, all };
enum class Fp8GradientFormat { e5m2, e4m3 };
enum class Fp8KernelsKind { emulated, native };
enum class Fp8ScalingKind { tensor, block, tensor_sticky, nvfp4 };
enum class RedLightRule { lines, lanes };
// How the env workers' steps reach the GPU during a rollout (ppo/rollout.hpp). The collected data is byte-identical
// in both for the same vec.batch_size.
//   collectors     every env batch has a collector thread and CUDA streams of its own and cycles between its
//                  workers and the GPU at its own pace; the GPU overlaps the forward passes of different batches
//   driver         one driver serves the env batches in turn, as the reference does
// (A third mode that filled every forward pass with whichever workers were ready was measured twice at full scale,
// with the CPUs and with the GPU as the limit, gained nothing over the collectors and was removed on 2026-11-21.)
enum class Collection { collectors, driver };

struct VecConfig {
    // Kept for file compatibility. This trainer always runs one simulator worker thread per env worker.
    VectorBackend backend = VectorBackend::Multiprocessing;
    // Simulator workers per GPU rank; each owns env.num_agents agents.
    [[=cfg::positive]] int num_envs = 128;
    // The reference requires num_workers == num_envs ("auto").
    cfg::AutoOr<int> num_workers = cfg::AutoOr<int>::automatic();
    // Workers stepped together while the GPU serves the other workers. The reference's auto is
    // max(num_envs / 2, 1); this trainer's auto is num_envs / 4 when such a batch has at least 16,384 agents or the
    // rank has fewer cores than num_envs / 2, else the reference's value (trainer.cpp, choose_workers_per_batch).
    // The value changes speed and rounding (as another seed would), not what is computed.
    cfg::AutoOr<int> batch_size = cfg::AutoOr<int>::automatic();
    // Seed of the env creation streams (maps, agent split). null draws a seed from the clock.
    [[=cfg::nonnegative]] std::optional<int64_t> seed = 42;
};

struct PolicyConfig {
    // Encoder widths (each encoder is Linear -> norm -> ReLU -> Linear at this width; the norm is LayerNorm unless
    // extensions.encoder_norm says otherwise).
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
    // relu (the default since 2026-12-01) or gelu (the reference's default). relu is the first part of the second
    // network design: the activation then runs inside the matrix products instead of as passes over the activations
    // (policy/policy.hpp).
    Activation backbone_activation = Activation::relu;
    bool backbone_layer_norm = false;
    [[=cfg::positive]] int actor_hidden_size = 256;
    [[=cfg::nonnegative]] int actor_num_layers = 1;
    bool actor_head_layer_norm = false;
    [[=cfg::positive]] int critic_hidden_size = 256;
    [[=cfg::nonnegative]] int critic_num_layers = 1;
    bool critic_head_layer_norm = false;
    // true (the reference's default): the heads compute in float32 while the backbones compute in bfloat16. false (the
    // default since 2026-12-01): the heads compute in bfloat16 too (two more tensor-core products, logits and values
    // rounded to bf16 before the float32 loss); this trainer implements that for backbone_activation relu only
    // (policy/policy.hpp, "bf16 heads"), and the reference's rule then wants train.tf32=true.
    bool fp32_heads = false;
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
    // Cosine annealing of the learning rate to 0 over the run's epochs (ResolvedSizes::schedule_epochs).
    bool anneal_lr = true;
    Precision precision = Precision::bfloat16;
    // TensorFloat-32 for float32 matrix products. This trainer has none with policy.fp32_heads=false, so the value
    // changes nothing; the reference's rule (config_validate) wants true with bf16 heads, hence the default (since
    // 2026-12-01; the reference's is false) and false with float32 heads.
    bool tf32 = true;
    RolloutDtype rollout_dtype = RolloutDtype::float16;
    // Samples to train on, summed over all ranks: every collected row, the rows of extensions.log_replay's workers
    // as much as self-play's (since 2026-12-09, the user: "Can't we rather put total timesteps to 375B?"; before,
    // self-play's alone). It is the last step a run logs. 375 B: with the default log replay 300 B self-play steps
    // and 75 B replay steps, the training of the 300 B before that day (300 B since 2026-12-04, the user: "Make the
    // config of this run the default (using 300 B samples)", run k_0117_3000: the training return of AdamW's 1 T
    // runs in 2 h 13 min on 8 GPUs; AGENTS.md section 1.6). Without log replay all 375 B are self-play's: that
    // run's budget is train.total_timesteps=300000000000. The reference's is 1 T (1000000000000).
    [[=cfg::positive]] int64_t total_timesteps = 375000000000;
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

// Model and training options that the reference does not have. The defaults (since 2026-12-01) are this trainer's best
// configuration; the values that config_set_reference_design() sets give the reference's model. A model trained with
// encoder_norm=rms_norm or shared_network=true is one that the reference's Python code cannot build (the
// evaluation's copy in eval/ can: eval/README.md), and its checkpoints load only with the same setting.
struct ExtensionConfig {
    // The norm between an encoder's two layers (policy.encoder_layer_norm must be true):
    //   layer_norm  nn.LayerNorm, as in the reference
    //   rms_norm    torch.nn.RMSNorm(width, eps=1e-5): no mean subtraction and no bias. The second part of the
    //               second network design; the encoder kernels need two row reductions instead of four with it. The
    //               default since 2026-12-01.
    EncoderNormKind encoder_norm = EncoderNormKind::rms_norm;
    // true (the default since 2026-12-01): one backbone (the six encoders and the trunk) for actor and critic, with
    // separate heads. The reference had it as policy.shared_network until its commit cda8d310 removed the option. One
    // backbone pass per transition instead of two, in the rollout and in the update. Needs
    // policy.backbone_activation=relu and policy.fp32_heads=false (policy/policy.hpp, "Shared network"). false: a
    // backbone each for actor and critic, as in the reference.
    bool shared_network = true;
    // FP8 emulation (policy/policy.hpp, "FP8 emulation"; the user's experiment of 2026-11-23): the inputs of the
    // backbone's matrix products are rounded to 8-bit float values at power-of-two scales, so the training computes
    // what FP8 tensor-core products would compute, at the speed of the bf16 products plus the rounding passes.
    //   disabled  bf16 products, as in the reference (not "off" or "none": YAML readers take those for a
    //             boolean or for null)
    //   forward   weights and activations are rounded (e4m3), gradients are not
    //   all       gradients too, in fp8_gradient_format; the default since 2026-12-01
    // Needs policy.backbone_activation=relu and policy.fp32_heads=false. Unlike the two settings above it changes
    // neither the parameters nor the files: a model trained with it loads without it, and the evaluations in eval/
    // run it with bf16 products.
    Fp8EmulationKind fp8_emulation = Fp8EmulationKind::all;
    // The format of the gradients with fp8_emulation=all:
    //   e5m2  2 mantissa bits, 30 binades of normal values (the usual choice for gradients, which spread widely)
    //   e4m3  3 mantissa bits, 15 binades
    Fp8GradientFormat fp8_gradient_format = Fp8GradientFormat::e5m2;
    // How the rounded products are computed (policy/policy.hpp, Fp8Options::native):
    //   emulated  bf16 products of the rounded values, plus the rounding passes
    //   native    the same numbers from 8-bit operands on the FP8 tensor cores, where a native kernel exists (so
    //             far the encoders' second-layer product in the forward pass, and with fp8_emulation=all the
    //             trunk's three products); the rest stays emulated. Needs fp8_emulation forward or all, and a GPU
    //             with FP8 tensor cores (sm_120 here). MFU counts the native products against the FP8 peak. "The
    //             same numbers" holds with fp8_scaling=tensor: the default scaling, tensor_sticky, lets the native
    //             trunk's gradient scales stay (below). The default since 2026-12-01.
    Fp8KernelsKind fp8_kernels = Fp8KernelsKind::native;
    // The scales of the FP8 operands (gpu/gpu_api.h, "Per-block scaling"):
    //   tensor  one power-of-two scale per tensor: the emulation's rule (and, with native kernels, its numbers)
    //   block   one power-of-two scale per block of 32 values along the dimension a product sums over (MXFP8), applied
    //           by the FP8 tensor cores. Other numbers than the emulation's: an ablation of its own (PLAN.md,
    //           2026-11-23). Needs fp8_kernels=native and fp8_emulation=all.
    //   tensor_sticky  the default (user decision of 2026-11-25: 3.8 to 4.2 % less time per optimizer step of a full
    //           run's ranks, PLAN.md, 2026-11-25 04:04). tensor, but the three gradients that the native trunk's
    //           backward products write as codes keep the scale of the pass before while it is at most two binades
    //           larger than their largest magnitude asks for (policy.hpp, Fp8Options::sticky_gradient_scale). With
    //           tensor those products are computed a second time whenever that magnitude crosses a power of two, in
    //           22 to 44 % of the passes per tensor (PLAN.md, 2026-11-24 22:00). Other numbers than the emulation's:
    //           the same rounding at a scale up to 4 times coarser at the small end. It applies where those products
    //           exist, that is with fp8_kernels=native and fp8_emulation=all (ppo/policy_config.hpp,
    //           trainer_fp8_options); everywhere else it is tensor: the emulation has no such rule, and without FP8
    //           there are no scales. So native kernels give the emulation's numbers bit for bit with
    //           fp8_scaling=tensor only.
    //   nvfp4   an ablation next to FP8 (user, 2026-11-25): the trunk's forward products and input gradients read
    //           4-bit operands (NVFP4: e2m1 values, a scale byte per block of 16, a scale per tensor; activations and
    //           weights rounded to nearest even, the weights in tiles of 16 x 16, gradients rounded stochastically;
    //           policy.hpp, Fp8Options::nvfp4_trunk). The trunk's weight gradients, the encoders and the heads compute
    //           as with tensor. Other numbers than the emulation's. Needs fp8_kernels=native, fp8_emulation=all,
    //           shared_network=true, and policy.backbone_hidden_size and the sum of the six encoder widths
    //           (policy.*_input_size) as multiples of 128.
    Fp8ScalingKind fp8_scaling = Fp8ScalingKind::tensor_sticky;
    // The optimizer (AGENTS.md section 4.2) is Muon for the weight matrices of the hidden layers (policy/policy.hpp,
    // policy_hidden_matrices: the encoders' second layers, the trunk, the heads' first layers) and AdamW (the
    // train.adam_* settings) for the rest (the encoders' first layers, which read the observations, the heads' output
    // layers, biases and norm weights), the split of frontier LLM trainings (Moonshot's Moonlight and Kimi K2,
    // DeepSeek-V4). Muon's step is torch.optim.Muon's (Nesterov momentum, a Newton-Schulz iteration of bf16 products,
    // decoupled weight decay) with PufferLib 5.0's coefficient schedule (gpu/muon.hpp), at train.learning_rate and its
    // schedule, with muon_weight_decay, from the gradient clipped as for AdamW. It came as the user's ablation of
    // 2026-11-26, as the value muon of the setting extensions.optimizer, whose other value adamw stepped every parameter
    // with AdamW as the reference does; Muon ended 10 % higher in return (AGENTS.md section 1.3), and the setting was
    // removed on 2026-12-01 (the user: "you can remove the old option"). Trainer states record the optimizer, and one
    // of AdamW is refused (ppo/checkpoint.hpp).
    // Muon's momentum coefficient. 0.98 by the user's decision of 2026-12-01, the best of the Muon study on job 10770's
    // configuration (AGENTS.md section 1.3; final return over the last 100 epochs): 0.98 6.263 on two seeds, 0.95
    // (torch.optim.Muon's and PufferLib 5.0's default) 6.217 on three, 0.9 6.074, 0.99 6.235.
    [[=cfg::probability]] double muon_momentum = 0.98;
    // The RMS of a Muon step per element, in units of the learning rate: the orthogonalised update of a [rows][cols]
    // matrix is multiplied by muon_update_rms * sqrt(max(rows, cols)) (Moonshot's rule, arXiv 2502.16982, which lets
    // Muon take AdamW's learning rate and weight decay). Moonshot's 0.2 was the RMS of AdamW's steps in their LLM
    // trainings; this trainer's AdamW steps on the same matrices have an RMS of 0.33 to 0.48, 0.73 on the critic head's
    // first layer and 0.39 weighted by size (job 10770's final trainer state, AGENTS.md section 4.2), so 0.4 keeps the
    // step size of the baseline. The Muon study kept it: 0.2 6.044, 0.4 6.217, 0.6 6.224, 0.8 6.203.
    [[=cfg::positive]] double muon_update_rms = 0.4;
    // Muon's decoupled weight decay: each step multiplies its matrices by 1 - learning rate * muon_weight_decay.
    // null = train.adam_weight_decay. The AdamW parameters keep train.adam_weight_decay either way. The Muon study
    // kept null (0.01): 0 ended at 6.150, 0.1 at 6.205.
    [[=cfg::nonnegative]] std::optional<double> muon_weight_decay;
    // Log-replay training (user, 2026-12-04; AGENTS.md section 12; not in the reference). false: the self-play
    // training, bit for bit as without the option. true, the default since 2026-12-07 (run k_0127_1000's settings,
    // AGENTS.md section 4.3): every env batch gets log-replay workers beside its self-play workers
    // (env/env_pool.hpp, EnvPoolConfig::replay_workers_per_batch). A replay worker has
    // env.num_agents sub-environments of one agent each: the ego of a logged scenario, which the policy drives,
    // among the scenario's other agents, which replay their logs and do not react (sim/replay_tape.h); every
    // episode is another scenario of the scenario store. The replay rows train together with the self-play rows,
    // under one advantage filter. train.total_timesteps, the logged step, SPS and the schedules count every row,
    // the replay rows too (since 2026-12-09; src/ppo/README.md, "What counts as a step"), so the option takes its
    // rows out of the budget: at the default ratio a fifth of it. environment/* stays self-play's and
    // log_replay/* is the replay workers'. The replay sub-environments take
    // the env settings that both kinds share (rewards, observations, dt, noise, what an infraction does) and their
    // own for the rest (env/tape_worker.hpp, tape_env_config).
    bool log_replay = true;
    // The scenario store of log_replay: the directory spc_replay_pack wrote, with store.bin and the folder maps
    // (src/replay/README.md). A relative path is resolved as env.map_dir is (runtime.resource_root, else the
    // repository's root). The default is the store of the nuPlan train split and NuRec's train scenes in the cluster's
    // project folder (67.5 GB; run k_0129_1000's, until 2026-12-07 nuPlan's alone); where there is none, as on the dev PC,
    // a training needs extensions.log_replay=false or another store (the dev PC's: AGENTS.md section 2.3).
    [[=cfg::nonempty]] std::string log_replay_store_dir = "experiments/log_replay_store_nuplan_nurec";
    // Replay agent steps per self-play agent step (user, 2026-12-04: 75 B replay steps beside the 300 B of
    // self-play). An env batch gets round(log_replay_ratio * its self-play workers) replay workers, at least one:
    // 4 beside the 16 of a production batch. The trainer's start-up line has the numbers
    // (trainer_replay_workers_per_batch).
    [[=cfg::positive]] double log_replay_ratio = 0.25;
    // The share of each of the store's datasets among the replay episodes, as name=weight pairs separated by
    // commas. An episode's scenario is drawn from a dataset by weight and then among the dataset's scenarios, each as
    // likely as any other. Every dataset of the store must be named, with a finite weight >= 0 and one above 0; a text
    // that does not fit the store ends the start with the store's dataset names. Empty: every scenario of the store
    // is as likely as any other. The default fits the default store: 90 % nuPlan and 10 % NuRec (user, 2026-12-04; run
    // k_0129_1000's). A store of nuPlan alone needs nuplan=1.
    std::string log_replay_dataset_weights = "nuplan=0.9,nurec=0.1";
    // What reaching the goal at the end of its route does to the replay ego (user, 2026-12-05). true: the ego's
    // episode ends there, with the goal's reward; it is removed as at the route's end. false: the reference's replay
    // mode, which gives the ego that goal again until less than env.goal_radius of the route is left; with
    // env.reward_randomization the radius that reaches a goal is drawn from 2 to 12 m, so an ego that stays inside
    // it collects env.reward_goal at every step (sim/README.md, "retire_at_route_end"; run k_0123_1000).
    bool log_replay_retire_at_route_end = true;
    // Which logged starts a replay episode may have (user, 2026-12-07, about an ego that starts off the road: "this
    // shouldn't happen in training"). true: a reset draws another scenario while the ego's start fails self-play's
    // road-edge test of a spawn (its box, 10 % larger, crosses a road edge: a car parked at the kerb, centimetres over
    // or next to it) or the reset itself ends the episode. false: every start, the reference's replay mode
    // (sim/README.md, "valid_starts_only").
    bool log_replay_valid_starts_only = true;
    // What the end of its route is to a replay ego (user, 2026-12-07: "Ok implement your idea"). true: reaching the goal
    // there ends the episode as the log's end does, a truncation: the goal is still in the last observation, its
    // env.reward_goal is not paid, and the critic's value of that observation stands for both and what would follow;
    // log_replay_retire_at_route_end is then not read. false: that setting decides. With its terminal a policy learns to
    // avoid the goal at its route's end (AGENTS.md section 12, "The ego that avoids its last goal"; sim/README.md,
    // "truncate_at_route_end"). On by default since 2026-12-07 (user: "k_0129_1000 seems superior to 128 so it can become the
    // new default").
    bool log_replay_truncate_at_route_end = true;
    // The replay ego's top speed (C_vel times env.base_max_speed_mps, drawn per episode). false: as drawn, the reference's
    // replay: where the log is faster, the ego's first step cuts the log's speed to it, in 65 % of NuRec's highway episodes
    // from 28 to 16 m/s on average, in front of recorded cars that do not brake. true (the default since 2026-12-08, as run
    // k_0151_1000 trained): at least 1.1 times the fastest speed of the log (sim_api.h, SimTapeOptions; AGENTS.md section 12,
    // "The slow car on the highway").
    bool log_replay_top_speed_covers_log = true;
    // With env.parking_goal_share: the share of the replay ego's goal sets whose last goal is a parking goal, in place of
    // self-play's. 0: every last goal counts at any speed, as recorded cars do not react to a car that stops in front of them.
    // Not read without env.parking_goal_share.
    [[=cfg::probability]] double log_replay_parking_goal_share = 0.0;
    // The spacing of the replay ego's goals along its route, in m (user, 2026-12-06: "implement the change with the
    // goals"; AGENTS.md section 12). Each goal lies a distance drawn uniformly from [min, max] along the route beyond
    // the one before, the first beyond the ego, as env.min_goal_spacing and env.max_goal_spacing space them, which stay
    // self-play's. null: env's, the reference's replay (20 to 200 m); 35 to 350 m are the default since 2026-12-07
    // (run k_0125_1000's, then k_0127_1000's). With the same spacing replay pays more than twice
    // self-play's goals per km driven, because self-play starts every set of goals at a random place on the map
    // (run k_0124_1000: 6.35 against 2.85), and with gamma = 0.999 the replay rows' values follow that rate. The
    // observation scales the goals' offsets as self-play's (env.obs_norm_goal_offset_m). The two must make a range,
    // min <= max, with env's value for one that is null.
    [[=cfg::nonnegative]] std::optional<double> log_replay_min_goal_spacing = 35.0;
    [[=cfg::positive]] std::optional<double> log_replay_max_goal_spacing = 350.0;
    // Which red lights count in training, in self-play and in log replay (user, 2026-12-06: "the challenge is to have
    // a red light infraction test that cant be cheated and has (almost) no false positive"; AGENTS.md section 12,
    // "Red lights in the logged scenes"). lines: the reference's, every red light whose stop line, extended by 15 m
    // beyond either end, lies within the agent's footprint; on maps with a light per lane or movement (nuPlan's) it
    // counts the lights of the neighbouring lanes and the other movements of the agent's own line. lanes: the same
    // footprint test, a red light counted only for an agent whose movement it governs, on its approach lane at once
    // (CARLA's maps: the reference's verdicts), else by the movement lane the agent takes past the line
    // (sim/fast_step.h, "Red lights by lane"); an agent on no lane is held to the reference's check. lanes is the
    // default since 2026-12-07 (run k_0127_1000's); until that day lanes counted an entry into a red light's movement
    // lane past its line instead (k_0126_3000; AGENTS.md section 12). The evaluations keep the reference's.
    RedLightRule red_light_rule = RedLightRule::lanes;
    // The most of the critic's value that a truncated step pays: its reward gets gamma * min(V(last observation),
    // this) instead of gamma * V. null: all of it, as in the reference. Ours, after run k_0154_1000 (user, 2026-12-09;
    // AGENTS.md section 4.2): a log-replay episode ends by truncation after about 66 steps, so 94 % of its first value
    // is the value paid at its end, the critic's own. In a scene whose passes earn next to nothing that value has no
    // other source; there it ran away to 600, and its advantages starved the advantage filter of every rank. A bound
    // stops that. It does not make the scene's value right: it then sits at the bound. 30 by default since 2026-12-14
    // (user: "ok add this as default to run 170"): 12 of the 16 full runs without it had such values, none of the 5
    // with it, and it changes no bit until a value passes it (docs/history/advantage_filter.md). Without
    // train.use_value_bootstrapping no truncation pays a value, and it does nothing.
    // WARNING: the number is in units of reward. 30, run k_0155_1000's, was chosen for the default rewards
    // (env.reward_goal 1, env.reward_mode gigaflow, no train.normalize_rewards) and train.gamma 0.999, with the default
    // goal spacings: there a healthy run's largest value is 16 to 19 in self-play and 28 to 30 in log replay
    // (k_0151_1000). Whoever changes the size of the rewards, the discount or how often a goal comes has to choose
    // it anew: too low and it cuts values that are real, too high and it bounds nothing.
    // config_truncation_value_max_text() is the line a run prints about it at its start, with a warning when those
    // settings are not the ones the number was chosen for.
    [[=cfg::positive]] std::optional<double> truncation_value_max = 30.0;
};

// Settings of this C++ trainer that the reference does not have. They change speed and memory use, never the
// training semantics.
struct RuntimeConfig {
    // Rows per forward/backward pass inside one minibatch of the PPO update. The gradient of a minibatch is the sum
    // over its chunks, so this only trades GPU memory against speed. auto = the whole minibatch when it fits into
    // the free GPU memory (51 kB per row for the second design with bf16 heads, a shared backbone and native FP8,
    // 68 kB for it in bf16, 80 kB for the reference design), else the fewest equal chunks that fit. On an RTX
    // PRO 6000 with the production rollout that is one chunk up to about 1.2 million rows. Chunks differ in rounding
    // (a bf16 weight gradient is rounded once per chunk), so a run that must be reproducible bit for bit on a GPU
    // where the minibatch does not always fit should set a number here.
    cfg::AutoOr<int> update_chunk_rows = cfg::AutoOr<int>::automatic();
    // Pin simulator threads to cores as the reference pins its worker processes. auto = pin when the GPU's NUMA
    // node is known (the reference's rule).
    cfg::AutoOr<bool> pin_workers = cfg::AutoOr<bool>::automatic();
    // How the env workers' steps reach the GPU during a rollout (see Collection). collectors is the default (user
    // decision of 2026-11-21); with it vec.batch_size "auto" makes the env batches about 16,384 agents.
    Collection collection = Collection::collectors;
    // With collectors: how many env batches may have work on the GPU at the same time (the others wait their turn
    // in the order in which their workers finished). auto = as many as make up about 32,768 agents.
    cfg::AutoOr<int> collector_gpu_slots = cfg::AutoOr<int>::automatic();
    // With collectors: the GPU serves the batch with the fewest rollout steps done first, and never one that is
    // more than this many steps ahead of the slowest.
    [[=cfg::nonnegative]] int collector_lead_steps = 1;
    // Where the driver thread (the one that feeds the GPU) runs while simulator workers are pinned. false: every
    // core goes to the workers and the driver sleeps while it waits for the GPU. true: the reference's layout,
    // the last core is kept free of workers and the driver busy-waits on it; slower when a rank has fewer cores
    // than workers per env batch plus one.
    bool reserve_driver_core = false;
    // With pinned workers: false = one hardware thread per worker, as the reference pins its worker processes;
    // true = a worker may run on any hardware thread of its L3 cache domain.
    bool workers_float_in_cache_domain = false;
    // Not in the reference. With pinned workers and more workers than hardware threads (128 on a rank's 60): false =
    // the workers beyond the last whole pass over the hardware threads take the first threads of the reference's
    // order again, which puts 2.5 workers on each hardware thread of a small piece of a cache domain where the other
    // pieces have 2.1 (the second of four ranks on a NUMA node of the cluster); true = they go to the cache domains
    // with the fewest workers per hardware thread. Which worker sits in which domain decides its maps (dedicated_maps
    // and the reference's shares), so the two settings train on the same maps in another order: other numbers for a
    // seed (not with deterministic, where the worker's index decides its map and the two settings differ only in
    // time). The start-up line "rank r: ... workers / threads per cache domain" shows the plan. Stays off (user
    // decision of 2026-11-25): with worker_executors the executors of the emptier pieces help the fullest one, and
    // the ranks' rollouts take the same time with either plan (PLAN.md, 2026-11-25 06:50).
    bool even_worker_spread = false;
    // Not in the reference (default on since 2026-11-25, user decision: +6 % SPS on a half-scale copy of a full run,
    // with the same model; PLAN.md, 2026-11-25 06:50). With pinned workers: true = one executor thread per hardware
    // thread, which runs the queued steps of its cache domain's workers one after the other, each from start to end
    // (EnvPoolConfig::worker_executors); false = one thread per simulator worker, as the reference has one process
    // per worker. With more workers than hardware threads (128 on a rank's 60) the kernel time-slices two or three
    // worker threads of different env batches on a hardware thread, and every batch waits for its slowest worker.
    // The collected data is the same either way (a seed gives the same model); only the rollout's time differs.
    // Without pinned workers (pin_workers false, or auto on a machine where it does not pin) there are no executors,
    // whatever this says: an executor belongs to one hardware thread. A rank's start-up line says which it runs.
    bool worker_executors = true;
    // Not in the reference (default on since 2026-11-24: +34 % simulator throughput on the dev PC). Every env worker
    // simulates one map instead of drawing its sub-environments' maps from all maps (or its cache domain's share of
    // them). Each rank takes an equal slice of the maps (rank r of R: the slice r / R in the maps' spread order), and
    // its workers get the slice's maps in contiguous blocks along their L3 cache domains, so a domain works on few
    // maps and their data stays in its cache. Every map gets the same number of workers (to one), so the same number
    // of agents; a sub-environment's size stays random. With fewer workers than maps in a slice, every worker gets a
    // block of floor or ceil of maps / workers maps instead and every map one worker (the agents of a map in a smaller
    // block then outnumber those of a map in a larger one by that ratio). Changes which maps a rank trains on: the
    // reference draws every sub-environment's map from all maps. Needs at least as many maps as ranks.
    bool dedicated_maps = true;
    // Not in the reference (user decision of 2026-11-25). true = a seed trains the same model wherever the run
    // executes, at the price of speed: what makes the model depend on the machine is replaced by its slower form that
    // does not. Today that is one thing. The workers of a pinned rank take their hardware threads cache domain after
    // cache domain instead of in the reference's order, so that the worker's index alone decides its map
    // (dedicated_maps); by default the maps follow the cache domains of the CPUs a rank happens to get, and the same
    // seed on other CPUs (a job on a shared node, other CPUs per rank) trains another model. The model is then the
    // one of a run whose workers are not pinned (pin_workers=false), with either worker spread and with or without
    // executors. It costs 3 % SPS: rollouts take 7 % longer, because an env batch then lies in one cache domain
    // instead of in all, and a domain's hardware threads idle while its batches wait for the GPU (half-scale copy of
    // a full run, PLAN.md, 2026-11-25 17:04). Needs dedicated_maps: the reference's map shares follow the cache
    // domains by construction. Not covered: a model also depends on the number of ranks, and a requeued run does not
    // continue bit for bit (the FP8 scales kept from earlier steps are not in a checkpoint). Not the reference's
    // train.torch_deterministic, a PyTorch switch that this trainer only carries in its config files: the same
    // binary, settings, seed and CPUs give the same model here in any case.
    bool deterministic = false;
    // The simulator computes observations with the reference's own functions instead of the exact AVX-512 versions
    // of their scans (sim/fast_observations.h). Both give the same values bit for bit; true is slower and exists
    // to measure the difference and to rule the fast versions out when chasing a problem.
    bool reference_observations = false;
    // With several ranks: the all-reduce of the gradients that are final early in an optimizer step's last backward
    // pass runs while the rest of that pass computes, as the reference's DistributedDataParallel overlaps its
    // gradient buckets with backward(): with two networks the actor's while the critic's passes compute, with a
    // shared network the trunk's and the heads' (94 % of the parameters) while the encoders' backward pass computes.
    // false: one all-reduce of all gradients before the optimizer step.
    bool overlap_gradient_allreduce = true;
    // The rollout's forward pass computes the first layer of the two float32 heads as three bf16 tensor-core
    // products instead of one float32 product (policy.hpp Policy::inference_head_on_tensor_cores): the same
    // values up to the order of float32 additions (about 1e-6 relative), 40 % less time for that layer, 4 % of the
    // rollout when the GPU limits it. false: the float32 product of the reference, bit-identical to PyTorch.
    bool inference_head_on_tensor_cores = true;
    // Directory that a relative env.map_dir is resolved against; empty = the current directory.
    std::string resource_root = "";
    // Measure the GPU's tensor-core peak at start-up (needed for the MFU metrics; takes about a second).
    bool measure_tensor_core_peak = true;
    // Measure the simulator's ceiling on this rank's CPUs at start-up for this many seconds (plus a fifth of that
    // as warm-up): the agent steps per second of workers that never wait for the policy (env/simulator_peak.hpp).
    // Each rollout is then also logged as a share of that ceiling (profile/rollout_simulator_utilization), which
    // says whether data collection is limited by the CPUs; the share of busy hardware threads cannot say that.
    // The measurement uses an env pool of its own and does not change the training. 0 = do not measure.
    [[=cfg::nonnegative]] double measure_simulator_peak_seconds = 0.0;
    // Every this many epochs, time the GPU stages of one epoch and print the table (rank 0). The profiled epoch
    // waits for the GPU at every stage boundary, so it runs a little slower. 0 never profiles.
    [[=cfg::nonnegative]] int profile_interval_epochs = 0;
};

// The env section's defaults of a training. The simulator's own (sim/sim_env_config.h) stay the reference's, which its
// tests compare with bit for bit; a training differs from them in twelve keys:
// - three since 2026-12-13, run k_0163_1000's (the user: "add the 163 to the default then so that future runs all use this
//   setting"): every agent's strongest braking is drawn up to 11 m/s^2 and shown to the policy (k_0161_1000), C_acc is
//   drawn up to 3.0, 7.5 m/s^2 (k_0162_1000), and three in four wrecks leave once another agent has waited for them;
// - nine of the ten car's options since 2026-12-14, run k_0168_1000's without env.swerve_jerk_mps3 (the user: "Ok make 168
//   the default + 163", then "Ok revert to the original action space. I guess only by default for now to not brake existing
//   policies but make a note that we remove this feature in the future."; sim/README.md, "The car's options"): the largest
//   steering angle and lateral acceleration are drawn and shown, braking and cornering share the grip, the car turns about
//   its rear axle, understeers, answers late and now and then steers off by itself, all hidden, and the policy sees the
//   car's measured motion. env.swerve_jerk_mps3 stays null (the reference's 12 actions) and is kept only for existing
//   16-action policies (k_0167_1000 to k_0169_2000), to be removed in the future.
// config_set_reference_data() sets them back, and a run's saved settings without one of them read as the reference's
// (config_load_run_settings).
inline SimEnvConfig config_default_env() {
    SimEnvConfig env;
    env.brake_limit_random_max_mps2 = {true, 11.0};
    env.accel_scale_random_max = {true, 3.0};
    env.wreck_clear_share = 0.75;
    env.steer_limit_random_max_rad = {true, 0.85};
    env.lateral_limit_random_max_mps2 = {true, 8.0};
    env.grip_circle = true;
    env.rear_axle_random_max_ratio = {true, 0.34};
    env.understeer_random_max_s2pm2 = {true, 0.002};
    env.steer_lag_random_max_s = {true, 0.3};
    env.accel_lag_random_max_s = {true, 0.3};
    env.steer_offset_random_max_rad = {true, 0.07};
    env.obs_measured_motion = true;
    return env;
}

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
    // The run's wandb tag: 1 to 64 characters (wandb's limit, checked by config_validate).
    std::optional<std::string> tag;
    PolicyName policy_name = PolicyName::Drive;
    VecConfig vec;
    SimEnvConfig env = config_default_env();
    PolicyConfig policy;
    TrainConfig train;
    ExtensionConfig extensions;
    RuntimeConfig runtime;
};

using ConfigResult = std::expected<void, std::string>;

// Applies YAML text in the reference's file format on top of config. Unknown keys are errors. The sections `eval`
// and `git` and the key `no_model_upload` belong to the Python tooling: they are accepted and ignored. A setting this
// trainer had and removed (trainer_config.cpp, REMOVED_SETTINGS) is an error that says so; only
// config_load_run_settings reads past it.
ConfigResult config_load_yaml_text(TrainerConfig &config, std::string_view text, std::string_view source_name);
ConfigResult config_load_yaml_file(TrainerConfig &config, const std::string &path);

// Applies one command-line override of the form "section.key=value" or "key=value". Removed settings are errors, as
// in config_load_yaml_text.
ConfigResult config_apply_override(TrainerConfig &config, std::string_view assignment);

// Sets the settings whose defaults are not the reference's (since 2026-12-01) to the reference's values: the
// reference's model (GELU trunk, LayerNorm encoders, float32 heads, a backbone each for actor and critic) with bf16
// products (policy.backbone_activation=gelu, policy.fp32_heads=true, train.tf32=false,
// extensions.encoder_norm=layer_norm, extensions.shared_network=false, extensions.fp8_emulation=disabled,
// extensions.fp8_kernels=emulated). The optimizer stays Muon: AdamW for every parameter is no longer a setting.
void config_set_reference_design(TrainerConfig &config);

// Sets the training data and world to the reference's, which the defaults are not since 2026-12-07: self-play only
// (extensions.log_replay=false) with the reference's red-light check (extensions.red_light_rule=lines), its cars and its
// wrecks, which stay (the twelve env keys of config_default_env and env.swerve_jerk_mps3: null, false and 0), and the
// critic's whole value paid at a truncation (extensions.truncation_value_max=null). The other log-replay settings stay
// as they are; without log replay they are not read.
void config_set_reference_data(TrainerConfig &config);

// The settings of a finished run, for the programs that evaluate its models (spc_eval, the co-simulations' policy
// servers): <run_dir>/config_full.yaml, else <run_dir>/config.yaml (the reference's own runs write only that).
// A key the file does not hold takes the value of the behaviour before the key existed where that is not the default,
// so that every file reads as what its run trained: a file lacks the keys that did not exist when it was written (the
// reference's config.yaml lacks all of `extensions`; run 1's config_full.yaml has no `extensions` design keys either).
// Those keys are the design's and the training data's and world's (config_set_reference_design,
// config_set_reference_data: the runs before k_0161_1000 have none of the twelve env keys of config_default_env, those
// before k_0155_1000 no extensions.truncation_value_max, which reads as null),
// extensions.log_replay_retire_at_route_end (false before 2026-12-05, as k_0123_1000 trained),
// extensions.log_replay_min_goal_spacing and _max_goal_spacing (null, env's, before 2026-12-06) and
// extensions.log_replay_valid_starts_only and _truncate_at_route_end (false before 2026-12-07) and
// extensions.log_replay_top_speed_covers_log (false in the files without it: the key and the files that hold it are of
// 2026-12-08, the day it became the default). Every other missing
// key takes its default. Removed settings (trainer_config.cpp, REMOVED_SETTINGS) are read and dropped.
struct RunSettings {
    TrainerConfig config;
    std::string path;  // the file read
};
std::expected<RunSettings, std::string> config_load_run_settings(const std::string &run_dir);

// Checks every annotated constraint, the cross-field rules of the reference (config_schema.py) and the limits of
// this trainer. The error text lists every violation, one per line.
ConfigResult config_validate(const TrainerConfig &config);

// What a run says at its start about extensions.truncation_value_max; empty with null and when no truncation pays a
// value (train.use_value_bootstrapping=false). The bound is a number in units of reward
// (ExtensionConfig::truncation_value_max): the text ends with a warning that names every setting among
// env.reward_goal, env.reward_mode, train.normalize_rewards and train.gamma that is not the one the value 30 was
// chosen for (TRUNCATION_VALUE_MAX_CHOSEN_FOR_*).
inline constexpr double TRUNCATION_VALUE_MAX_CHOSEN_FOR_REWARD_GOAL = 1.0;
inline constexpr double TRUNCATION_VALUE_MAX_CHOSEN_FOR_GAMMA = 0.999;
std::string config_truncation_value_max_text(const TrainerConfig &config);

// The whole configuration as YAML that config_load_yaml_text reads back. With include_own_sections false the
// sections `extensions` and `runtime` are left out: the output then has only keys the reference knows, so the Python
// tooling can load it (config.yaml next to a checkpoint).
std::string config_to_yaml(const TrainerConfig &config, bool include_own_sections);

// Sizes the reference derives at start-up (rl.py PPOTrainer.__init__, vector.make and train()).
struct ResolvedSizes {
    int worker_count;                   // vec.num_envs
    int workers_per_batch;              // vec.batch_size; for auto the reference's max(num_envs / 2, 1), which
                                        // the trainer replaces by its own choice (choose_workers_per_batch)
    int agents_per_worker;              // env.num_agents
    int64_t total_agents;               // worker_count * agents_per_worker = rollout segments
    int horizon;                        // train.bptt_horizon (derived from batch_size when auto)
    int64_t batch_size;                 // transitions per rank and epoch = total_agents * horizon
    int64_t minibatch_size;             // min(train.minibatch_size, train.max_minibatch_size)
    int accumulate_minibatches;         // max(1, train.minibatch_size / train.max_minibatch_size)
    int64_t optimizer_batch_size;       // minibatch_size * accumulate_minibatches
    int64_t rank_total_timesteps;       // train.total_timesteps / world_size: rows of both kinds
    int64_t schedule_epochs;            // cosine schedule length = rank_total_timesteps / rollout_transitions
    // extensions.log_replay: zeros from config_resolve_sizes, which leaves the sizes of the training without the
    // option; the trainer sets them once it has chosen workers_per_batch (config_set_replay_workers with
    // ppo/trainer.hpp's trainer_replay_workers_per_batch). The sizes above schedule_epochs stay self-play's.
    int replay_workers_per_batch;       // log-replay workers beside the workers_per_batch self-play workers
    int replay_worker_count;            // of the rank: replay_workers_per_batch * (worker_count / workers_per_batch)
    int64_t replay_agents;              // replay_worker_count * agents_per_worker: one single-ego scenario each
    int64_t rollout_transitions;        // batch_size + replay_agents * horizon: the rows of a rollout, which the
                                        // update's buffers are sized for
};
// config must have passed config_validate.
ResolvedSizes config_resolve_sizes(const TrainerConfig &config, int world_size);
// Gives every env batch of sizes.workers_per_batch self-play workers replay_workers_per_batch log-replay workers:
// sets the four replay sizes and, a rollout having more rows, schedule_epochs. The budget counts those rows too, so
// the run has fewer epochs than without them.
void config_set_replay_workers(ResolvedSizes &sizes, int replay_workers_per_batch);

}  // namespace spc
