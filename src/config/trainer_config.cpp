#include "config/trainer_config.hpp"

#include "base/check.hpp"
#include "config/yaml_subset.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace spc {

namespace {

// Top-level entries of the reference's config files that belong to the Python tooling.
constexpr std::array<std::string_view, 3> IGNORED_YAML_KEYS = {"eval", "git", "no_model_upload"};

// Settings this trainer had and removed. The saved settings of older runs still hold them: config_load_run_settings
// drops them; as a setting for training they are errors that say what happened.
struct RemovedSetting {
    std::string_view path;
    std::string_view note;
};
constexpr std::string_view HIGH_SPEED_NOTE =
    "was removed on 2026-12-08: an experiment of the high-speed work that brought nothing (AGENTS.md section 12, \"The Town06 "
    "test\")";
constexpr std::string_view COLLISION_RULE_NOTE =
    "was removed on 2026-12-08: every collision of the replay ego counts; policies trained without some of them drove less "
    "safely (AGENTS.md section 12, \"The stop at the last goal\")";
constexpr std::string_view COMFORT_BOUNDS_NOTE =
    "was removed on 2026-12-08: the comfort term's bounds are the reference's; run k_0147_1000 with 4.05 m/s^2 drove half as far per "
    "infraction as k_0132_1000 (AGENTS.md section 12)";
constexpr std::string_view LOG_END_NOTE =
    "was removed on 2026-12-09: an experiment on what the end of a replay log is worth that brought nothing; run k_0153_1000 "
    "with finite episodes held the human's speed on highways and lost score in nuPlan and self-play (AGENTS.md section 12, "
    "\"What a log's end is worth\")";
constexpr std::string_view TURN_GATES_NOTE =
    "was removed on 2026-12-14, the day it was built: goals in front of the turns that one lane alone takes; policies trained "
    "without them reach 98 % of them in self-play (docs/decisions.md, \"Goals that count only in the route's lane\")";
constexpr std::array<RemovedSetting, 20> REMOVED_SETTINGS = {{
    {"extensions.optimizer",
     "was removed on 2026-12-01: every run steps the hidden layers' weight matrices with Muon and the other parameters "
     "with AdamW (extensions.muon_*, train.adam_*; AGENTS.md section 4.2)"},
    {"extensions.overspeed_reward_scale", HIGH_SPEED_NOTE},
    {"extensions.crashed_agent_seconds", HIGH_SPEED_NOTE},
    {"extensions.light_traffic_maps", HIGH_SPEED_NOTE},
    {"extensions.light_traffic_max_agents", HIGH_SPEED_NOTE},
    {"extensions.light_traffic_penalty_scale", HIGH_SPEED_NOTE},
    {"extensions.goal_reward_spread", HIGH_SPEED_NOTE},
    {"env.obs_merge_max_deviation_m", HIGH_SPEED_NOTE},
    {"extensions.log_replay_at_fault_collisions_only", COLLISION_RULE_NOTE},
    {"extensions.log_replay_excuse_hits_from_behind", COLLISION_RULE_NOTE},
    {"extensions.log_replay_next_scenario_at_route_end",
     "was removed on 2026-12-08: run k_0130_1000 with it was worse than k_0129_1000 with "
     "extensions.log_replay_truncate_at_route_end (AGENTS.md section 12)"},
    {"extensions.adv_filter_quantile",
     "was removed on 2026-12-08: the advantage filter's threshold follows the largest |advantage|; run k_0131_1000 with a quantile "
     "was no better than k_0130_1000 (AGENTS.md section 12, \"The filter on a quantile\")"},
    {"env.comfort_max_brake_mps2", COMFORT_BOUNDS_NOTE},
    {"env.comfort_max_lateral_mps2", COMFORT_BOUNDS_NOTE},
    {"extensions.log_replay_end_value", LOG_END_NOTE},
    {"extensions.log_replay_route_ends_with_log", LOG_END_NOTE},
    {"env.critic_time_left", LOG_END_NOTE},
    {"env.time_limit_terminal", LOG_END_NOTE},
    {"env.turn_gate_share", TURN_GATES_NOTE},
    {"env.turn_gate_radius_max", TURN_GATES_NOTE},
}};

const RemovedSetting *removed_setting(std::string_view path) {
    for (const RemovedSetting &removed : REMOVED_SETTINGS) {
        if (removed.path == path) return &removed;
    }
    return nullptr;
}

// Sets the parsed entries on config; drop_removed: skip the removed settings instead of refusing them.
ConfigResult apply_yaml_entries(TrainerConfig &config, const std::vector<cfg::YamlEntry> &entries,
                                std::string_view source_name, bool drop_removed) {
    for (const cfg::YamlEntry &entry : entries) {
        if (const RemovedSetting *removed = removed_setting(entry.path)) {
            if (drop_removed) continue;
            return std::unexpected(std::format("{}: line {}: the setting '{}' {}", source_name, entry.line_number,
                                               entry.path, removed->note));
        }
        cfg::SetResult result = cfg::set_by_path(config, entry.path, entry.value_text);
        if (result.status == cfg::SetStatus::unknown_key) {
            return std::unexpected(
                std::format("{}: line {}: unknown setting '{}'", source_name, entry.line_number, entry.path));
        }
        if (result.status == cfg::SetStatus::bad_value) {
            return std::unexpected(
                std::format("{}: line {}: {}: {}", source_name, entry.line_number, entry.path, result.message));
        }
    }
    return {};
}

std::expected<std::string, std::string> read_text_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::unexpected(std::format("cannot open config file '{}'", path));
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::string join_lines(const std::vector<std::string> &lines, std::string_view separator) {
    std::string joined;
    for (const std::string &line : lines) {
        if (!joined.empty()) joined += separator;
        joined += line;
    }
    return joined;
}

void require(std::vector<std::string> &violations, bool condition, std::string message) {
    if (!condition) violations.push_back(std::move(message));
}

// Port of the train/vec part of _validate_cross_field_constraints in config_schema.py (training context).
void collect_cross_field_violations(const TrainerConfig &config, std::vector<std::string> &violations) {
    const TrainConfig &train = config.train;
    const VecConfig &vec = config.vec;

    require(violations, !(train.batch_size.is_auto && train.bptt_horizon.is_auto),
            "train: batch_size and bptt_horizon cannot both be 'auto'");
    require(violations, train.batch_size.is_auto || train.batch_size.value > 0,
            "train.batch_size: must be a positive integer");
    require(violations, train.bptt_horizon.is_auto || train.bptt_horizon.value > 0,
            "train.bptt_horizon: must be a positive integer");
    require(violations, vec.num_workers.is_auto || vec.num_workers.value > 0,
            "vec.num_workers: must be a positive integer");
    require(violations, vec.batch_size.is_auto || vec.batch_size.value > 0,
            "vec.batch_size: must be a positive integer");
    require(violations, config.runtime.update_chunk_rows.is_auto || config.runtime.update_chunk_rows.value > 0,
            "runtime.update_chunk_rows: must be a positive integer");
    require(violations, config.runtime.collector_gpu_slots.is_auto || config.runtime.collector_gpu_slots.value > 0,
            "runtime.collector_gpu_slots: must be a positive integer");
    constexpr int64_t MAX_C_SEED = 0x7FFFFFFF;
    require(violations, !vec.seed || *vec.seed <= MAX_C_SEED,
            std::format("vec.seed: must not exceed the C RNG maximum {}", MAX_C_SEED));
    if (!violations.empty()) return;  // the rules below divide by these values

    require(violations,
            train.minibatch_size <= train.max_minibatch_size || train.minibatch_size % train.max_minibatch_size == 0,
            "train.minibatch_size: must be divisible by train.max_minibatch_size when it exceeds that value");
    require(violations, train.batch_size.is_auto || train.batch_size.value >= train.minibatch_size,
            "train.batch_size: must be at least train.minibatch_size");

    int64_t effective_minibatch_size = std::min(train.minibatch_size, train.max_minibatch_size);
    int64_t total_agents = (int64_t) vec.num_envs * config.env.num_agents;
    if (train.adv_filter_fixed_minibatch_count) {
        const char *path = "train.adv_filter_fixed_minibatch_count";
        require(violations, train.adv_filter_enabled, std::format("{}: requires train.adv_filter_enabled", path));
        require(violations, train.adv_filter_leak_fraction <= 0.0,
                std::format("{}: cannot be combined with train.adv_filter_leak_fraction", path));
        require(violations, !train.min_batch_size, std::format("{}: cannot be combined with train.min_batch_size", path));
        if (!train.bptt_horizon.is_auto || !train.batch_size.is_auto) {
            int64_t resolved_batch_size =
                train.batch_size.is_auto ? total_agents * train.bptt_horizon.value : train.batch_size.value;
            int64_t fixed_transition_count = (int64_t) *train.adv_filter_fixed_minibatch_count * train.minibatch_size;
            require(violations, fixed_transition_count <= resolved_batch_size,
                    std::format("{}: {} transitions exceed the batch_size ({})", path, fixed_transition_count,
                                resolved_batch_size));
        }
    }
    if (!train.bptt_horizon.is_auto) {
        int horizon = train.bptt_horizon.value;
        require(violations, effective_minibatch_size % horizon == 0,
                "train.minibatch_size: the effective minibatch size must be divisible by train.bptt_horizon");
        if (train.batch_size.is_auto) {
            int64_t derived_batch_size = total_agents * horizon;
            require(violations, derived_batch_size >= train.minibatch_size,
                    std::format("train.batch_size: the derived batch_size ({}) must be at least train.minibatch_size ({})",
                                derived_batch_size, train.minibatch_size));
        } else {
            int64_t segments = train.batch_size.value / horizon;
            require(violations, total_agents <= segments,
                    std::format("train.batch_size: total agents ({}) must be <= segments ({}) (batch_size {} // "
                                "bptt_horizon {})",
                                total_agents, segments, train.batch_size.value, horizon));
        }
    } else {
        require(violations, train.batch_size.value >= total_agents,
                std::format("train.batch_size: batch_size {} must be at least total agents {} to automatically "
                            "derive bptt_horizon",
                            train.batch_size.value, total_agents));
        if (train.batch_size.value >= total_agents) {
            int64_t horizon = train.batch_size.value / total_agents;
            require(violations, effective_minibatch_size % horizon == 0,
                    std::format("train.minibatch_size: the effective minibatch size ({}) must be divisible by the "
                                "auto-computed bptt_horizon ({})",
                                effective_minibatch_size, horizon));
        }
    }
    require(violations, !train.render_num_maps || *train.render_num_maps <= config.env.num_maps,
            "train.render_num_maps: must not exceed env.num_maps");
    // The truncation at a replay route's end takes the goal's reward back because the critic's value of the last
    // observation stands for it; with no value paid at a truncation the goal would be lost without a word.
    require(violations, !config.extensions.log_replay || train.use_value_bootstrapping
                            || !config.extensions.log_replay_truncate_at_route_end,
            "train.use_value_bootstrapping: false needs extensions.log_replay_truncate_at_route_end=false in a training "
            "with log replay (the goal at a route's end is then paid, with a terminal: "
            "extensions.log_replay_retire_at_route_end)");
    // the bound is on the value a truncation pays: with no value paid it would bound nothing
    require(violations, !config.extensions.truncation_value_max || train.use_value_bootstrapping,
            "extensions.truncation_value_max: needs train.use_value_bootstrapping=true (without it no truncation pays "
            "a value)");
    // only a log-replay ego has a logged pose: without replay workers the reward pays nobody
    require(violations, config.extensions.log_replay || !(config.env.human_pose_reward > 0.0),
            "env.human_pose_reward: above 0 needs extensions.log_replay=true (self-play has no logged pose to pay "
            "for)");
    // the replay goals' spacing, a null end being env's (as tape_worker.cpp's replay_source_open takes it)
    const double replay_min_spacing = config.extensions.log_replay_min_goal_spacing.value_or(config.env.min_goal_spacing);
    const double replay_max_spacing = config.extensions.log_replay_max_goal_spacing.value_or(config.env.max_goal_spacing);
    require(violations, replay_min_spacing <= replay_max_spacing,
            std::format("extensions.log_replay_min_goal_spacing: {} m is more than extensions.log_replay_max_goal_spacing "
                        "{} m (a null one is env.min_goal_spacing or env.max_goal_spacing)",
                        replay_min_spacing, replay_max_spacing));
}

// What the reference can be configured to do but this trainer does not implement. Each line names the key, so a
// user sees exactly which setting to change instead of getting silently different behaviour.
void collect_unsupported_settings(const TrainerConfig &config, std::vector<std::string> &violations) {
    const PolicyConfig &policy = config.policy;
    const TrainConfig &train = config.train;
    const char *suffix = " (the only value this C++ trainer implements)";
    auto supported = [&](bool condition, std::string_view key, std::string_view required_value) {
        require(violations, condition, std::format("{}: must be {}{}", key, required_value, suffix));
    };
    supported(policy.encoder_activation == Activation::relu, "policy.encoder_activation", "relu");
    supported(policy.encoder_layer_norm, "policy.encoder_layer_norm", "true");
    supported(policy.backbone_activation == Activation::gelu || policy.backbone_activation == Activation::relu,
              "policy.backbone_activation", "gelu or relu");
    supported(!policy.backbone_layer_norm, "policy.backbone_layer_norm", "false");
    supported(policy.backbone_num_layers >= 1, "policy.backbone_num_layers", "at least 1");
    supported(policy.actor_num_layers == 1, "policy.actor_num_layers", "1");
    supported(policy.critic_num_layers == 1, "policy.critic_num_layers", "1");
    supported(!policy.actor_head_layer_norm, "policy.actor_head_layer_norm", "false");
    supported(!policy.critic_head_layer_norm, "policy.critic_head_layer_norm", "false");
    require(violations, policy.fp32_heads || policy.backbone_activation == Activation::relu,
            "policy.fp32_heads: false (bf16 heads) is implemented for policy.backbone_activation=relu only");
    // The reference's own rule (rl.py, PPOTrainer.__init__ and the evaluation): tf32 false promises pure float32
    // matrix products, and under bf16 precision that needs float32 heads. So bf16 heads go with train.tf32=true, as
    // there. In this trainer the value changes nothing then: with bf16 heads no float32 matrix product is left.
    require(violations, train.tf32 || policy.fp32_heads || train.precision != Precision::bfloat16,
            "train.tf32: false with train.precision=bfloat16 requires policy.fp32_heads=true (the reference's rule); "
            "set train.tf32=true for bf16 heads");
    require(violations,
            !config.extensions.shared_network
                || (policy.backbone_activation == Activation::relu && !policy.fp32_heads),
            "extensions.shared_network: true (one backbone for actor and critic) is implemented for "
            "policy.backbone_activation=relu with policy.fp32_heads=false only");
    // the value head's own inputs are implemented for the shared network (src/policy/policy.hpp)
    require(violations,
            config.extensions.shared_network || !(config.env.human_pose_reward > 0.0)
                || config.env.human_pose_critic_inputs == SIM_HUMAN_POSE_CRITIC_INPUTS_NONE,
            "env.human_pose_critic_inputs: flag and pose need extensions.shared_network=true (the value head's own "
            "inputs are implemented for the shared network only); none trains without them");
    require(violations,
            config.extensions.fp8_emulation == Fp8EmulationKind::disabled
                || (policy.backbone_activation == Activation::relu && !policy.fp32_heads),
            "extensions.fp8_emulation: forward and all are implemented for policy.backbone_activation=relu with "
            "policy.fp32_heads=false only");
    require(violations,
            config.extensions.fp8_kernels == Fp8KernelsKind::emulated
                || config.extensions.fp8_emulation != Fp8EmulationKind::disabled,
            "extensions.fp8_kernels: native computes the FP8 emulation's numbers natively: it needs "
            "extensions.fp8_emulation forward or all");
    // wandb refuses a run whose tag is not 1 to 64 characters long (UpsertBucket: HTTP 400), and the trainer then
    // trains without the upload: a full run started that way on 2026-11-25
    require(violations, !config.tag || (!config.tag->empty() && config.tag->size() <= 64),
            std::format("tag: wandb takes 1 to 64 characters, this one has {}", config.tag ? config.tag->size() : 0));
    require(violations, !config.runtime.deterministic || config.runtime.dedicated_maps,
            "runtime.deterministic: needs runtime.dedicated_maps=true (the reference's map shares follow the cache "
            "domains of the CPUs a rank gets)");
    // tensor_sticky, the default, asks for nothing: it applies where the native trunk's gradient products exist and
    // is tensor everywhere else (trainer_config.hpp)
    require(violations,
            config.extensions.fp8_scaling != Fp8ScalingKind::block
                || (config.extensions.fp8_kernels == Fp8KernelsKind::native
                    && config.extensions.fp8_emulation == Fp8EmulationKind::all),
            "extensions.fp8_scaling: block is implemented for extensions.fp8_kernels=native with "
            "extensions.fp8_emulation=all only");
    {
        const int encoder_width_sum = policy.ego_input_size + policy.partner_input_size + policy.lane_input_size +
                                      policy.boundary_input_size + policy.traffic_control_input_size + policy.context_input_size;
        require(violations,
                config.extensions.fp8_scaling != Fp8ScalingKind::nvfp4
                    || (config.extensions.fp8_kernels == Fp8KernelsKind::native
                        && config.extensions.fp8_emulation == Fp8EmulationKind::all && config.extensions.shared_network
                        && policy.backbone_hidden_size % 128 == 0 && encoder_width_sum % 128 == 0),
                "extensions.fp8_scaling: nvfp4 is implemented for extensions.fp8_kernels=native with "
                "extensions.fp8_emulation=all and extensions.shared_network=true, with policy.backbone_hidden_size and "
                "the sum of the six policy.*_input_size as multiples of 128");
    }
    supported(policy.fused_slot_encoder, "policy.fused_slot_encoder", "true");
    supported(policy.action_type == ActionType::discrete, "policy.action_type", "discrete");
    for (auto [key, width] : {std::pair{"policy.partner_input_size", policy.partner_input_size},
                              std::pair{"policy.lane_input_size", policy.lane_input_size},
                              std::pair{"policy.boundary_input_size", policy.boundary_input_size},
                              std::pair{"policy.traffic_control_input_size", policy.traffic_control_input_size}}) {
        require(violations, width == 64 || width == 128 || width == 256,
                std::format("{}: the fused slot encoder supports the widths 64, 128 and 256, got {}", key, width));
    }
    supported(train.precision == Precision::bfloat16, "train.precision", "bfloat16");
    // TensorFloat-32 for float32 matrix products is not implemented; only bf16 heads have none (see above)
    supported(!train.tf32 || !policy.fp32_heads, "train.tf32", "false while policy.fp32_heads is true");
    supported(train.rollout_dtype == RolloutDtype::float16, "train.rollout_dtype", "float16");
    supported(train.device == "cuda", "train.device", "cuda");
    supported(!train.min_batch_size, "train.min_batch_size", "null");
    supported(train.adv_filter_leak_fraction == 0.0, "train.adv_filter_leak_fraction", "0");
    supported(!train.render, "train.render", "false");
    supported(config.vec.num_workers.is_auto || config.vec.num_workers.value == config.vec.num_envs, "vec.num_workers",
              "auto or equal to vec.num_envs");
    supported(config.vec.backend == VectorBackend::Multiprocessing, "vec.backend", "Multiprocessing");
    // The reference lets batch_size exceed one pass over the agents (several segments per agent and epoch).
    if (!train.batch_size.is_auto && !train.bptt_horizon.is_auto) {
        int64_t one_pass = (int64_t) config.vec.num_envs * config.env.num_agents * train.bptt_horizon.value;
        supported(train.batch_size.value == one_pass, "train.batch_size",
                  "auto or vec.num_envs * env.num_agents * train.bptt_horizon");
    }
}

}  // namespace

ConfigResult config_load_yaml_text(TrainerConfig &config, std::string_view text, std::string_view source_name) {
    auto entries = cfg::parse_yaml_subset(text, IGNORED_YAML_KEYS);
    if (!entries) return std::unexpected(std::format("{}: {}", source_name, entries.error()));
    return apply_yaml_entries(config, *entries, source_name, false);
}

ConfigResult config_load_yaml_file(TrainerConfig &config, const std::string &path) {
    auto text = read_text_file(path);
    if (!text) return std::unexpected(text.error());
    return config_load_yaml_text(config, *text, path);
}

ConfigResult config_apply_override(TrainerConfig &config, std::string_view assignment) {
    size_t equals = assignment.find('=');
    if (equals == std::string_view::npos || equals == 0) {
        return std::unexpected(std::format("override '{}' is not of the form section.key=value", assignment));
    }
    std::string_view path = assignment.substr(0, equals);
    std::string_view value_text = assignment.substr(equals + 1);
    if (const RemovedSetting *removed = removed_setting(path)) {
        return std::unexpected(std::format("override '{}': the setting '{}' {}", assignment, path, removed->note));
    }
    cfg::SetResult result = cfg::set_by_path(config, path, value_text);
    if (result.status == cfg::SetStatus::unknown_key) {
        return std::unexpected(std::format("override '{}': unknown setting '{}'", assignment, path));
    }
    if (result.status == cfg::SetStatus::bad_value) {
        return std::unexpected(std::format("override '{}': {}", assignment, result.message));
    }
    return {};
}

void config_set_reference_design(TrainerConfig &config) {
    config.policy.backbone_activation = Activation::gelu;
    config.policy.fp32_heads = true;
    config.train.tf32 = false;
    config.extensions.encoder_norm = EncoderNormKind::layer_norm;
    config.extensions.shared_network = false;
    config.extensions.fp8_emulation = Fp8EmulationKind::disabled;
    config.extensions.fp8_kernels = Fp8KernelsKind::emulated;
}

void config_set_reference_data(TrainerConfig &config) {
    config.extensions.log_replay = false;
    config.extensions.red_light_rule = RedLightRule::lines;
    const SimEnvConfig reference;
    config.env.brake_limit_random_max_mps2 = reference.brake_limit_random_max_mps2;
    config.env.accel_scale_random_max = reference.accel_scale_random_max;
    config.env.wreck_clear_share = reference.wreck_clear_share;
    config.env.steer_limit_random_max_rad = reference.steer_limit_random_max_rad;
    config.env.lateral_limit_random_max_mps2 = reference.lateral_limit_random_max_mps2;
    config.env.swerve_jerk_mps3 = reference.swerve_jerk_mps3;
    config.env.grip_circle = reference.grip_circle;
    config.env.rear_axle_random_max_ratio = reference.rear_axle_random_max_ratio;
    config.env.understeer_random_max_s2pm2 = reference.understeer_random_max_s2pm2;
    config.env.steer_lag_random_max_s = reference.steer_lag_random_max_s;
    config.env.accel_lag_random_max_s = reference.accel_lag_random_max_s;
    config.env.steer_offset_random_max_rad = reference.steer_offset_random_max_rad;
    config.env.obs_measured_motion = reference.obs_measured_motion;
}

std::expected<RunSettings, std::string> config_load_run_settings(const std::string &run_dir) {
    RunSettings settings;
    settings.path = run_dir + "/config_full.yaml";
    if (!std::filesystem::is_regular_file(settings.path)) settings.path = run_dir + "/config.yaml";
    auto text = read_text_file(settings.path);
    if (!text) return std::unexpected(text.error());
    auto entries = cfg::parse_yaml_subset(*text, IGNORED_YAML_KEYS);
    if (!entries) return std::unexpected(std::format("{}: {}", settings.path, entries.error()));
    // a key the file lacks: what the run trained before the key existed (trainer_config.hpp)
    config_set_reference_design(settings.config);
    config_set_reference_data(settings.config);
    settings.config.extensions.log_replay_retire_at_route_end = false;
    settings.config.extensions.log_replay_valid_starts_only = false;
    settings.config.extensions.log_replay_truncate_at_route_end = false;
    settings.config.extensions.log_replay_top_speed_covers_log = false;
    settings.config.extensions.log_replay_min_goal_spacing.reset();
    settings.config.extensions.log_replay_max_goal_spacing.reset();
    if (ConfigResult applied = apply_yaml_entries(settings.config, *entries, settings.path, true); !applied) {
        return std::unexpected(applied.error());
    }
    return settings;
}

ConfigResult config_validate(const TrainerConfig &config) {
    std::vector<std::string> violations;
    cfg::collect_constraint_violations(config, "", violations);
    if (violations.empty()) collect_cross_field_violations(config, violations);
    collect_unsupported_settings(config, violations);
    if (violations.empty()) return {};
    return std::unexpected("invalid configuration:\n  " + join_lines(violations, "\n  "));
}

std::string config_truncation_value_max_text(const TrainerConfig &config) {
    if (!config.extensions.truncation_value_max) return {};
    std::string text = std::format("truncations: a truncated step pays at most a value of {} "
                                   "(extensions.truncation_value_max, a number in units of reward)",
                                   *config.extensions.truncation_value_max);
    std::string changed;
    auto note = [&](bool differs, const std::string &setting) {
        if (differs) changed += (changed.empty() ? "" : ", ") + setting;
    };
    note(config.env.reward_goal != TRUNCATION_VALUE_MAX_CHOSEN_FOR_REWARD_GOAL,
         std::format("env.reward_goal={}", config.env.reward_goal));
    note(config.env.reward_mode != SIM_REWARD_MODE_GIGAFLOW, "env.reward_mode=carl");
    note(config.train.normalize_rewards, "train.normalize_rewards=true");
    note(config.train.gamma != TRUNCATION_VALUE_MAX_CHOSEN_FOR_GAMMA, std::format("train.gamma={}", config.train.gamma));
    if (!changed.empty()) {
        text += std::format("; WARNING: 30 was chosen for env.reward_goal={}, env.reward_mode=gigaflow, "
                            "train.normalize_rewards=false and train.gamma={}, and this run has {}: check that the "
                            "bound is still above the values a healthy run pays (AGENTS.md section 4.2)",
                            TRUNCATION_VALUE_MAX_CHOSEN_FOR_REWARD_GOAL, TRUNCATION_VALUE_MAX_CHOSEN_FOR_GAMMA, changed);
    }
    return text;
}

std::string config_to_yaml(const TrainerConfig &config, bool include_own_sections) {
    std::vector<cfg::KeyValue> key_values;
    cfg::collect_key_values(config, "", key_values);
    std::string yaml;
    std::string open_section;
    for (const cfg::KeyValue &key_value : key_values) {
        size_t dot = key_value.path.find('.');
        if (dot == std::string::npos) {
            yaml += std::format("{}: {}\n", key_value.path, key_value.value_text);
            open_section.clear();
            continue;
        }
        std::string section = key_value.path.substr(0, dot);
        if ((section == "runtime" || section == "extensions") && !include_own_sections) continue;
        if (section != open_section) {
            yaml += std::format("{}:\n", section);
            open_section = section;
        }
        yaml += std::format("  {}: {}\n", key_value.path.substr(dot + 1), key_value.value_text);
    }
    return yaml;
}

ResolvedSizes config_resolve_sizes(const TrainerConfig &config, int world_size) {
    const TrainConfig &train = config.train;
    ResolvedSizes sizes{};
    sizes.worker_count = config.vec.num_envs;
    sizes.workers_per_batch =
        config.vec.batch_size.is_auto ? std::max(config.vec.num_envs / 2, 1) : config.vec.batch_size.value;
    sizes.agents_per_worker = config.env.num_agents;
    sizes.total_agents = (int64_t) sizes.worker_count * sizes.agents_per_worker;
    if (train.batch_size.is_auto) {
        sizes.horizon = train.bptt_horizon.value;
        sizes.batch_size = sizes.total_agents * sizes.horizon;
    } else if (train.bptt_horizon.is_auto) {
        sizes.batch_size = train.batch_size.value;
        sizes.horizon = (int) (sizes.batch_size / sizes.total_agents);
    } else {
        sizes.batch_size = train.batch_size.value;
        sizes.horizon = train.bptt_horizon.value;
    }
    sizes.minibatch_size = std::min(train.minibatch_size, train.max_minibatch_size);
    sizes.accumulate_minibatches = (int) std::max<int64_t>(1, train.minibatch_size / train.max_minibatch_size);
    sizes.optimizer_batch_size = sizes.minibatch_size * sizes.accumulate_minibatches;
    sizes.rank_total_timesteps = train.total_timesteps / world_size;
    config_set_replay_workers(sizes, 0);
    return sizes;
}

void config_set_replay_workers(ResolvedSizes &sizes, int replay_workers_per_batch) {
    SPC_CHECK(replay_workers_per_batch >= 0 && sizes.workers_per_batch > 0);
    sizes.replay_workers_per_batch = replay_workers_per_batch;
    sizes.replay_worker_count = replay_workers_per_batch * (sizes.worker_count / sizes.workers_per_batch);
    sizes.replay_agents = (int64_t) sizes.replay_worker_count * sizes.agents_per_worker;
    sizes.rollout_transitions = sizes.batch_size + sizes.replay_agents * sizes.horizon;
    sizes.schedule_epochs = sizes.rank_total_timesteps / sizes.rollout_transitions;
}

}  // namespace spc
