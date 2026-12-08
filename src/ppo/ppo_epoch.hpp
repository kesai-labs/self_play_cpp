// One PPO update over a collected rollout: advantages, the advantage filter, and the epochs of minibatches.
// Port of PufferDrive/opengigaflow/rl.py _compute_advantages and _train_ppo_transition (551-693).
#pragma once

#include "ppo/ppo_update.hpp"
#include "ppo/rollout.hpp"

#include <cstdint>
#include <optional>

namespace spc {

// Device scratch of the transition selection, sized for all transitions of a rollout.
struct EpochSelection {
    int64_t transition_capacity = 0;
    int32_t *index_a = nullptr;        // [capacity]: the kept transitions, then scratch of the permutation
    int32_t *index_b = nullptr;        // [capacity]: the other of the two roles
    float *abs_advantage = nullptr;    // [capacity]
    uint64_t *permutation_keys = nullptr;  // [capacity]
    double *valid_sums = nullptr;      // f64 [5], see spc_valid_statistics
};
void epoch_selection_create(gpu::Device &device, EpochSelection &selection, int64_t transition_capacity);

struct EpochSettings {
    PpoSettings ppo;
    float gamma = 0.999f;
    float gae_lambda = 0.95f;
    int update_epochs = 3;
    int64_t minibatch_size = 0;        // min(train.minibatch_size, train.max_minibatch_size)
    int accumulate_minibatches = 1;    // minibatches per optimiser step
    bool discard_partial_minibatch = true;
    bool adv_filter_enabled = true;
    double adv_filter_ewma_beta = 0.25;
    double adv_filter_threshold_scale = 0.01;
    double adv_filter_quantile = 1.0;  // 1: the threshold follows the largest |advantage|; below: this quantile of it
    std::optional<int> adv_filter_fixed_minibatch_count;
    float ent_coef = 0.01f;            // entropy coefficient in effect this epoch
    double learning_rate = 5e-4;       // learning rate in effect this epoch
    uint64_t permutation_seed = 0;     // Philox key of the minibatch permutations (differs per rank)
};

// What the reference logs as losses/* for one epoch (NaN where the reference has no value), and
// discounted_returns, which the reference does not log.
struct EpochLosses {
    double policy_loss = 0.0, value_loss = 0.0, entropy = 0.0, approx_kl = 0.0, clipfrac = 0.0;
    double masked_fraction = 0.0;
    double ema_max = 0.0;              // threshold mode only
    bool has_ema_max = false;
    double filter_threshold = 0.0, kept_fraction = 0.0, filtered_fraction = 0.0;  // with the filter enabled
    bool has_filter = false;
    double actor_grad_norm = 0.0, critic_grad_norm = 0.0;  // of the last optimiser step
    bool has_grad_norm = false;
    double explained_variance = 0.0;
    // Mean over the rollout's valid transitions of the returns, advantages + values: the critic's targets,
    // lambda-returns with train.gamma and train.gae_lambda, bootstrapped from the critic's values. CaRL logs this as
    // discounted_returns (carla_closed_loop/team_code_roach/dd_ppo.py:1384; ppo.cpp src/carla/ac_ppo_carla.cpp:710).
    // NaN without a valid transition.
    double discounted_returns = 0.0;
    // Mean over the same transitions of the critic's values from the rollout, sum(returns) - sum(advantages) of
    // spc_valid_statistics: what the critic predicts next to what it is trained toward (discounted_returns). Ours,
    // not the reference's or CaRL's (src/ppo/README.md). NaN without a valid transition.
    double value_mean = 0.0;
};

struct EpochResult {
    EpochLosses losses;
    int64_t trained_transition_count = 0;  // update_epochs * retained transitions: the update's share of the MFU
    int64_t optimizer_step_count = 0;
    int64_t minibatch_count = 0;
    // This rank's transitions with mask 1, and those of them that train: what the advantage filter kept, or without
    // the filter the trim to the ranks' smallest count (before a partial minibatch is discarded).
    int64_t valid_count = 0, kept_count = 0;
    // Of the two, the rows of the log-replay workers (RolloutBuffer::replay_batch_agent_count); 0 without such rows.
    int64_t replay_valid_count = 0, replay_kept_count = 0;
};

// epoch: the trainer's epoch counter (the filter's EMA starts at epoch 0). ema_max: the filter's state, updated.
// permutation_counter: advanced by one per permutation drawn, so every permutation of a run is distinct.
// Waits for the stream before it returns.
EpochResult ppo_update_epoch(gpu::Device &device, Comm &comm, Policy &policy, UpdateWorkspace &workspace,
                             EpochSelection &selection, RolloutBuffer &rollout, const EpochSettings &settings,
                             int64_t epoch, double &ema_max, uint64_t &permutation_counter);

}  // namespace spc
