// Checkpoints of a run directory (train.data_dir), in safetensors files:
//
//   models/model_opengigaflow_<epoch, 6 digits>.safetensors   the policy's parameters under their PyTorch
//       state_dict names.
//       Only the newest model file is kept, as in the reference.
//   trainer_state.safetensors   everything needed to continue the run: the parameters (policy/<name>), the AdamW
//       moments (adam_first_moment/<name>, adam_second_moment/<name>) and, as metadata, the counters.
//   <train.final_model_name with the extension .safetensors>   copy of the last model, written when the run ends.
//
// Port of PPOTrainer.save_checkpoint / load_training_state / close (PufferDrive/opengigaflow/rl.py:310-324,
// 750-811). Random number state needs no saving: every draw is a function of (seed, epoch, step, row).
// All files are written atomically (temporary file, then rename).
//
// Both file kinds record the network design in their metadata (design.trunk_activation, design.encoder_norm:
// ParamLayout::design), and loading refuses a file whose recorded design differs from the layout's: a ReLU trunk
// and a GELU trunk have the same tensors, so nothing else would notice. Files without these keys (older runs, the
// reference's converted checkpoints) load as before. A model file and a trainer state must also hold exactly the
// layout's tensors (a trainer state three times: parameters and both moments), which catches a LayerNorm file
// without a recorded design given to an RMSNorm layout (its norm biases would otherwise be ignored). What cannot be
// caught is a file without a recorded design whose trunk activation differs from the configuration's.
//
// A trainer state also records its optimizer (metadata "optimizer": "adamw" or "muon"), and loading refuses a state
// of another optimizer than the caller's: with Muon the first moment of a hidden weight matrix is Muon's momentum
// buffer and its second moment is zero (ppo/ppo_update.hpp), which AdamW would misread. The trainer writes and
// expects "muon" (since 2026-12-01; until then the setting extensions.optimizer chose), so it refuses the states of
// AdamW runs. States written before the key existed (2026-11-26) are AdamW's.
#pragma once

#include "policy/policy.hpp"

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace spc {

inline constexpr const char *TRAINER_STATE_FILE_NAME = "trainer_state.safetensors";
inline constexpr const char *TRAINER_STATE_VERSION = "spc-1";

// The counters of a run that a checkpoint carries besides the tensors.
struct TrainerCounters {
    int64_t epoch = 0;                 // completed epochs
    int64_t global_step = 0;           // self-play agent steps collected by this rank
    int64_t replay_step = 0;           // log-replay rows collected by this rank beside them (extensions.log_replay)
    int64_t optimizer_step_count = 0;  // AdamW's t
    uint64_t permutation_counter = 0;  // permutations drawn so far
    double ema_max = 0.0;              // state of the advantage filter
    double best_score = 0.0;           // best environment score seen (-infinity before the first)
};

// Every row the rank has collected: what train.total_timesteps counts (a rank's share of it) and, summed over the
// ranks, a log line's step.
inline int64_t trainer_collected_steps(const TrainerCounters &counters) {
    return counters.global_step + counters.replay_step;
}

struct TrainerStateTensors {
    std::vector<float> params;         // flat-buffer order of the layout
    std::vector<float> first_moment;
    std::vector<float> second_moment;
};

// "<data_dir>/models/model_opengigaflow_000050.safetensors"
std::string checkpoint_model_path(const std::string &data_dir, int64_t epoch);

// Writes the model file of this epoch (unless it exists) and removes every other model_*.safetensors in models/.
// Returns the model file's path.
std::expected<std::string, std::string> checkpoint_save_model(const std::string &data_dir, const ParamLayout &layout,
                                                              const std::vector<float> &params, int64_t epoch);

// optimizer: "adamw" or "muon" (ppo_update.hpp, optimizer_name)
std::expected<void, std::string> checkpoint_save_trainer_state(const std::string &data_dir, const ParamLayout &layout,
                                                               const TrainerStateTensors &tensors,
                                                               const TrainerCounters &counters,
                                                               const std::string &run_name,
                                                               const std::string &optimizer = "adamw");

struct LoadedTrainerState {
    TrainerStateTensors tensors;
    TrainerCounters counters;
    // false: the state has no "replay_step" (written before 2026-12-09, when the budget and a line's step were the
    // self-play steps alone) and counters.replay_step is 0. The trainer then takes the count its present settings
    // give (trainer.cpp, replay_step_of_an_older_state).
    bool replay_step_recorded = true;
};
// optimizer: the configured one; a state of another optimizer is refused
std::expected<LoadedTrainerState, std::string> checkpoint_load_trainer_state(const std::string &path,
                                                                            const ParamLayout &layout,
                                                                            const std::string &optimizer = "adamw");

// The policy parameters of a model file (state_dict names without prefix).
std::expected<std::vector<float>, std::string> checkpoint_load_model(const std::string &path,
                                                                    const ParamLayout &layout);

// Copies a file atomically (final model, best model).
std::expected<void, std::string> checkpoint_copy_file(const std::string &source_path, const std::string &target_path);

// The run directory a model file belongs to: the parent of its models/ or best_models/ directory, else its own
// directory (resolve_run_dir in the reference).
std::string checkpoint_run_dir_of_model(const std::string &model_path);

}  // namespace spc
