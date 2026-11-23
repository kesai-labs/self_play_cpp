// One shard of a self-play evaluation on one GPU: the port of rl.py _run_eval_rollout with this trainer's policy.
//
//   per step and env batch:  eval_pool_recv -> float32 observations to the GPU -> policy_forward_inference_f32
//                            -> spc_eval_select_actions (mean or mode) -> actions to the host -> eval_pool_send
//
// until every scenario of the shard has finished. The episodes come back in the reference's order (by the step
// that finished them, then worker, then sub-environment). The policy's float32 head is computed by the float32
// product (Policy::inference_head_on_tensor_cores false), bit-identical with PyTorch, as the reference evaluates it.
//
// With one env batch (vec.batch_size auto) every step waits for all workers, as the reference's eval loop does;
// with more, the workers of one batch simulate while the GPU serves another. The scenarios are the same either way;
// the actions can differ in the last bit (cuBLAS picks its kernels by the batch's row count), so a fixed batch size
// gives a fixed result.
#pragma once

#include "eval/eval_config.hpp"
#include "eval/eval_report.hpp"
#include "gpu/device.hpp"
#include "gpu/gpu_api.h"
#include "policy/policy.hpp"

#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace spc {

// A failure of the evaluation that is no programming error (the reference raises APIUsageError for the same):
// non-finite actions, a model that does not fit the configuration.
struct EvalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The action tables of sim_api.h in the form spc_eval_select_actions takes (ocean/torch.py action_table,
// action_table_physical and the three scales).
SpcEvalActionTable eval_action_table();

// The policy of the run for the evaluation's observation layout, with the model file's parameters. Throws EvalError
// when the file does not fit (another design, missing tensors).
void eval_load_policy(gpu::Device &device, Policy &policy, const EvalSetup &setup);

struct EvalRunStats {
    double seconds = 0.0;            // from the reset to the last episode
    double env_wait_seconds = 0.0;   // waiting for the workers (eval_pool_recv)
    double gpu_seconds = 0.0;        // copies, forward pass and actions, waited for
    int64_t steps = 0;               // simulator steps of the longest worker
    int64_t agent_steps = 0;         // steps times agent rows (all rows, as the policy sees them)
};

struct EvalRunResult {
    std::vector<EvalReportRow> rows;  // every episode of the shard
    EvalRunStats stats;
};

// progress(episodes done, episodes expected) is called whenever an env batch finished episodes.
using EvalProgress = std::function<void(int64_t, int64_t)>;

EvalRunResult eval_run(gpu::Device &device, const Policy &policy, const EvalSetup &setup, bool pin_workers,
                       const EvalProgress &progress);

// ---- The replay pages of failed episodes (rl.py _render_eval_failures, eval_replay.py EvalReplayCapture)
//
// The failed episodes of a shard are played again by map and episode seed (the simulator regenerates an episode
// from them) with replay capture, in waves: with setup.replay.capture_observations at most wave_size scenarios at a
// time, one per worker with env.num_agents = max_agents_per_env (the observations of a 9,000-step episode take
// 1.4 GB), otherwise all of them at once in the benchmark's rows. The policy's batch is padded with zero rows to the
// benchmark's inference batch (setup.workers_per_batch * env.num_agents rows): its result for a row does not depend
// on the other rows (tests/policy/test_row_independence.cpp), so each episode repeats the benchmark's exactly
// (tests/eval/test_eval_runner.cpp checks the rows). A wave whose rows would exceed that batch is refused, as the
// reference refuses it. Per step the policy's outputs for every row are kept (eval_replay.py capture_frame): the
// action class (argmax), the action executed, the value, the entropy, the class probabilities (softmax of the
// logits in the logits' precision), with capture_observations the observation rows as float16 and the pool winners
// (which slot each feature of a slot encoder's max-pool came from, computed in float32 as the reference computes
// them outside the autocast; where the reference computes with TF32 products, train.tf32, a near tie can pick another
// slot). At an episode's end its page is written to pages_dir/<map>__seed_<seed>__episode_<id>.html, up to
// replay.writer_count pages at once (all workers' without capture_observations), id counting from 0 in the order the
// episodes finish (per shard, as the reference counts).
// ocean/torch.py pool_slot_counts for the actor's slot encoder encoder_idx: for every row of rows_f32 (float32
// observation rows on the device) and every slot, the number of the encoder's output features whose max over the
// slots that slot attains first (all slots count, valid or not, as there), into buffers.counts [rows][slots]. The
// encoder runs in float32 (Linear, LayerNorm or RMSNorm, ReLU, Linear), on the stream.
struct EvalPoolBuffers {
    float *features = nullptr;  // [rows][slots][max(features, width)] each
    float *hidden = nullptr;
    float *encoded = nullptr;
    int16_t *counts = nullptr;  // [rows][slots]
};
void eval_pool_winner_counts(gpu::Device &device, const Policy &policy, size_t encoder_idx, const float *rows_f32,
                             int rows, const EvalPoolBuffers &buffers);

struct EvalReplayEpisode {
    EvalReportRow row;      // the re-run's summary (the benchmark's values when the episode repeated)
    std::string page_path;  // the page written
};
std::vector<EvalReplayEpisode> eval_render_failures(gpu::Device &device, const Policy &policy, const EvalSetup &setup,
                                                    std::span<const EvalReportRow> failures,
                                                    const std::string &pages_dir, bool pin_workers);

}  // namespace spc
