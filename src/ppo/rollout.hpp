// Rollout collection: the port of PPOTrainer.evaluate (PufferDrive/opengigaflow/rl.py:337-430).
//
// Buffers are on the GPU and time-major: element [step][agent] of every array is at step * agent_count + agent, so
// the observations of one env batch at one step are one contiguous block. That block is filled by a single copy
// straight from the env pool's page-locked observation buffer, the policy reads it in place, and the update later
// gathers its minibatch rows from the same memory. (The reference stores [agent][step]; only the meaning of a flat
// transition index differs.)
//
// One step of one env batch:
//   env_pool_recv -> copy observations, rewards and flags to the GPU -> policy forward (actor and critic)
//   -> sample actions, store the step (spc_rollout_step) -> copy the actions back -> env_pool_send
// While the GPU serves one batch, the workers of the other batches simulate. The observation copy has its own
// stream: when the next batch is ready before the current one's actions are, its observations travel to the GPU
// while the GPU still runs the current batch's forward pass.
#pragma once

#include "env/env_pool.hpp"
#include "policy/policy.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace spc {

struct RolloutBuffer {
    int horizon = 0;            // steps per agent and epoch
    int agent_count = 0;        // all agents of this rank
    int batch_agent_count = 0;  // agents of one env batch
    // extensions.log_replay: the last rows of every env batch are its log-replay workers' (env/env_pool.hpp,
    // EnvBatch); 0 without. Nothing in the rollout treats them differently: the update counts what it trains on per
    // source (ppo_epoch.hpp, EpochResult).
    int replay_batch_agent_count = 0;
    int row_float_count = 0;    // observation values per agent
    int action_count = 0;       // discrete action classes

    // device, [horizon * agent_count] each (observations: times row_float_count)
    uint16_t *observations = nullptr;  // f16
    int32_t *actions = nullptr;
    float *logprobs = nullptr;
    float *rewards = nullptr;
    float *values = nullptr;
    float *advantages = nullptr;       // written by the update
    uint8_t *terminals = nullptr;      // terminal | truncation
    uint8_t *masks = nullptr;

    // device staging of one env batch, [batch_agent_count] each
    float *raw_rewards = nullptr;
    uint8_t *raw_terminals = nullptr;
    uint8_t *raw_truncations = nullptr;
    uint8_t *raw_masks = nullptr;
    float *continuous_actions = nullptr;  // [batch_agent_count][2]
    float *action_table = nullptr;        // [action_count][2]

    // host
    float *host_actions = nullptr;          // page-locked [batch_agent_count][2]
    void *registered_observations = nullptr;  // the env pool's observation buffer, page-locked for this device
    void *registered_meta[4] = {nullptr, nullptr, nullptr, nullptr};  // rewards, terminals, truncations, masks

    // The observation copies run on copy_stream; copy_done_events[i % 2] marks the end of batch step i's copy,
    // and the main stream waits for it before that batch's forward pass. main_stream_event orders the copy stream
    // behind the main stream's work at the start of a rollout (the update before it read the observations).
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_done_events[2] = {nullptr, nullptr};
    cudaEvent_t main_stream_event = nullptr;
};

// Allocates the buffers and page-locks the env pool's observation buffer (cudaHostRegister).
void rollout_buffer_create(gpu::Device &device, RolloutBuffer &rollout, EnvPool *pool, int horizon, int action_count);
// Releases the page locks, the copy stream and its events. Call before the env pool is destroyed; the device
// buffers go with the device.
void rollout_buffer_release_host(gpu::Device &device, RolloutBuffer &rollout);

struct RolloutSettings {
    float gamma = 0.999f;
    bool use_value_bootstrapping = true;
    bool normalize_rewards = false;
    // extensions.truncation_value_max: the most of the critic's value that a truncated step pays; 0: all of it
    float truncation_value_max = 0.0f;
    uint64_t sampling_seed = 0;      // Philox key of the action draws (the rank's torch seed in the reference)
    uint64_t first_rollout_step = 0; // global step counter of the first step: epoch * horizon
};

// Times of one rollout, in seconds (added up over the rollouts of a log window by the caller).
struct RolloutTimings {
    // Waiting for the simulator: the driver blocked in env_pool_recv; with concurrent collectors the mean over the
    // collectors of the time each spent waiting for its batch's workers.
    double env_wait = 0.0;
    // Wall time during which at least one env batch had work on the GPU: from the copy of its observations until
    // its actions are back on the host. gpu / total is the GPU's busy share of the rollout.
    double gpu = 0.0;
    double total = 0.0;
    // CPU time of the whole process (all threads) during the rollout: cpu / (total * usable CPUs) is the CPU
    // utilisation of the rollout.
    double cpu = 0.0;
    // Batch steps whose observation copy started while the GPU still worked on the step before, and the batch
    // steps for which that is possible (all but the first of a rollout).
    int64_t batch_steps_received_ahead = 0;
    int64_t batch_steps_after_the_first = 0;
    // Observed per-encoder valid-slot sums across collected transitions, for true hardware-utilization MFU.
    PolicySlotStats slot_stats;
};

// Collects `horizon` steps for every agent into the buffer. Expects the pool in the state after
// env_pool_async_reset or after the previous rollout_collect (every batch has a command in flight), and leaves it
// in that state. Returns the number of agent steps collected (horizon * agent_count).
int64_t rollout_collect(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference, EnvPool *pool,
                        RolloutBuffer &rollout, const RolloutSettings &settings, RolloutTimings &timings);

// ---- Concurrent collection (after the asynchronous collectors of ppo.cpp)
//
// One collector per env batch. A collector has streams, cuBLASLt plans and buffers of its own on the rank's GPU,
// and during a rollout a thread that does, for its batch alone and `horizon` times:
//   wait for the batch's workers -> copy the observations, forward pass, sample -> wait for the GPU -> send actions
// The batches do not take turns. While one batch's forward pass runs, the other batches step or run their forward
// passes on their own streams, and the GPU overlaps the kernels of different streams. A batch waits only for its
// own workers or for the GPU, so with more workers than cores both the cores and the GPU stay busy.
//
// The collected data does not depend on the timing: the policy is fixed during a rollout, every draw is keyed by
// (seed, agent, step), and each batch's forward pass has the same shape and the same rows as when the batches are
// served one after the other (rollout_collect with the same batch size gives bit-identical buffers).
struct Collector {
    gpu::Device device;                   // streams and cuBLASLt state of its own, on the rank's GPU
    InferenceWorkspace inference;         // for one env batch
    // device staging of the batch, [batch_agent_count] each
    float *raw_rewards = nullptr;
    uint8_t *raw_terminals = nullptr;
    uint8_t *raw_truncations = nullptr;
    uint8_t *raw_masks = nullptr;
    float *continuous_actions = nullptr;  // [batch_agent_count][2]
    float *host_actions = nullptr;        // page-locked [batch_agent_count][2]
    // results of the last rollout
    double env_wait_seconds = 0.0;        // waiting for the batch's workers
    PolicySlotStats slot_stats;           // valid-slot counts observed by this collector
    std::string error;                    // not empty: the batch's workers failed (EnvError text)
};

struct RolloutCollectors {
    std::vector<std::unique_ptr<Collector>> collectors;  // one per env batch, in batch order
    // How many env batches may have work on the GPU at the same time. Without a limit, batches with equal periods
    // fall into step: all step together and then all queue on the GPU together, which leaves the cores idle half
    // of the time and the GPU the other half (measured: 4 batches of 32 workers, CPU 45 %, GPU 55 %), and many
    // small forward passes at once use the GPU less well than a few large ones. With a limit the batches leave
    // the GPU one after the other and stay spread out.
    int gpu_slot_count = 1;
    // A free slot goes to the waiting batch with the fewest steps done, and never to a batch more than this many
    // steps ahead of the slowest batch (rollout.cpp, GpuScheduler).
    int lead_limit = 1;
};

// Opens one collector per env batch of the pool on the GPU of `device`. blocking_sync as for the main device
// (gpu::DeviceOptions). gpu_slot_count, lead_limit: see RolloutCollectors.
void rollout_collectors_create(RolloutCollectors &collectors, const gpu::Device &device, const PolicyShape &shape,
                               const RolloutBuffer &rollout, EnvPool *pool, bool blocking_sync, int gpu_slot_count,
                               int lead_limit);
// Frees the collectors' host buffers and closes their devices. Safe on an empty set.
void rollout_collectors_destroy(RolloutCollectors &collectors);

// The same contract as rollout_collect, with every env batch served by its collector. Waits for the main stream
// first (the update before this rollout). Throws EnvError when a batch's workers fail.
int64_t rollout_collect_concurrent(gpu::Device &device, const Policy &policy, RolloutCollectors &collectors,
                                   EnvPool *pool, RolloutBuffer &rollout, const RolloutSettings &settings,
                                   RolloutTimings &timings);

}  // namespace spc
