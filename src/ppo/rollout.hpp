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
// While the GPU serves one batch, the workers of the other batches simulate.
#pragma once

#include "env/env_pool.hpp"
#include "policy/policy.hpp"

#include <cstdint>

namespace spc {

struct RolloutBuffer {
    int horizon = 0;            // steps per agent and epoch
    int agent_count = 0;        // all agents of this rank
    int batch_agent_count = 0;  // agents of one env batch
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
};

// Allocates the buffers and page-locks the env pool's observation buffer (cudaHostRegister).
void rollout_buffer_create(gpu::Device &device, RolloutBuffer &rollout, EnvPool *pool, int horizon, int action_count);
// Releases the page locks. Call before the env pool is destroyed; the device buffers go with the device.
void rollout_buffer_release_host(gpu::Device &device, RolloutBuffer &rollout);

struct RolloutSettings {
    float gamma = 0.999f;
    bool use_value_bootstrapping = true;
    bool normalize_rewards = false;
    uint64_t sampling_seed = 0;      // Philox key of the action draws (the rank's torch seed in the reference)
    uint64_t first_rollout_step = 0; // global step counter of the first step: epoch * horizon
};

// Wall time of the pieces of one rollout, in seconds.
struct RolloutTimings {
    double env_wait = 0.0;  // blocked in env_pool_recv
    double gpu = 0.0;       // copies, forward pass, sampling, until the actions are back on the host
    double total = 0.0;
};

// Collects `horizon` steps for every agent into the buffer. Expects the pool in the state after
// env_pool_async_reset or after the previous rollout_collect (every batch has a command in flight), and leaves it
// in that state. Returns the number of agent steps collected (horizon * agent_count).
int64_t rollout_collect(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference, EnvPool *pool,
                        RolloutBuffer &rollout, const RolloutSettings &settings, RolloutTimings &timings);

}  // namespace spc
