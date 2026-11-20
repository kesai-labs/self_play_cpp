#include "ppo/rollout.hpp"

#include <chrono>
#include <vector>

namespace spc {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

void rollout_buffer_create(gpu::Device &device, RolloutBuffer &rollout, EnvPool *pool, int horizon, int action_count) {
    const ObservationLayout layout = env_pool_observation_layout(pool);
    rollout.horizon = horizon;
    rollout.agent_count = env_pool_agent_count(pool);
    rollout.batch_agent_count = env_pool_batch_agent_count(pool);
    rollout.row_float_count = layout.row_float_count;
    rollout.action_count = action_count;
    SPC_CHECK(action_count == sim_discrete_action_count(), "the policy has {} action classes, the simulator {}",
              action_count, sim_discrete_action_count());
    SPC_CHECK(sim_action_float_count() == 2);

    const size_t transitions = (size_t) horizon * rollout.agent_count;
    const size_t batch = rollout.batch_agent_count;
    rollout.observations = gpu::device_alloc<uint16_t>(device, transitions * layout.row_float_count, "rollout.observations");
    rollout.actions = gpu::device_alloc<int32_t>(device, transitions, "rollout.actions");
    rollout.logprobs = gpu::device_alloc<float>(device, transitions, "rollout.logprobs");
    rollout.rewards = gpu::device_alloc<float>(device, transitions, "rollout.rewards");
    rollout.values = gpu::device_alloc<float>(device, transitions, "rollout.values");
    rollout.advantages = gpu::device_alloc<float>(device, transitions, "rollout.advantages");
    rollout.terminals = gpu::device_alloc<uint8_t>(device, transitions, "rollout.terminals");
    rollout.masks = gpu::device_alloc<uint8_t>(device, transitions, "rollout.masks");
    rollout.raw_rewards = gpu::device_alloc<float>(device, batch, "rollout.raw_rewards");
    rollout.raw_terminals = gpu::device_alloc<uint8_t>(device, batch, "rollout.raw_terminals");
    rollout.raw_truncations = gpu::device_alloc<uint8_t>(device, batch, "rollout.raw_truncations");
    rollout.raw_masks = gpu::device_alloc<uint8_t>(device, batch, "rollout.raw_masks");
    rollout.continuous_actions = gpu::device_alloc<float>(device, batch * 2, "rollout.continuous_actions");
    rollout.action_table = gpu::device_alloc<float>(device, (size_t) action_count * 2, "rollout.action_table");
    std::vector<float> action_table((size_t) action_count * 2);
    sim_discrete_action_table(action_table.data());
    gpu::device_upload(device, rollout.action_table, action_table);

    SPC_CUDA(cudaHostAlloc((void **) &rollout.host_actions, batch * 2 * sizeof(float), cudaHostAllocDefault));
    // Page-locking the pool's observation buffer lets the copy to the GPU run without a staging copy, as the
    // reference does with vecenv.pin_observations().
    EnvPoolObservationBuffer observations = env_pool_observation_buffer(pool);
    SPC_CUDA(cudaHostRegister(observations.data, observations.byte_count, cudaHostRegisterDefault));
    rollout.registered_observations = observations.data;
}

void rollout_buffer_release_host(gpu::Device &device, RolloutBuffer &rollout) {
    gpu::device_synchronize(device);  // no copy may still read the registered buffer
    if (rollout.registered_observations != nullptr) {
        SPC_CUDA(cudaHostUnregister(rollout.registered_observations));
        rollout.registered_observations = nullptr;
    }
    if (rollout.host_actions != nullptr) {
        SPC_CUDA(cudaFreeHost(rollout.host_actions));
        rollout.host_actions = nullptr;
    }
}

int64_t rollout_collect(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference, EnvPool *pool,
                        RolloutBuffer &rollout, const RolloutSettings &settings, RolloutTimings &timings) {
    const auto rollout_start = std::chrono::steady_clock::now();
    const cudaStream_t stream = device.stream;
    const int agent_count = rollout.agent_count;
    const int batch_rows = rollout.batch_agent_count;
    const int batch_count = agent_count / batch_rows;
    const size_t row_bytes = (size_t) rollout.row_float_count * sizeof(uint16_t);
    SPC_CHECK(batch_rows <= inference.row_capacity);
    env_pool_bind_driver_thread(pool);

    // every batch contributes `horizon` steps; recv hands the batches out round-robin
    for (int step = 0; step < rollout.horizon; ++step) {
        for (int batch_idx = 0; batch_idx < batch_count; ++batch_idx) {
            const auto wait_start = std::chrono::steady_clock::now();
            EnvBatch batch = env_pool_recv(pool);
            timings.env_wait += seconds_since(wait_start);
            const auto gpu_start = std::chrono::steady_clock::now();
            SPC_CHECK(batch.agent_row_count == batch_rows && batch.first_agent_row == batch_idx * batch_rows,
                      "env batch covers rows {}..{}, expected batch {} of {} rows", batch.first_agent_row,
                      batch.first_agent_row + batch.agent_row_count, batch_idx, batch_rows);
            SPC_CHECK(batch.observations_float16 != nullptr, "the env pool must transport float16 observations");

            const size_t first_transition = (size_t) step * agent_count + batch.first_agent_row;
            uint16_t *step_observations = rollout.observations + first_transition * rollout.row_float_count;
            SPC_CUDA(cudaMemcpyAsync(step_observations, batch.observations_float16, batch_rows * row_bytes,
                                     cudaMemcpyHostToDevice, stream));
            SPC_CUDA(cudaMemcpyAsync(rollout.raw_rewards, batch.rewards, batch_rows * sizeof(float),
                                     cudaMemcpyHostToDevice, stream));
            SPC_CUDA(cudaMemcpyAsync(rollout.raw_terminals, batch.terminals, batch_rows, cudaMemcpyHostToDevice, stream));
            SPC_CUDA(cudaMemcpyAsync(rollout.raw_truncations, batch.truncations, batch_rows, cudaMemcpyHostToDevice, stream));
            SPC_CUDA(cudaMemcpyAsync(rollout.raw_masks, batch.masks, batch_rows, cudaMemcpyHostToDevice, stream));

            policy_forward_inference(device, policy, inference, step_observations, nullptr, batch_rows);
            SpcRolloutStep rollout_step{
                .logits = inference.logits,
                .values = inference.values,
                .raw_rewards = rollout.raw_rewards,
                .raw_terminals = rollout.raw_terminals,
                .raw_truncations = rollout.raw_truncations,
                .raw_masks = rollout.raw_masks,
                .action_table = rollout.action_table,
                .actions_out = rollout.actions + first_transition,
                .logprobs_out = rollout.logprobs + first_transition,
                .rewards_out = rollout.rewards + first_transition,
                .values_out = rollout.values + first_transition,
                .terminals_out = rollout.terminals + first_transition,
                .masks_out = rollout.masks + first_transition,
                .continuous_actions_out = rollout.continuous_actions,
                .row_count = batch_rows,
                .action_count = rollout.action_count,
                .first_agent_row = batch.first_agent_row,
                .use_value_bootstrapping = settings.use_value_bootstrapping ? 1 : 0,
                .normalize_rewards = settings.normalize_rewards ? 1 : 0,
                .gamma = settings.gamma,
                .seed = settings.sampling_seed,
                .rollout_step = settings.first_rollout_step + (uint64_t) step,
            };
            SPC_CUDA(spc_rollout_step(stream, &rollout_step));
            SPC_CUDA(cudaMemcpyAsync(rollout.host_actions, rollout.continuous_actions,
                                     (size_t) batch_rows * 2 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            // The wait also guarantees that the observation copy has finished reading the pool's buffer before
            // the workers overwrite it.
            SPC_CUDA(cudaStreamSynchronize(stream));
            timings.gpu += seconds_since(gpu_start);
            env_pool_send(pool, rollout.host_actions);
        }
    }
    env_pool_release_driver_thread(pool);
    timings.total += seconds_since(rollout_start);
    return (int64_t) rollout.horizon * agent_count;
}

}  // namespace spc
