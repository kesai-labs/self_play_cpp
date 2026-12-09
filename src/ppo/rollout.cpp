#include "ppo/rollout.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <limits>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

namespace spc {

namespace {

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// CPU time this process has used so far, all threads together.
double process_cpu_seconds() {
    timespec time{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
    return (double) time.tv_sec + 1e-9 * (double) time.tv_nsec;
}

// One env batch at one rollout step: the copies of its simulator outputs to the GPU, the forward pass, the sampling
// kernel and the copy of the actions back, all queued on device.stream (the observation copy on
// observation_stream, when the caller wants it elsewhere, must have been ordered before by the caller). The
// staging pointers are the batch's own; `step` is the rollout step of this batch.
struct BatchStepBuffers {
    float *raw_rewards;
    uint8_t *raw_terminals, *raw_truncations, *raw_masks;
    float *continuous_actions;
    float *host_actions;
};

void queue_batch_step(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference,
                      const RolloutBuffer &rollout, const BatchStepBuffers &buffers, const EnvBatch &batch, int step,
                      const RolloutSettings &settings) {
    const cudaStream_t stream = device.stream;
    const int batch_rows = rollout.batch_agent_count;
    const size_t first_transition = (size_t) step * (size_t) rollout.agent_count + (size_t) batch.first_agent_row;
    uint16_t *step_observations = rollout.observations + first_transition * (size_t) rollout.row_float_count;
    SPC_CUDA(cudaMemcpyAsync(buffers.raw_rewards, batch.rewards, batch_rows * sizeof(float), cudaMemcpyHostToDevice, stream));
    SPC_CUDA(cudaMemcpyAsync(buffers.raw_terminals, batch.terminals, batch_rows, cudaMemcpyHostToDevice, stream));
    SPC_CUDA(cudaMemcpyAsync(buffers.raw_truncations, batch.truncations, batch_rows, cudaMemcpyHostToDevice, stream));
    SPC_CUDA(cudaMemcpyAsync(buffers.raw_masks, batch.masks, batch_rows, cudaMemcpyHostToDevice, stream));

    policy_forward_inference(device, policy, inference, step_observations, nullptr, batch_rows);
    SpcRolloutStep rollout_step{
        .logits = inference.logits,
        .values = inference.values,
        .raw_rewards = buffers.raw_rewards,
        .raw_terminals = buffers.raw_terminals,
        .raw_truncations = buffers.raw_truncations,
        .raw_masks = buffers.raw_masks,
        .action_table = rollout.action_table,
        .actions_out = rollout.actions + first_transition,
        .logprobs_out = rollout.logprobs + first_transition,
        .rewards_out = rollout.rewards + first_transition,
        .values_out = rollout.values + first_transition,
        .terminals_out = rollout.terminals + first_transition,
        .masks_out = rollout.masks + first_transition,
        .continuous_actions_out = buffers.continuous_actions,
        .row_count = batch_rows,
        .action_count = rollout.action_count,
        .first_agent_row = batch.first_agent_row,
        .use_value_bootstrapping = settings.use_value_bootstrapping ? 1 : 0,
        .normalize_rewards = settings.normalize_rewards ? 1 : 0,
        .gamma = settings.gamma,
        .truncation_value_max = settings.truncation_value_max,
        .seed = settings.sampling_seed,
        .rollout_step = settings.first_rollout_step + (uint64_t) step,
    };
    gpu::device_stage(device, "rollout sampling and copy back");
    SPC_CUDA(spc_rollout_step(stream, &rollout_step));
    SPC_CUDA(cudaMemcpyAsync(buffers.host_actions, buffers.continuous_actions, (size_t) batch_rows * 2 * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
}

}  // namespace

void rollout_buffer_create(gpu::Device &device, RolloutBuffer &rollout, EnvPool *pool, int horizon, int action_count) {
    const ObservationLayout layout = env_pool_observation_layout(pool);
    rollout.horizon = horizon;
    rollout.agent_count = env_pool_agent_count(pool);
    rollout.batch_agent_count = env_pool_batch_agent_count(pool);
    rollout.replay_batch_agent_count = env_pool_replay_batch_agent_count(pool);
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

    SPC_CUDA(cudaStreamCreate(&rollout.copy_stream));
    for (cudaEvent_t &event : rollout.copy_done_events) {
        SPC_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }
    SPC_CUDA(cudaEventCreateWithFlags(&rollout.main_stream_event, cudaEventDisableTiming));
    SPC_CUDA(cudaHostAlloc((void **) &rollout.host_actions, batch * 2 * sizeof(float), cudaHostAllocDefault));
    // Page-locking the pool's transport buffers (observations plus rewards/terminals/truncations/masks) lets every
    // H2D copy run directly over PCIe DMA without synchronous pageable host staging.
    EnvPoolPinnedBuffers pinned = env_pool_pinned_buffers(pool);
    SPC_CUDA(cudaHostRegister(pinned.observations.data, pinned.observations.byte_count, cudaHostRegisterDefault));
    rollout.registered_observations = pinned.observations.data;
    const EnvPoolObservationBuffer meta[4] = {pinned.rewards, pinned.terminals, pinned.truncations, pinned.masks};
    for (int i = 0; i < 4; ++i) {
        if (meta[i].data != nullptr && meta[i].byte_count > 0) {
            SPC_CUDA(cudaHostRegister(meta[i].data, meta[i].byte_count, cudaHostRegisterDefault));
            rollout.registered_meta[i] = meta[i].data;
        }
    }
}

void rollout_buffer_release_host(gpu::Device &device, RolloutBuffer &rollout) {
    gpu::device_synchronize(device);
    if (rollout.copy_stream != nullptr) {
        SPC_CUDA(cudaStreamSynchronize(rollout.copy_stream));  // no copy may still read the registered buffer
        for (cudaEvent_t &event : rollout.copy_done_events) {
            SPC_CUDA(cudaEventDestroy(event));
            event = nullptr;
        }
        SPC_CUDA(cudaEventDestroy(rollout.main_stream_event));
        rollout.main_stream_event = nullptr;
        SPC_CUDA(cudaStreamDestroy(rollout.copy_stream));
        rollout.copy_stream = nullptr;
    }
    if (rollout.registered_observations != nullptr) {
        SPC_CUDA(cudaHostUnregister(rollout.registered_observations));
        rollout.registered_observations = nullptr;
    }
    for (void *&ptr : rollout.registered_meta) {
        if (ptr != nullptr) {
            SPC_CUDA(cudaHostUnregister(ptr));
            ptr = nullptr;
        }
    }
    if (rollout.host_actions != nullptr) {
        SPC_CUDA(cudaFreeHost(rollout.host_actions));
        rollout.host_actions = nullptr;
    }
}

int64_t rollout_collect(gpu::Device &device, const Policy &policy, InferenceWorkspace &inference, EnvPool *pool,
                        RolloutBuffer &rollout, const RolloutSettings &settings, RolloutTimings &timings) {
    const auto rollout_start = std::chrono::steady_clock::now();
    const double cpu_start = process_cpu_seconds();
    const cudaStream_t stream = device.stream;
    const int agent_count = rollout.agent_count;
    const int batch_rows = rollout.batch_agent_count;
    const int batch_count = agent_count / batch_rows;
    const int batch_step_count = rollout.horizon * batch_count;
    const size_t row_bytes = (size_t) rollout.row_float_count * sizeof(uint16_t);
    SPC_CHECK(batch_rows <= inference.row_capacity);
    env_pool_bind_driver_thread(pool);

    // The copies of this rollout overwrite the observations that the update before it read on the main stream.
    // The copy stream therefore starts behind everything queued on the main stream so far, whether or not the
    // caller has waited for it.
    SPC_CUDA(cudaEventRecord(rollout.main_stream_event, stream));
    SPC_CUDA(cudaStreamWaitEvent(rollout.copy_stream, rollout.main_stream_event, 0));

    // Every batch contributes `horizon` steps; recv hands the batches out round-robin, so batch step i is step
    // i / batch_count of batch i % batch_count.
    auto first_transition_of = [&](int batch_step, const EnvBatch &batch) {
        return (size_t) (batch_step / batch_count) * (size_t) agent_count + (size_t) batch.first_agent_row;
    };
    // Receives the batch of a batch step and starts the copy of its observations to their place in the rollout
    // buffer. The copy runs on its own stream, so it can overlap with the forward pass of the batch before it.
    auto receive = [&](int batch_step) {
        const auto wait_start = std::chrono::steady_clock::now();
        EnvBatch batch = env_pool_recv(pool);
        timings.env_wait += seconds_since(wait_start);
        const int batch_idx = batch_step % batch_count;
        SPC_CHECK(batch.agent_row_count == batch_rows && batch.first_agent_row == batch_idx * batch_rows,
                  "env batch covers rows {}..{}, expected batch {} of {} rows", batch.first_agent_row,
                  batch.first_agent_row + batch.agent_row_count, batch_idx, batch_rows);
        SPC_CHECK(batch.observations_float16 != nullptr, "the env pool must transport float16 observations");
        gpu::device_stage(device, "rollout copies to the GPU");
        uint16_t *step_observations =
            rollout.observations + first_transition_of(batch_step, batch) * (size_t) rollout.row_float_count;
        SPC_CUDA(cudaMemcpyAsync(step_observations, batch.observations_float16, batch_rows * row_bytes,
                                 cudaMemcpyHostToDevice, rollout.copy_stream));
        SPC_CUDA(cudaEventRecord(rollout.copy_done_events[batch_step % 2], rollout.copy_stream));
        return batch;
    };

    const BatchStepBuffers buffers{rollout.raw_rewards, rollout.raw_terminals, rollout.raw_truncations,
                                   rollout.raw_masks, rollout.continuous_actions, rollout.host_actions};
    inference_slot_stats_reset(device, inference);
    EnvBatch batch = receive(0);
    for (int batch_step = 0; batch_step < batch_step_count; ++batch_step) {
        const auto gpu_start = std::chrono::steady_clock::now();
        // the main stream continues once this batch's observations have arrived
        SPC_CUDA(cudaStreamWaitEvent(stream, rollout.copy_done_events[batch_step % 2], 0));
        queue_batch_step(device, policy, inference, rollout, buffers, batch, batch_step / batch_count, settings);

        // While the GPU computes this batch's actions: as soon as the next batch's workers have finished, its
        // observations start their way to the GPU (27 to 54 MB over PCIe per batch), instead of after this
        // batch. The driver looks every 50 microseconds until the next batch has arrived or the GPU is done. A
        // profiled epoch keeps the stages apart and does not look ahead.
        const bool has_next = batch_step + 1 < batch_step_count;
        EnvBatch next_batch{};
        bool next_received = false;
        if (has_next && device.stage_profile == nullptr) {
            while (true) {
                if (env_pool_next_batch_ready(pool)) {
                    next_batch = receive(batch_step + 1);
                    next_received = true;
                    timings.batch_steps_received_ahead += 1;
                    break;
                }
                const cudaError_t status = cudaStreamQuery(stream);
                if (status == cudaSuccess) break;
                if (status != cudaErrorNotReady) SPC_CUDA(status);
                usleep(50);
            }
        }
        // The wait also guarantees that this batch's copies have finished reading the pool's buffers before its
        // workers overwrite them.
        SPC_CUDA(cudaStreamSynchronize(stream));
        gpu::device_stage(device, "other");
        timings.gpu += seconds_since(gpu_start);
        env_pool_send(pool, rollout.host_actions);
        if (has_next) batch = next_received ? next_batch : receive(batch_step + 1);
    }
    timings.batch_steps_after_the_first += batch_step_count - 1;
    inference_slot_stats_collect(device, inference, timings.slot_stats);
    env_pool_release_driver_thread(pool);
    timings.total += seconds_since(rollout_start);
    timings.cpu += process_cpu_seconds() - cpu_start;
    return (int64_t) rollout.horizon * agent_count;
}

// ---- concurrent collection

namespace {

// The GPU as the collectors share it.
//
// A collector asks for the GPU when its batch's workers have finished a step. At most slot_count batches have work
// on the GPU at a time. When a slot is free it goes to the waiting batch that has done the fewest steps (ties: the
// lower batch index), but never to a batch that is more than lead_limit steps ahead of the slowest batch: a batch
// that is ahead waits, its workers leave the cores to the slower batches, and all batches finish the rollout
// together instead of leaving a tail in which a few batches run alone. Which batch is served when depends on the
// timing; what is computed for a batch does not.
struct GpuScheduler {
    std::mutex mutex;
    int slot_count = 1;
    int lead_limit = 1;
    int taken_count = 0;
    struct Batch {
        int steps_done = 0;                // rollout steps this batch has finished (or given up: horizon)
        bool waiting = false;              // asked for a slot and has not got it yet
        bool granted = false;              // the slot is this batch's; its collector may go on
        std::condition_variable granted_changed;
    };
    std::vector<std::unique_ptr<Batch>> batches;
    // the GPU's busy time: wall time with at least one slot taken
    std::chrono::steady_clock::time_point busy_since;
    double busy_seconds = 0.0;
};

// Hands free slots to waiting batches (caller holds the mutex).
void scheduler_grant_slots(GpuScheduler &scheduler) {
    while (scheduler.taken_count < scheduler.slot_count) {
        int slowest_steps = std::numeric_limits<int>::max();
        for (const std::unique_ptr<GpuScheduler::Batch> &batch : scheduler.batches) {
            slowest_steps = std::min(slowest_steps, batch->steps_done);
        }
        GpuScheduler::Batch *best = nullptr;
        for (const std::unique_ptr<GpuScheduler::Batch> &batch : scheduler.batches) {
            if (!batch->waiting || batch->steps_done > slowest_steps + scheduler.lead_limit) continue;
            if (best == nullptr || batch->steps_done < best->steps_done) best = batch.get();
        }
        if (best == nullptr) return;
        best->waiting = false;
        best->granted = true;
        if (scheduler.taken_count++ == 0) scheduler.busy_since = std::chrono::steady_clock::now();
        best->granted_changed.notify_one();
    }
}

// Blocks until the batch may use the GPU.
void scheduler_acquire(GpuScheduler &scheduler, int batch_index) {
    GpuScheduler::Batch &batch = *scheduler.batches[(size_t) batch_index];
    std::unique_lock lock(scheduler.mutex);
    batch.waiting = true;
    scheduler_grant_slots(scheduler);
    batch.granted_changed.wait(lock, [&] { return batch.granted; });
    batch.granted = false;
}

// The batch has its actions: frees its slot and counts the step. final_steps_done >= 0 replaces the step count
// (a collector that stops early reports the horizon, so that nobody waits for it).
void scheduler_release(GpuScheduler &scheduler, int batch_index, bool held_slot, int final_steps_done = -1) {
    std::lock_guard lock(scheduler.mutex);
    GpuScheduler::Batch &batch = *scheduler.batches[(size_t) batch_index];
    if (held_slot && --scheduler.taken_count == 0) scheduler.busy_seconds += seconds_since(scheduler.busy_since);
    batch.steps_done = final_steps_done >= 0 ? final_steps_done : batch.steps_done + 1;
    scheduler_grant_slots(scheduler);
}

// The rollout of one env batch, on the collector's thread.
void collector_run(Collector &collector, int batch_index, const Policy &policy, EnvPool *pool,
                   const RolloutBuffer &rollout, const RolloutSettings &settings, GpuScheduler &scheduler) {
    SPC_CUDA(cudaSetDevice(collector.device.index));
    const cudaStream_t stream = collector.device.stream;
    const size_t row_bytes = (size_t) rollout.row_float_count * sizeof(uint16_t);
    const BatchStepBuffers buffers{collector.raw_rewards, collector.raw_terminals, collector.raw_truncations,
                                   collector.raw_masks, collector.continuous_actions, collector.host_actions};
    collector.env_wait_seconds = 0.0;
    collector.slot_stats = PolicySlotStats{};
    collector.error.clear();
    inference_slot_stats_reset(collector.device, collector.inference);
    try {
        for (int step = 0; step < rollout.horizon; ++step) {
            const auto wait_start = std::chrono::steady_clock::now();
            EnvBatch batch = env_pool_recv_batch(pool, batch_index);
            collector.env_wait_seconds += seconds_since(wait_start);
            SPC_CHECK(batch.agent_row_count == rollout.batch_agent_count && batch.observations_float16 != nullptr);

            // The observations start their way to the GPU at once (a copy over PCIe, no GPU compute), also while
            // the batch still waits for its turn; the forward pass is queued behind the copy on the same stream.
            const size_t first_transition = (size_t) step * (size_t) rollout.agent_count + (size_t) batch.first_agent_row;
            SPC_CUDA(cudaMemcpyAsync(rollout.observations + first_transition * (size_t) rollout.row_float_count,
                                     batch.observations_float16, (size_t) rollout.batch_agent_count * row_bytes,
                                     cudaMemcpyHostToDevice, stream));
            scheduler_acquire(scheduler, batch_index);
            queue_batch_step(collector.device, policy, collector.inference, rollout, buffers, batch, step, settings);
            // The wait frees this thread's CPU for the simulator (blocking waits) and guarantees that the copies
            // have finished reading the pool's buffers before the batch's workers overwrite them.
            SPC_CUDA(cudaStreamSynchronize(stream));
            scheduler_release(scheduler, batch_index, true);
            env_pool_send_batch(pool, batch_index, collector.host_actions);
        }
        inference_slot_stats_collect(collector.device, collector.inference, collector.slot_stats);
    } catch (const EnvError &error) {
        collector.error = error.what();
        // nobody may wait for this batch any more (a failed recv holds no slot)
        scheduler_release(scheduler, batch_index, false, rollout.horizon);
    }
}

}  // namespace

void rollout_collectors_create(RolloutCollectors &collectors, const gpu::Device &device, const PolicyShape &shape,
                               const RolloutBuffer &rollout, EnvPool *pool, bool blocking_sync, int gpu_slot_count,
                               int lead_limit) {
    SPC_CHECK(collectors.collectors.empty(), "the collectors exist already");
    SPC_CHECK(gpu_slot_count >= 1 && lead_limit >= 0, "gpu_slot_count {}, lead_limit {}", gpu_slot_count, lead_limit);
    collectors.gpu_slot_count = gpu_slot_count;
    collectors.lead_limit = lead_limit;
    const size_t batch = (size_t) rollout.batch_agent_count;
    for (int batch_index = 0; batch_index < env_pool_batch_count(pool); ++batch_index) {
        auto collector = std::make_unique<Collector>();
        // forward passes only: no cuBLAS handle; the plans and their scratch memory are the collector's own
        gpu::device_open(collector->device, device.index, {.blocking_sync = blocking_sync, .with_cublas = false});
        inference_workspace_create(collector->device, collector->inference, shape, rollout.batch_agent_count);
        collector->raw_rewards = gpu::device_alloc<float>(collector->device, batch, "collector.raw_rewards");
        collector->raw_terminals = gpu::device_alloc<uint8_t>(collector->device, batch, "collector.raw_terminals");
        collector->raw_truncations = gpu::device_alloc<uint8_t>(collector->device, batch, "collector.raw_truncations");
        collector->raw_masks = gpu::device_alloc<uint8_t>(collector->device, batch, "collector.raw_masks");
        collector->continuous_actions = gpu::device_alloc<float>(collector->device, batch * 2, "collector.continuous_actions");
        SPC_CUDA(cudaHostAlloc((void **) &collector->host_actions, batch * 2 * sizeof(float), cudaHostAllocDefault));
        collectors.collectors.push_back(std::move(collector));
    }
}

void rollout_collectors_destroy(RolloutCollectors &collectors) {
    for (std::unique_ptr<Collector> &collector : collectors.collectors) {
        gpu::device_synchronize(collector->device);
        if (collector->host_actions != nullptr) SPC_CUDA(cudaFreeHost(collector->host_actions));
        collector->host_actions = nullptr;
        gpu::device_close(collector->device);
    }
    collectors.collectors.clear();
}

int64_t rollout_collect_concurrent(gpu::Device &device, const Policy &policy, RolloutCollectors &collectors,
                                   EnvPool *pool, RolloutBuffer &rollout, const RolloutSettings &settings,
                                   RolloutTimings &timings) {
    const auto rollout_start = std::chrono::steady_clock::now();
    const double cpu_start = process_cpu_seconds();
    const int batch_count = env_pool_batch_count(pool);
    SPC_CHECK((int) collectors.collectors.size() == batch_count, "{} collectors for {} env batches",
              collectors.collectors.size(), batch_count);
    SPC_CHECK(rollout.batch_agent_count == env_pool_batch_agent_count(pool));
    // The collectors' streams read the weights and overwrite the observations that the update before this rollout
    // used on the main stream: wait for the main stream first.
    gpu::device_synchronize(device);
    env_pool_bind_driver_thread(pool);

    GpuScheduler scheduler;
    scheduler.slot_count = collectors.gpu_slot_count;
    scheduler.lead_limit = collectors.lead_limit;
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        scheduler.batches.push_back(std::make_unique<GpuScheduler::Batch>());
    }
    std::vector<std::thread> threads;
    threads.reserve((size_t) batch_count);
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
        Collector &collector = *collectors.collectors[(size_t) batch_index];
        threads.emplace_back([&collector, batch_index, &policy, pool, &rollout, &settings, &scheduler] {
            collector_run(collector, batch_index, policy, pool, rollout, settings, scheduler);
        });
    }
    for (std::thread &thread : threads) thread.join();
    env_pool_release_driver_thread(pool);

    double env_wait_sum = 0.0;
    for (const std::unique_ptr<Collector> &collector : collectors.collectors) {
        if (!collector->error.empty()) throw EnvError(collector->error);
        env_wait_sum += collector->env_wait_seconds;
        policy_add_slot_stats(timings.slot_stats, collector->slot_stats);
    }
    timings.env_wait += env_wait_sum / batch_count;
    timings.gpu += scheduler.busy_seconds;
    timings.total += seconds_since(rollout_start);
    timings.cpu += process_cpu_seconds() - cpu_start;
    return (int64_t) rollout.horizon * rollout.agent_count;
}

}  // namespace spc
