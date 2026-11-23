// The simulator's ceiling on a set of CPUs: the agent steps per second the env workers deliver when no worker
// ever waits.
//
// During a rollout a worker waits three times per step: for the other workers of its env batch, for the batch's
// turn on the GPU, and for the forward pass. measure_simulator_peak removes all three. It runs a temporary env
// pool in which every worker is a batch of its own and gets its next actions as soon as its step is done, so
// every worker is runnable all the time and the CPUs the calling thread may use are as busy as this simulator can
// make them.
//
// A rollout's agent steps per second divided by this rate is the share of the CPUs' real capacity that the
// rollout uses. The share of busy hardware threads does not say that: the two hardware threads of a core share
// its execution units and caches, and all cores of a socket share its memory bandwidth, so the second half of
// the threads adds much less than the first half. A rollout that keeps 75 % of the hardware threads busy can
// already be at the ceiling, and only this measurement shows it.
//
// The actions are uniform random in [-1, 1], about what an untrained policy sends. A trained policy keeps its
// agents alive longer, which changes the cost of a step a little, so compare with rollouts of an early policy.
#pragma once

#include "env/env_pool.hpp"

#include <cstdint>
#include <functional>

namespace spc {

struct SimulatorPeak {
    double agent_steps_per_second = 0.0;  // all workers together, over the measured window
    double cpu_utilization = 0.0;         // CPU time of the process in the window / (window x usable CPUs)
    double measured_seconds = 0.0;        // length of the window
    int64_t worker_steps = 0;             // worker steps finished in the window
    int usable_cpu_count = 0;             // hardware threads the calling thread may run on
};

// pool_config: the pool to measure (worker count, seed, pinning, transport dtype); its workers_per_batch is
// ignored. The workers run for warmup_seconds before the window of measure_seconds starts.
// start_gate, when set, is called once after the temporary pool is ready and before the warm-up. A caller with
// several ranks waits there for the others, so that all ranks load the machine at the same time, as in a rollout.
// The pool is created and destroyed inside the call; nothing else is changed. Throws EnvError when the workers
// fail (as env_pool_create and env_pool_recv_batch do).
SimulatorPeak measure_simulator_peak(const SimEnvConfig &env_config, EnvPoolConfig pool_config, double warmup_seconds,
                                     double measure_seconds, const std::function<void()> &start_gate = {});

}  // namespace spc
