// Communication between the ranks of a multi-GPU run (one process per GPU). The trainer calls these functions at
// the points where the reference's DistributedDataParallel setup synchronises: advantage statistics of a minibatch,
// kept-transition counts, gradients, and the logged metrics (PLAN.md section 4.6).
//
// Two backends implement this interface:
//   single rank   every reduction is the identity (comm_single.cpp)
//   MPI + NCCL    MPI (C API) starts the ranks, broadcasts the NCCL id and reduces small host values; NCCL reduces
//                 GPU buffers on a stream of its own, ordered against the trainer's stream with events
//                 (comm_mpi_nccl.cpp, built when SPC_ENABLE_MPI is on)
// A rank is always rank 0 of a world of 1 until comm_init_distributed has run.
#pragma once

#include "gpu/device.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace spc {

struct CommBackend;  // opaque state of the MPI + NCCL backend; null for a single rank

struct Comm {
    int rank = 0;        // global rank of this process
    int world_size = 1;  // number of ranks (GPUs) in the run
    int local_rank = 0;  // index of this rank among the ranks on the same node: selects the GPU
    int local_size = 1;  // ranks on this node
    CommBackend *backend = nullptr;
};

inline bool comm_is_root(const Comm &comm) { return comm.rank == 0; }

// Starts MPI when the process was launched with more than one rank (mpirun / srun --mpi=pmix); otherwise leaves
// comm as the single-rank default. Call before any CUDA call: it decides which GPU the rank uses.
void comm_init(Comm &comm, int *argc, char ***argv);
// Creates the NCCL communicator on the rank's device and stream. No-op for a single rank.
void comm_attach_device(Comm &comm, gpu::Device &device);
// Waits for all ranks, then shuts NCCL and MPI down. No-op for a single rank.
void comm_finalize(Comm &comm);
// Aborts every rank of the run (a failed rank must not leave the others waiting in a reduction).
[[noreturn]] void comm_abort(Comm &comm, const std::string &message);

// In-place sum over all ranks of a device buffer, in the order of the device's stream: it sees what was queued
// there before the call, and what is queued there after the call sees the sum (no host synchronisation).
void comm_allreduce_sum_device_f32(Comm &comm, gpu::Device &device, float *values, int64_t count);
void comm_allreduce_sum_device_f64(Comm &comm, gpu::Device &device, double *values, int64_t count);

// The same sum in two halves, for a reduction that can run while the device's stream computes something else
// (the gradients of one network while the other network's passes run: what the reference's
// DistributedDataParallel does with its gradient buckets during backward()).
//   start  the reduction begins as soon as what is queued on the device's stream so far has finished, on the
//          communication stream; the device's stream is not held up. Several reductions may be started; they
//          run one after the other.
//   join   what is queued on the device's stream from here on waits for every started reduction.
// Between start and join nothing on the device's stream may read or write values. Every rank must start and join
// at the same points of its program. With a single rank both are no-ops; with the host reduction (tests on one
// GPU) the whole reduction happens inside start.
void comm_allreduce_sum_device_f32_start(Comm &comm, gpu::Device &device, float *values, int64_t count);
void comm_allreduce_sum_device_f64_start(Comm &comm, gpu::Device &device, double *values, int64_t count);
void comm_allreduce_join(Comm &comm, gpu::Device &device);

// Reductions of host values over all ranks.
int64_t comm_allreduce_min_i64(Comm &comm, int64_t value);
int64_t comm_allreduce_sum_i64(Comm &comm, int64_t value);
void comm_allreduce_sum_f64(Comm &comm, double *values, int count);
// The root's value on every rank.
int64_t comm_broadcast_i64(Comm &comm, int64_t root_value);
// Every rank's bytes on the root, in rank order (the evaluation's episodes); the other ranks get an empty list.
// Collective: every rank calls it once at the same point.
std::vector<std::vector<uint8_t>> comm_gather_bytes(Comm &comm, std::span<const uint8_t> bytes);

}  // namespace spc
