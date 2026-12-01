// Single-rank backend of comm.hpp: one process, one GPU, every reduction is the identity.
// Built instead of comm_mpi_nccl.cpp when SPC_ENABLE_MPI is off.
#include "comm/comm.hpp"

#include <cstdlib>
#include <print>

namespace spc {

void comm_init(Comm &comm, int *, char ***) { comm = Comm{}; }
void comm_attach_device(Comm &, gpu::Device &) {}
void comm_finalize(Comm &) {}

void comm_abort(Comm &, const std::string &message) {
    std::println(stderr, "fatal: {}", message);
    std::abort();
}

void comm_allreduce_sum_device_f32(Comm &, gpu::Device &, float *, int64_t) {}
void comm_allreduce_sum_device_f64(Comm &, gpu::Device &, double *, int64_t) {}
void comm_allreduce_sum_device_f32_start(Comm &, gpu::Device &, float *, int64_t) {}
void comm_allreduce_sum_device_f64_start(Comm &, gpu::Device &, double *, int64_t) {}
void comm_allreduce_join(Comm &, gpu::Device &) {}
int64_t comm_allreduce_min_i64(Comm &, int64_t value) { return value; }
int64_t comm_allreduce_sum_i64(Comm &, int64_t value) { return value; }
void comm_allreduce_sum_f64(Comm &, double *, int) {}
int64_t comm_broadcast_i64(Comm &, int64_t root_value) { return root_value; }

std::vector<std::vector<uint8_t>> comm_gather_bytes(Comm &, std::span<const uint8_t> bytes) {
    return {std::vector<uint8_t>(bytes.begin(), bytes.end())};
}

}  // namespace spc
