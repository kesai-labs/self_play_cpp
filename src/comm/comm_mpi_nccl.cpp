// MPI + NCCL backend of comm.hpp: one process per GPU, started by mpirun or srun --mpi=pmix.
//
//   MPI (C API)  rank numbering, the node-local rank that selects the GPU, the broadcast of the NCCL id, and
//                reductions of small host values
//   NCCL         in-place all-reduce of GPU buffers, enqueued on the trainer's stream like any kernel
//
// Every rank runs the same sequence of calls, so the collective operations pair up by program order.
//
// SPC_COMM_GPU_REDUCE=host replaces the NCCL reductions by "copy to host, MPI_Allreduce, copy back". It is slow and
// waits for the stream, but it needs no second GPU: several ranks can then share one GPU, which is how the
// multi-rank logic is tested on a single-GPU machine. The default is nccl.
#include "comm/comm.hpp"

#include <mpi.h>
#include <nccl.h>

#include <cstdlib>
#include <print>
#include <string_view>
#include <vector>

namespace spc {

struct CommBackend {
    bool mpi_initialized_here = false;
    bool reduce_on_host = false;    // SPC_COMM_GPU_REDUCE=host
    ncclComm_t nccl = nullptr;      // null until comm_attach_device, and always null with reduce_on_host
    std::vector<float> host_f32;    // scratch of the host reductions
    std::vector<double> host_f64;
};

namespace {

void check_mpi(Comm &comm, int error_code, const char *what) {
    if (error_code == MPI_SUCCESS) return;
    char text[MPI_MAX_ERROR_STRING];
    int length = 0;
    MPI_Error_string(error_code, text, &length);
    comm_abort(comm, std::format("{} failed: {}", what, std::string_view(text, (size_t) length)));
}

void check_nccl(Comm &comm, ncclResult_t result, const char *what) {
    if (result == ncclSuccess) return;
    comm_abort(comm, std::format("{} failed: {}", what, ncclGetErrorString(result)));
}

}  // namespace

void comm_init(Comm &comm, int *argc, char ***argv) {
    comm = Comm{};
    static CommBackend backend;  // one per process; lives until exit
    comm.backend = &backend;
    int already_initialized = 0;
    MPI_Initialized(&already_initialized);
    if (!already_initialized) {
        if (MPI_Init(argc, argv) != MPI_SUCCESS) {
            std::println(stderr, "fatal: MPI_Init failed");
            std::abort();
        }
        backend.mpi_initialized_here = true;
    }
    check_mpi(comm, MPI_Comm_rank(MPI_COMM_WORLD, &comm.rank), "MPI_Comm_rank");
    check_mpi(comm, MPI_Comm_size(MPI_COMM_WORLD, &comm.world_size), "MPI_Comm_size");
    // ranks that share this node, in rank order: the position among them selects the GPU
    MPI_Comm node_comm;
    check_mpi(comm, MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, comm.rank, MPI_INFO_NULL, &node_comm),
              "MPI_Comm_split_type");
    check_mpi(comm, MPI_Comm_rank(node_comm, &comm.local_rank), "MPI_Comm_rank (node)");
    check_mpi(comm, MPI_Comm_size(node_comm, &comm.local_size), "MPI_Comm_size (node)");
    MPI_Comm_free(&node_comm);
    const char *reduce_mode = std::getenv("SPC_COMM_GPU_REDUCE");
    backend.reduce_on_host = reduce_mode != nullptr && std::string_view(reduce_mode) == "host";
}

void comm_attach_device(Comm &comm, gpu::Device &device) {
    (void) device;  // NCCL binds to the calling thread's current device, which device_open selected
    if (comm.world_size == 1 || comm.backend->reduce_on_host) return;
    ncclUniqueId id;
    if (comm.rank == 0) check_nccl(comm, ncclGetUniqueId(&id), "ncclGetUniqueId");
    check_mpi(comm, MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, MPI_COMM_WORLD), "MPI_Bcast (NCCL id)");
    check_nccl(comm, ncclCommInitRank(&comm.backend->nccl, comm.world_size, id, comm.rank), "ncclCommInitRank");
}

void comm_finalize(Comm &comm) {
    CommBackend *backend = comm.backend;
    if (backend == nullptr) return;
    if (backend->nccl != nullptr) {
        ncclCommDestroy(backend->nccl);
        backend->nccl = nullptr;
    }
    if (backend->mpi_initialized_here) {
        // every rank must be done before any rank tears the job down
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Finalize();
        backend->mpi_initialized_here = false;
    }
}

void comm_abort(Comm &comm, const std::string &message) {
    std::println(stderr, "fatal (rank {}): {}", comm.rank, message);
    std::fflush(stderr);
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

void comm_allreduce_sum_device_f32(Comm &comm, gpu::Device &device, float *values, int64_t count) {
    if (comm.world_size == 1) return;
    CommBackend &backend = *comm.backend;
    if (!backend.reduce_on_host) {
        check_nccl(comm, ncclAllReduce(values, values, (size_t) count, ncclFloat32, ncclSum, backend.nccl, device.stream),
                   "ncclAllReduce (float32)");
        return;
    }
    backend.host_f32.resize((size_t) count);
    gpu::device_download_bytes(device, backend.host_f32.data(), values, (size_t) count * sizeof(float));
    check_mpi(comm, MPI_Allreduce(MPI_IN_PLACE, backend.host_f32.data(), (int) count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce (float32 buffer)");
    gpu::device_upload_bytes(device, values, backend.host_f32.data(), (size_t) count * sizeof(float));
}

void comm_allreduce_sum_device_f64(Comm &comm, gpu::Device &device, double *values, int64_t count) {
    if (comm.world_size == 1) return;
    CommBackend &backend = *comm.backend;
    if (!backend.reduce_on_host) {
        check_nccl(comm, ncclAllReduce(values, values, (size_t) count, ncclFloat64, ncclSum, backend.nccl, device.stream),
                   "ncclAllReduce (float64)");
        return;
    }
    backend.host_f64.resize((size_t) count);
    gpu::device_download_bytes(device, backend.host_f64.data(), values, (size_t) count * sizeof(double));
    check_mpi(comm, MPI_Allreduce(MPI_IN_PLACE, backend.host_f64.data(), (int) count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce (float64 buffer)");
    gpu::device_upload_bytes(device, values, backend.host_f64.data(), (size_t) count * sizeof(double));
}

int64_t comm_allreduce_min_i64(Comm &comm, int64_t value) {
    if (comm.world_size == 1) return value;
    int64_t result = value;
    check_mpi(comm, MPI_Allreduce(&value, &result, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce (min)");
    return result;
}

int64_t comm_allreduce_sum_i64(Comm &comm, int64_t value) {
    if (comm.world_size == 1) return value;
    int64_t result = value;
    check_mpi(comm, MPI_Allreduce(&value, &result, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD), "MPI_Allreduce (sum)");
    return result;
}

void comm_allreduce_sum_f64(Comm &comm, double *values, int count) {
    if (comm.world_size == 1) return;
    check_mpi(comm, MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce (float64)");
}

int64_t comm_broadcast_i64(Comm &comm, int64_t root_value) {
    if (comm.world_size == 1) return root_value;
    int64_t value = root_value;
    check_mpi(comm, MPI_Bcast(&value, 1, MPI_INT64_T, 0, MPI_COMM_WORLD), "MPI_Bcast");
    return value;
}

}  // namespace spc
