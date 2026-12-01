// MPI + NCCL backend of comm.hpp: one process per GPU, started by mpirun or srun --mpi=pmix.
//
//   MPI (C API)  rank numbering, the node-local rank that selects the GPU, the broadcast of the NCCL id, and
//                reductions of small host values
//   NCCL         in-place all-reduce of GPU buffers. Every NCCL call of the communicator is enqueued on one
//                stream of the backend's own; events order it against the trainer's stream: behind the work queued
//                there so far (start), and in front of what is queued there after the join. A caller that does
//                not join at once gets the reduction overlapped with whatever its stream runs meanwhile.
//
// Every rank runs the same sequence of calls, so the collective operations pair up by program order.
//
// SPC_COMM_GPU_REDUCE=host replaces the NCCL reductions by "copy to host, MPI_Allreduce, copy back". It is slow and
// waits for the stream, but it needs no second GPU: several ranks can then share one GPU, which is how the
// multi-rank logic is tested on a single-GPU machine. The default is nccl.
#include "comm/comm.hpp"

#include <mpi.h>
#include <nccl.h>

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <print>
#include <string_view>
#include <thread>
#include <vector>

namespace spc {

struct CommBackend {
    bool mpi_initialized_here = false;
    bool reduce_on_host = false;    // SPC_COMM_GPU_REDUCE=host
    ncclComm_t nccl = nullptr;      // null until comm_attach_device, and always null with reduce_on_host
    cudaStream_t stream = nullptr;  // every NCCL call of this communicator goes here
    cudaEvent_t start_event = nullptr;  // on the trainer's stream: where a reduction may begin
    cudaEvent_t done_event = nullptr;   // on `stream`: behind every started reduction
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
    // Started without a launcher: stay a single rank and do not touch MPI, which a lone process does not need.
    // (On 2026-11-20 MPI_Init of a lone process hung in two of two attempts with Open MPI 5.0.10 on the development
    // machine, while the same program under `mpirun -n 1` started at once.) mpirun and srun --mpi=pmix both export
    // PMIx variables to the processes they start.
    bool started_by_launcher = false;
    for (const char *variable : {"PMIX_RANK", "PMIX_NAMESPACE", "OMPI_COMM_WORLD_SIZE", "PMI_RANK"}) {
        if (std::getenv(variable) != nullptr) started_by_launcher = true;
    }
    if (!started_by_launcher) return;
    int already_initialized = 0;
    MPI_Initialized(&already_initialized);
    if (!already_initialized) {
        // Open MPI's start-up can hang indefinitely when its ports collide (user, 2026-11-20). A watchdog turns
        // such a hang into a prompt, visible failure that a job script can retry: exit code 75 (EX_TEMPFAIL).
        double timeout_seconds = 120.0;
        if (const char *text = std::getenv("SPC_MPI_INIT_TIMEOUT_SECONDS")) timeout_seconds = std::atof(text);
        std::mutex mutex;
        std::condition_variable init_done;
        bool done = false;
        std::thread watchdog([&] {
            std::unique_lock lock(mutex);
            if (init_done.wait_for(lock, std::chrono::duration<double>(timeout_seconds), [&] { return done; })) return;
            std::println(stderr,
                         "fatal: MPI_Init has not returned after {:.0f} s. Open MPI start-up can hang when its ports "
                         "collide; start the job again (exit code 75 marks this case; the limit is "
                         "SPC_MPI_INIT_TIMEOUT_SECONDS).",
                         timeout_seconds);
            std::fflush(stderr);
            std::_Exit(75);
        });
        int init_result = MPI_Init(argc, argv);
        {
            std::lock_guard lock(mutex);
            done = true;
        }
        init_done.notify_one();
        watchdog.join();
        if (init_result != MPI_SUCCESS) {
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
    SPC_CUDA(cudaStreamCreate(&comm.backend->stream));
    SPC_CUDA(cudaEventCreateWithFlags(&comm.backend->start_event, cudaEventDisableTiming));
    SPC_CUDA(cudaEventCreateWithFlags(&comm.backend->done_event, cudaEventDisableTiming));
}

void comm_finalize(Comm &comm) {
    CommBackend *backend = comm.backend;
    if (backend == nullptr) return;
    if (backend->nccl != nullptr) {
        if (backend->stream != nullptr) {
            cudaStreamSynchronize(backend->stream);
            cudaEventDestroy(backend->start_event);
            cudaEventDestroy(backend->done_event);
            cudaStreamDestroy(backend->stream);
            backend->stream = nullptr;
        }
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
    // whoever initialised MPI: the other ranks must not be left waiting in a reduction
    int mpi_initialized = 0, mpi_finalized = 0;
    MPI_Initialized(&mpi_initialized);
    MPI_Finalized(&mpi_finalized);
    if (mpi_initialized && !mpi_finalized) MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

namespace {

// Enqueues the NCCL reduction on the backend's stream, behind everything queued on the device's stream so far.
void nccl_start(Comm &comm, gpu::Device &device, void *values, int64_t count, ncclDataType_t type, const char *what) {
    CommBackend &backend = *comm.backend;
    SPC_CUDA(cudaEventRecord(backend.start_event, device.stream));
    SPC_CUDA(cudaStreamWaitEvent(backend.stream, backend.start_event, 0));
    check_nccl(comm, ncclAllReduce(values, values, (size_t) count, type, ncclSum, backend.nccl, backend.stream), what);
}

// Host reduction of a device buffer through MPI: waits for the stream. For runs whose ranks share one GPU.
template <class Element>
void host_reduce(Comm &comm, gpu::Device &device, Element *values, int64_t count, std::vector<Element> &scratch,
                 MPI_Datatype type, const char *what) {
    scratch.resize((size_t) count);
    gpu::device_download_bytes(device, scratch.data(), values, (size_t) count * sizeof(Element));
    check_mpi(comm, MPI_Allreduce(MPI_IN_PLACE, scratch.data(), (int) count, type, MPI_SUM, MPI_COMM_WORLD), what);
    gpu::device_upload_bytes(device, values, scratch.data(), (size_t) count * sizeof(Element));
}

}  // namespace

void comm_allreduce_sum_device_f32_start(Comm &comm, gpu::Device &device, float *values, int64_t count) {
    if (comm.world_size == 1) return;
    CommBackend &backend = *comm.backend;
    if (backend.reduce_on_host) {
        host_reduce(comm, device, values, count, backend.host_f32, MPI_FLOAT, "MPI_Allreduce (float32 buffer)");
        return;
    }
    nccl_start(comm, device, values, count, ncclFloat32, "ncclAllReduce (float32)");
}

void comm_allreduce_join(Comm &comm, gpu::Device &device) {
    if (comm.world_size == 1 || comm.backend->reduce_on_host) return;
    CommBackend &backend = *comm.backend;
    SPC_CUDA(cudaEventRecord(backend.done_event, backend.stream));
    SPC_CUDA(cudaStreamWaitEvent(device.stream, backend.done_event, 0));
}

void comm_allreduce_sum_device_f32(Comm &comm, gpu::Device &device, float *values, int64_t count) {
    comm_allreduce_sum_device_f32_start(comm, device, values, count);
    comm_allreduce_join(comm, device);
}

void comm_allreduce_sum_device_f64_start(Comm &comm, gpu::Device &device, double *values, int64_t count) {
    if (comm.world_size == 1) return;
    CommBackend &backend = *comm.backend;
    if (backend.reduce_on_host) {
        host_reduce(comm, device, values, count, backend.host_f64, MPI_DOUBLE, "MPI_Allreduce (float64 buffer)");
        return;
    }
    nccl_start(comm, device, values, count, ncclFloat64, "ncclAllReduce (float64)");
}

void comm_allreduce_sum_device_f64(Comm &comm, gpu::Device &device, double *values, int64_t count) {
    comm_allreduce_sum_device_f64_start(comm, device, values, count);
    comm_allreduce_join(comm, device);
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

std::vector<std::vector<uint8_t>> comm_gather_bytes(Comm &comm, std::span<const uint8_t> bytes) {
    if (comm.world_size == 1) return {std::vector<uint8_t>(bytes.begin(), bytes.end())};
    // MPI counts are ints: a rank's share must stay below 2 GB (the evaluation sends about 200 bytes per episode)
    SPC_CHECK(bytes.size() <= (size_t) INT32_MAX, "comm_gather_bytes: {} bytes from one rank", bytes.size());
    const int count = (int) bytes.size();
    std::vector<int> counts(comm_is_root(comm) ? (size_t) comm.world_size : 0);
    check_mpi(comm, MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Gather");
    std::vector<int> displacements(counts.size());
    int64_t total = 0;
    for (size_t rank = 0; rank < counts.size(); ++rank) {
        SPC_CHECK(total <= INT32_MAX, "comm_gather_bytes: more than 2 GB in all");
        displacements[rank] = (int) total;
        total += counts[rank];
    }
    std::vector<uint8_t> gathered((size_t) total);
    check_mpi(comm, MPI_Gatherv(bytes.data(), count, MPI_BYTE, gathered.data(), counts.data(), displacements.data(),
                                MPI_BYTE, 0, MPI_COMM_WORLD),
              "MPI_Gatherv");
    std::vector<std::vector<uint8_t>> per_rank;
    for (size_t rank = 0; rank < counts.size(); ++rank) {
        per_rank.emplace_back(gathered.begin() + displacements[rank],
                              gathered.begin() + displacements[rank] + counts[rank]);
    }
    return per_rank;
}

}  // namespace spc
