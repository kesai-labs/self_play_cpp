// Host-side device utilities: one CUDA device with one stream and one cuBLAS handle, tracked device allocations,
// and error checks. All GPU work of a rank is enqueued on Device::stream, in program order.
//
// Memory rule (PLAN.md section 7): every device buffer is allocated once at start-up through device_alloc, so the
// memory table printed by device_print_allocations is the complete budget of a Device's own buffers and no buffer
// is allocated during training. Not in a Device's table: the other Devices of the process (the trainer's
// collectors have one each), and what CUDA holds itself: its context and libraries (0.6 to 0.9 GiB), the kernels'
// code as they are first launched, and the driver's memory for one kernel (policy.hpp, policy_prime_training).
#pragma once

#include "base/check.hpp"
#include "gpu/gpu_api.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc::gpu {

[[noreturn]] void fail_cuda(int error_code, const char *call_text, std::source_location where);
[[noreturn]] void fail_cublas(int status, const char *call_text, std::source_location where);

// Wrap every CUDA runtime call and every gpu_api.h launch function: SPC_CUDA(cudaStreamSynchronize(stream));
#define SPC_CUDA(call)                                                                              \
    do {                                                                                            \
        int spc_cuda_error = (int) (call);                                                          \
        if (spc_cuda_error != 0) [[unlikely]] {                                                     \
            ::spc::gpu::fail_cuda(spc_cuda_error, #call, std::source_location::current());          \
        }                                                                                           \
    } while (0)

#define SPC_CUBLAS(call)                                                                            \
    do {                                                                                            \
        int spc_cublas_status = (int) (call);                                                       \
        if (spc_cublas_status != 0) [[unlikely]] {                                                  \
            ::spc::gpu::fail_cublas(spc_cublas_status, #call, std::source_location::current());     \
        }                                                                                           \
    } while (0)

struct DeviceAllocation {
    void *pointer;
    size_t byte_count;
    std::string name;
};

// Optional per-stage timing of the GPU work (benchmarks and profiling runs). While Device::stage_profile is set,
// device_stage() waits for the stream at every stage boundary and adds the elapsed wall time to the stage that
// just ended; while it is null (training), device_stage() does nothing, so the stream stays asynchronous.
struct StageProfile {
    struct Entry {
        std::string name;
        double seconds = 0.0;
        int64_t call_count = 0;
    };
    std::vector<Entry> entries;  // in order of first use
    int current_entry = -1;      // the stage that is running, -1 before the first device_stage call
    double current_start_seconds = 0.0;
};

struct LtState;  // cuBLASLt handle, plans and workspace (linear.cpp)

struct Device {
    int index = -1;
    cudaStream_t stream = nullptr;       // the main stream: every operation runs here unless it says otherwise
    cudaStream_t side_stream = nullptr;  // for kernels that may overlap with the main stream (device_fork)
    cudaEvent_t fork_event = nullptr;    // orders the side stream behind the main stream's earlier work
    cudaEvent_t join_event = nullptr;    // orders the main stream behind the side stream's work
    cublasHandle_t cublas = nullptr;     // bound to the main stream; null when opened without_cublas
    size_t lt_workspace_bytes = 0;       // scratch memory cuBLASLt may use for one product (DeviceOptions)
    int sm_count = 0;                 // streaming multiprocessors; sizes the kernel grids
    size_t total_memory_bytes = 0;
    std::string name;
    std::vector<DeviceAllocation> allocations;
    size_t allocated_byte_count = 0;
    std::vector<cudaGraphExec_t> owned_graphs;
    StageProfile *stage_profile = nullptr;  // not owned; see StageProfile
    LtState *lt_state = nullptr;            // created by the first cuBLASLt product, destroyed by device_close
};

void lt_state_destroy(Device &device);  // linear.cpp
void device_own_graph(Device &device, cudaGraphExec_t graph);

// Marks the start of the stage `name` (and the end of the previous one). No-op unless profiling is on.
void device_stage_slow(const Device &device, const char *name);
inline void device_stage(const Device &device, const char *name) {
    if (device.stage_profile != nullptr) [[unlikely]] device_stage_slow(device, name);
}
// Ends the running stage without starting a new one (call before reading the profile).
void device_stage_end(const Device &device);

struct DeviceOptions {
    // A thread sleeps while it waits for the GPU (cudaDeviceScheduleBlockingSync) instead of spinning on a CPU,
    // which CUDA does by default. The trainer sets it so that threads that wait for the GPU need no core next to
    // the simulator workers; a wait then returns some tens of microseconds later. The setting belongs to the
    // GPU's context: it holds for every Device opened on that GPU in this process afterwards.
    bool blocking_sync = false;
    // false: no cuBLAS handle (Device::cublas stays null). For devices that only run forward passes, which use
    // cuBLASLt alone; the backward products of linear.hpp need the handle.
    bool with_cublas = true;
    // What cuBLASLt may use as scratch memory for one product; it bounds the algorithms its heuristic can pick.
    // 32 MiB is PyTorch's default for current cuBLAS versions.
    size_t lt_workspace_bytes = (size_t) 32 << 20;
};

// Selects the device for the calling thread and creates its streams and, by default, its cuBLAS handle. Several
// Device objects may be open on one GPU: each has streams, plans and scratch memory of its own, so different
// threads can run forward passes at the same time, one thread per Device (a thread that did not open the Device
// calls cudaSetDevice(device.index) first).
void device_open(Device &device, int device_index, DeviceOptions options = {});
// Waits for the streams, frees every allocation, destroys the streams and the handle.
void device_close(Device &device);
// Waits for both streams.
void device_synchronize(const Device &device);

// Two independent groups of kernels can share the GPU: launched on different streams, the blocks of one fill the
// SMs that the other leaves idle (a grid rarely fills a whole number of waves of blocks).
//   cudaStream_t side = device_fork(device);   // the side stream starts after everything queued on the main one
//   ... launch group A on `side`, group B on device.stream; they must not touch the same memory ...
//   device_join(device);                       // the main stream continues after everything queued on the side
// While a stage profile is set, device_fork returns the main stream and device_join does nothing: the groups then
// run one after the other, which keeps the stage times meaningful (and is a little slower).
cudaStream_t device_fork(const Device &device);
void device_join(const Device &device);
// One line per allocation plus totals, to stdout.
void device_print_allocations(const Device &device);

// Zero-filled device memory of byte_count bytes (at least 256-byte aligned), tracked under name.
// Aborts with the allocation table when the device cannot provide it.
void *device_alloc_bytes(Device &device, size_t byte_count, std::string_view name);

template <class Element>
Element *device_alloc(Device &device, size_t element_count, std::string_view name) {
    return static_cast<Element *>(device_alloc_bytes(device, element_count * sizeof(Element), name));
}

// Synchronous copies for set-up code and tests (they wait for the stream first).
void device_upload_bytes(const Device &device, void *device_pointer, const void *host_pointer, size_t byte_count);
void device_download_bytes(const Device &device, void *host_pointer, const void *device_pointer, size_t byte_count);

template <class Element>
void device_upload(const Device &device, Element *device_pointer, std::span<const Element> host_values) {
    device_upload_bytes(device, device_pointer, host_values.data(), host_values.size_bytes());
}

template <class Element>
void device_upload(const Device &device, Element *device_pointer, const std::vector<Element> &host_values) {
    device_upload_bytes(device, device_pointer, host_values.data(), host_values.size() * sizeof(Element));
}

template <class Element>
std::vector<Element> device_download(const Device &device, const Element *device_pointer, size_t element_count) {
    std::vector<Element> host_values(element_count);
    device_download_bytes(device, host_values.data(), device_pointer, element_count * sizeof(Element));
    return host_values;
}

}  // namespace spc::gpu
