// Host-side device utilities: one CUDA device with one stream and one cuBLAS handle, tracked device allocations,
// and error checks. All GPU work of a rank is enqueued on Device::stream, in program order.
//
// Memory rule (PLAN.md section 7): every device buffer is allocated once at start-up through device_alloc, so the
// memory table printed by device_print_allocations is the complete budget and nothing allocates during training.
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

struct Device {
    int index = -1;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    int sm_count = 0;                 // streaming multiprocessors; sizes the kernel grids
    size_t total_memory_bytes = 0;
    std::string name;
    std::vector<DeviceAllocation> allocations;
    size_t allocated_byte_count = 0;
    StageProfile *stage_profile = nullptr;  // not owned; see StageProfile
};

// Marks the start of the stage `name` (and the end of the previous one). No-op unless profiling is on.
void device_stage_slow(const Device &device, const char *name);
inline void device_stage(const Device &device, const char *name) {
    if (device.stage_profile != nullptr) [[unlikely]] device_stage_slow(device, name);
}
// Ends the running stage without starting a new one (call before reading the profile).
void device_stage_end(const Device &device);

// Selects the device for the calling thread and creates its stream and cuBLAS handle.
void device_open(Device &device, int device_index);
// Waits for the stream, frees every allocation, destroys the stream and the handle.
void device_close(Device &device);
void device_synchronize(const Device &device);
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
