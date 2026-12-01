#include "gpu/device.hpp"

#include <chrono>
#include <print>

namespace spc::gpu {

void fail_cuda(int error_code, const char *call_text, std::source_location where) {
    spc::fail_at(where, std::format("CUDA call failed: {}", call_text),
                 std::format("error {}: {}", error_code, cudaGetErrorString((cudaError_t) error_code)));
}

void fail_cublas(int status, const char *call_text, std::source_location where) {
    spc::fail_at(where, std::format("cuBLAS call failed: {}", call_text),
                 std::format("status {}: {}", status, cublasGetStatusString((cublasStatus_t) status)));
}

void device_open(Device &device, int device_index, DeviceOptions options) {
    SPC_CHECK(device.stream == nullptr, "device is already open");
    // The flags are given both ways: cudaInitDevice applies them when it creates the context, cudaSetDeviceFlags
    // overwrites the flags of a context that exists already.
    const unsigned int schedule_flags = options.blocking_sync ? cudaDeviceScheduleBlockingSync : cudaDeviceScheduleAuto;
    SPC_CUDA(cudaInitDevice(device_index, schedule_flags, cudaInitDeviceFlagsAreValid));
    SPC_CUDA(cudaSetDevice(device_index));
    SPC_CUDA(cudaSetDeviceFlags(schedule_flags));
    cudaDeviceProp properties;
    SPC_CUDA(cudaGetDeviceProperties(&properties, device_index));
    device.index = device_index;
    device.name = properties.name;
    device.sm_count = properties.multiProcessorCount;
    device.total_memory_bytes = properties.totalGlobalMem;
    SPC_CUDA(cudaStreamCreate(&device.stream));
    SPC_CUDA(cudaStreamCreate(&device.side_stream));
    SPC_CUDA(cudaEventCreateWithFlags(&device.fork_event, cudaEventDisableTiming));
    SPC_CUDA(cudaEventCreateWithFlags(&device.join_event, cudaEventDisableTiming));
    device.lt_workspace_bytes = options.lt_workspace_bytes;
    if (options.with_cublas) {
        SPC_CUBLAS(cublasCreate(&device.cublas));
        SPC_CUBLAS(cublasSetStream(device.cublas, device.stream));
        // Scalars such as alpha and beta are passed from host memory.
        SPC_CUBLAS(cublasSetPointerMode(device.cublas, CUBLAS_POINTER_MODE_HOST));
    }
}

void device_own_graph(Device &device, cudaGraphExec_t graph) {
    if (graph != nullptr) device.owned_graphs.push_back(graph);
}

void device_close(Device &device) {
    if (device.stream == nullptr) return;
    device_synchronize(device);
    for (cudaGraphExec_t graph : device.owned_graphs) SPC_CUDA(cudaGraphExecDestroy(graph));
    device.owned_graphs.clear();
    lt_state_destroy(device);
    for (DeviceAllocation &allocation : device.allocations) SPC_CUDA(cudaFree(allocation.pointer));
    device.allocations.clear();
    device.allocated_byte_count = 0;
    if (device.cublas != nullptr) SPC_CUBLAS(cublasDestroy(device.cublas));
    SPC_CUDA(cudaEventDestroy(device.fork_event));
    SPC_CUDA(cudaEventDestroy(device.join_event));
    SPC_CUDA(cudaStreamDestroy(device.side_stream));
    SPC_CUDA(cudaStreamDestroy(device.stream));
    device.cublas = nullptr;
    device.fork_event = nullptr;
    device.join_event = nullptr;
    device.side_stream = nullptr;
    device.stream = nullptr;
}

void device_synchronize(const Device &device) {
    SPC_CUDA(cudaStreamSynchronize(device.side_stream));
    SPC_CUDA(cudaStreamSynchronize(device.stream));
}

cudaStream_t device_fork(const Device &device) {
    if (device.stage_profile != nullptr) return device.stream;
    SPC_CUDA(cudaEventRecord(device.fork_event, device.stream));
    SPC_CUDA(cudaStreamWaitEvent(device.side_stream, device.fork_event, 0));
    return device.side_stream;
}

void device_join(const Device &device) {
    if (device.stage_profile != nullptr) return;
    SPC_CUDA(cudaEventRecord(device.join_event, device.side_stream));
    SPC_CUDA(cudaStreamWaitEvent(device.stream, device.join_event, 0));
}

namespace {

double monotonic_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

void device_stage_end(const Device &device) {
    StageProfile *profile = device.stage_profile;
    if (profile == nullptr || profile->current_entry < 0) return;
    SPC_CUDA(cudaStreamSynchronize(device.stream));
    StageProfile::Entry &entry = profile->entries[profile->current_entry];
    entry.seconds += monotonic_seconds() - profile->current_start_seconds;
    entry.call_count += 1;
    profile->current_entry = -1;
}

void device_stage_slow(const Device &device, const char *name) {
    device_stage_end(device);
    StageProfile *profile = device.stage_profile;
    int entry_idx = 0;
    while (entry_idx < (int) profile->entries.size() && profile->entries[entry_idx].name != name) ++entry_idx;
    if (entry_idx == (int) profile->entries.size()) profile->entries.push_back({name, 0.0, 0});
    profile->current_entry = entry_idx;
    profile->current_start_seconds = monotonic_seconds();
}

void device_print_allocations(const Device &device) {
    std::println("GPU {} ({}): {} allocations, {:.3f} GiB of {:.3f} GiB", device.index, device.name,
                 device.allocations.size(), (double) device.allocated_byte_count / (1 << 30),
                 (double) device.total_memory_bytes / (1 << 30));
    for (const DeviceAllocation &allocation : device.allocations) {
        std::println("  {:>12.3f} MiB  {}", (double) allocation.byte_count / (1 << 20), allocation.name);
    }
}

void *device_alloc_bytes(Device &device, size_t byte_count, std::string_view name) {
    SPC_CHECK(device.stream != nullptr, "device is not open");
    // cudaMalloc(0) returns NULL; a one-byte allocation keeps every buffer a valid, distinct pointer.
    size_t padded_byte_count = byte_count == 0 ? 1 : byte_count;
    void *pointer = nullptr;
    cudaError_t error = cudaMalloc(&pointer, padded_byte_count);
    if (error != cudaSuccess) {
        device_print_allocations(device);
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        spc::fatal("cannot allocate {:.3f} MiB for '{}' on GPU {}: {} ({:.3f} GiB free)",
                   (double) byte_count / (1 << 20), name, device.index, cudaGetErrorString(error),
                   (double) free_bytes / (1 << 30));
    }
    SPC_CUDA(cudaMemsetAsync(pointer, 0, padded_byte_count, device.stream));
    device.allocations.push_back({pointer, byte_count, std::string(name)});
    device.allocated_byte_count += byte_count;
    return pointer;
}

void device_upload_bytes(const Device &device, void *device_pointer, const void *host_pointer, size_t byte_count) {
    SPC_CUDA(cudaStreamSynchronize(device.stream));
    SPC_CUDA(cudaMemcpy(device_pointer, host_pointer, byte_count, cudaMemcpyHostToDevice));
}

void device_download_bytes(const Device &device, void *host_pointer, const void *device_pointer, size_t byte_count) {
    SPC_CUDA(cudaStreamSynchronize(device.stream));
    SPC_CUDA(cudaMemcpy(host_pointer, device_pointer, byte_count, cudaMemcpyDeviceToHost));
}

}  // namespace spc::gpu
