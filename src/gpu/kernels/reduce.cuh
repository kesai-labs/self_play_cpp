// Deterministic reductions shared by the kernel files. The result of each is the same on every run and for every
// scheduling, because the order of the additions is fixed.
//
// 1. float64 scalar statistics: a sum over rows is taken inside each block by a fixed binary tree (block_tree_sum),
//    written as one partial per block, and the partials are then reduced the same way, level by level, until at
//    most one block's worth is left for a single thread to add in index order (launch_reduce_partials).
// 2. float32 column sums of a row-major matrix of partial sums (launch_column_reduce), at the end of this file.
#pragma once

#include "gpu/kernels/kernel_common.cuh"

constexpr int REDUCE_THREADS = 256;  // block size of every kernel that calls block_tree_sum

// Sums value over the threads of the block (inactive threads pass 0) and returns the total in thread 0.
// scratch: shared double [REDUCE_THREADS]. Preserves the exact binary addition tree while using warp shuffles
// for the inner 32 lanes (4 barriers instead of 10).
__device__ __forceinline__ double block_tree_sum(double value, double *scratch) {
    const int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();
    if (tid < 128) scratch[tid] += scratch[tid + 128];
    __syncthreads();
    if (tid < 64) scratch[tid] += scratch[tid + 64];
    __syncthreads();
    double total = 0.0;
    if (tid < 32) {
        total = scratch[tid] + scratch[tid + 32];
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            total += __shfl_down_sync(0xffffffffu, total, stride);
        }
    }
    __syncthreads();
    return total;
}

// One level of the reduction over the block partials: out[group][k] = sum of in[i][k] over the REDUCE_THREADS
// entries i of the group, by the same fixed tree.
static __global__ void reduce_level_f64_kernel(const double *in, int64_t count, int stat_count, double *out) {
    __shared__ double scratch[REDUCE_THREADS];
    int64_t index = (int64_t) blockIdx.x * REDUCE_THREADS + threadIdx.x;
    for (int stat = 0; stat < stat_count; stat++) {
        double total = block_tree_sum(index < count ? in[index * stat_count + stat] : 0.0, scratch);
        if (threadIdx.x == 0) out[(int64_t) blockIdx.x * stat_count + stat] = total;
    }
}

// out[k] (+)= sum of partial[i * stat_count + k] over i < count, added in index order; stat_count <= 32.
static __global__ void reduce_final_f64_kernel(const double *partial, int64_t count, int stat_count, double *out,
                                               bool accumulate) {
    int stat = threadIdx.x;
    if (stat >= stat_count) return;
    double sum = 0.0;
    for (int64_t index = 0; index < count; index++) sum += partial[index * stat_count + stat];
    out[stat] = accumulate ? out[stat] + sum : sum;
}

// Entries (each stat_count doubles) a partial buffer needs for a reduction over n elements: the block partials
// plus the smaller levels above them.
static inline int64_t reduce_partial_entry_count(int64_t n) {
    int64_t total = 0;
    int64_t count = (n + REDUCE_THREADS - 1) / REDUCE_THREADS;
    while (true) {
        total += count;
        if (count <= REDUCE_THREADS) break;
        count = (count + REDUCE_THREADS - 1) / REDUCE_THREADS;
    }
    return total;
}

// out[k] (+)= sum over the block_count block partials at the start of `partial` (stat_count doubles each). Large
// counts are first reduced level by level into the space behind them (see reduce_partial_entry_count), so that no
// single thread has to walk more than REDUCE_THREADS values.
static inline cudaError_t launch_reduce_partials(cudaStream_t stream, double *partial, int64_t block_count,
                                                 int stat_count, double *out, bool accumulate) {
    double *level = partial;
    int64_t count = block_count;
    while (count > REDUCE_THREADS) {
        double *next = level + count * stat_count;
        int64_t group_count = (count + REDUCE_THREADS - 1) / REDUCE_THREADS;
        reduce_level_f64_kernel<<<(unsigned) group_count, REDUCE_THREADS, 0, stream>>>(level, count, stat_count, next);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return error;
        level = next;
        count = group_count;
    }
    reduce_final_f64_kernel<<<1, 32, 0, stream>>>(level, count, stat_count, out, accumulate);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------------------------------------------
// Column sums of float32 partial rows: out[c] += sum over r of partial[r][c].
//
// The rows are reduced in levels of COLUMN_REDUCE_FAN_IN: one thread per (group of consecutive rows, column) adds
// its rows in row order. The threads of a warp hold neighbouring columns, so each of their loads is one contiguous
// run of memory, and no thread waits for more than COLUMN_REDUCE_FAN_IN loads in a row. (One thread per column
// walking thousands of rows is several times slower: it waits for every load. One warp per column, each lane taking
// every 32nd row, reads scattered memory instead.)

constexpr int COLUMN_REDUCE_FAN_IN = 32;
constexpr int COLUMN_REDUCE_THREADS = 256;

// out[group][c] = sum, in row order, of in[r][c] over the group's rows r. One-dimensional grid of
// group_count * blocks_per_group blocks, blocks_per_group = ceil(column_count / COLUMN_REDUCE_THREADS).
static __global__ void column_reduce_level_kernel(const float *in, int64_t row_count, int column_count,
                                                  int blocks_per_group, float *out) {
    const int64_t group = blockIdx.x / blocks_per_group;
    const int column = (int) (blockIdx.x % blocks_per_group) * COLUMN_REDUCE_THREADS + threadIdx.x;
    if (column >= column_count) return;
    const int64_t row_begin = group * COLUMN_REDUCE_FAN_IN;
    int64_t row_end = row_begin + COLUMN_REDUCE_FAN_IN;
    if (row_end > row_count) row_end = row_count;
    float sum = 0.0f;
    for (int64_t row = row_begin; row < row_end; row++) sum += in[row * column_count + column];
    out[group * column_count + column] = sum;
}

// out[e] += (round_to_bf16 ? bf16(sum) : sum) for e < out_count, where sum adds, in row order, the row_count
// values in[r][(e / out_cols) * partial_cols + e % out_cols]: with partial_cols > out_cols the output drops the
// padding columns at the end of every run of partial_cols columns.
static __global__ void column_reduce_final_kernel(const float *in, int row_count, int column_count, int partial_cols,
                                                  int out_cols, int out_count, float *out, bool round_to_bf16) {
    const int element = blockIdx.x * COLUMN_REDUCE_THREADS + threadIdx.x;
    if (element >= out_count) return;
    const int64_t column = (int64_t) (element / out_cols) * partial_cols + element % out_cols;
    float sum = 0.0f;
    for (int64_t row = 0; row < row_count; row++) sum += in[row * column_count + column];
    out[element] += round_to_bf16 ? bf16_round(sum) : sum;
}

// Rows of scratch that launch_column_reduce needs behind the row_count rows it reduces (the levels above them).
static inline int64_t column_reduce_scratch_rows(int64_t row_count) {
    int64_t total = 0;
    int64_t count = row_count;
    while (count > COLUMN_REDUCE_FAN_IN) {
        count = (count + COLUMN_REDUCE_FAN_IN - 1) / COLUMN_REDUCE_FAN_IN;
        total += count;
    }
    return total;
}

// out[e] += the column sums of partial (f32 [row_count][column_count], row-major), mapped as in
// column_reduce_final_kernel; out_count <= column_count / partial_cols * out_cols. The memory behind the rows,
// column_reduce_scratch_rows(row_count) more rows, is overwritten.
static inline cudaError_t launch_column_reduce(cudaStream_t stream, float *partial, int64_t row_count,
                                               int column_count, int partial_cols, int out_cols, int out_count,
                                               float *out, bool round_to_bf16) {
    float *level = partial;
    int64_t count = row_count;
    const int blocks_per_group = (column_count + COLUMN_REDUCE_THREADS - 1) / COLUMN_REDUCE_THREADS;
    while (count > COLUMN_REDUCE_FAN_IN) {
        float *next = level + count * column_count;
        const int64_t group_count = (count + COLUMN_REDUCE_FAN_IN - 1) / COLUMN_REDUCE_FAN_IN;
        column_reduce_level_kernel<<<(unsigned) (group_count * blocks_per_group), COLUMN_REDUCE_THREADS, 0, stream>>>(
            level, count, column_count, blocks_per_group, next);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return error;
        level = next;
        count = group_count;
    }
    column_reduce_final_kernel<<<(out_count + COLUMN_REDUCE_THREADS - 1) / COLUMN_REDUCE_THREADS,
                                 COLUMN_REDUCE_THREADS, 0, stream>>>(level, (int) count, column_count, partial_cols,
                                                                     out_cols, out_count, out, round_to_bf16);
    return cudaGetLastError();
}

// Batched column reduction: runs up to COLUMN_REDUCE_BATCH_MAX independent reductions in one kernel per level and
// one final kernel, preserving the exact fan-in-32 row-order addition tree of launch_column_reduce.
constexpr int COLUMN_REDUCE_BATCH_MAX = 8;

struct ColumnReduceSpec {
    float *partial;
    int64_t row_count;
    int column_count;
    int partial_cols;
    int out_cols;
    int out_count;
    float *out;
    bool round_to_bf16;
};

struct ColumnReduceLevelTask {
    const float *in;
    float *out;
    int64_t row_count;
    int column_count;
    int blocks_per_group;
    int block_end;
};

struct ColumnReduceLevelBatch {
    ColumnReduceLevelTask tasks[COLUMN_REDUCE_BATCH_MAX];
    int task_count;
};

struct ColumnReduceFinalTask {
    const float *in;
    float *out;
    int row_count;
    int column_count;
    int partial_cols;
    int out_cols;
    int out_count;
    int block_end;
    bool round_to_bf16;
};

struct ColumnReduceFinalBatch {
    ColumnReduceFinalTask tasks[COLUMN_REDUCE_BATCH_MAX];
    int task_count;
};

static __global__ void column_reduce_level_batch_kernel(ColumnReduceLevelBatch batch) {
    const int bid = (int) blockIdx.x;
    int t = 0;
    int prev_end = 0;
    while (t + 1 < batch.task_count && bid >= batch.tasks[t].block_end) {
        prev_end = batch.tasks[t].block_end;
        t++;
    }
    const ColumnReduceLevelTask task = batch.tasks[t];
    const int local_bid = bid - prev_end;
    const int64_t group = local_bid / task.blocks_per_group;
    const int column = (local_bid % task.blocks_per_group) * COLUMN_REDUCE_THREADS + (int) threadIdx.x;
    if (column >= task.column_count) return;
    const int64_t row_begin = group * COLUMN_REDUCE_FAN_IN;
    int64_t row_end = row_begin + COLUMN_REDUCE_FAN_IN;
    if (row_end > task.row_count) row_end = task.row_count;
    float sum = 0.0f;
    if (row_end - row_begin == COLUMN_REDUCE_FAN_IN) {
        const float *base = task.in + row_begin * task.column_count + column;
        #pragma unroll 4
        for (int i = 0; i < COLUMN_REDUCE_FAN_IN; i++) sum += base[(int64_t) i * task.column_count];
    } else {
        for (int64_t row = row_begin; row < row_end; row++) sum += task.in[row * task.column_count + column];
    }
    task.out[group * task.column_count + column] = sum;
}

static __global__ void column_reduce_final_batch_kernel(ColumnReduceFinalBatch batch) {
    const int bid = (int) blockIdx.x;
    int t = 0;
    int prev_end = 0;
    while (t + 1 < batch.task_count && bid >= batch.tasks[t].block_end) {
        prev_end = batch.tasks[t].block_end;
        t++;
    }
    const ColumnReduceFinalTask task = batch.tasks[t];
    const int element = (bid - prev_end) * COLUMN_REDUCE_THREADS + (int) threadIdx.x;
    if (element >= task.out_count) return;
    const int64_t column = (int64_t) (element / task.out_cols) * task.partial_cols + element % task.out_cols;
    float sum = 0.0f;
    for (int64_t row = 0; row < task.row_count; row++) sum += task.in[row * task.column_count + column];
    task.out[element] += task.round_to_bf16 ? bf16_round(sum) : sum;
}

static inline cudaError_t launch_column_reduce_batch(cudaStream_t stream, const ColumnReduceSpec *specs,
                                                     int spec_count) {
    if (spec_count <= 0) return cudaSuccess;
    if (spec_count > COLUMN_REDUCE_BATCH_MAX) return cudaErrorInvalidValue;
    float *levels[COLUMN_REDUCE_BATCH_MAX];
    int64_t counts[COLUMN_REDUCE_BATCH_MAX];
    int blocks_per_group[COLUMN_REDUCE_BATCH_MAX];
    for (int i = 0; i < spec_count; i++) {
        levels[i] = specs[i].partial;
        counts[i] = specs[i].row_count;
        blocks_per_group[i] = (specs[i].column_count + COLUMN_REDUCE_THREADS - 1) / COLUMN_REDUCE_THREADS;
    }
    while (true) {
        ColumnReduceLevelBatch batch{};
        int total_blocks = 0;
        for (int i = 0; i < spec_count; i++) {
            if (counts[i] <= COLUMN_REDUCE_FAN_IN) continue;
            const int64_t group_count = (counts[i] + COLUMN_REDUCE_FAN_IN - 1) / COLUMN_REDUCE_FAN_IN;
            float *next = levels[i] + counts[i] * specs[i].column_count;
            total_blocks += (int) (group_count * blocks_per_group[i]);
            batch.tasks[batch.task_count++] = ColumnReduceLevelTask{
                levels[i], next, counts[i], specs[i].column_count, blocks_per_group[i], total_blocks,
            };
            levels[i] = next;
            counts[i] = group_count;
        }
        if (batch.task_count == 0) break;
        column_reduce_level_batch_kernel<<<(unsigned) total_blocks, COLUMN_REDUCE_THREADS, 0, stream>>>(batch);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) return error;
    }
    ColumnReduceFinalBatch final_batch{};
    int total_final_blocks = 0;
    for (int i = 0; i < spec_count; i++) {
        const int blocks = (specs[i].out_count + COLUMN_REDUCE_THREADS - 1) / COLUMN_REDUCE_THREADS;
        total_final_blocks += blocks;
        final_batch.tasks[final_batch.task_count++] = ColumnReduceFinalTask{
            levels[i], specs[i].out, (int) counts[i], specs[i].column_count, specs[i].partial_cols,
            specs[i].out_cols, specs[i].out_count, total_final_blocks, specs[i].round_to_bf16,
        };
    }
    column_reduce_final_batch_kernel<<<(unsigned) total_final_blocks, COLUMN_REDUCE_THREADS, 0, stream>>>(final_batch);
    return cudaGetLastError();
}
