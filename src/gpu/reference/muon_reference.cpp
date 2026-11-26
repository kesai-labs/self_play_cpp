#include "gpu/reference/muon_reference.hpp"

#include "base/check.hpp"
#include "base/float_formats.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace spc::reference {

namespace {

// Runs body(begin, end) on contiguous pieces of [0, count) on every hardware thread.
template <class Body>
void parallel_ranges(int64_t count, const Body &body) {
    const int64_t thread_count = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, std::max<int64_t>(count, 1));
    std::vector<std::jthread> threads;
    for (int64_t thread = 0; thread < thread_count; ++thread) {
        const int64_t begin = count * thread / thread_count, end = count * (thread + 1) / thread_count;
        threads.emplace_back([&body, begin, end] { body(begin, end); });
    }
}

// c[m][n] = bf16(alpha * sum_k a(m, k) b(k, n) + beta * c_in[m][n]) for row-major float matrices holding bf16 values;
// a(m, k) = a[m][k], or a[k][m] when transpose_a (likewise b). c_in may be empty when beta is 0.
std::vector<float> product(const std::vector<float> &a, bool transpose_a, const std::vector<float> &b, bool transpose_b,
                           int m, int n, int k, double alpha, double beta, const std::vector<float> &c_in) {
    std::vector<float> c((size_t) m * n);
    parallel_ranges(m, [&](int64_t row_begin, int64_t row_end) {
        std::vector<double> row(n);
        for (int64_t i = row_begin; i < row_end; ++i) {
            std::fill(row.begin(), row.end(), 0.0);
            for (int64_t inner = 0; inner < k; ++inner) {
                const double left = transpose_a ? a[(size_t) inner * m + i] : a[(size_t) i * k + inner];
                if (left == 0.0) continue;
                for (int64_t j = 0; j < n; ++j) {
                    row[j] += left * (transpose_b ? b[(size_t) j * k + inner] : b[(size_t) inner * n + j]);
                }
            }
            for (int64_t j = 0; j < n; ++j) {
                const double extra = beta == 0.0 ? 0.0 : beta * c_in[(size_t) i * n + j];
                c[(size_t) i * n + j] = round_to_bf16((float) (alpha * row[j] + extra));
            }
        }
    });
    return c;
}

}  // namespace

float torch_lerp(float start, float end, float weight) {
    return std::abs(weight) < 0.5f ? std::fma(weight, end - start, start) : std::fma(-(end - start), 1.0f - weight, end);
}

std::vector<uint16_t> muon_momentum(const std::vector<float> &grads, std::vector<float> &momentum_buffer, float clip,
                                    double momentum) {
    SPC_CHECK(grads.size() == momentum_buffer.size());
    const float first_weight = (float) (1.0 - momentum), weight = (float) momentum;
    std::vector<uint16_t> update(grads.size());
    for (size_t i = 0; i < grads.size(); ++i) {
        const float grad = grads[i] * clip;
        momentum_buffer[i] = torch_lerp(momentum_buffer[i], grad, first_weight);
        update[i] = f32_to_bf16_bits(torch_lerp(grad, momentum_buffer[i], weight));
    }
    return update;
}

void muon_normalize(std::vector<uint16_t> &x, float eps) {
    double sum_squares = 0.0;
    for (uint16_t bits : x) sum_squares += (double) bf16_bits_to_f32(bits) * bf16_bits_to_f32(bits);
    const float norm = round_to_bf16((float) std::sqrt(sum_squares));
    const float divisor = std::isnan(norm) ? norm : std::max(norm, round_to_bf16(eps));
    for (uint16_t &bits : x) bits = f32_to_bf16_bits(bf16_bits_to_f32(bits) / divisor);
}

std::vector<uint16_t> muon_newton_schulz(const std::vector<uint16_t> &x_bits, int rows, int cols,
                                         std::span<const gpu::NewtonSchulzStep> schedule) {
    SPC_CHECK(rows >= 1 && cols >= 1 && x_bits.size() == (size_t) rows * cols);
    // torch's orientation: the wide matrix [r][l] (the transpose of a tall one)
    const bool tall = rows > cols;
    const int r = tall ? cols : rows, l = tall ? rows : cols;
    std::vector<float> x((size_t) r * l);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const float value = bf16_bits_to_f32(x_bits[(size_t) row * cols + col]);
            x[tall ? (size_t) col * l + row : (size_t) row * l + col] = value;
        }
    }
    for (const gpu::NewtonSchulzStep &step : schedule) {
        // the scalars as float32, as the GPU products receive them
        const double a = (float) step.a, b = (float) step.b, c = (float) step.c;
        const std::vector<float> gram = product(x, false, x, true, r, r, l, 1.0, 0.0, {});
        const std::vector<float> polynomial = product(gram, false, gram, false, r, r, r, c, b, gram);
        x = product(polynomial, false, x, false, r, l, r, 1.0, a, x);
    }
    std::vector<uint16_t> result(x_bits.size());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const float value = x[tall ? (size_t) col * l + row : (size_t) row * l + col];
            result[(size_t) row * cols + col] = f32_to_bf16_bits(value);
        }
    }
    return result;
}

void muon_apply(std::vector<float> &params, const std::vector<uint16_t> &orthogonalized, float decay_factor,
                float step_size) {
    SPC_CHECK(params.size() == orthogonalized.size());
    for (size_t i = 0; i < params.size(); ++i) {
        params[i] = std::fma(-step_size, bf16_bits_to_f32(orthogonalized[i]), params[i] * decay_factor);
    }
}

std::vector<uint16_t> muon_step(std::vector<float> &params, const std::vector<float> &grads,
                                std::vector<float> &momentum_buffer, float clip, const gpu::MuonStep &step) {
    SPC_CHECK(params.size() == (size_t) step.rows * step.cols && grads.size() == params.size());
    std::vector<uint16_t> x = muon_momentum(grads, momentum_buffer, clip, step.momentum);
    muon_normalize(x, gpu::MUON_NORM_EPS);
    std::vector<uint16_t> orthogonalized = muon_newton_schulz(x, step.rows, step.cols, step.schedule);
    const double adjusted_ratio = step.update_rms * std::sqrt((double) std::max(step.rows, step.cols));
    muon_apply(params, orthogonalized, (float) (1.0 - step.learning_rate * step.weight_decay),
               (float) (step.learning_rate * adjusted_ratio));
    return orthogonalized;
}

}  // namespace spc::reference
