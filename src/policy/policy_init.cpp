#include "policy/policy_init.hpp"

#include "base/philox.h"

#include <cmath>
#include <numbers>

namespace spc {

namespace {

// Standard normal via Box-Muller; element and draw_stream select the counter.
double standard_normal(uint64_t seed, uint32_t draw_stream, uint64_t element) {
    PhiloxOutput random = philox4x32((uint32_t) seed, (uint32_t) (seed >> 32), (uint32_t) element,
                                     (uint32_t) (element >> 32), draw_stream, PHILOX_STREAM_PARAMETER_INIT);
    double uniform_radius = philox_uniform_double(random.v[0], random.v[1]);
    double uniform_angle = philox_uniform_double(random.v[2], random.v[3]);
    // 1 - u is in (0, 1], so the logarithm is finite
    return std::sqrt(-2.0 * std::log(1.0 - uniform_radius)) * std::cos(2.0 * std::numbers::pi * uniform_angle);
}

}  // namespace

std::vector<float> orthogonal_matrix(int rows, int columns, double gain, uint64_t seed, uint32_t draw_stream) {
    SPC_CHECK(rows >= 1 && columns >= 1);
    // torch.nn.init.orthogonal_: QR of a Gaussian matrix with at least as many rows as columns, Q's columns
    // multiplied by the signs of R's diagonal, transposed back if the tensor is wide. Gram-Schmidt yields exactly
    // that Q (its R has a positive diagonal). Each vector is orthogonalised twice, which keeps the result
    // orthonormal to rounding even for the 1152 x 1024 trunk matrices.
    const bool wide = rows < columns;
    const int tall_rows = wide ? columns : rows;      // length of each basis vector
    const int vector_count = wide ? rows : columns;   // number of basis vectors
    std::vector<double> basis((size_t) vector_count * tall_rows);  // basis[v][i]: vector v, stored contiguously
    for (int vector = 0; vector < vector_count; ++vector) {
        double *current = &basis[(size_t) vector * tall_rows];
        for (int index = 0; index < tall_rows; ++index) {
            // element numbering of the Gaussian matrix [tall_rows][vector_count], row-major
            current[index] = standard_normal(seed, draw_stream, (uint64_t) index * vector_count + vector);
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < vector; ++previous) {
                const double *other = &basis[(size_t) previous * tall_rows];
                double projection = 0.0;
                for (int index = 0; index < tall_rows; ++index) projection += current[index] * other[index];
                for (int index = 0; index < tall_rows; ++index) current[index] -= projection * other[index];
            }
        }
        double norm_squared = 0.0;
        for (int index = 0; index < tall_rows; ++index) norm_squared += current[index] * current[index];
        SPC_CHECK(norm_squared > 0.0, "degenerate Gaussian matrix in orthogonal initialisation");
        double inverse_norm = 1.0 / std::sqrt(norm_squared);
        for (int index = 0; index < tall_rows; ++index) current[index] *= inverse_norm;
    }
    // tall case: Q is [rows][columns] with the basis vectors as columns; wide case: the vectors are the rows
    std::vector<float> matrix((size_t) rows * columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            double value = wide ? basis[(size_t) row * tall_rows + column] : basis[(size_t) column * tall_rows + row];
            matrix[(size_t) row * columns + column] = (float) (gain * value);
        }
    }
    return matrix;
}

std::vector<float> policy_init_params(const ParamLayout &layout, uint64_t seed) {
    std::vector<float> params(layout.total_count, 0.0f);
    // The random stream of a matrix is keyed by the tensor's position in the reference design's layout, so that a
    // seed gives every design the same matrices: an RMSNorm has no bias tensor, and the position skips the place
    // where a LayerNorm's bias would be; a shared network has no critic backbone, and the critic head's positions
    // skip the places where its tensors would be.
    uint32_t stream = 0;
    uint32_t backbone_positions = 0;  // positions of one backbone in the reference design's layout
    bool at_critic_head = false;
    for (size_t tensor_idx = 0; tensor_idx < layout.tensors.size(); ++tensor_idx, ++stream) {
        const ParamTensor &tensor = layout.tensors[tensor_idx];
        float *values = &params[tensor.offset];
        if (layout.design.shared_network && !at_critic_head && tensor.name.starts_with("critic_head.")) {
            stream += backbone_positions;
            at_critic_head = true;
        }
        if (tensor.name == "critic_head.value_inputs.weight") {
            // ours (policy.hpp, "Value-head-only inputs"): 0, so the network starts as one without these inputs and
            // the padding columns stay 0; it is the last tensor, so no other tensor's stream moves
        } else if (tensor.shape.size() == 2) {
            double gain = std::numbers::sqrt2;
            if (tensor.name == "actor_head.2.weight") gain = 0.01;
            if (tensor.name == "critic_head.2.weight") gain = 1.0;
            std::vector<float> matrix =
                orthogonal_matrix((int) tensor.shape[0], (int) tensor.shape[1], gain, seed, stream);
            std::copy(matrix.begin(), matrix.end(), values);
        } else if (tensor.name.ends_with(".1.weight")) {
            // the second module of an encoder is its norm (Linear, LayerNorm or RMSNorm, ReLU, Linear)
            std::fill_n(values, tensor.element_count, 1.0f);
            if (layout.design.encoder_norm == EncoderNorm::rms_norm) ++stream;
        }
        // biases and LayerNorm biases stay 0
        if (tensor.name.starts_with("actor_backbone.")) backbone_positions = stream + 1;
    }
    return params;
}

}  // namespace spc
