// Initial parameters: orthogonality and gains as in the reference's layer_init, biases and LayerNorm values.
#include "policy/policy_init.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>

namespace {

using namespace spc;

// Largest deviation of M M^T (rows <= columns) or M^T M (rows > columns) from gain^2 * identity.
double orthogonality_error(const std::vector<float> &matrix, int rows, int columns, double gain) {
    bool wide = rows <= columns;
    int count = wide ? rows : columns, length = wide ? columns : rows;
    double worst = 0.0;
    for (int first = 0; first < count; ++first) {
        for (int second = first; second < count; ++second) {
            double dot = 0.0;
            for (int index = 0; index < length; ++index) {
                double a = wide ? matrix[(size_t) first * columns + index] : matrix[(size_t) index * columns + first];
                double b = wide ? matrix[(size_t) second * columns + index] : matrix[(size_t) index * columns + second];
                dot += a * b;
            }
            worst = std::max(worst, std::abs(dot - (first == second ? gain * gain : 0.0)));
        }
    }
    return worst;
}

}  // namespace

TEST_CASE(orthogonal_matrices_are_orthonormal_times_gain) {
    for (auto [rows, columns] : {std::pair{128, 11}, std::pair{12, 256}, std::pair{64, 64}, std::pair{1, 256}, std::pair{256, 300}}) {
        std::vector<float> matrix = orthogonal_matrix(rows, columns, 1.4142135623730951, 7, 3);
        CHECK(orthogonality_error(matrix, rows, columns, 1.4142135623730951) < 1e-5);
    }
    // the seed and the draw stream select the matrix
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) == orthogonal_matrix(8, 8, 1.0, 7, 3));
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) != orthogonal_matrix(8, 8, 1.0, 8, 3));
    CHECK(orthogonal_matrix(8, 8, 1.0, 7, 3) != orthogonal_matrix(8, 8, 1.0, 7, 4));
}

TEST_CASE(orthogonal_entries_look_gaussian) {
    // an orthogonal matrix from a Gaussian has entries with mean 0 and variance 1 / max(rows, columns)
    const int rows = 256, columns = 300;
    std::vector<float> matrix = orthogonal_matrix(rows, columns, 1.0, 1234, 0);
    double sum = 0.0, sum_squares = 0.0;
    for (float value : matrix) {
        sum += value;
        sum_squares += (double) value * value;
    }
    double count = (double) matrix.size();
    CHECK_NEAR(sum / count, 0.0, 5.0 / std::sqrt(count * columns));
    CHECK_NEAR(sum_squares / count, 1.0 / columns, 0.02 / columns);
}

TEST_CASE(policy_init_follows_the_reference_layer_init) {
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 64;
    sizes.actor_head_width = sizes.critic_head_width = 64;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes);
    ParamLayout layout = param_layout(shape);
    std::vector<float> params = policy_init_params(layout, 42);
    REQUIRE((int64_t) params.size() == layout.total_count);
    int weight_count = 0;
    for (const ParamTensor &tensor : layout.tensors) {
        const float *values = &params[tensor.offset];
        std::vector<float> copy(values, values + tensor.element_count);
        if (tensor.shape.size() == 2) {
            double gain = tensor.name == "actor_head.2.weight" ? 0.01 : tensor.name == "critic_head.2.weight" ? 1.0 : std::sqrt(2.0);
            double error = orthogonality_error(copy, (int) tensor.shape[0], (int) tensor.shape[1], gain);
            if (error >= 1e-5) test::note(std::format("{}: orthogonality error {:.2e}", tensor.name, error));
            CHECK(error < 1e-5);
            ++weight_count;
        } else if (tensor.name.ends_with(".1.weight")) {
            CHECK(std::all_of(copy.begin(), copy.end(), [](float value) { return value == 1.0f; }));
        } else {
            CHECK(std::all_of(copy.begin(), copy.end(), [](float value) { return value == 0.0f; }));
        }
    }
    CHECK_EQ(weight_count, 2 * (6 * 2 + 3) + 4);
    // the actor and the critic get different weights, and another seed gives another policy
    const NetworkParamOffsets &actor = layout.networks[0], &critic = layout.networks[1];
    CHECK(!std::equal(params.begin() + actor.trunk_weight[1], params.begin() + actor.trunk_weight[1] + 4096,
                      params.begin() + critic.trunk_weight[1]));
    CHECK(policy_init_params(layout, 42) == params);
    CHECK(policy_init_params(layout, 43) != params);
}
