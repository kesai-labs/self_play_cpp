#include "gpu/reference/eval_actions_reference.hpp"

#include "base/float_formats.hpp"

#include <cmath>
#include <limits>

namespace spc::reference {

void eval_select_actions(const float *logits, int rows, int selection, const SpcEvalActionTable &table,
                         float *actions) {
    constexpr int classes = SPC_EVAL_ACTION_CLASSES;
    for (int row = 0; row < rows; ++row) {
        const float *row_logits = logits + (size_t) row * classes;
        float values[16];
        for (int k = 0; k < 16; ++k) values[k] = k < classes ? row_logits[k] : -std::numeric_limits<float>::infinity();
        float max_value = values[0];
        for (int k = 1; k < 16; ++k) max_value = max_value < values[k] ? values[k] : max_value;
        for (float &value : values) value = std::exp(value - max_value);
        float sum8[8], sum4[4];
        for (int k = 0; k < 8; ++k) sum8[k] = values[k] + values[k + 8];
        for (int k = 0; k < 4; ++k) sum4[k] = sum8[k] + sum8[k + 4];
        const float sum = (sum4[0] + sum4[2]) + (sum4[1] + sum4[3]);
        float probabilities[classes];
        for (int k = 0; k < classes; ++k) probabilities[k] = values[k] / sum;
        float *out = actions + (size_t) row * 2;
        if (selection == SPC_EVAL_ACTION_MODE) {
            int best = 0;
            for (int k = 1; k < classes; ++k) best = probabilities[k] > probabilities[best] ? k : best;
            out[0] = table.normalized[best][0];
            out[1] = table.normalized[best][1];
            continue;
        }
        double mean[2] = {0.0, 0.0};
        for (int k = 0; k < classes; ++k) {
            const double probability = round_to_bf16(probabilities[k]);
            for (int column = 0; column < 2; ++column) mean[column] += probability * round_to_bf16(table.physical[k][column]);
        }
        const float mean_long = round_to_bf16((float) mean[0]);
        const float mean_lat = round_to_bf16((float) mean[1]);
        const float inverse_long = 1.0f / (mean_long < 0.0f ? table.long_negative_scale : table.long_positive_scale);
        float long_norm = round_to_bf16(mean_long * inverse_long);
        float lat_norm = round_to_bf16(mean_lat * (1.0f / table.lateral_scale));
        out[0] = long_norm < -1.0f ? -1.0f : (long_norm > 1.0f ? 1.0f : long_norm);
        out[1] = lat_norm < -1.0f ? -1.0f : (lat_norm > 1.0f ? 1.0f : lat_norm);
    }
}

}  // namespace spc::reference
