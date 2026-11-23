#include "gpu/reference/fp8_reference.hpp"

#include "gpu/gpu_api.h"

#include <algorithm>
#include <cmath>

namespace spc::reference {

namespace {

struct Fp8Format {
    int mantissa_bits;        // behind the leading one
    int smallest_exponent;    // of a normal value; the subnormals share its step
    double largest;           // the largest finite value
};

Fp8Format fp8_format(int format) {
    return format == SPC_FP8_E4M3 ? Fp8Format{3, -6, 448.0} : Fp8Format{2, -14, 57344.0};
}

}  // namespace

float fp8_round(float value, int format, int shift) {
    if (std::isnan(value)) return value;
    const Fp8Format fp8 = fp8_format(format);
    double magnitude = std::ldexp(std::fabs((double) value), -shift);
    if (magnitude >= fp8.largest) {
        magnitude = fp8.largest;
    } else if (magnitude > 0.0) {
        int exponent = 0;
        std::frexp(magnitude, &exponent);  // magnitude = fraction * 2^exponent with fraction in [0.5, 1)
        const int step_exponent = std::max(exponent - 1, fp8.smallest_exponent) - fp8.mantissa_bits;
        // a division by a power of two is exact, and nearbyint rounds ties to even in the default rounding mode
        magnitude = std::ldexp(std::nearbyint(std::ldexp(magnitude, -step_exponent)), step_exponent);
    }
    return (float) std::copysign(std::ldexp(magnitude, shift), (double) value);
}

int fp8_shift_of_amax(float amax, int format) {
    const double largest = fp8_format(format).largest;
    int shift = -100;
    while (shift < 118 && (double) amax > std::ldexp(largest, shift)) ++shift;
    return shift;
}

void fp8_round_tensor(std::vector<float> &values, int format) {
    float amax = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) return;
        amax = std::max(amax, std::fabs(value));
    }
    if (amax == 0.0f) return;
    const int shift = fp8_shift_of_amax(amax, format);
    for (float &value : values) value = fp8_round(value, format, shift);
}

bool fp8_representable(float value, int format, int shift) {
    return std::isfinite(value) && fp8_round(value, format, shift) == value;
}

}  // namespace spc::reference
