// Python's and numpy's arithmetic where the co-sim's reference code relies on it, so the port computes the same bits.
// Compiled with -ffp-contract=off like all host code: no product is fused into a sum the reference does not fuse.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

namespace spc::py {

// CPython's math.radians and math.degrees: one product with the constant pi / 180 (or 180 / pi), as doubles.
inline double radians(double degrees) {
    constexpr double kDegToRad = std::numbers::pi / 180.0;
    return degrees * kDegToRad;
}
inline double degrees(double radians) {
    constexpr double kRadToDeg = 180.0 / std::numbers::pi;
    return radians * kRadToDeg;
}

// np.clip on a scalar: NaN stays NaN.
inline double clip(double value, double low, double high) {
    return value < low ? low : (value > high ? high : value);
}

// np.interp(x, xp, fp) for increasing xp, with numpy's rules: below xp[0] fp[0], above xp[-1] fp[-1], exactly on a
// knot its value, else slope * (x - xp[j]) + fp[j] with slope = (fp[j+1] - fp[j]) / (xp[j+1] - xp[j]).
inline double interp(double x, std::span<const double> xp, std::span<const double> fp) {
    if (std::isnan(x)) return x;
    const size_t n = xp.size();
    if (x < xp[0]) return fp[0];
    if (x > xp[n - 1]) return fp[n - 1];
    size_t j = static_cast<size_t>(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin()) - 1;  // xp[j] <= x
    if (j == n - 1 || xp[j] == x) return fp[j];
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double result = slope * (x - xp[j]) + fp[j];
    if (std::isnan(result)) {
        result = slope * (x - xp[j + 1]) + fp[j + 1];
        if (std::isnan(result) && fp[j] == fp[j + 1]) result = fp[j];
    }
    return result;
}

// np.median of float64 values: the middle value, or the mean (a + b) / 2 of the two middle values; NaN when empty.
inline double median(std::vector<double> values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    const size_t half = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(half), values.end());
    const double upper = values[half];
    if (values.size() % 2 == 1) return upper;
    const double lower = *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(half));
    return (lower + upper) / 2.0;
}

// Python's float % for a positive divisor: the result has the divisor's sign.
inline double mod(double value, double divisor) {
    double result = std::fmod(value, divisor);
    if (result != 0.0) {
        if ((divisor < 0.0) != (result < 0.0)) result += divisor;
    } else {
        result = std::copysign(0.0, divisor);
    }
    return result;
}

}  // namespace spc::py
