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

// CPython's math.hypot(x, y) (Modules/mathmodule.c vector_norm, 3.10 and later): not libm's hypot, which differs from
// it in the last bit for about 0.5 % of inputs. The largest magnitude scales both values into [0.5, 1) by a power of
// two, the squares and their sum are kept exactly as double-double values (fma for the products' low parts), and one
// Newton step corrects the square root. Checked against Python 3.12 on 300,006 pairs (tests/cosim/test_alpasim_bridge).
namespace detail {
struct DoubleLength {
    double hi, lo;
};
inline DoubleLength dl_fast_sum(double a, double b) {  // |a| >= |b|
    const double x = a + b;
    const double z = x - a;
    return {x, b - z};
}
inline DoubleLength dl_mul(double x, double y) {
    const double z = x * y;
    return {z, std::fma(x, y, -z)};
}
inline double vector_norm2(double a, double b, double max) {
    if (std::isinf(max)) return max;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    if (max == 0.0) return max;
    int max_e = 0;
    std::frexp(max, &max_e);
    if (max_e < -1023) {  // subnormal: ldexp(1, -max_e) would overflow
        constexpr double kMin = std::numeric_limits<double>::min();
        return kMin * vector_norm2(a / kMin, b / kMin, max / kMin);
    }
    const double scale = std::ldexp(1.0, -max_e);
    double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
    for (const double value : {a, b}) {
        const double x = value * scale;  // lossless
        const DoubleLength pr = dl_mul(x, x);
        const DoubleLength sm = dl_fast_sum(csum, pr.hi);
        csum = sm.hi;
        frac1 += pr.lo;
        frac2 += sm.lo;
    }
    double h = std::sqrt(csum - 1.0 + (frac1 + frac2));
    const DoubleLength pr = dl_mul(-h, h);
    const DoubleLength sm = dl_fast_sum(csum, pr.hi);
    csum = sm.hi;
    frac1 += pr.lo;
    frac2 += sm.lo;
    const double x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);  // the differential correction
    return h / scale;
}
}  // namespace detail
inline double hypot(double x, double y) {
    const double a = std::fabs(x), b = std::fabs(y);
    return detail::vector_norm2(a, b, std::isnan(a) || a < b ? b : a);
}
// math.dist(p, q) for two points in the plane: vector_norm of |p - q| per coordinate (math.hypot of the differences).
inline double dist(double px, double py, double qx, double qy) { return hypot(px - qx, py - qy); }
// np.arange(start, stop, step) of doubles: ceil((stop - start) / step) values, start, start + step, then the fill loop
// start + i * delta with delta = (start + step) - start (numpy's DOUBLE_fill), not start + i * step.
inline std::vector<double> arange(double start, double stop, double step) {
    const double count = std::ceil((stop - start) / step);
    if (!(count > 0.0)) return {};
    std::vector<double> values(static_cast<size_t>(count));
    values[0] = start;
    if (values.size() > 1) values[1] = start + step;
    const double delta = values.size() > 1 ? values[1] - start : 0.0;
    for (size_t i = 2; i < values.size(); ++i) values[i] = start + static_cast<double>(i) * delta;
    return values;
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
// np.unwrap(p) of float64 angles (period 2 pi, discont pi; numpy 2.2): a jump of pi or more between neighbours is
// taken out as a multiple of 2 pi, the corrections accumulated in order (np.cumsum). np.mod is Python's float %.
inline std::vector<double> unwrap(std::span<const double> p) {
    constexpr double kPi = std::numbers::pi, kPeriod = 2.0 * std::numbers::pi;
    std::vector<double> up(p.begin(), p.end());
    double correction = 0.0;
    for (size_t i = 1; i < p.size(); ++i) {
        const double dd = p[i] - p[i - 1];
        double ddmod = mod(dd + kPi, kPeriod) - kPi;
        if (ddmod == -kPi && dd > 0.0) ddmod = kPi;
        const double ph_correct = std::fabs(dd) < kPi ? 0.0 : ddmod - dd;
        correction = i == 1 ? ph_correct : correction + ph_correct;
        up[i] = p[i] + correction;
    }
    return up;
}

}  // namespace spc::py
