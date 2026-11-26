// Minimal unit-test harness for this repo (no third-party framework; must stay warning-free under GCC 16, C++26).
//
// Writing a test file:
//     #include "tests/harness/test_harness.hpp"
//     TEST_CASE(adds_two_numbers) {
//         CHECK_EQ(add(1, 2), 3);
//         CHECK_NEAR(half(1.0), 0.5, 1e-12);
//         REQUIRE(pointer != nullptr);        // stops this test case when it fails
//     }
// Register the file with spc_add_test() in the CMakeLists.txt next to it. The harness supplies main():
//     <test binary>                 runs every test case, exit code 1 if any check failed
//     <test binary> --list          prints the test case names
//     <test binary> --filter=text   runs only the test cases whose name contains text
//
// Every failed check prints file, line, the checked expressions and both values. A test case keeps running after a
// failed CHECK so that one run shows all mismatches; use REQUIRE where continuing would crash or mislead.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace test {

struct TestCase {
    const char *name;
    void (*run)();
};

// Thrown by REQUIRE to leave the current test case.
struct AbortTestCase {};

std::vector<TestCase> &registry();
// Records one executed check; on failure prints "file:line: message" and counts the failure.
void record_check(bool passed, std::source_location where, const std::string &message);
// Prints a note that belongs to the current test case (shown with the test output).
void note(const std::string &message);

// ---- Golden files (tests/golden/, inventory in tests/golden/README.md) ----
// A test compares what this repository's code computes with its golden files. With SPC_UPDATE_GOLDENS=1 in the
// environment (tools/regenerate_goldens.sh) a test that has an update mode (CTest label golden) first writes those
// files from what the code computes, in their own format and keeping the inputs they hold (configurations, recorded
// messages, weights), and then reads and compares them as usual. Any other value or no variable: compare only.
bool updating_goldens();
// Writes one golden file whole (a temporary file next to it, renamed over it) and notes the path; a failure to write
// fails the current test case. Only for the update mode.
void write_golden_file(const std::string &path, std::string_view bytes);

struct Registrar {
    Registrar(const char *name, void (*run)()) { registry().push_back({name, run}); }
};

template <class Value>
std::string describe(const Value &value) {
    if constexpr (std::formattable<Value, char>) {
        return std::format("{}", value);
    } else {
        return "<unprintable>";
    }
}

inline bool check_true(bool condition, const char *expression, std::source_location where) {
    record_check(condition, where, std::format("CHECK({}) is false", expression));
    return condition;
}

template <class Actual, class Expected>
bool check_equal(const Actual &actual, const Expected &expected, const char *actual_text, const char *expected_text,
                 std::source_location where) {
    bool passed = actual == expected;
    if (passed) {
        record_check(true, where, {});
    } else {
        record_check(false, where, std::format("CHECK_EQ({}, {}): actual {} != expected {}", actual_text,
                                               expected_text, describe(actual), describe(expected)));
    }
    return passed;
}

// Passes when |actual - expected| <= abs_tolerance. NaN never passes.
inline bool check_near(double actual, double expected, double abs_tolerance, const char *actual_text,
                       const char *expected_text, std::source_location where) {
    bool passed = std::abs(actual - expected) <= abs_tolerance;
    record_check(passed, where, passed ? std::string{}
                                       : std::format("CHECK_NEAR({}, {}): actual {:.9g}, expected {:.9g}, "
                                                     "difference {:.3g} > tolerance {:.3g}",
                                                     actual_text, expected_text, actual, expected, actual - expected,
                                                     abs_tolerance));
    return passed;
}

// Element-wise tolerance: an element passes when |actual - expected| <= abs + rel * |expected|.
struct Tolerance {
    double abs = 0.0;
    double rel = 0.0;
};

// Shared reporting for the array comparators: counts mismatches and prints the worst and the first few.
struct ArrayMismatchReport {
    size_t mismatch_count = 0;
    size_t worst_index = 0;
    double worst_excess = -1.0;  // how far beyond tolerance (or the raw distance for exact compares)
    std::string first_lines;     // up to 5 mismatches, one per line
    size_t listed_count = 0;

    void add(size_t index, double excess, const std::string &actual_text, const std::string &expected_text) {
        ++mismatch_count;
        if (excess > worst_excess) {
            worst_excess = excess;
            worst_index = index;
        }
        if (listed_count < 5) {
            first_lines += std::format("\n      [{}] actual {} expected {}", index, actual_text, expected_text);
            ++listed_count;
        }
    }
};

inline bool finish_array_check(const ArrayMismatchReport &report, size_t element_count, const char *what,
                               const char *actual_text, const char *expected_text, std::source_location where) {
    bool passed = report.mismatch_count == 0;
    record_check(passed, where, passed ? std::string{}
                                       : std::format("{}({}, {}): {} of {} elements differ, worst at index {}{}", what,
                                                     actual_text, expected_text, report.mismatch_count, element_count,
                                                     report.worst_index, report.first_lines));
    return passed;
}

template <class Element>
bool check_array_equal(std::span<const Element> actual, std::span<const Element> expected, const char *actual_text,
                       const char *expected_text, std::source_location where) {
    if (actual.size() != expected.size()) {
        record_check(false, where, std::format("CHECK_ARRAY_EQ({}, {}): sizes differ, {} != {}", actual_text,
                                               expected_text, actual.size(), expected.size()));
        return false;
    }
    ArrayMismatchReport report;
    for (size_t index = 0; index < actual.size(); ++index) {
        // memcmp: exact comparison that also treats equal NaN bit patterns as equal and -0.0 != +0.0
        if (std::memcmp(&actual[index], &expected[index], sizeof(Element)) == 0) continue;
        report.add(index, 1.0, describe(actual[index]), describe(expected[index]));
    }
    return finish_array_check(report, actual.size(), "CHECK_ARRAY_EQ", actual_text, expected_text, where);
}

template <class Element>
bool check_array_near(std::span<const Element> actual, std::span<const Element> expected, Tolerance tolerance,
                      const char *actual_text, const char *expected_text, std::source_location where) {
    if (actual.size() != expected.size()) {
        record_check(false, where, std::format("CHECK_ARRAY_NEAR({}, {}): sizes differ, {} != {}", actual_text,
                                               expected_text, actual.size(), expected.size()));
        return false;
    }
    ArrayMismatchReport report;
    for (size_t index = 0; index < actual.size(); ++index) {
        double actual_value = (double) actual[index];
        double expected_value = (double) expected[index];
        double allowed = tolerance.abs + tolerance.rel * std::abs(expected_value);
        double distance = std::abs(actual_value - expected_value);
        if (distance <= allowed) continue;  // false for NaN, so NaN is always reported
        double excess = std::isnan(distance) ? INFINITY : distance - allowed;
        report.add(index, excess, std::format("{:.9g}", actual_value), std::format("{:.9g}", expected_value));
    }
    return finish_array_check(report, actual.size(), "CHECK_ARRAY_NEAR", actual_text, expected_text, where);
}

// Position of a bfloat16 bit pattern on a line where neighbouring representable values differ by exactly 1.
// (bfloat16 is the upper 16 bits of an IEEE float32: sign, 8 exponent bits, 7 mantissa bits.)
inline int bf16_ordinal(uint16_t bits) {
    int magnitude = bits & 0x7FFF;
    return (bits & 0x8000) ? -magnitude : magnitude;
}

// Passes when every pair of bfloat16 values is at most max_ulp_distance representable values apart.
// NaN patterns must match exactly.
inline bool check_array_bf16_ulp(std::span<const uint16_t> actual_bits, std::span<const uint16_t> expected_bits,
                                 int max_ulp_distance, const char *actual_text, const char *expected_text,
                                 std::source_location where) {
    if (actual_bits.size() != expected_bits.size()) {
        record_check(false, where, std::format("CHECK_ARRAY_BF16_ULP({}, {}): sizes differ, {} != {}", actual_text,
                                               expected_text, actual_bits.size(), expected_bits.size()));
        return false;
    }
    auto is_nan = [](uint16_t bits) { return (bits & 0x7F80) == 0x7F80 && (bits & 0x007F) != 0; };
    auto as_float = [](uint16_t bits) {
        uint32_t wide = (uint32_t) bits << 16;
        float value;
        std::memcpy(&value, &wide, sizeof value);
        return value;
    };
    ArrayMismatchReport report;
    for (size_t index = 0; index < actual_bits.size(); ++index) {
        uint16_t actual = actual_bits[index];
        uint16_t expected = expected_bits[index];
        int distance = std::abs(bf16_ordinal(actual) - bf16_ordinal(expected));
        bool nan_mismatch = (is_nan(actual) || is_nan(expected)) && actual != expected;
        if (!nan_mismatch && distance <= max_ulp_distance) continue;
        report.add(index, nan_mismatch ? INFINITY : (double) distance,
                   std::format("{:.6g} (0x{:04x})", as_float(actual), actual),
                   std::format("{:.6g} (0x{:04x})", as_float(expected), expected));
    }
    return finish_array_check(report, actual_bits.size(), "CHECK_ARRAY_BF16_ULP", actual_text, expected_text, where);
}

// Lets the array macros accept vectors, arrays and spans alike.
template <class Container>
auto as_span(const Container &container) {
    return std::span<const typename Container::value_type>(container.data(), container.size());
}

}  // namespace test

#define TEST_CASE(name)                                                                    \
    static void test_case_##name();                                                        \
    static const ::test::Registrar test_registrar_##name(#name, &test_case_##name);        \
    static void test_case_##name()

#define CHECK(condition) ::test::check_true(static_cast<bool>(condition), #condition, std::source_location::current())
#define CHECK_EQ(actual, expected) \
    ::test::check_equal((actual), (expected), #actual, #expected, std::source_location::current())
#define CHECK_NEAR(actual, expected, abs_tolerance) \
    ::test::check_near((double) (actual), (double) (expected), (abs_tolerance), #actual, #expected, \
                       std::source_location::current())
// Exact, bitwise element comparison of two contiguous containers.
#define CHECK_ARRAY_EQ(actual, expected) \
    ::test::check_array_equal(::test::as_span(actual), ::test::as_span(expected), #actual, #expected, \
                              std::source_location::current())
// Element-wise |actual - expected| <= abs + rel * |expected|; pass a ::test::Tolerance{.abs = ..., .rel = ...}.
#define CHECK_ARRAY_NEAR(actual, expected, tolerance) \
    ::test::check_array_near(::test::as_span(actual), ::test::as_span(expected), (tolerance), #actual, #expected, \
                             std::source_location::current())
// Containers of uint16_t bfloat16 bit patterns, at most max_ulp_distance representable values apart.
#define CHECK_ARRAY_BF16_ULP(actual_bits, expected_bits, max_ulp_distance) \
    ::test::check_array_bf16_ulp(::test::as_span(actual_bits), ::test::as_span(expected_bits), (max_ulp_distance), \
                                 #actual_bits, #expected_bits, std::source_location::current())
#define REQUIRE(condition)                             \
    do {                                               \
        if (!CHECK(condition)) throw ::test::AbortTestCase{}; \
    } while (0)
