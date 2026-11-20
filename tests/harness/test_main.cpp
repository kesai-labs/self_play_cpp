// main() of every test executable: runs the registered test cases and reports failed checks. See test_harness.hpp.
#include "tests/harness/test_harness.hpp"

#include <cstdio>
#include <exception>
#include <print>

namespace test {

namespace {

struct RunState {
    const char *current_test_name = "";
    int check_count = 0;
    int failure_count = 0;
};

RunState run_state;

}  // namespace

std::vector<TestCase> &registry() {
    static std::vector<TestCase> test_cases;
    return test_cases;
}

void record_check(bool passed, std::source_location where, const std::string &message) {
    ++run_state.check_count;
    if (passed) return;
    ++run_state.failure_count;
    std::println("  FAILED {}:{} [{}]\n    {}", where.file_name(), where.line(), run_state.current_test_name, message);
    std::fflush(stdout);
}

void note(const std::string &message) {
    std::println("  note [{}] {}", run_state.current_test_name, message);
}

}  // namespace test

int main(int argc, char **argv) {
    std::string_view name_filter;
    bool list_only = false;
    for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
        std::string_view arg = argv[arg_idx];
        if (arg == "--list") {
            list_only = true;
        } else if (arg.starts_with("--filter=")) {
            name_filter = arg.substr(std::string_view("--filter=").size());
        } else {
            std::println(stderr, "unknown argument '{}'; usage: {} [--list] [--filter=text]", arg, argv[0]);
            return 2;
        }
    }

    int test_count = 0;
    int failed_test_count = 0;
    for (const test::TestCase &test_case : test::registry()) {
        std::string_view name = test_case.name;
        if (name.find(name_filter) == std::string_view::npos) continue;
        if (list_only) {
            std::println("{}", name);
            continue;
        }
        ++test_count;
        test::run_state.current_test_name = test_case.name;
        int failures_before = test::run_state.failure_count;
        try {
            test_case.run();
        } catch (const test::AbortTestCase &) {
            // REQUIRE already recorded the failure
        } catch (const std::exception &error) {
            test::record_check(false, std::source_location::current(),
                               std::format("uncaught exception: {}", error.what()));
        }
        bool passed = test::run_state.failure_count == failures_before;
        if (!passed) ++failed_test_count;
        std::println("[{}] {}", passed ? " ok " : "FAIL", name);
        std::fflush(stdout);
    }
    if (list_only) return 0;

    if (test_count == 0) {
        std::println(stderr, "no test case matches the filter '{}'", name_filter);
        return 2;
    }
    std::println("{} test cases, {} failed; {} checks, {} failed", test_count, failed_test_count,
                 test::run_state.check_count, test::run_state.failure_count);
    return test::run_state.failure_count == 0 ? 0 : 1;
}
