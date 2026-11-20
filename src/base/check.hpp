// Fail-fast checks for host C++ code. A failed check prints the location and a message, then aborts the process.
//
//   SPC_CHECK(condition, "format {}", args...)   always compiled in; use at module boundaries and for impossible state
//   SPC_DCHECK(condition, "format {}", args...)  only in debug builds (NDEBUG not defined); use inside hot loops
//   spc::fatal("format {}", args...)             unconditional failure
//
// Aborting (instead of throwing) keeps the failing state available in a core dump or debugger and cannot be
// swallowed by a caller.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <format>
#include <source_location>
#include <string>
#include <string_view>

namespace spc {

[[noreturn]] inline void fail_at(std::source_location where, std::string_view what, const std::string &message) {
    std::fprintf(stderr, "\n%s:%u: in %s\n  %.*s\n  %s\n", where.file_name(), (unsigned) where.line(),
                 where.function_name(), (int) what.size(), what.data(), message.c_str());
    std::fflush(stderr);
    std::abort();
}

// A format string that also captures the caller's source location, so fatal() needs no macro.
template <class... Args>
struct FormatWithLocation {
    std::format_string<Args...> format;
    std::source_location where;

    template <class Text>
    consteval FormatWithLocation(const Text &text, std::source_location location = std::source_location::current())
        : format(text), where(location) {}
};

template <class... Args>
[[noreturn]] void fatal(FormatWithLocation<std::type_identity_t<Args>...> format, Args &&...args) {
    fail_at(format.where, "fatal error", std::format(format.format, std::forward<Args>(args)...));
}

}  // namespace spc

#define SPC_CHECK(condition, ...)                                                                           \
    do {                                                                                                    \
        if (!(condition)) [[unlikely]] {                                                                    \
            ::spc::fail_at(std::source_location::current(), "check failed: " #condition,                    \
                           ::std::format("" __VA_ARGS__));                                                  \
        }                                                                                                   \
    } while (0)

#ifdef NDEBUG
#define SPC_DCHECK(condition, ...) \
    do {                           \
    } while (0)
#else
#define SPC_DCHECK(condition, ...) SPC_CHECK(condition, __VA_ARGS__)
#endif
