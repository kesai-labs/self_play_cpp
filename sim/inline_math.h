/* fminf and fmaxf inline for the whole simulator unit (not in the reference).
 *
 * Included by sim.c before <drive.h>, so every fminf and fmaxf of the verbatim sources becomes the function below.
 *
 * Why: without -ffinite-math-only the compiler calls libm for both (x86 has no instruction with their NaN rule), and
 * the reference calls them in its innermost tests: twelve times per road-edge segment in
 * check_segment_crosses_moving_box alone, each call forcing the values around it onto the stack. In a loaded
 * simulator the two libm functions were 2.7 % of the time themselves (perf, 2026-11-24) and their callers several
 * times that.
 *
 * Exactness: glibc's x86-64 fminf is `ucomiss; jp <NaN handling>; minss %xmm1, %xmm0` (sysdeps/x86_64/fpu/s_fminf.S,
 * the same in the installed libm.so.6: disassemble fminf), and minss x, y is "x if x < y, else y", which is what the
 * C expression below says, also for equal operands (fminf(-0, +0) = +0, fminf(+0, -0) = -0). fmaxf is the same with
 * maxss, "x if x > y, else y". With a NaN operand the libm function itself is called. So every result is libm's bit
 * for bit; tests/env/test_fast_observations.cpp compares the two on special and random values through
 * sim_test_fminf / sim_test_fmaxf.
 */
#include <math.h>

static inline float sim_fminf(float x, float y) {
    if (__builtin_expect(__builtin_isunordered(x, y), 0)) {
        return fminf(x, y);
    }
    return x < y ? x : y;
}

static inline float sim_fmaxf(float x, float y) {
    if (__builtin_expect(__builtin_isunordered(x, y), 0)) {
        return fmaxf(x, y);
    }
    return x > y ? x : y;
}

#define fminf(x, y) sim_fminf((x), (y))
#define fmaxf(x, y) sim_fmaxf((x), (y))
