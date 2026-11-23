// float32 -> IEEE binary16 for the observation transport (vector.py:259-260: the worker casts its float32
// observations into the shared float16 buffer with torch's Tensor.copy_, which on x86 uses VCVTPS2PH).
// Round to nearest even, overflow to +-inf, subnormals kept, NaN stays NaN (quiet, payload truncated as the hardware
// does). Checked against torch: tests/env/test_float16.cpp, tests/golden/sim/float16_vectors.txt.
#pragma once

#include <cstddef>
#include <cstdint>

namespace spc {

// AVX-512 (VCVTPS2PH, 16 values per instruction, masked tail). source and destination must not overlap.
void convert_float32_to_float16(const float *source, uint16_t *destination, size_t count);

// The same values, written with non-temporal stores: the destination's cache lines are not read first and do not
// displace anything from the caller's cache. For a destination this core will not read soon, such as the
// observation transport buffer that the copy to the GPU reads. Ends with a store fence, so another thread that is
// woken afterwards sees the values.
void convert_float32_to_float16_streaming(const float *source, uint16_t *destination, size_t count);

// Portable bit-twiddling reference of the same rounding (tests only; not used on the hot path).
uint16_t float16_bits_reference(float value);

}  // namespace spc
