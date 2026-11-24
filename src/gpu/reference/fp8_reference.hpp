// Plain C++ reference of the FP8 emulation's rounding (gpu_api.h, "FP8 emulation"), used by tests to check the
// kernels: the same rules written out with host arithmetic instead of the GPU's conversion instruction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spc::reference {

// The value of the format (SPC_FP8_E4M3 or SPC_FP8_E5M2) nearest to value * 2^-shift, times 2^shift: ties to even,
// magnitudes above the format's largest finite value (an infinity too) become it, a NaN stays a NaN, a zero keeps
// its sign.
float fp8_round(float value, int format, int shift);

// The scale of a tensor with the largest magnitude amax (finite, not 0): the smallest shift with
// amax <= (the format's largest finite value) * 2^shift, kept inside [-100, 118] like the kernels'.
int fp8_shift_of_amax(float amax, int format);

// Per-block scaling (gpu_api.h, "Per-block scaling"): the shift of a block of count values at values[i * stride] (the
// rule above applied to the block), 0 for an all-zero block and for one that holds a value that is not finite
// (not_finite reports which). The block's scale byte is 127 + shift; its values are fp8_round(value, format, shift),
// or NaN when not_finite.
int mx_shift_of_block(const float *values, int count, std::ptrdiff_t stride, int format, bool &not_finite);

// What spc_fp8_round_bf16 does to a tensor of bf16 values (given as float32): rounds every value at the tensor's
// own scale; leaves a tensor alone that is all zero or holds a value that is not finite.
void fp8_round_tensor(std::vector<float> &values, int format);

// True when value is one of the format's values at the scale 2^shift (0 is; a NaN or an infinity is not).
bool fp8_representable(float value, int format, int shift);

// The value of an FP8 code (native FP8, spc_fp8_cast_bf16): e4m3 (1 + m / 8) * 2^(e - 7), subnormals m * 2^-9, the
// code 0x7F / 0xFF NaN; e5m2 (1 + m / 4) * 2^(e - 15), subnormals m * 2^-16, exponent 31 infinity (m = 0) or NaN.
float fp8_code_value(uint8_t code, int format);

}  // namespace spc::reference
