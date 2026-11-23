// The policy a trainer configuration describes: policy.* and extensions.* mapped onto PolicyShape, for observation
// rows of a given layout. The trainer builds its policy with it, and the evaluation (src/eval) for its benchmark's
// layout, which can have more slots per row (the self-play benchmark sees 40 partners, training 20): the parameters
// are the same, the encoders pool over however many slots a row has.
// Also the FP8 emulation the configuration asks for (extensions.fp8_emulation, extensions.fp8_gradient_format;
// src/policy/README.md, "FP8 emulation"). Only the trainer applies it: it says how the training computed, and an
// evaluation runs the model with bf16 products, as the Python evaluations do (eval/README.md).
#pragma once

#include "config/trainer_config.hpp"
#include "env/env_config.hpp"
#include "policy/policy.hpp"

namespace spc {

PolicyShape trainer_policy_shape(const TrainerConfig &config, const ObservationLayout &layout);

Fp8Options trainer_fp8_options(const TrainerConfig &config);

}  // namespace spc
