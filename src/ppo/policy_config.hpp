// The policy a trainer configuration describes: policy.* and extensions.* mapped onto PolicyShape, for observation
// rows of a given layout. The trainer builds its policy with it, and the evaluation (src/eval) for its benchmark's
// layout, which can have more slots per row (the self-play benchmark sees 40 partners, training 20): the parameters
// are the same, the encoders pool over however many slots a row has.
#pragma once

#include "config/trainer_config.hpp"
#include "env/env_config.hpp"
#include "policy/policy.hpp"

namespace spc {

PolicyShape trainer_policy_shape(const TrainerConfig &config, const ObservationLayout &layout);

}  // namespace spc
