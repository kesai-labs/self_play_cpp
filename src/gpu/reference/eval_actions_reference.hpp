// Plain C++ model of spc_eval_select_actions (gpu_api.h) for the tests: the same steps and roundings, with two
// differences the tests allow for: std::exp may differ from CUDA's expf in a float32 last bit, and the dot product of
// the mean is the exact sum of the 12 products rounded once, where a tensor core can drop a product far below the
// largest one (two equally likely classes with opposite lateral jerk then give exactly 0 on the GPU, a few 1e-11 here).
#pragma once

#include "gpu/gpu_api.h"

namespace spc::reference {

// logits: [rows][SPC_EVAL_ACTION_CLASSES]; actions: [rows][2].
void eval_select_actions(const float *logits, int rows, int selection, const SpcEvalActionTable &table,
                         float *actions);

}  // namespace spc::reference
