// The trainer's environment/* metrics from the env logs the workers emit:
//   accumulate  rl.py PPOTrainer.evaluate:404-409 + utils.py accumulate_environment_metric: every log dict (my_log
//               values) is weighted by its episode count n; n and the window sums are plain sums with count 1;
//   merge       rl.py mean_and_log:715-731: ranks add their sums and counts, in rank order;
//   finalize    utils.py finalize_environment_metrics: weighted means, n as a sum, and the window-sum ratios.
// Double arithmetic in the reference's order, so the values equal the Python ones bit for bit.
#pragma once

#include "sim/sim_api.h"

#include <array>
#include <string>
#include <vector>

namespace spc {

// Per my_log key (index = sim_log_key_name index). Plain arrays so ranks can exchange them as raw doubles.
struct EnvMetricSums {
    std::array<double, SIM_LOG_KEY_CAPACITY> value_sum{};   // weighted sum (plain sum for n and the window sums)
    std::array<double, SIM_LOG_KEY_CAPACITY> weight_sum{};  // summed weights (log count for n and the window sums)
    std::array<bool, SIM_LOG_KEY_CAPACITY> present{};       // the key appeared in at least one log
};

// One info dict, weight = its own n (values[0]).
void env_metric_sums_accumulate(EnvMetricSums &sums, const SimLogValues &log);
// total += rank_sums, key by key (merge order matters for the last bit: merge ranks in rank order).
void env_metric_sums_merge(EnvMetricSums &total, const EnvMetricSums &rank_sums);
void env_metric_sums_clear(EnvMetricSums &sums);

struct EnvMetric {
    std::string name;  // without the "environment/" prefix
    double value;
};
// finalize_environment_metrics, in the reference's key order. The trainer does not chart n,
// total_distance_travelled and total_infractions (rl.py UNCHARTED_WINDOW_SUM_METRICS): see is_uncharted_env_metric.
std::vector<EnvMetric> finalize_env_metrics(const EnvMetricSums &sums);
bool is_uncharted_env_metric(const std::string &name);

}  // namespace spc
