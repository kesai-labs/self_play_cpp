#include "env/env_metrics.hpp"

#include "base/check.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace spc {

namespace {

// utils.py EPISODE_COUNT_KEY and WINDOW_SUM_KEYS, as indices of the my_log keys.
struct SpecialKeys {
    int episode_count = -1;   // "n"
    int distance_sum = -1;    // "total_distance_travelled_sum"
    int infraction_sum = -1;  // "total_infraction_count"
    int avg_distance_per_infraction = -1;
};

const SpecialKeys &special_keys() {
    static const SpecialKeys keys = [] {
        SpecialKeys found;
        for (int key_idx = 0; key_idx < SIM_LOG_KEY_CAPACITY; ++key_idx) {
            const char *name = sim_log_key_name(key_idx);
            if (std::strcmp(name, "n") == 0) found.episode_count = key_idx;
            if (std::strcmp(name, "total_distance_travelled_sum") == 0) found.distance_sum = key_idx;
            if (std::strcmp(name, "total_infraction_count") == 0) found.infraction_sum = key_idx;
            if (std::strcmp(name, "avg_distance_per_infraction") == 0) found.avg_distance_per_infraction = key_idx;
        }
        SPC_CHECK(found.episode_count == 0 && found.distance_sum >= 0 && found.infraction_sum >= 0
                      && found.avg_distance_per_infraction >= 0,
                  "sim log keys changed");
        return found;
    }();
    return keys;
}

bool is_episode_sum_key(int key_idx) {
    const SpecialKeys &keys = special_keys();
    return key_idx == keys.episode_count || key_idx == keys.distance_sum || key_idx == keys.infraction_sum;
}

}  // namespace

void env_metric_sums_accumulate(EnvMetricSums &sums, const SimLogValues &log) {
    SPC_CHECK(log.count > 0 && log.count <= SIM_LOG_KEY_CAPACITY, "log value count {}", log.count);
    const double weight = static_cast<double>(log.values[special_keys().episode_count]);  // float(i.get("n", 1.0))
    for (int key_idx = 0; key_idx < log.count; ++key_idx) {
        const double value = static_cast<double>(log.values[key_idx]);
        // a key the configuration does not compute (sim_api.h: the eval-only keys of a reward_mode carl training)
        if (std::isnan(value)) continue;
        sums.present[key_idx] = true;
        if (is_episode_sum_key(key_idx)) {
            sums.value_sum[key_idx] += value;
            sums.weight_sum[key_idx] += 1.0;
        } else {
            sums.value_sum[key_idx] += value * weight;
            sums.weight_sum[key_idx] += weight;
        }
    }
}

void env_metric_sums_merge(EnvMetricSums &total, const EnvMetricSums &rank_sums) {
    for (int key_idx = 0; key_idx < SIM_LOG_KEY_CAPACITY; ++key_idx) {
        if (!rank_sums.present[key_idx]) continue;
        total.present[key_idx] = true;
        total.value_sum[key_idx] += rank_sums.value_sum[key_idx];
        total.weight_sum[key_idx] += rank_sums.weight_sum[key_idx];
    }
}

void env_metric_sums_clear(EnvMetricSums &sums) {
    sums = EnvMetricSums{};
}

std::vector<EnvMetric> finalize_env_metrics(const EnvMetricSums &sums) {
    const SpecialKeys &keys = special_keys();
    const bool has_window_sums = sums.present[keys.distance_sum] && sums.present[keys.infraction_sum];
    const double total_distance = sums.value_sum[keys.distance_sum];
    const double total_infractions = sums.value_sum[keys.infraction_sum];
    std::vector<EnvMetric> metrics;
    for (int key_idx = 0; key_idx < SIM_LOG_KEY_CAPACITY; ++key_idx) {
        if (!sums.present[key_idx] || key_idx == keys.distance_sum || key_idx == keys.infraction_sum) continue;
        double value;
        if (key_idx == keys.episode_count) {
            value = sums.value_sum[key_idx];
        } else if (key_idx == keys.avg_distance_per_infraction && has_window_sums) {
            // overwritten below in the reference, keeping its position in the dict
            value = total_distance / std::max(total_infractions, 1.0);
        } else {
            value = sums.value_sum[key_idx] / std::max(sums.weight_sum[key_idx], 1.0);
        }
        metrics.push_back({sim_log_key_name(key_idx), value});
    }
    if (has_window_sums) {
        // agent_episode_count = metric_sums.get("n", [0.0, 0])[0]
        const double agent_episode_count = sums.present[keys.episode_count] ? sums.value_sum[keys.episode_count] : 0.0;
        metrics.push_back({"total_distance_travelled", total_distance});
        metrics.push_back({"total_infractions", total_infractions});
        metrics.push_back({"distance_per_agent", total_distance / std::max(agent_episode_count, 1.0)});
        metrics.push_back({"infractions_per_agent", total_infractions / std::max(agent_episode_count, 1.0)});
        if (!sums.present[keys.avg_distance_per_infraction]) {
            metrics.push_back({"avg_distance_per_infraction", total_distance / std::max(total_infractions, 1.0)});
        }
    }
    return metrics;
}

bool is_uncharted_env_metric(const std::string &name) {
    return name == "n" || name == "total_distance_travelled" || name == "total_infractions";
}

}  // namespace spc
