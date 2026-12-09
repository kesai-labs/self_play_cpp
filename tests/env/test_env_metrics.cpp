// env_metrics.cpp: test_environment_metric_weighting.py and the rank merge of rl.py mean_and_log. Bit-exactness on
// real logs is covered by the trace parity tests (their final metrics are compared bit for bit).
#include "env/env_metrics.hpp"
#include "tests/harness/test_harness.hpp"

#include <cstring>
#include <map>

namespace {

int key_index(const char *name) {
    for (int key_idx = 0; key_idx < SIM_LOG_KEY_CAPACITY; ++key_idx) {
        if (std::strcmp(sim_log_key_name(key_idx), name) == 0) return key_idx;
    }
    return -1;
}

SimLogValues log_with(std::initializer_list<std::pair<const char *, float>> values) {
    SimLogValues log{};
    log.count = sim_log_key_count(0);
    for (const auto &[name, value] : values) log.values[key_index(name)] = value;
    return log;
}

std::map<std::string, double> finalized(const spc::EnvMetricSums &sums) {
    std::map<std::string, double> metrics;
    for (const spc::EnvMetric &metric : spc::finalize_env_metrics(sums)) metrics[metric.name] = metric.value;
    return metrics;
}

}  // namespace

TEST_CASE(weighted_mean_over_completed_episodes) {
    spc::EnvMetricSums sums;
    spc::env_metric_sums_accumulate(sums, log_with({{"n", 10.0f}, {"episode_return", 1.0f},
                                                    {"total_distance_travelled_sum", 100.0f}, {"total_infraction_count", 1.0f}}));
    spc::env_metric_sums_accumulate(sums, log_with({{"n", 990.0f}, {"episode_return", 3.0f},
                                                    {"total_distance_travelled_sum", 9900.0f}, {"total_infraction_count", 9.0f}}));
    std::map<std::string, double> metrics = finalized(sums);
    CHECK_EQ(metrics["n"], 1000.0);
    CHECK_NEAR(metrics["episode_return"], (10 * 1.0 + 990 * 3.0) / 1000, 1e-12);
    CHECK_EQ(metrics["total_distance_travelled"], 10000.0);
    CHECK_EQ(metrics["total_infractions"], 10.0);
    CHECK_NEAR(metrics["distance_per_agent"], 10.0, 1e-12);
    CHECK_NEAR(metrics["infractions_per_agent"], 0.01, 1e-15);
    CHECK_EQ(metrics["avg_distance_per_infraction"], 1000.0);  // from the window sums, not the per-log means
    CHECK(!metrics.contains("total_distance_travelled_sum"));
    CHECK(!metrics.contains("total_infraction_count"));
}

TEST_CASE(single_episode_logs_keep_the_plain_mean) {
    spc::EnvMetricSums sums;
    spc::env_metric_sums_accumulate(sums, log_with({{"n", 1.0f}, {"lane_center_rate", 0.5f}}));
    spc::env_metric_sums_accumulate(sums, log_with({{"n", 1.0f}, {"lane_center_rate", 1.5f}}));
    CHECK_EQ(finalized(sums)["lane_center_rate"], 1.0);
}

TEST_CASE(metrics_come_in_the_reference_order) {
    spc::EnvMetricSums sums;
    spc::env_metric_sums_accumulate(sums, log_with({{"n", 2.0f}}));
    std::vector<spc::EnvMetric> metrics = spc::finalize_env_metrics(sums);
    REQUIRE(metrics.size() == size_t{30 + 4});  // 32 keys - 2 window sums + 4 derived
    CHECK_EQ(metrics.front().name, std::string("n"));
    CHECK_EQ(metrics[17].name, std::string("avg_distance_per_infraction"));  // keeps its my_log position
    CHECK_EQ(metrics.back().name, std::string("infractions_per_agent"));
    CHECK(spc::finalize_env_metrics(spc::EnvMetricSums{}).empty());
}

TEST_CASE(merging_ranks_adds_sums_and_counts) {
    spc::EnvMetricSums rank0, rank1, sequential, merged;
    SimLogValues first = log_with({{"n", 3.0f}, {"score", 0.25f}, {"total_distance_travelled_sum", 7.0f}});
    SimLogValues second = log_with({{"n", 5.0f}, {"score", 0.75f}, {"total_distance_travelled_sum", 9.0f}});
    spc::env_metric_sums_accumulate(rank0, first);
    spc::env_metric_sums_accumulate(rank1, second);
    spc::env_metric_sums_accumulate(sequential, first);
    spc::env_metric_sums_accumulate(sequential, second);
    spc::env_metric_sums_merge(merged, rank0);
    spc::env_metric_sums_merge(merged, rank1);
    CHECK(finalized(merged) == finalized(sequential));  // exact here: every partial sum is representable
    spc::env_metric_sums_clear(merged);
    CHECK(spc::finalize_env_metrics(merged).empty());
}

// The trainer's total/episode_return: the sums of the self-play workers and of the replay workers, merged like two
// ranks, give the mean over the episodes of both kinds, whatever each kind's count.
TEST_CASE(merging_two_kinds_of_workers_gives_the_mean_over_all_their_episodes) {
    spc::EnvMetricSums self_play, replay, both;
    spc::env_metric_sums_accumulate(self_play, log_with({{"n", 2.0f}, {"episode_return", 4.0f}}));
    spc::env_metric_sums_accumulate(replay, log_with({{"n", 5.0f}, {"episode_return", 1.0f}}));
    spc::env_metric_sums_accumulate(replay, log_with({{"n", 3.0f}, {"episode_return", 0.5f}}));
    spc::env_metric_sums_merge(both, self_play);
    spc::env_metric_sums_merge(both, replay);
    CHECK_EQ(finalized(both)["n"], 10.0);
    CHECK_NEAR(finalized(both)["episode_return"], (2 * 4.0 + 5 * 1.0 + 3 * 0.5) / 10, 1e-12);
    CHECK_EQ(finalized(self_play)["episode_return"], 4.0);
    CHECK_NEAR(finalized(replay)["episode_return"], (5 * 1.0 + 3 * 0.5) / 8, 1e-12);
    // a window in which only one kind ended an episode: that kind's own mean, bit for bit
    spc::EnvMetricSums only_self_play = self_play;
    spc::env_metric_sums_merge(only_self_play, spc::EnvMetricSums{});
    CHECK_EQ(finalized(only_self_play)["episode_return"], finalized(self_play)["episode_return"]);
}

TEST_CASE(window_sum_metrics_are_not_charted) {
    CHECK(spc::is_uncharted_env_metric("n"));
    CHECK(spc::is_uncharted_env_metric("total_distance_travelled"));
    CHECK(spc::is_uncharted_env_metric("total_infractions"));
    CHECK(!spc::is_uncharted_env_metric("distance_per_agent"));
}
