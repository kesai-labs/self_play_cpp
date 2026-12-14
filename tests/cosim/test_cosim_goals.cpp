// The co-sims' route goals, goal window and yellow countdown (src/cosim/cosim_goals.hpp): the reference's own tests,
// ported when the Python went (PufferDrive eval/tests/unit_tests/test_route_goal_window_sliding.py and
// test_light_timing.py's YellowCountdown cases). The window is driven by a goal progress of the test's own, as the
// reference's tests drove it with a fake env; the CARLA and nuPlan goldens check it against the reference step by step.
#include "cosim/cosim_goals.hpp"
#include "tests/harness/test_harness.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kNumGoals = 3;
constexpr double kGoalRadiusM = 10.0;
const std::vector<std::array<double, 2>> kRouteXy{{20.0, 0.0}, {40.0, 0.0}, {60.0, 0.0}, {80.0, 0.0}, {100.0, 0.0}};

// The test's _FakeEnv: records the pushed windows; the test consumes goals.
struct FakeProgress {
    spc::RouteGoalWindow window;
    std::vector<std::vector<std::array<float, 2>>> pushed;
    int current_goal_idx = 0, goal_count = 0;

    explicit FakeProgress(bool sliding)
        : window(spc::route_goals_from_xy(kRouteXy, std::nullopt), kNumGoals, kGoalRadiusM, sliding) {}
    void sync(double x, double y) {
        const std::optional<int> start = window.next_window_start(current_goal_idx, goal_count, x, y);
        if (!start) return;
        std::vector<std::array<float, 2>> goals;
        for (const spc::RouteGoal &goal : window.window(*start)) goals.push_back({goal[0], goal[1]});
        pushed.push_back(goals);
        window.window_pushed(*start);
        current_goal_idx = 0;
        goal_count = static_cast<int>(goals.size());
    }
    void consume() { ++current_goal_idx; }
};

using Window = std::vector<std::array<float, 2>>;

}  // namespace

TEST_CASE(the_first_route_goals_direction_comes_from_the_origin) {
    const std::vector<std::array<double, 2>> goals{{10.0, 40.0}, {10.0, 80.0}};  // a left turn up the cross street
    const auto plain = spc::route_goals_from_xy(goals, std::nullopt);
    CHECK_EQ(plain[0][3], 0.0f);
    CHECK_EQ(plain[0][4], 0.0f);
    const auto with_origin = spc::route_goals_from_xy(goals, std::array<double, 2>{0.0, 0.0});
    CHECK_EQ(with_origin[0], (spc::RouteGoal{10.0f, 40.0f, 0.0f, 10.0f, 40.0f}));
    CHECK_EQ(with_origin[1], (spc::RouteGoal{10.0f, 80.0f, 0.0f, 0.0f, 40.0f}));
    // float64 differences, then float32 (np.column_stack(...).astype(np.float32))
    const auto fine = spc::route_goals_from_xy({{1.0e6 + 0.1, 0.0}}, std::array<double, 2>{1.0e6, 0.0});
    CHECK_EQ(fine[0][3], static_cast<float>((1.0e6 + 0.1) - 1.0e6));
}

TEST_CASE(target_points_become_route_goals_with_the_dense_routes_direction) {
    // CARLA frame: straight east 0..100, then a left turn north (CARLA y down: north is -y)
    std::vector<std::array<double, 3>> dense;
    for (int x = 0; x <= 100; ++x) dense.push_back({static_cast<double>(x), 0.0, 0.0});
    for (int y = 1; y <= 40; ++y) dense.push_back({100.0, -static_cast<double>(y), 0.0});
    const std::vector<std::array<double, 3>> targets{{0.0, 0.0, 0.0}, {100.0, 0.0, 0.0}, {100.0, -40.0, 0.0}};
    const auto to_bin = [](double x, double y) { return std::pair<double, double>{x + 5.0, -y}; };  // flips y
    const auto goals = spc::route_goals_from_target_points(targets, dense, to_bin, to_bin(0.0, 0.0), 10.0);
    REQUIRE(goals.size() == 2);  // the start point under the ego is dropped
    CHECK_NEAR(goals[0][0], 105.0, 1e-6);
    CHECK_NEAR(goals[1][1], 40.0, 1e-6);
    CHECK_NEAR(goals[0][3], 1.0, 1e-6);  // arriving at the entry: heading east
    CHECK_NEAR(goals[1][4], 1.0, 1e-6);  // at the end: heading north in the bin frame
    CHECK_EQ(spc::route_goals_from_target_points(targets, dense, to_bin, to_bin(50.0, 0.0), 10.0).size(), size_t{3});
}

TEST_CASE(a_batch_window_is_replaced_only_when_exhausted) {
    FakeProgress env(false);
    env.sync(0.0, 0.0);
    CHECK(env.pushed == (std::vector<Window>{{{20.0f, 0.0f}, {40.0f, 0.0f}, {60.0f, 0.0f}}}));
    env.consume();
    env.sync(22.0, 0.0);
    CHECK_EQ(env.pushed.size(), size_t{1});
    env.consume();
    env.consume();
    env.sync(62.0, 0.0);
    CHECK(env.pushed.back() == (Window{{80.0f, 0.0f}, {100.0f, 0.0f}}));
}

TEST_CASE(a_sliding_window_refills_after_each_consumed_goal) {
    FakeProgress env(true);
    env.sync(0.0, 0.0);
    env.consume();
    env.sync(22.0, 0.0);
    CHECK(env.pushed.back() == (Window{{40.0f, 0.0f}, {60.0f, 0.0f}, {80.0f, 0.0f}}));
    CHECK_EQ(env.window.window_start(), 1);
    CHECK_EQ(env.window.current_index(), 1);
    env.consume();
    env.sync(42.0, 0.0);
    CHECK(env.pushed.back() == (Window{{60.0f, 0.0f}, {80.0f, 0.0f}, {100.0f, 0.0f}}));
    env.consume();
    env.sync(62.0, 0.0);
    CHECK(env.pushed.back() == (Window{{80.0f, 0.0f}, {100.0f, 0.0f}}));  // the route end: the last window stays partial
    env.consume();
    env.consume();
    env.sync(102.0, 0.0);
    CHECK_EQ(env.pushed.size(), size_t{4});  // exhausted at the route end: nothing left to push
}

TEST_CASE(a_sliding_window_skips_ahead_when_a_goal_is_passed_without_being_consumed) {
    FakeProgress env(true);
    env.sync(0.0, 0.0);
    env.sync(35.0, 0.0);  // 15 m past the first goal, never consumed
    CHECK(env.pushed.back() == (Window{{40.0f, 0.0f}, {60.0f, 0.0f}, {80.0f, 0.0f}}));
}

// Turn gates (ours, RouteGoalWindow::set_turn_gates): the second goal is one, where the route turns left out of a road
// along +x
TEST_CASE(a_turn_gate_passed_on_another_lane_is_skipped_and_the_others_keep_their_rule) {
    const auto window_at_the_gate = [](std::vector<spc::RouteGateDirection> gates) {
        spc::RouteGoalWindow window(spc::route_goals_from_xy({{20.0, 0.0}, {60.0, 0.0}, {72.0, 12.0}, {72.0, 60.0}}, std::nullopt),
                                    kNumGoals, kGoalRadiusM, true);
        if (!gates.empty()) window.set_turn_gates(std::move(gates), 2.0);
        window.window_pushed(1);
        return window;
    };
    const std::vector<spc::RouteGateDirection> gates{{0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    spc::RouteGoalWindow gated = window_at_the_gate(gates);
    CHECK(!gated.is_turn_gate(0) && gated.is_turn_gate(1) && !gated.is_turn_gate(2));
    CHECK_EQ(gated.goal_radius(0), kGoalRadiusM);
    CHECK_EQ(gated.goal_radius(1), 2.0);
    // up to its radius behind it, in the lane to the right, the gate stays the goal; then the turn's exit is
    CHECK(gated.next_window_start(0, 3, 50.0, -3.5) == std::nullopt);
    CHECK(gated.next_window_start(0, 3, 61.9, -3.5) == std::nullopt);
    CHECK(gated.next_window_start(0, 3, 62.1, -3.5) == std::optional<int>(2));
    CHECK(gated.next_window_start(0, 3, 62.1, -7.0) == std::optional<int>(2));  // two lanes beside it
    CHECK(gated.next_window_start(0, 3, 62.1, -9.0) == std::nullopt);           // another road
    CHECK(gated.next_window_start(0, 3, 90.0, -3.5) == std::nullopt);           // a route that comes to it later
    // reached: the simulator's count, as for every goal
    CHECK(gated.next_window_start(1, 3, 59.0, 0.0) == std::optional<int>(2));
    // without gates the reference's rule: 10 m farther along the route's goals
    spc::RouteGoalWindow plain = window_at_the_gate({});
    CHECK(!plain.is_turn_gate(1));
    CHECK_EQ(plain.goal_radius(1), kGoalRadiusM);
    CHECK(plain.next_window_start(0, 3, 62.1, -3.5) == std::nullopt);
    bool refused = false;
    try {
        plain.set_turn_gates(gates, 2.0);  // it has pushed a window already
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused);
}

TEST_CASE(the_yellow_countdown_runs_from_onset_and_floors_at_one_step) {
    spc::YellowCountdown countdown(2.0, 0.1);
    CHECK((countdown.tick({7}, 10.0) == std::map<int64_t, double>{{7, 2.0}}));
    CHECK_NEAR(countdown.tick({7}, 10.5).at(7), 1.5, 1e-12);
    CHECK_NEAR(countdown.tick({7}, 12.5).at(7), 0.1, 1e-12);  // past the assumed total: one step stays
    CHECK(countdown.tick({}, 12.6).empty());
    CHECK((countdown.tick({7}, 20.0) == std::map<int64_t, double>{{7, 2.0}}));  // restarts after a non-yellow tick
}

TEST_CASE(the_yellow_countdown_tracks_lights_independently) {
    spc::YellowCountdown countdown(2.0, 0.1);
    countdown.tick({1}, 0.0);
    const auto both = countdown.tick({1, 2}, 1.0);
    CHECK_NEAR(both.at(1), 1.0, 1e-12);
    CHECK_EQ(both.at(2), 2.0);
}

TEST_CASE(the_yellow_countdown_refuses_non_positive_durations) {
    bool refused_total = false, refused_minimum = false;
    try {
        spc::YellowCountdown(0.0, 0.1);
    } catch (const std::invalid_argument &) {
        refused_total = true;
    }
    try {
        spc::YellowCountdown(2.0, 0.0);
    } catch (const std::invalid_argument &) {
        refused_minimum = true;
    }
    CHECK(refused_total);
    CHECK(refused_minimum);
}
