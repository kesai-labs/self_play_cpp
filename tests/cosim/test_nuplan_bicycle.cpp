// The nuPlan planner's bicycle-model commands (src/cosim/nuplan_bicycle.hpp): the reference's own tests
// (PufferDrive eval/tests/unit_tests/test_nuplan_bicycle_command.py, ported) and exact cases whose expected bits the
// reference's nuplan_bicycle.py computed (Python 3.9 of the carl_nuplan env; float.hex).
#include "cosim/nuplan_bicycle.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace {

constexpr double kDt = 0.1;
constexpr double kPacificaWheelBaseM = 3.089;
constexpr double kPacificaRearAxleToCenterM = 1.461;
constexpr double kAccelCapMps2 = 2.304;

struct DevkitStep {
    double accel, steering, speed;
};

// KinematicBicycleModel._update_commands plus forward Euler on the longitudinal state, written out (the reference
// test's devkit_step).
DevkitStep devkit_step(const spc::BicycleCommandConfig &config, double accel, double steering, double speed,
                       double accel_cmd, double steering_rate_cmd) {
    const double accel_gain = spc::bicycle_low_pass_gain(kDt, config.accel_time_constant_s);
    const double steering_gain = spc::bicycle_low_pass_gain(kDt, config.steering_time_constant_s);
    const double accel_next = accel_gain * (accel_cmd - accel) + accel;
    const double steering_next = steering_gain * (kDt * steering_rate_cmd + steering - steering) + steering;
    return {accel_next, steering_next, speed + accel_next * kDt};
}

spc::BicycleCommandConfig center_cap_config() {
    return {.dt_s = kDt, .min_speed_mps = 0.0, .center_accel_cap_mps2 = kAccelCapMps2,
            .wheel_base_m = kPacificaWheelBaseM, .rear_axle_to_center_m = kPacificaRearAxleToCenterM};
}

}  // namespace

TEST_CASE(the_model_realises_the_lag_fraction_of_the_step) {
    const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = -2.0};
    const auto command = spc::bicycle_commands(config, 1.5, -0.2, 0.3, 0.1, 5.0);
    CHECK_NEAR(command.accel_mps2, 1.5, 1e-12);
    CHECK_NEAR(command.steering_rate_radps, (-0.2 - 0.1) / kDt, 1e-12);
    const DevkitStep next = devkit_step(config, 0.3, 0.1, 5.0, command.accel_mps2, command.steering_rate_radps);
    CHECK_NEAR(next.accel, 0.3 + (1.5 - 0.3) / 3.0, 1e-12);
    CHECK_NEAR(next.steering, 0.1 + (-0.2 - 0.1) * 2.0 / 3.0, 1e-12);
}

TEST_CASE(the_speed_floor_binds_on_the_realised_acceleration) {
    for (const auto &[min_speed, speed] : {std::pair{0.0, 0.05}, std::pair{-2.0, -1.95}}) {
        const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = min_speed};
        const auto command = spc::bicycle_commands(config, -3.0, 0.0, -1.0, 0.0, speed);
        CHECK_NEAR(devkit_step(config, -1.0, 0.0, speed, command.accel_mps2, 0.0).speed, min_speed, 1e-12);
    }
}

TEST_CASE(a_zero_floor_holds_a_standstill_against_a_braking_target) {
    const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = 0.0};
    const auto command = spc::bicycle_commands(config, -2.0, 0.0, -0.5, 0.0, 0.0);
    const DevkitStep next = devkit_step(config, -0.5, 0.0, 0.0, command.accel_mps2, 0.0);
    CHECK_NEAR(next.accel, 0.0, 1e-12);
    CHECK_NEAR(next.speed, 0.0, 1e-12);
}

TEST_CASE(the_shadow_stop_snap_brings_the_model_to_exactly_zero_speed) {
    for (const double min_speed : {0.0, -2.0}) {
        const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = min_speed};
        const auto command = spc::bicycle_commands(config, 0.0, 0.0, -1.8, 0.0, 0.15, 0.0, true);
        CHECK_NEAR(devkit_step(config, -1.8, 0.0, 0.15, command.accel_mps2, 0.0).speed, 0.0, 1e-12);
    }
}

TEST_CASE(the_floor_leaves_a_command_alone_that_does_not_cross_it) {
    const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = 0.0};
    CHECK_NEAR(spc::bicycle_commands(config, -3.0, 0.0, -1.0, 0.0, 8.0).accel_mps2, -3.0, 1e-12);
}

TEST_CASE(the_response_is_the_devkit_step_for_the_elapsed_time) {
    const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = -2.0};
    const auto command = spc::bicycle_commands(config, 1.0, 0.0, 0.0, 0.0, 3.0);
    const DevkitStep next = devkit_step(config, 0.0, 0.0, 3.0, command.accel_mps2, 0.0);
    const auto response = spc::bicycle_response(config, 0.0, command.accel_mps2, 3.0, kDt);
    CHECK_NEAR(response.accel_mps2, next.accel, 1e-12);
    CHECK_NEAR(response.speed_mps, next.speed, 1e-12);
}

TEST_CASE(the_config_refuses_invalid_values_with_the_reference_messages) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(!spc::bicycle_config_check({.dt_s = 0.0, .min_speed_mps = 0.0}));
    CHECK(!spc::bicycle_config_check({.dt_s = nan, .min_speed_mps = 0.0}));
    CHECK(!spc::bicycle_config_check({.dt_s = kDt, .min_speed_mps = 0.5}));
    CHECK(!spc::bicycle_config_check({.dt_s = kDt, .min_speed_mps = 0.0, .accel_time_constant_s = -0.1}));
    const auto geometry = spc::bicycle_config_check({.dt_s = kDt, .min_speed_mps = 0.0, .center_accel_cap_mps2 = 2.0});
    REQUIRE(!geometry);
    CHECK_EQ(geometry.error(), std::string("center_accel_cap_mps2 needs wheel_base_m > 0 and rear_axle_to_center_m >= 0"));
    const auto floor = spc::bicycle_config_check({.dt_s = kDt, .min_speed_mps = 0.5});
    REQUIRE(!floor);
    CHECK_EQ(floor.error(), std::string("min_speed_mps must be <= 0, got 0.5"));
    CHECK(spc::bicycle_config_check(center_cap_config()).has_value());
}

TEST_CASE(the_centre_cap_binds_only_when_the_yaw_terms_push_the_centre_over_it) {
    const spc::BicycleCommandConfig config = center_cap_config();
    const double accel_gain = spc::bicycle_low_pass_gain(kDt, config.accel_time_constant_s);
    const double speed = 0.5, accel = 2.0;
    const double straight = spc::bicycle_commands(config, kAccelCapMps2, 0.0, accel, 0.0, speed).accel_mps2;
    const spc::BicycleCommandConfig unlimited{.dt_s = kDt, .min_speed_mps = 0.0};
    CHECK_NEAR(straight, spc::bicycle_commands(unlimited, kAccelCapMps2, 0.0, accel, 0.0, speed).accel_mps2, 1e-12);
    const auto left = spc::bicycle_commands(config, kAccelCapMps2, 0.3, accel, 0.3, speed, 0.0);
    const double realised = spc::bicycle_low_pass_response(accel, left.accel_mps2, accel_gain);
    CHECK(realised < spc::bicycle_low_pass_response(accel, straight, accel_gain));
    const double steering_next = spc::bicycle_low_pass_response(
        0.3, 0.3 + left.steering_rate_radps * kDt, spc::bicycle_low_pass_gain(kDt, config.steering_time_constant_s));
    CHECK(realised + spc::bicycle_center_accel_shift(config, realised, speed, steering_next, 0.0)
          <= kAccelCapMps2 + 1e-9);
    const double right = spc::bicycle_commands(config, kAccelCapMps2, -0.3, accel, -0.3, speed, 0.0).accel_mps2;
    CHECK_NEAR(right, straight, 1e-12);
}

TEST_CASE(the_intent_accel_is_zeroed_only_while_braking_on_the_floor) {
    for (const double min_speed : {0.0, -2.0}) {
        const spc::BicycleCommandConfig config{.dt_s = kDt, .min_speed_mps = min_speed};
        CHECK_EQ(spc::bicycle_floor_clamped_intent_accel(config, min_speed, -3.0), 0.0);
        CHECK_EQ(spc::bicycle_floor_clamped_intent_accel(config, min_speed + 5e-7, -3.0), 0.0);
        CHECK_EQ(spc::bicycle_floor_clamped_intent_accel(config, min_speed, 1.2), 1.2);
        CHECK_EQ(spc::bicycle_floor_clamped_intent_accel(config, min_speed + 0.5, -3.0), -3.0);
    }
}

// Every branch with the reference's bits (the planner's cap is EGO_ACCEL_CAP_MPS2 * 0.95 = 2.304 * 0.95).
TEST_CASE(the_commands_are_the_references_bit_for_bit) {
    const spc::BicycleCommandConfig cap{.dt_s = kDt, .min_speed_mps = 0.0, .center_accel_cap_mps2 = 2.304 * 0.95,
                                        .wheel_base_m = kPacificaWheelBaseM,
                                        .rear_axle_to_center_m = kPacificaRearAxleToCenterM};
    spc::BicycleCommandConfig cap_fast = cap;
    cap_fast.dt_s = 0.05;
    struct Case {
        std::string name;
        spc::BicycleCommandConfig config;
        double target_accel, target_steering, accel, steering, speed, yaw_rate;
        bool stop;
        double expected_accel, expected_rate;
    };
    const Case cases[] = {
        {"plain", {.dt_s = kDt, .min_speed_mps = -2.0}, 1.5, -0.2, 0.3, 0.1, 5.0, 0.0, false, 0x1.8000000000000p+0,
         -0x1.8000000000001p+1},
        {"floor_binds", {.dt_s = kDt, .min_speed_mps = 0.0}, -3.0, 0.0, -1.0, 0.0, 0.05, 0.0, false,
         0x1.0000000000000p-1, 0x0.0p+0},
        {"floor_reverse", {.dt_s = kDt, .min_speed_mps = -2.0}, -3.0, 0.0, -1.0, 0.0, -1.95, 0.0, false,
         0x1.fffffffffffe8p-2, 0x0.0p+0},
        {"stop_snap", {.dt_s = kDt, .min_speed_mps = 0.0}, 0.0, 0.0, -1.8, 0.0, 0.15, 0.0, true,
         -0x1.cccccccccccc6p-1, 0x0.0p+0},
        {"cap_left", cap, 2.304, 0.3, 2.0, 0.3, 0.5, 0.0, false, -0x1.2535bbde2510cp-1, 0x0.0p+0},
        {"cap_right", cap, 2.304, -0.3, 2.0, -0.3, 0.5, 0.0, false, 0x1.26e978d4fdf3bp+1, 0x0.0p+0},
        {"cap_yaw", cap, 1.1, 0.12345, 0.7, 0.1, 7.3, 0.21, false, 0x1.199999999999ap+0, 0x1.e04189374bc6ap-3},
        {"cap_stop", cap_fast, 0.4, -0.05, -0.9, 0.02, 0.31, -0.03, true, -0x1.b666666666664p+4,
         -0x1.6666666666667p+0},
    };
    for (const Case &c : cases) {
        test::note(c.name);
        const auto command = spc::bicycle_commands(c.config, c.target_accel, c.target_steering, c.accel, c.steering,
                                                   c.speed, c.yaw_rate, c.stop);
        CHECK_EQ(command.accel_mps2, c.expected_accel);
        CHECK_EQ(command.steering_rate_radps, c.expected_rate);
    }
    CHECK_EQ(spc::bicycle_center_accel_shift(cap, 1.234, 6.5, 0.0789, 0.15), 0x1.4f279f3af9d44p-2);
    // the planner's elapsed time is (time_us - last time_us) * 1e-6, one ulp below 0.1 here
    for (const double elapsed : {0x1.999999999999ap-4, 0x1.9999999999999p-4}) {
        const auto response = spc::bicycle_response(cap, 0.3, 1.7, 4.2, elapsed);
        CHECK_EQ(response.accel_mps2, 0x1.8888888888888p-1);
        CHECK_EQ(response.speed_mps, 0x1.11b4e81b4e81cp+2);
    }
    CHECK_EQ((1'000'100'000.0 - 1'000'000'000.0) * 1e-6, 0x1.9999999999999p-4);
}
