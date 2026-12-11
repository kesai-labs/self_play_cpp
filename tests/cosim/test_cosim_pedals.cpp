// The CARLA path's standstill logic (src/cosim/cosim_plant_hold.hpp) and pedal map (src/cosim/cosim_pedals.hpp) on
// plain numbers, without a shadow env. The standstill cases are the reference's own tests of ShadowEgo._plant_state
// at its commit 73ffdcbb, which had the reverse gear (PufferDrive tests/unit_tests/test_shadow_ego_plant_state.py);
// the cases of the pedal request, the speed floor, the reverse gear's pedals and the reverse yaw-rate gain are this
// repository's. The golden route (test_cosim_shadow) checks the same code without reverse against the reference's
// server bit for bit; its last test case drives a stand-in car backwards through the whole shadow ego.
#include "cosim/cosim_numeric.hpp"
#include "cosim/cosim_pedals.hpp"
#include "cosim/cosim_plant_hold.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kResidualSpeedMps = 0.02;  // a standing CARLA car's creep
constexpr double kFloorMps = -2.0;          // MAX_BACKWARD_SPEED
constexpr double kDt = 0.05;

spc::PlantHold hold_state(bool held = false, double moving_direction = 1.0) {
    return spc::PlantHold{.standing = false, .held = held, .moving_direction = moving_direction};
}

spc::PedalGains gains_of(const char *blueprint) {
    auto gains = spc::pedal_gains_for(blueprint);
    REQUIRE(gains.has_value());
    return *gains;
}

// what a released throttle brakes in a gear at a speed, before the cap: the measured value of the gear, or the
// reference's holding throttle's worth
double released_throttle_braking(const spc::PedalGains &gains, const spc::GearGains &gear, double speed_mps) {
    const double released =
        gear.engine_braking_per_mps > 0.0
            ? gear.engine_braking_per_mps * speed_mps
            : spc::py::interp(speed_mps, gear.speeds_mps, gear.throttle_holding_speed) *
                  spc::py::interp(speed_mps, gear.speeds_mps, gear.accel_per_throttle_mps2);
    return std::min(released, gains.max_engine_braking_mps2);
}

// the number behind "'<key>': " in PedalMap::stats()
double stat_value(const std::string &stats, const std::string &key) {
    const std::string tag = "'" + key + "': ";
    const size_t at = stats.find(tag);
    REQUIRE(at != std::string::npos);
    return std::strtod(stats.c_str() + at + tag.size(), nullptr);
}

}  // namespace

TEST_CASE(a_moving_car_keeps_its_velocity_and_the_integrator_acceleration) {
    spc::PlantHold hold = hold_state(true);
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, 3.0, -2.0, true);
    CHECK(!reading.reads_stopped);
    CHECK_EQ(reading.intent_accel_mps2, -2.0);
    CHECK(!hold.held && !hold.standing);
    CHECK_EQ(hold.moving_direction, 1.0);
}

TEST_CASE(braking_to_a_stop_holds_the_car_and_starts_the_acceleration_from_zero) {
    for (bool pedal_reverse : {false, true}) {
        spc::PlantHold hold = hold_state();
        const spc::PlantHoldReading reading = spc::plant_hold_read(hold, kResidualSpeedMps, -2.0, pedal_reverse);
        CHECK(reading.reads_stopped);
        CHECK_EQ(reading.intent_accel_mps2, 0.0);
        CHECK(hold.held && hold.standing);
    }
}

TEST_CASE(stopping_from_reverse_holds_the_car_too) {
    spc::PlantHold hold = hold_state(false, -1.0);
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, -kResidualSpeedMps, 1.5, true);
    CHECK(reading.reads_stopped);
    CHECK_EQ(reading.intent_accel_mps2, 0.0);
    CHECK(hold.held);
}

TEST_CASE(a_launch_from_the_hold_keeps_its_acceleration_in_either_direction) {
    for (double launch_accel_mps2 : {0.4, -0.4}) {
        spc::PlantHold hold = hold_state(true);
        const spc::PlantHoldReading reading = spc::plant_hold_read(hold, 0.0, launch_accel_mps2, true);
        CHECK_EQ(reading.intent_accel_mps2, launch_accel_mps2);
        CHECK(hold.held);
    }
}

TEST_CASE(without_reverse_a_request_to_go_backwards_never_builds_up) {
    spc::PlantHold hold = hold_state(true);
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, 0.0, -0.4, false);
    CHECK_EQ(reading.intent_accel_mps2, 0.0);
    CHECK(hold.held && reading.reads_stopped);
}

TEST_CASE(without_reverse_a_car_that_rolls_backwards_is_held_like_a_standing_one) {
    spc::PlantHold hold = hold_state();
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, -0.5, -1.0, false);
    CHECK(reading.reads_stopped);
    CHECK_EQ(reading.intent_accel_mps2, 0.0);
    CHECK(hold.standing && hold.held);
    CHECK_EQ(hold.moving_direction, 1.0);
}

TEST_CASE(with_reverse_a_car_that_rolls_backwards_counts_as_moving) {
    spc::PlantHold hold = hold_state();
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, -0.5, -1.0, true);
    CHECK(!reading.reads_stopped);
    CHECK_EQ(reading.intent_accel_mps2, -1.0);
    CHECK(!hold.standing && !hold.held);
    CHECK_EQ(hold.moving_direction, -1.0);
}

TEST_CASE(a_standing_car_reads_stopped_even_when_it_creeps_against_the_launch) {
    spc::PlantHold hold = hold_state(true);
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, kResidualSpeedMps, -0.4, true);
    CHECK(reading.reads_stopped);
    CHECK_EQ(reading.intent_accel_mps2, -0.4);
}

TEST_CASE(a_car_that_creeps_in_the_direction_of_its_launch_keeps_its_velocity) {
    for (double direction : {1.0, -1.0}) {
        spc::PlantHold hold = hold_state(true);
        const spc::PlantHoldReading reading =
            spc::plant_hold_read(hold, direction * kResidualSpeedMps, direction * 0.4, true);
        CHECK(!reading.reads_stopped);
        CHECK_EQ(reading.intent_accel_mps2, direction * 0.4);
    }
}

TEST_CASE(a_car_that_is_still_accelerating_when_it_stalls_is_not_held) {
    spc::PlantHold hold = hold_state();
    const spc::PlantHoldReading reading = spc::plant_hold_read(hold, kResidualSpeedMps, 1.0, true);
    CHECK_EQ(reading.intent_accel_mps2, 1.0);
    CHECK(!hold.held);
    // and backwards: a car that backs up and stalls while the policy still asks to back up
    spc::PlantHold backing = hold_state(false, -1.0);
    const spc::PlantHoldReading backwards = spc::plant_hold_read(backing, -kResidualSpeedMps, -1.0, true);
    CHECK_EQ(backwards.intent_accel_mps2, -1.0);
    CHECK(!backing.held && !backwards.reads_stopped);
}

TEST_CASE(a_held_car_launches_backwards_only_with_reverse) {
    spc::PlantHold hold{.standing = true, .held = true, .moving_direction = 1.0};
    const spc::PlantDrive with_reverse = spc::plant_hold_drive(hold, 0.0, -0.4, true, kFloorMps, kDt);
    CHECK(with_reverse.reverse && !with_reverse.hold_standstill);
    CHECK_EQ(with_reverse.target_accel_mps2, -0.4);
    const spc::PlantDrive without = spc::plant_hold_drive(hold, 0.0, -0.4, false, kFloorMps, kDt);
    CHECK(!without.reverse && without.hold_standstill);
    // no request: the brake, in both; a request to go forward: the launch, in both
    for (bool pedal_reverse : {false, true}) {
        const spc::PlantDrive waiting = spc::plant_hold_drive(hold, 0.0, 0.0, pedal_reverse, kFloorMps, kDt);
        CHECK(waiting.hold_standstill && !waiting.reverse);
        const spc::PlantDrive forward = spc::plant_hold_drive(hold, 0.0, 0.4, pedal_reverse, kFloorMps, kDt);
        CHECK(!forward.hold_standstill && !forward.reverse);
        CHECK_EQ(forward.target_accel_mps2, 0.4);
    }
}

TEST_CASE(a_car_that_rolls_backwards_stays_in_reverse_until_it_stands) {
    // a positive acceleration there is a braking in the reverse gear, not a forward gear against the motion
    const spc::PlantHold moving{.standing = false, .held = false, .moving_direction = -1.0};
    const spc::PlantDrive braking = spc::plant_hold_drive(moving, -1.0, 1.5, true, kFloorMps, kDt);
    CHECK(braking.reverse && !braking.hold_standstill);
    CHECK_EQ(braking.target_accel_mps2, 1.5);
    // forwards nothing changes, whatever the acceleration
    const spc::PlantHold forward{.standing = false, .held = false, .moving_direction = 1.0};
    for (double accel_mps2 : {-3.0, 0.0, 2.0}) {
        const spc::PlantDrive drive = spc::plant_hold_drive(forward, 5.0, accel_mps2, true, kFloorMps, kDt);
        CHECK(!drive.reverse && !drive.hold_standstill);
        CHECK_EQ(drive.target_accel_mps2, accel_mps2);
    }
}

TEST_CASE(the_speed_floor_asks_for_the_acceleration_the_jerk_model_realises) {
    const spc::PlantHold moving{.standing = false, .held = false, .moving_direction = -1.0};
    auto target = [&](double speed_mps, double accel_mps2) {
        return spc::plant_hold_drive(moving, speed_mps, accel_mps2, true, kFloorMps, kDt).target_accel_mps2;
    };
    CHECK_EQ(target(-1.0, -1.0), -1.0);              // far from the floor: the policy's own
    CHECK_NEAR(target(-1.98, -1.0), -0.4, 1e-12);    // what reaches the floor in one step
    CHECK_EQ(target(-2.0, -1.0), 0.0);               // at the floor: hold the speed
    CHECK_NEAR(target(-2.1, -1.0), 2.0, 1e-12);      // beyond it: back to the floor in one step
    CHECK_EQ(target(-2.0, 1.5), 1.5);                // a braking is never reduced
    // the launch from standstill is not limited
    const spc::PlantHold held{.standing = true, .held = true, .moving_direction = 1.0};
    CHECK_EQ(spc::plant_hold_drive(held, 0.0, -3.0, true, kFloorMps, kDt).target_accel_mps2, -3.0);
}

TEST_CASE(the_reverse_gear_pushes_backwards_with_the_throttle_and_brakes_a_positive_acceleration) {
    for (const char *blueprint : {"vehicle.lincoln.mkz_2020", "vehicle.lincoln.mkz2017"}) {
        const spc::PedalGains gains = gains_of(blueprint);
        const double hold_throttle = gains.reverse.throttle_holding_speed[0];
        const double accel_per_throttle = gains.reverse.accel_per_throttle_mps2[0];
        spc::PedalMap map(gains);
        // a launch backwards from rest: the throttle that just moves the car plus the acceleration's share
        const auto launch = map.step(-0.96, 0.0, 0.0, 1, false, true);
        CHECK_NEAR(launch[1], hold_throttle + 0.96 / accel_per_throttle, 1e-12);
        CHECK_EQ(launch[2], 0.0);
        // rolling backwards at 1 m/s with +3 m/s^2 asked: no throttle, the brake for what the engine does not brake
        const auto braking = map.step(3.0, 0.0, -1.0, spc::kReverseGear, false, true);
        CHECK_EQ(braking[1], 0.0);
        CHECK_NEAR(braking[2], gains.brake_per_mps2 * (3.0 - released_throttle_braking(gains, gains.reverse, 1.0)), 1e-12);
        // the same numbers forwards are the forward gear's, as before the reverse gear
        const auto forward = map.step(0.96, 0.0, 0.0, 1, false, false);
        const auto expected = spc::pedals(gains.gears[0], gains.max_engine_braking_mps2, gains.brake_per_mps2, false,
                                          0.96, 0.0);
        CHECK_EQ(forward[1], expected[0]);
        CHECK_EQ(forward[2], expected[1]);
        // the hold is the full brake in either gear
        const auto held = map.step(-0.5, 0.0, 0.0, 1, true, false);
        CHECK_EQ(held[1], 0.0);
        CHECK_EQ(held[2], 1.0);
    }
}

TEST_CASE(the_reverse_gears_are_the_measured_ones) {
    // the measurements of 2026-12-11 (cosim_pedals.cpp): a change of these numbers is a new measurement
    const spc::GearGains car_2_0 = gains_of("vehicle.lincoln.mkz_2020").reverse;
    CHECK(car_2_0.speeds_mps == std::vector<double>({0.0, 1.0, 1.5, 2.0}));
    CHECK(car_2_0.throttle_holding_speed == std::vector<double>({0.19, 0.20, 0.25, 0.28}));
    CHECK(car_2_0.accel_per_throttle_mps2 == std::vector<double>({3.5, 3.7, 4.25, 4.3}));
    CHECK_EQ(car_2_0.engine_braking_per_mps, 0.49);
    const spc::GearGains car_1_0 = gains_of("vehicle.lincoln.mkz2017").reverse;
    CHECK(car_1_0.speeds_mps == std::vector<double>({0.0, 1.0, 1.5, 2.0}));
    CHECK(car_1_0.throttle_holding_speed == std::vector<double>({0.24, 0.22, 0.25, 0.27}));
    CHECK(car_1_0.accel_per_throttle_mps2 == std::vector<double>({3.9, 3.9, 4.4, 4.15}));
    CHECK_EQ(car_1_0.engine_braking_per_mps, 0.56);
}

TEST_CASE(the_reverse_gear_brakes_what_exceeds_the_measured_engine_braking) {
    for (const char *blueprint : {"vehicle.lincoln.mkz_2020", "vehicle.lincoln.mkz2017"}) {
        const spc::PedalGains gains = gains_of(blueprint);
        const double per_mps = gains.reverse.engine_braking_per_mps;
        REQUIRE(per_mps > 0.0);
        spc::PedalMap map(gains);
        const double speed_mps = 0.6;
        const double hold_throttle =
            spc::py::interp(speed_mps, gains.reverse.speeds_mps, gains.reverse.throttle_holding_speed);
        const double accel_per_throttle =
            spc::py::interp(speed_mps, gains.reverse.speeds_mps, gains.reverse.accel_per_throttle_mps2);
        // Rolling backwards at 0.6 m/s the released throttle brakes 0.3 m/s^2. Asked for 0.55 (with the holding
        // throttle's worth, 0.7 m/s^2 and more, as engine braking this met neither pedal, and the car rolled on to
        // 1.1 m before the car behind it): the brake has the rest
        const auto firm = map.step(0.55, 0.0, -speed_mps, spc::kReverseGear, false, true);
        CHECK_NEAR(firm[1], hold_throttle - 0.55 / accel_per_throttle, 1e-12);
        CHECK_NEAR(firm[2], gains.brake_per_mps2 * (0.55 - per_mps * speed_mps), 1e-12);
        CHECK(firm[2] > 0.0);
        CHECK(hold_throttle * accel_per_throttle > 0.55);  // the reference's form would have left it to the throttle
        // asked for less than the engine brakes: the throttle alone, below the one that holds the speed
        const auto gentle = map.step(0.2, 0.0, -speed_mps, spc::kReverseGear, false, true);
        CHECK_NEAR(gentle[1], hold_throttle - 0.2 / accel_per_throttle, 1e-12);
        CHECK(gentle[1] > 0.0 && gentle[1] < hold_throttle);
        CHECK_EQ(gentle[2], 0.0);
        // the engine braking never counts for more than max_engine_braking_mps2, as in the forward gears
        const auto fast = spc::pedals(gains.reverse, gains.max_engine_braking_mps2, gains.brake_per_mps2, false, -6.0, 10.0);
        CHECK_NEAR(fast[1], gains.brake_per_mps2 * (6.0 - gains.max_engine_braking_mps2), 1e-12);
        // and not at all while the gearbox shifts
        const auto shifting =
            spc::pedals(gains.reverse, gains.max_engine_braking_mps2, gains.brake_per_mps2, true, -0.55, speed_mps);
        CHECK_NEAR(shifting[1], gains.brake_per_mps2 * 0.55, 1e-12);
    }
}

TEST_CASE(the_forward_gears_keep_the_reference_form_of_the_engine_braking) {
    for (const char *blueprint : {"vehicle.lincoln.mkz_2020", "vehicle.lincoln.mkz2017"}) {
        const spc::PedalGains gains = gains_of(blueprint);
        for (const spc::GearGains &gear : gains.gears) CHECK_EQ(gear.engine_braking_per_mps, 0.0);
        // first gear at 0.6 m/s with 0.55 m/s^2 of braking asked: the holding throttle's worth is more, no brake
        const auto pedals = spc::pedals(gains.gears[0], gains.max_engine_braking_mps2, gains.brake_per_mps2, false, -0.55, 0.6);
        CHECK(pedals[0] > 0.0);
        CHECK_EQ(pedals[1], 0.0);
    }
}

TEST_CASE(the_steer_for_a_curvature_is_the_same_in_both_directions) {
    const spc::PedalGains gains = gains_of("vehicle.lincoln.mkz_2020");
    spc::PedalMap map(gains);
    const double curvature_per_m = 0.1;
    const double forward = map.step(0.5, curvature_per_m, 0.0, 1, false, false)[0];
    const double backward = map.step(-0.5, curvature_per_m, -1.5, spc::kReverseGear, false, true)[0];
    CHECK_EQ(forward, curvature_per_m / gains.curvature_per_steer_at_rest);
    CHECK_EQ(backward, forward);  // backwards the curvature per steer is the one at rest
}

TEST_CASE(a_forward_gear_the_gains_lack_is_refused_and_reverse_needs_none) {
    spc::PedalMap map(gains_of("vehicle.lincoln.mkz2017"));  // five forward gears
    bool refused = false;
    try {
        map.step(0.5, 0.0, 30.0, 6, false, false);
    } catch (const std::out_of_range &) {
        refused = true;
    }
    CHECK(refused);
    const auto backwards = map.step(-0.5, 0.0, 0.0, 6, false, true);  // the gear a broken report left engaged
    CHECK(backwards[1] > 0.0);
}

TEST_CASE(the_stats_report_the_reverse_gear_and_the_reverse_yaw_rate_gain) {
    const spc::PedalGains gains = gains_of("vehicle.lincoln.mkz_2020");
    // forwards only: no reverse entries (the reference's line)
    spc::PedalMap forward(gains);
    double speed_mps = 3.0;
    for (int tick = 0; tick < 20; ++tick) {
        forward.observe(speed_mps, 0.05 * speed_mps, kDt);
        forward.step(1.0, 0.05, speed_mps, 1, false, false);
        speed_mps += 1.0 * kDt;
    }
    forward.observe(speed_mps, 0.05 * speed_mps, kDt);
    const std::string forward_stats = forward.stats();
    CHECK(forward_stats.find("'yaw_rate_gain': ") != std::string::npos);
    CHECK(forward_stats.find("yaw_rate_gain_reverse") == std::string::npos);
    CHECK(forward_stats.find("-1: (") == std::string::npos);

    // backwards with a car that turns 0.8 of what was asked: gear -1 and a reverse gain of 0.8
    spc::PedalMap backward(gains);
    speed_mps = 0.0;
    for (int tick = 0; tick < 40; ++tick) {
        backward.observe(speed_mps, 0.8 * 0.05 * speed_mps, kDt);
        backward.step(-0.5, 0.05, speed_mps, tick == 0 ? 1 : spc::kReverseGear, false, true);
        speed_mps -= 0.5 * kDt;
    }
    backward.observe(speed_mps, 0.8 * 0.05 * speed_mps, kDt);
    const std::string backward_stats = backward.stats();
    CHECK(backward_stats.find("'accel_bias_by_gear_mps2': {-1: (40, ") != std::string::npos);
    CHECK_NEAR(stat_value(backward_stats, "yaw_rate_gain_reverse"), 0.8, 1e-12);
    CHECK(backward_stats.find("'yaw_rate_gain': ") == std::string::npos);  // never faster than 2 m/s forwards

    // a car that turns the wrong way backwards shows as a negative gain
    spc::PedalMap wrong_way(gains);
    speed_mps = -1.0;
    for (int tick = 0; tick < 5; ++tick) {
        wrong_way.observe(speed_mps, -0.05 * speed_mps, kDt);
        wrong_way.step(0.0, 0.05, speed_mps, spc::kReverseGear, false, true);
    }
    wrong_way.observe(speed_mps, -0.05 * speed_mps, kDt);
    CHECK_NEAR(stat_value(wrong_way.stats(), "yaw_rate_gain_reverse"), -1.0, 1e-12);
}
