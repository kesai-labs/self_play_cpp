#include "cosim/cosim_pedals.hpp"

#include "cosim/cosim_numeric.hpp"
#include "eval/eval_report.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <stdexcept>

namespace spc {

namespace {

constexpr double kYawTrackingMinSpeedMps = 2.0;  // controller.py YAW_TRACKING_MIN_SPEED_MPS

// CARLA 1.0's car (SquaredThrottleDrive). Its gear reads 0 while it stands and for the 0.1 s of a shift; it stands in
// first gear, which the gearbox keeps up to 11.7 m/s and goes back to at 6.9.
constexpr double kFirstGearSpeedMps = 2.0;
// A start that has not moved the car after this many ticks (a level road needs 3) is pushed harder by
// kStartPushPerTickMps2 each tick, up to kStartPushMps2 more: uphill the least drive that moves it is larger.
constexpr int kStartTicks = 4;
constexpr double kStartPushPerTickMps2 = 0.05, kStartPushMps2 = 1.0;
constexpr double kGravityMps2 = 9.81;
// Not in the reference: backwards the car never reaches the forward threshold (the jerk model's floor is 2 m/s)
constexpr double kReverseYawTrackingMinSpeedMps = 0.5;

// the least-squares gain of realised over target yaw rate; nullopt without a target
std::optional<double> yaw_rate_gain(const std::vector<std::array<double, 2>> &rows) {
    double target_power = 0.0, cross = 0.0;
    for (const auto &[target, realised] : rows) {
        target_power += target * target;
        cross += target * realised;
    }
    if (!(target_power > 0.0)) return std::nullopt;
    return cross / target_power;
}

// Python's round(x, 2) for the stats line: the decimal value correctly rounded to two places.
double round2(double value) {
    const std::string text = std::format("{:.2f}", value);
    double rounded = 0.0;
    std::from_chars(text.data(), text.data() + text.size(), rounded);
    return rounded;
}

}  // namespace

std::expected<PedalGains, std::string> pedal_gains_for(const std::string &blueprint) {
    // controller.py PEDAL_GAINS_BY_BLUEPRINT: measured open loop per held gear (CARLA 0.9.15, 0.9.10.1). First gear
    // and reverse hold at rest the throttle at which the standing car starts to move.
    // The reverse gears were measured again for this port (2026-12-11, 20 Hz, a straight flat lane;
    // experiments/scratch/reverse_gear/reverse_probe.py), because the reference's of commit 73ffdcbb (one holding
    // throttle and one acceleration per throttle for every speed, and the holding throttle's worth as engine braking)
    // let the car roll on when the policy asked it to slow down gently (eval/cosim/README.md, "The reverse gear"):
    //   2.0 car, CARLA 0.9.15, Town10HD: the standing car starts to move at 0.19 throttle; a held throttle of 0.20,
    //     0.25 and 0.28 ends at 1.0, 1.5 and 2.0 m/s; half a second of another throttle at a held speed gives 3.5 to
    //     4.3 m/s^2 per unit; the released throttle brakes 0.49 m/s^2 per m/s (the reference: 0.21, 4.8, 1.0 m/s^2).
    //   1.0 car, CARLA 0.9.10 (the benchmark runs 0.9.10.1), Town03: it stands at 0.22 and starts to move at 0.25;
    //     0.22, 0.25 and 0.27 hold 1.0, 1.5 and 2.0 m/s; 3.9 to 4.4 m/s^2 per unit; the released throttle brakes
    //     0.56 m/s^2 per m/s (the reference: 0.20, 4.4, 0.88 m/s^2).
    if (blueprint == "vehicle.lincoln.mkz_2020") {
        return PedalGains{
            .gears = {{{0.0, 2.6, 5.3}, {0.30, 0.35, 0.47}, {4.4, 8.0, 10.4}},
                      {{5.7, 10.2}, {0.40, 0.45}, {8.4, 13.2}},
                      {{10.0, 16.8}, {0.37, 0.47}, {7.8, 9.7}},
                      {{12.7, 22.1}, {0.38, 0.47}, {5.8, 8.0}},
                      {{18.3, 26.5}, {0.38, 0.48}, {4.3, 5.3}},
                      {{24.5, 28.0}, {0.44, 0.52}, {3.2, 3.6}}},
            .reverse = {{0.0, 1.0, 1.5, 2.0}, {0.19, 0.20, 0.25, 0.28}, {3.5, 3.7, 4.25, 4.3}, 0.49},
            .gear_shift_seconds = 0.1,
            .max_engine_braking_mps2 = 2.0,
            .brake_per_mps2 = 0.22,
            .curvature_per_steer_at_rest = 0.376,
            .curvature_per_steer_per_mps = -0.0023,
            .rear_axle_to_center_m = 1.25,
        };
    }
    if (blueprint == "vehicle.lincoln.mkz2017") {
        return PedalGains{
            .gears = {{{0.0, 2.0, 4.6}, {0.27, 0.30, 0.46}, {4.7, 5.6, 6.9}},
                      {{1.3, 8.4}, {0.18, 0.49}, {4.1, 5.9}},
                      {{2.6, 12.3}, {0.21, 0.49}, {3.0, 4.3}},
                      {{10.2, 15.3}, {0.38, 0.49}, {2.8, 3.2}},
                      {{13.9, 28.0}, {0.44, 0.71}, {2.7, 2.7}}},
            .reverse = {{0.0, 1.0, 1.5, 2.0}, {0.24, 0.22, 0.25, 0.27}, {3.9, 3.9, 4.4, 4.15}, 0.56},
            .gear_shift_seconds = 0.5,
            .max_engine_braking_mps2 = 1.0,
            .brake_per_mps2 = 0.16,
            .curvature_per_steer_at_rest = 0.387,
            .curvature_per_steer_per_mps = -0.0031,
            .rear_axle_to_center_m = 1.3,
        };
    }
    if (blueprint == "vehicle.lincoln.mkz") {
        // CARLA 1.0 (not in the reference), measured 2026-12-14 at 20 Hz under -nullrhi on 950 m of straight, level road
        // of Town13 and, the steer, on a generated plane (experiments/scratch/carla_1_0_port/: car_map_probe.py,
        // low_speed_probe.py, steer_table_probe.py and their logs; eval/cosim/README.md, "CARLA 1.0's car").
        //   Engine: held throttles of 0.26 to 0.9 in gears 1 to 5 lie on the one curve within 2 % from 8 m/s of first
        //     gear on; below, an engine that has to speed up gives up to 8 % less than one that has not, and the table
        //     holds what a throttle of 0.5 gets. The ratios are the gearbox's own (4.0, 2.5, 1.912, 1.612, 1.0, 0.746;
        //     reverse 2.943).
        //   Drag: rolling with a throttle of 0.01, above 28 m/s from the strong throttles in gear 5.
        //   Road: on slopes of 1 to 3 degrees the car feels g sin(slope) whole from 4.4 m/s on, 0.45 of it at 2 m/s; where
        //     it stands it stays. The slope is the road's: the body's pitch is 0.25 degrees lower.
        //   Start: a throttle of 0.240 (0.31 m/s^2) leaves the standing car where it is, 0.245 (0.33) moves it; from
        //     0.05 m/s on it follows 0.03 m/s^2.
        //   Steer: the same angle per unit for a steer of 0.02 to 0.6 within 2 %, backwards 1 to 3 % more.
        //   It turns about a point 1.45 (5 m/s) to 1.6 m (1 m/s) behind its box's centre.
        std::vector<double> wheel_angle_per_steer_rad;
        for (double angle_deg : {57.4, 56.5, 55.4, 54.3, 52.7, 51.3, 50.0, 48.6, 47.1, 45.3, 43.4, 41.3, 39.4, 37.5}) {
            wheel_angle_per_steer_rad.push_back(py::radians(angle_deg));
        }
        return PedalGains{
            .gears = {},
            .reverse = {},
            .gear_shift_seconds = 0.1,
            .max_engine_braking_mps2 = 0.0,
            .brake_per_mps2 = 0.0,
            .curvature_per_steer_at_rest = 0.0,
            .curvature_per_steer_per_mps = 0.0,
            .rear_axle_to_center_m = 1.5,
            .squared_throttle = SquaredThrottleDrive{
                .engine_speeds_mps = {0.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.2, 8.8, 10.3, 12.0},
                .engine_accel_mps2 = {5.41, 5.43, 5.68, 7.06, 8.48, 9.38, 9.96, 10.38, 10.47, 10.5},
                .gear_ratios = {1.0, 0.625, 0.478, 0.403, 0.25, 0.1865},
                .reverse_ratio = 0.7358,
                .drag_speeds_mps = {0.0, 1.5, 2.5, 3.5, 5.0, 6.9, 8.8, 10.7, 12.7, 14.5, 16.5, 18.3, 21.1, 25.5, 28.5,
                                    31.0, 35.0, 39.0, 43.0},
                .drag_mps2 = {0.0, 0.006, 0.012, 0.018, 0.032, 0.059, 0.088, 0.120, 0.154, 0.189, 0.229, 0.269, 0.336,
                              0.44, 0.52, 0.58, 0.72, 0.86, 0.99},
                .brake_mps2 = 6.65,
                .road_pull_whole_speed_mps = 4.4,
                .start_accel_mps2 = 0.34,
                .rolling_speed_mps = 0.05,
                .steer_speeds_mps = {1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 11.0, 13.5, 16.0, 19.0, 22.0, 25.0, 28.0, 31.0},
                .wheel_angle_per_steer_rad = wheel_angle_per_steer_rad,
                .wheelbase_m = 2.867,
            },
        };
    }
    return std::unexpected(std::format("no measured pedal gains for ego blueprint '{}'; known: "
                                       "['vehicle.lincoln.mkz', 'vehicle.lincoln.mkz2017', 'vehicle.lincoln.mkz_2020']",
                                       blueprint));
}

std::array<double, 2> pedals(const GearGains &gear, double max_engine_braking_mps2, double brake_per_mps2,
                             bool shifting, double target_accel_mps2, double speed_mps) {
    const double accel_per_throttle = py::interp(speed_mps, gear.speeds_mps, gear.accel_per_throttle_mps2);
    const double throttle_holding_speed = py::interp(speed_mps, gear.speeds_mps, gear.throttle_holding_speed);
    // a released throttle brakes by the holding throttle's worth, or by what was measured for the gear; while the
    // gearbox shifts the engine is disconnected
    const double released_mps2 = gear.engine_braking_per_mps > 0.0 ? gear.engine_braking_per_mps * speed_mps
                                                                    : throttle_holding_speed * accel_per_throttle;
    const double engine_braking_mps2 = shifting ? 0.0 : std::min(released_mps2, max_engine_braking_mps2);
    const double throttle = py::clip(throttle_holding_speed + target_accel_mps2 / accel_per_throttle, 0.0, 1.0);
    const double brake = py::clip(brake_per_mps2 * (-target_accel_mps2 - engine_braking_mps2), 0.0, 1.0);
    return {throttle, brake};
}

std::array<double, 2> squared_throttle_pedals(const SquaredThrottleDrive &drive, double gear_ratio,
                                              double target_accel_mps2, double speed_mps, double slope_sin) {
    const double road_pull_mps2 = kGravityMps2 * slope_sin * std::min(speed_mps / drive.road_pull_whole_speed_mps, 1.0);
    // what the drive (above 0) or the brake (below) has to give
    const double needed_mps2 =
        target_accel_mps2 + py::interp(speed_mps, drive.drag_speeds_mps, drive.drag_mps2) + road_pull_mps2;
    if (needed_mps2 >= 0.0) {
        const double whole_throttle_mps2 =
            gear_ratio * py::interp(gear_ratio * speed_mps, drive.engine_speeds_mps, drive.engine_accel_mps2);
        return {py::clip(std::sqrt(needed_mps2 / whole_throttle_mps2), kIdleThrottle, 1.0), 0.0};
    }
    const double brake = -needed_mps2 / drive.brake_mps2;
    if (brake >= 1.0) return {0.0, 1.0};  // the hardest stop there is: the engine's braking on top
    return {kIdleThrottle, brake};
}

void PedalMap::observe(double speed_mps, double yaw_rate_radps, double tick_dt) {
    if (!has_command_) return;
    const Command &c = command_;
    accel_rows_.push_back({c.target_accel_mps2, (speed_mps - c.speed_mps) / tick_dt, c.brake,
                           static_cast<double>(c.gear)});
    if (speed_mps > kYawTrackingMinSpeedMps) {
        yaw_rate_rows_.push_back({c.target_curvature_per_m * speed_mps, yaw_rate_radps});
    } else if (speed_mps < -kReverseYawTrackingMinSpeedMps) {
        // the same curvature backwards turns the car the other way: the target's sign comes with the speed's
        reverse_yaw_rate_rows_.push_back({c.target_curvature_per_m * speed_mps, yaw_rate_radps});
    }
}

std::array<double, 3> PedalMap::step(double target_accel_mps2, double target_curvature_per_m, double speed_mps,
                                     int gear, bool hold_standstill, bool reverse, double road_slope_sin) {
    if (gear > 0) engaged_gear_ = gear;
    double steer = 0.0;
    if (gains_.squared_throttle) {
        const SquaredThrottleDrive &drive = *gains_.squared_throttle;
        const double wheel_angle_per_steer_rad =
            py::interp(std::fabs(speed_mps), drive.steer_speeds_mps, drive.wheel_angle_per_steer_rad);
        steer = py::clip(std::atan(target_curvature_per_m * drive.wheelbase_m) / wheel_angle_per_steer_rad, -1.0, 1.0);
    } else {
        const double forward_speed_mps = std::max(speed_mps, 0.0);
        const double curvature_per_steer =
            gains_.curvature_per_steer_at_rest + gains_.curvature_per_steer_per_mps * forward_speed_mps;
        steer = py::clip(target_curvature_per_m / curvature_per_steer, -1.0, 1.0);
    }
    if (hold_standstill) {
        has_command_ = false;
        start_ticks_ = 0;
        return {steer, 0.0, 1.0};
    }
    if (gains_.squared_throttle) {
        const auto [throttle, brake] =
            step_squared_throttle(target_accel_mps2, speed_mps, gear, reverse, road_slope_sin);
        has_command_ = true;
        command_ = {target_accel_mps2, target_curvature_per_m, speed_mps, brake, reverse ? kReverseGear : gear};
        return {steer, throttle, brake};
    }
    if (!reverse && (engaged_gear_ < 1 || engaged_gear_ > static_cast<int>(gains_.gears.size()))) {
        throw std::out_of_range(std::format("the ego reports gear {}, its pedal gains have gears 1 to {}",
                                            engaged_gear_, gains_.gears.size()));
    }
    // the pedals act along the direction the gear drives in
    const double drive_direction = reverse ? -1.0 : 1.0;
    const GearGains &gear_gains = reverse ? gains_.reverse : gains_.gears[static_cast<size_t>(engaged_gear_ - 1)];
    const auto [throttle, brake] =
        pedals(gear_gains, gains_.max_engine_braking_mps2, gains_.brake_per_mps2, gear == 0,
               drive_direction * target_accel_mps2, std::max(drive_direction * speed_mps, 0.0));
    has_command_ = true;
    command_ = {target_accel_mps2, target_curvature_per_m, speed_mps, brake, reverse ? kReverseGear : gear};
    return {steer, throttle, brake};
}

std::array<double, 2> PedalMap::step_squared_throttle(double target_accel_mps2, double speed_mps, int gear,
                                                      bool reverse, double road_slope_sin) {
    const SquaredThrottleDrive &drive = *gains_.squared_throttle;
    // along the direction the gear drives in
    double accel_mps2 = reverse ? -target_accel_mps2 : target_accel_mps2;
    const double drive_speed_mps = std::max(reverse ? -speed_mps : speed_mps, 0.0);
    if (gear == 0 && std::fabs(speed_mps) < kFirstGearSpeedMps) engaged_gear_ = 1;
    if (!reverse && (engaged_gear_ < 1 || engaged_gear_ > static_cast<int>(drive.gear_ratios.size()))) {
        throw std::out_of_range(std::format("the ego reports gear {}, its pedal gains have gears 1 to {}",
                                            engaged_gear_, drive.gear_ratios.size()));
    }
    const double ratio = reverse ? drive.reverse_ratio : drive.gear_ratios[static_cast<size_t>(engaged_gear_ - 1)];
    if (accel_mps2 > 0.0 && drive_speed_mps < drive.rolling_speed_mps) {
        // a standing car: at least the drive that moves it, until it rolls
        const double push_mps2 = std::min(kStartPushPerTickMps2 * std::max(start_ticks_ - kStartTicks, 0), kStartPushMps2);
        accel_mps2 = std::max(accel_mps2, drive.start_accel_mps2 + push_mps2);
        start_ticks_ += 1;
    } else {
        start_ticks_ = 0;
    }
    return squared_throttle_pedals(drive, ratio, accel_mps2, drive_speed_mps, reverse ? -road_slope_sin : road_slope_sin);
}

std::string PedalMap::stats() const {
    if (accel_rows_.empty()) return "{}";
    double abs_error_sum = 0.0, throttle_sum = 0.0, brake_sum = 0.0;
    int throttle_count = 0, brake_count = 0;
    std::map<int, std::pair<int, double>> by_gear;  // gear -> (ticks, error sum)
    for (const auto &[target, realised, brake, gear] : accel_rows_) {
        const double error = realised - target;
        abs_error_sum += std::fabs(error);
        auto &[ticks, sum] = by_gear[static_cast<int>(gear)];
        ++ticks;
        sum += error;
        if (brake > 0.0) {
            brake_sum += error;
            ++brake_count;
        } else {
            throttle_sum += error;
            ++throttle_count;
        }
    }
    const auto count = static_cast<double>(accel_rows_.size());
    std::string out = std::format("{{'accel_abs_err_mps2': {}, 'ticks': {}, 'accel_bias_by_gear_mps2': {{",
                                  python_float_repr(abs_error_sum / count), accel_rows_.size());
    bool first = true;
    for (const auto &[gear, entry] : by_gear) {
        out += std::format("{}{}: ({}, {})", first ? "" : ", ", gear, entry.first,
                           python_float_repr(round2(entry.second / entry.first)));
        first = false;
    }
    out += "}";
    if (throttle_count > 0) {
        out += std::format(", 'accel_bias_throttle_mps2': {}", python_float_repr(throttle_sum / throttle_count));
    }
    if (brake_count > 0) out += std::format(", 'accel_bias_brake_mps2': {}", python_float_repr(brake_sum / brake_count));
    if (const auto gain = yaw_rate_gain(yaw_rate_rows_)) {
        out += std::format(", 'yaw_rate_gain': {}", python_float_repr(*gain));
    }
    if (const auto gain = yaw_rate_gain(reverse_yaw_rate_rows_)) {
        out += std::format(", 'yaw_rate_gain_reverse': {}", python_float_repr(*gain));
    }
    return out + "}";
}

}  // namespace spc
