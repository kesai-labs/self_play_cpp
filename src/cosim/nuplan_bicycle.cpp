#include "cosim/nuplan_bicycle.hpp"

#include "config/reflect.hpp"

#include <algorithm>
#include <cmath>
#include <format>

namespace spc {

std::expected<void, std::string> bicycle_config_check(const BicycleCommandConfig &config) {
    if (!(config.dt_s > 0)) {
        return std::unexpected(std::format("dt_s must be > 0, got {}", cfg::format_scalar(config.dt_s)));
    }
    if (!(config.min_speed_mps <= 0)) {
        return std::unexpected(
            std::format("min_speed_mps must be <= 0, got {}", cfg::format_scalar(config.min_speed_mps)));
    }
    if (!(config.accel_time_constant_s >= 0 && config.steering_time_constant_s >= 0)) {
        return std::unexpected("the low-pass time constants must be >= 0");
    }
    if (!(config.center_accel_cap_mps2 >= 0)) {
        return std::unexpected(std::format("center_accel_cap_mps2 must be >= 0, got {}",
                                           cfg::format_scalar(config.center_accel_cap_mps2)));
    }
    if (config.center_accel_cap_mps2 > 0 && !(config.wheel_base_m > 0 && config.rear_axle_to_center_m >= 0)) {
        return std::unexpected("center_accel_cap_mps2 needs wheel_base_m > 0 and rear_axle_to_center_m >= 0");
    }
    return {};
}

double bicycle_low_pass_gain(double dt_s, double time_constant_s) { return dt_s / (dt_s + time_constant_s); }

double bicycle_low_pass_response(double current, double command, double gain) {
    return current + gain * (command - current);
}

double bicycle_low_pass_command(double current, double target, double gain) {
    return current + (target - current) / gain;
}

double bicycle_floor_clamped_intent_accel(const BicycleCommandConfig &config, double speed_mps,
                                          double intent_accel_mps2) {
    if (speed_mps <= config.min_speed_mps + kBicycleFloorSpeedTolMps && intent_accel_mps2 < 0) return 0.0;
    return intent_accel_mps2;
}

double bicycle_center_accel_shift(const BicycleCommandConfig &config, double accel_mps2, double speed_mps,
                                  double steering_next_rad, double yaw_rate_radps) {
    const double speed_next = speed_mps + accel_mps2 * config.dt_s;
    const double yaw_rate_next = speed_next * std::tan(steering_next_rad) / config.wheel_base_m;
    const double yaw_accel_next = (yaw_rate_next - yaw_rate_radps) / config.dt_s;
    return config.rear_axle_to_center_m * (yaw_rate_next * yaw_rate_next + yaw_accel_next);
}

BicycleCommand bicycle_commands(const BicycleCommandConfig &config, double target_accel_mps2,
                                double target_steering_rad, double current_accel_mps2, double current_steering_rad,
                                double speed_mps, double yaw_rate_radps, bool stop_this_step) {
    const double accel_gain = bicycle_low_pass_gain(config.dt_s, config.accel_time_constant_s);
    const double steering_gain = bicycle_low_pass_gain(config.dt_s, config.steering_time_constant_s);
    double accel_cmd = target_accel_mps2;
    if (stop_this_step) accel_cmd = bicycle_low_pass_command(current_accel_mps2, -speed_mps / config.dt_s, accel_gain);
    const double accel_realised = bicycle_low_pass_response(current_accel_mps2, accel_cmd, accel_gain);
    if (config.center_accel_cap_mps2 > 0) {
        const double steering_next = bicycle_low_pass_response(current_steering_rad, target_steering_rad, steering_gain);
        const double shift =
            bicycle_center_accel_shift(config, accel_realised, speed_mps, steering_next, yaw_rate_radps);
        if (accel_realised > config.center_accel_cap_mps2 - shift) {
            accel_cmd = bicycle_low_pass_command(current_accel_mps2, config.center_accel_cap_mps2 - shift, accel_gain);
        }
    }
    const double floor_accel_mps2 = (config.min_speed_mps - speed_mps) / config.dt_s;
    // Python's max(a, b) keeps a unless b is larger: std::max's order
    accel_cmd = std::max(accel_cmd, bicycle_low_pass_command(current_accel_mps2, floor_accel_mps2, accel_gain));
    return {.accel_mps2 = accel_cmd, .steering_rate_radps = (target_steering_rad - current_steering_rad) / config.dt_s};
}

BicycleResponse bicycle_response(const BicycleCommandConfig &config, double current_accel_mps2,
                                 double accel_cmd_mps2, double speed_mps, double elapsed_s) {
    const double accel = bicycle_low_pass_response(current_accel_mps2, accel_cmd_mps2,
                                                   bicycle_low_pass_gain(elapsed_s, config.accel_time_constant_s));
    return {.accel_mps2 = accel, .speed_mps = speed_mps + accel * elapsed_s};
}

}  // namespace spc
