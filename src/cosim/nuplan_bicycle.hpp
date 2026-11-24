// Commands for nuPlan's kinematic bicycle model (the ego plant behind CaRL's one_stage_controller): the port of
// PufferDrive opengigaflow/ocean/cosim/nuplan_bicycle.py, in float64 with the reference's operation order, so every
// result has the reference's bits (tests/cosim/test_nuplan_bicycle.cpp holds cases computed by the reference).
//
// The devkit's model low-passes both commands with the gain dt / (dt + tau) (tau 0.2 s for the acceleration, 0.05 s
// for the steering angle) and has neither a speed floor nor a stop snap. The planner therefore commands what makes
// the model land where the shadow env's jerk integrator wants it: the target acceleration (or the one that stops it
// this step, or the one the centre-acceleration cap allows), never below the one that keeps the speed on the floor,
// and the steering rate that reaches the target angle in one step.
#pragma once

#include <expected>
#include <string>

namespace spc {

inline constexpr double kDevkitAccelTimeConstantS = 0.2;      // DEVKIT_ACCEL_TIME_CONSTANT_S
inline constexpr double kDevkitSteeringTimeConstantS = 0.05;  // DEVKIT_STEERING_TIME_CONSTANT_S
inline constexpr double kBicycleFloorSpeedTolMps = 1e-6;      // FLOOR_SPEED_TOL_MPS: the floor lands up to rounding

// BicycleCommandConfig (a frozen dataclass there; bicycle_config_check holds its __post_init__ checks).
struct BicycleCommandConfig {
    double dt_s = 0.0;                 // the planning step (the scenario's database_interval)
    double min_speed_mps = 0.0;        // floor on the model's next speed; 0 = CaRL's no-reverse driving
    double accel_time_constant_s = kDevkitAccelTimeConstantS;
    double steering_time_constant_s = kDevkitSteeringTimeConstantS;
    double center_accel_cap_mps2 = 0.0;  // cap on the devkit's centre acceleration; 0 = off
    double wheel_base_m = 0.0;
    double rear_axle_to_center_m = 0.0;
};

// The dataclass's checks, with its messages.
std::expected<void, std::string> bicycle_config_check(const BicycleCommandConfig &config);

double bicycle_low_pass_gain(double dt_s, double time_constant_s);                // dt / (dt + tau)
double bicycle_low_pass_response(double current, double command, double gain);   // where the model lands
double bicycle_low_pass_command(double current, double target, double gain);     // the command that lands on target

// Drive zeroes the acceleration when the car stops; on the floor a negative intent would wind down to the clip while
// the speed never moves, a state the policy never saw.
double bicycle_floor_clamped_intent_accel(const BicycleCommandConfig &config, double speed_mps,
                                          double intent_accel_mps2);

// What the devkit adds to the rear-axle acceleration at the vehicle centre after one model step:
// rear_axle_to_center * (yaw_rate_next^2 + yaw_accel_next).
double bicycle_center_accel_shift(const BicycleCommandConfig &config, double accel_mps2, double speed_mps,
                                  double steering_next_rad, double yaw_rate_radps);

struct BicycleCommand {
    double accel_mps2 = 0.0;          // the ActionTrajectory's acceleration command
    double steering_rate_radps = 0.0;  // its steering-rate command
};

// bicycle_commands: stop_this_step (the shadow env snapped to zero speed) lands the model on zero too.
BicycleCommand bicycle_commands(const BicycleCommandConfig &config, double target_accel_mps2,
                                double target_steering_rad, double current_accel_mps2, double current_steering_rad,
                                double speed_mps, double yaw_rate_radps = 0.0, bool stop_this_step = false);

struct BicycleResponse {
    double accel_mps2 = 0.0;
    double speed_mps = 0.0;
};

// bicycle_response: the acceleration and speed the devkit model reaches after elapsed_s under the command (the
// planner's tracking guard).
BicycleResponse bicycle_response(const BicycleCommandConfig &config, double current_accel_mps2,
                                 double accel_cmd_mps2, double speed_mps, double elapsed_s);

}  // namespace spc
