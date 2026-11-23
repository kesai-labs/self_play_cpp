// Acceleration and steering targets -> CARLA's pedals and steer: the port of PufferDrive
// opengigaflow/ocean/cosim/carla/controller.py (PedalGains, PEDAL_GAINS_BY_BLUEPRINT, pedals, PedalMap). Constant
// gains per ego blueprint and per gear, measured open loop on a straight road; the policy is the only feedback loop.
#pragma once

#include <array>
#include <expected>
#include <string>
#include <vector>

namespace spc {

struct GearGains {
    std::vector<double> speeds_mps;                // where the automatic gearbox uses the gear
    std::vector<double> throttle_holding_speed;    // at those speeds
    std::vector<double> accel_per_throttle_mps2;
};

struct PedalGains {
    std::vector<GearGains> gears;     // forward gear 1, 2, ...
    double gear_shift_seconds;        // no drive for this long while the gearbox shifts
    double max_engine_braking_mps2;   // the brake starts beyond this even in a gear that brakes harder
    double brake_per_mps2;
    double curvature_per_steer_at_rest;
    double curvature_per_steer_per_mps;
    double rear_axle_to_center_m;     // the car turns about its rear axle
};

// pedal_gains_for: the measured gains of an ego blueprint ("vehicle.lincoln.mkz_2020", "vehicle.lincoln.mkz2017");
// another blueprint is refused with the reference's message.
std::expected<PedalGains, std::string> pedal_gains_for(const std::string &blueprint);

// pedals: (throttle, brake) for a target acceleration in one gear.
std::array<double, 2> pedals(const GearGains &gear, double max_engine_braking_mps2, double brake_per_mps2,
                             bool shifting, double target_accel_mps2, double speed_mps);

class PedalMap {
  public:
    explicit PedalMap(PedalGains gains) : gains_(std::move(gains)) {}

    // CARLA's response to the previous tick's command, for stats().
    void observe(double speed_mps, double yaw_rate_radps, double tick_dt);
    // One tick -> (steer, throttle, brake). Speed and acceleration along the car's forward axis, curvature positive
    // to the right like CARLA's steer, gear as CARLA reports it (1.. forward, 0 while shifting). Throws for a gear the
    // gains do not have (the reference's IndexError).
    std::array<double, 3> step(double target_accel_mps2, double target_curvature_per_m, double speed_mps, int gear,
                               bool hold_standstill);
    // How far the gains are off, as the reference's dict repr (the route summary line).
    std::string stats() const;

    const PedalGains &gains() const { return gains_; }
    int engaged_gear() const { return engaged_gear_; }

  private:
    struct Command {
        double target_accel_mps2, target_curvature_per_m, speed_mps, brake;
        int gear;
    };
    PedalGains gains_;
    int engaged_gear_ = 1;
    bool has_command_ = false;
    Command command_{};
    std::vector<std::array<double, 4>> accel_rows_;     // target, realised, brake, gear
    std::vector<std::array<double, 2>> yaw_rate_rows_;  // target, realised
};

}  // namespace spc
