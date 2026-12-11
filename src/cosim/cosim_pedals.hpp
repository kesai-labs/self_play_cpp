// Acceleration and steering targets -> CARLA's pedals and steer: the port of PufferDrive
// opengigaflow/ocean/cosim/carla/controller.py (PedalGains, PEDAL_GAINS_BY_BLUEPRINT, pedals, PedalMap). Constant
// gains per ego blueprint and per gear, measured open loop on a straight road; the policy is the only feedback loop.
//
// The reverse gear (not in the reference at the commit this port was made from; its `COSIM_PEDAL_REVERSE` of commit
// 73ffdcbb, removed in cda8d310, is what this follows): with CosimSettings::pedal_reverse the shadow ego
// (cosim_plant_hold.hpp) asks for it, and step() then maps the acceleration along the direction the car drives in
// through PedalGains::reverse and reports CARLA's `VehicleControl.reverse`. The reverse gains of both cars are
// measured here (2026-12-11, cosim_pedals.cpp), not the reference's.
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
    // What a released throttle brakes, per m/s of speed (1/s). 0: the reference's form, the holding throttle's worth
    // (every forward gear). Measured for the reverse gears, where it is the larger part of the tuning: at walking
    // speed the holding throttle's worth is 0.7 to 1.2 m/s^2 and the car brakes 0.5 m/s^2 per m/s, so a request to
    // slow down gently met neither pedal and the car rolled on (eval/cosim/README.md, "The reverse gear").
    double engine_braking_per_mps = 0.0;
};

inline constexpr int kReverseGear = -1;  // what CARLA reports as the gear while VehicleControl.reverse is set

struct PedalGains {
    std::vector<GearGains> gears;     // forward gear 1, 2, ...
    GearGains reverse;                // the reverse gear: speeds are backward speeds (positive), 0 to 2 m/s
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

// pedals: (throttle, brake) for a target acceleration in one gear. Acceleration and speed are along the direction the
// gear drives in.
std::array<double, 2> pedals(const GearGains &gear, double max_engine_braking_mps2, double brake_per_mps2,
                             bool shifting, double target_accel_mps2, double speed_mps);

class PedalMap {
  public:
    explicit PedalMap(PedalGains gains) : gains_(std::move(gains)) {}

    // CARLA's response to the previous tick's command, for stats().
    void observe(double speed_mps, double yaw_rate_radps, double tick_dt);
    // One tick -> (steer, throttle, brake). Speed and acceleration along the car's forward axis, curvature positive
    // to the right like CARLA's steer, gear as CARLA reports it (1.. forward, 0 while shifting, kReverseGear in
    // reverse). reverse: drive with the reverse gear (the caller sets VehicleControl.reverse with it, unless
    // hold_standstill): the throttle then pushes backwards and the brake supplies a positive acceleration. Throws for
    // a forward gear the gains do not have (the reference's IndexError).
    std::array<double, 3> step(double target_accel_mps2, double target_curvature_per_m, double speed_mps, int gear,
                               bool hold_standstill, bool reverse);
    // How far the gains are off, as the reference's dict repr (the route summary line): the reverse gear is gear -1
    // of 'accel_bias_by_gear_mps2', and a route that backed up has 'yaw_rate_gain_reverse' too (not in the reference:
    // realised over commanded yaw rate on the ticks faster than 0.5 m/s backwards; 1 = the steer turns the car
    // backwards as the forward gains say, a negative value = the wrong way).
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
    std::vector<std::array<double, 2>> reverse_yaw_rate_rows_;  // the same on the ticks driven backwards
};

}  // namespace spc
