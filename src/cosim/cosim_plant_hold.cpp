#include "cosim/cosim_plant_hold.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace spc {

PlantHoldReading plant_hold_read(PlantHold &hold, double plant_speed_mps, double intent_accel_mps2,
                                 bool pedal_reverse) {
    // without reverse a car that rolls backwards is stopped like a standing one
    const double backward_standstill_mps =
        pedal_reverse ? kPlantStandstillSpeedMps : std::numeric_limits<double>::infinity();
    hold.standing = -backward_standstill_mps < plant_speed_mps && plant_speed_mps < kPlantStandstillSpeedMps;
    bool reads_stopped = false;
    if (!hold.standing) {
        hold.held = false;
        hold.moving_direction = std::copysign(1.0, plant_speed_mps);
    } else {
        const bool braked_to_a_stop = !hold.held && intent_accel_mps2 * hold.moving_direction <= 0.0;
        if (braked_to_a_stop || (intent_accel_mps2 < 0.0 && !pedal_reverse)) {
            // like the jerk model's, the acceleration starts again from zero; without reverse it cannot go below
            hold.held = true;
            intent_accel_mps2 = 0.0;
        }
        // held, or creeping against the launch: the jerk model would read that as a stop and cancel the launch
        reads_stopped = plant_speed_mps * intent_accel_mps2 <= 0.0;
    }
    return {intent_accel_mps2, reads_stopped};
}

PlantDrive plant_hold_drive(const PlantHold &hold, double plant_speed_mps, double accel_after_mps2, bool pedal_reverse,
                            double max_backward_speed_mps, double dt) {
    const bool launch_backwards = hold.standing && accel_after_mps2 < 0.0;
    const bool reverse = pedal_reverse && (launch_backwards || (!hold.standing && plant_speed_mps < 0.0));
    const bool hold_standstill = hold.held && (accel_after_mps2 == 0.0 || (launch_backwards && !pedal_reverse));
    double target_accel_mps2 = accel_after_mps2;
    if (reverse) {
        target_accel_mps2 = std::max(accel_after_mps2, (max_backward_speed_mps - plant_speed_mps) / dt);
    }
    return {hold_standstill, reverse && !hold_standstill, target_accel_mps2};
}

PlantHoldReading plant_hold_read_rolling(PlantHold &hold, double plant_speed_mps, double model_speed_mps,
                                         double intent_accel_mps2, bool pedal_reverse) {
    const double backward_standstill_mps =
        pedal_reverse ? kPlantStandstillSpeedMps : std::numeric_limits<double>::infinity();
    hold.standing = -backward_standstill_mps < plant_speed_mps && plant_speed_mps < kPlantStandstillSpeedMps;
    if (!hold.standing) {
        hold.held = false;
        hold.moving_direction = std::copysign(1.0, plant_speed_mps);
        return {intent_accel_mps2, false, plant_speed_mps};
    }
    if (!hold.held) {
        // a start goes on; a car that slows down, or whose start the policy gives up, is braked to a stop, from where the
        // jerk model's acceleration starts again from zero
        if (intent_accel_mps2 * hold.moving_direction > 0.0) return {intent_accel_mps2, false, plant_speed_mps};
        hold.held = true;
        return {0.0, true, 0.0};
    }
    if (!pedal_reverse && (intent_accel_mps2 < 0.0 || model_speed_mps < 0.0)) return {0.0, true, 0.0};
    return {intent_accel_mps2, true, model_speed_mps};
}

PlantDrive plant_hold_drive_rolling(PlantHold &hold, double plant_speed_mps, double model_speed_after_mps,
                                    double accel_after_mps2, double rolling_speed_mps, double start_accel_mps2,
                                    bool pedal_reverse, double max_backward_speed_mps, double dt) {
    if (hold.held) {
        const double direction = std::copysign(1.0, model_speed_after_mps != 0.0 ? model_speed_after_mps : accel_after_mps2);
        const bool rolls = std::fabs(model_speed_after_mps) >= rolling_speed_mps ||
                           accel_after_mps2 * direction >= start_accel_mps2;
        if (!rolls || (direction < 0.0 && !pedal_reverse)) return {true, false, accel_after_mps2};
        hold.held = false;
        hold.moving_direction = direction;
    }
    const bool reverse = pedal_reverse && (hold.standing ? hold.moving_direction < 0.0 : plant_speed_mps < 0.0);
    double target_accel_mps2 = accel_after_mps2;
    // the jerk model's car comes to its stop within this step, where its acceleration is 0 again: CARLA's stops with it
    if (!hold.standing && model_speed_after_mps == 0.0) target_accel_mps2 = -plant_speed_mps / dt;
    if (reverse) target_accel_mps2 = std::max(target_accel_mps2, (max_backward_speed_mps - plant_speed_mps) / dt);
    return {false, reverse, target_accel_mps2};
}

}  // namespace spc
