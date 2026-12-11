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

}  // namespace spc
