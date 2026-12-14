// The CARLA car against the jerk model around standstill: when the shadow ego holds the car on the brake, when it
// launches it, in which direction, and what acceleration the pedals are asked for. The port of the standstill logic
// of PufferDrive opengigaflow/ocean/cosim/carla/shadow_ego.py (`_plant_state`, `_integrate`, dynamics carla_pedals),
// with the reverse gear that the reference had in commit 73ffdcbb (`COSIM_PEDAL_REVERSE`) and removed in cda8d310.
// Plain functions of numbers, so the tests need no shadow env (tests/cosim/test_cosim_pedals.cpp).
//
// Why a hold at all: the jerk model (sim/drive/drive.h, the jerk dynamics) stops exactly at speed 0 with acceleration
// 0 when a speed changes its sign, and starts again from there. CARLA's car creeps instead: it never reads exactly 0,
// and its residual speed would be read by the jerk model as motion against the next launch, which cancels the launch.
// So a car slower than kPlantStandstillSpeedMps counts as standing: once it was braked there it is held on the full
// brake, reads exactly stopped and starts its acceleration again from zero.
//
// Without reverse (pedal_reverse false: the reference's behaviour at the port's commit, bit for bit) a standing car
// that is asked for a negative acceleration stays held, and a car that rolls backwards is stopped like a standing
// one. With reverse a negative acceleration launches the standing car backwards, a car faster than the standstill
// speed backwards counts as moving, and stopping from there holds the car as stopping from forward does.
//
// CARLA 1.0's car (PedalGains::squared_throttle; not in the reference) has functions of its own at the end. It stops
// smoothly, stays where it stands and follows small accelerations from a walking pace of 0.05 m/s on, but a standing one
// moves only with 0.34 m/s^2 and more. Released at every small request, as the car above is, it would start at that and
// be braked again all the time. A policy at a red light asks for such accelerations on most ticks: in the jerk model
// they move its car by millimetres. So while CARLA's car is held, the jerk model's own car goes on in its place: the
// shadow env is told the speed that car has reached. Once that is a speed CARLA's car can roll at, or the policy asks for
// what moves it anyway, CARLA's car is released.
#pragma once

namespace spc {

inline constexpr double kPlantStandstillSpeedMps = 0.1;  // shadow_ego.py STANDSTILL_SPEED_MPS

// What the standstill logic keeps from tick to tick.
struct PlantHold {
    bool standing = false;          // this tick's car is too slow to count as moving
    bool held = false;              // braked to a stop and kept on the brake until the policy asks to move
    double moving_direction = 1.0;  // +1 forward, -1 backwards: of the last motion
};

// What the shadow env is told about this tick's car.
struct PlantHoldReading {
    double intent_accel_mps2;  // the jerk integrator's acceleration to go on from (0 after a stop)
    bool reads_stopped;        // the car's velocity is written as exactly 0
    double told_speed_mps = 0.0;  // plant_hold_read_rolling only: the speed along the car's axis to write instead
};

// One tick's car before the shadow env's step. plant_speed_mps: CARLA's speed along the car's forward axis (negative
// backwards). intent_accel_mps2: the jerk integrator's acceleration after the last step. Updates hold.
PlantHoldReading plant_hold_read(PlantHold &hold, double plant_speed_mps, double intent_accel_mps2,
                                 bool pedal_reverse);

// What the pedal map is asked for (PedalMap::step's last three arguments).
struct PlantDrive {
    bool hold_standstill;       // the full brake, nothing else
    bool reverse;               // drive with the reverse gear
    double target_accel_mps2;   // along the car's forward axis
};

// One tick's pedals after the shadow env's step. accel_after_mps2: the jerk integrator's acceleration after this
// step. max_backward_speed_mps: the jerk model's reversing floor (SimCosimConstants::max_backward_speed, negative).
// dt: the shadow env's step (s).
//
// The speed floor (not in the reference, whose reverse had none): the jerk model clips the speed at
// max_backward_speed_mps and keeps the acceleration, so a policy that holds a negative acceleration backs up at the
// floor's speed there. CARLA's car would go on speeding up backwards, to speeds the policy never saw. So in reverse
// the pedals are asked for the acceleration the jerk model realises over one step from the car's speed,
// max(acceleration, (floor - speed) / dt): the policy's own far from the floor, zero at it, a braking beyond it.
PlantDrive plant_hold_drive(const PlantHold &hold, double plant_speed_mps, double accel_after_mps2, bool pedal_reverse,
                            double max_backward_speed_mps, double dt);

// ---- CARLA 1.0's car

// plant_hold_read for it. model_speed_mps: the jerk model's speed after the last step, which a held car is told
// (reads_stopped then says that the car is held: its measured motion is the jerk model's).
PlantHoldReading plant_hold_read_rolling(PlantHold &hold, double plant_speed_mps, double model_speed_mps,
                                         double intent_accel_mps2, bool pedal_reverse);

// plant_hold_drive for it. model_speed_after_mps and accel_after_mps2: the jerk model's after this step. The car is
// released at rolling_speed_mps, or at an acceleration of start_accel_mps2 in the direction it has started in
// (SquaredThrottleDrive). A moving car whose jerk model comes to a stop in this step (speed 0, and the acceleration with
// it) is asked for what stops it too: it would roll on with what speed it has left. Updates hold.
PlantDrive plant_hold_drive_rolling(PlantHold &hold, double plant_speed_mps, double model_speed_after_mps,
                                    double accel_after_mps2, double rolling_speed_mps, double start_accel_mps2,
                                    bool pedal_reverse, double max_backward_speed_mps, double dt);

}  // namespace spc
