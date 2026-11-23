// The Leaderboard 1.0 criteria for the telemetry's carla_* columns, recomputed in the policy server from what the
// Leaderboard 1.0 agent observes in CARLA each tick: the port of PufferDrive
// opengigaflow/ocean/cosim/carla/lb1/ground_truth.py (LeaderboardOneGroundTruth). Diagnostics only: the leaderboard's
// own result.json is the score.
#pragma once

#include "cosim/cosim_bridge.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace spc {

// One tick's ego state as the agents send it (shadow_ego.py ACTOR_STATE): x, y, z, yaw (deg), vx, vy, vz, angular
// velocity z (deg/s), accel x, accel y; CARLA frame.
using CarlaActorState = std::array<double, 10>;

// The agent's per-tick observation: the collisions since the last tick (actor type ids) and the ego's lane situation
// [driving distance, driving width, parking distance (-1: none), parking width, lane yaw (deg), is junction].
struct LeaderboardOneObservation {
    std::vector<std::string> collisions;
    std::array<double, 6> lane{};
};

struct InfractionFlags {
    double collision = 0.0, offroad = 0.0, red_light = 0.0, stop_sign = 0.0;
};

class LeaderboardOneGroundTruth {
  public:
    LeaderboardOneGroundTruth(const std::vector<CarlaLightGeometry> &lights,
                              const std::vector<CarlaStopSignGeometry> &stop_signs, double ego_extent_x);
    // The flags that fired this tick (1.0) from the ego state, the light states (id -> CARLA state name) and the
    // observation.
    InfractionFlags update(const CarlaActorState &ego, const std::map<int64_t, std::string> &light_states,
                           const LeaderboardOneObservation &observation);

  private:
    struct StopLine {
        std::array<double, 2> lane_forward, left, right;
    };
    struct LightLines {
        int64_t id;
        std::array<double, 2> trigger;
        std::vector<StopLine> lines;
    };
    struct StopSign {
        std::array<double, 2> center, extent;
    };

    bool ran_red_light(const CarlaActorState &ego, const std::map<int64_t, std::string> &light_states);
    bool affected_by_stop_sign(const CarlaActorState &ego, const StopSign &sign) const;
    bool ran_stop_sign(const CarlaActorState &ego, const std::array<double, 6> &lane);
    static bool outside_lanes(const CarlaActorState &ego, const std::array<double, 6> &lane);

    std::vector<LightLines> lights_;  // the lights in the order of the route's geometry
    std::vector<StopSign> stop_signs_;
    double ego_extent_x_;
    std::optional<int64_t> last_red_light_id_;
    std::optional<StopSign> target_stop_sign_;
    bool stop_completed_ = false;
    bool affected_by_stop_ = false;
};

// shadow_ego.py ego_speed_from_state: |(vx, vy, vz)|, as the leaderboard criteria read the speed.
double carla_ego_speed(const CarlaActorState &state);

}  // namespace spc
