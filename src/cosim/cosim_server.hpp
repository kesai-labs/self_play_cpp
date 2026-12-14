// The policy server of the CARLA leaderboard agents: the port of PufferDrive
// opengigaflow/ocean/cosim/carla/lb1/policy_server.py (serve) and lb1_protocol.py. One process per route, started by
// the agent with a socket it inherits; length-prefixed JSON messages, one request and one reply per CARLA tick:
//   server -> client  {"type": "config", "partner_slots", "partner_max_abs_dz_m", "light_probe_steps_m"}
//   client -> server  {"type": "init", "route": CosimRoute}                    -> {"type": "ready"}
//   client -> server  {"type": "tick", "snapshot": CosimSnapshot, "ground_truth": LeaderboardOneObservation or null}
//                                           -> {"type": "control", "control": [steer, throttle, brake], "reverse": bool}
//     ("reverse": carla.VehicleControl.reverse, true only with COSIM_PEDAL_REVERSE=1; not in the reference's protocol;
//      nor is the snapshot's "ego_road_slope", which Leaderboard 2.1's agent sends and CARLA 1.0's car needs)
//   client -> server  {"type": "finish"}                                        -> {"type": "done"}
// The agents of Leaderboard 1.0 and 2.1 send ground-truth observations (the telemetry's carla_* columns are computed here,
// LeaderboardOneGroundTruth); the Leaderboard 2.0 agent computes its flags with CaRL's criteria itself and sends them
// as "carla_flags": {"collision", "offroad", "red_light", "stop_sign"} (not in the reference: there that agent ran
// the shadow env in its own process).
#pragma once

#include "cosim/cosim_shadow.hpp"
#include "io/json.hpp"

#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace spc {

// lb1_protocol.py: a 4-byte big-endian length, then the UTF-8 JSON; messages up to 256 MiB.
inline constexpr size_t kLb1MaxMessageBytes = 256u * 1024u * 1024u;
// The next message's text, nullopt once the peer closed the connection between messages.
std::expected<std::optional<std::string>, std::string> lb1_receive(int fd);
std::expected<void, std::string> lb1_send(int fd, std::string_view json_text);

// The messages' payloads (the agents' dict layouts; numbers may be JSON integers or floats).
std::expected<CosimRoute, std::string> cosim_route_from_json(const JsonValue &route);
std::expected<CosimSnapshot, std::string> cosim_snapshot_from_json(const JsonValue &snapshot);
std::expected<LeaderboardOneObservation, std::string> lb1_observation_from_json(const JsonValue &observation);
std::expected<InfractionFlags, std::string> infraction_flags_from_json(const JsonValue &flags);

// policy_server.py serve: the handshake, then messages until "finish" or the client closes the connection.
std::expected<void, std::string> cosim_serve(int fd, ShadowEgo &shadow);

}  // namespace spc
