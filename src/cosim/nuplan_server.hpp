// The nuPlan planner's server (spc_nuplan_server, src/app/nuplan_server_main.cpp): one process per scenario, started
// by the Python planner (eval/opengigaflow/ocean/cosim/nuplan/planner.py) with a socket it inherits; lb1_protocol's
// framing (cosim_server.hpp lb1_receive / lb1_send). The messages are messages.py's (the protocol is written out
// there): config, setup, [registration], init, step ... step, finish; any failure answers {"type": "error",
// "message"} and ends the server. Not in the reference, whose planner ran everything in nuPlan's process.
#pragma once

#include "cosim/nuplan_planner.hpp"
#include "io/json.hpp"

#include <expected>
#include <optional>
#include <string>

namespace spc {

// No message for this long: the planner is gone without closing the socket (nuPlan keeps failed runners referenced).
inline constexpr int kNuplanServerIdleTimeoutS = 3600;

// The messages' payloads (messages.py's layouts; numbers may be JSON integers or floats).
std::expected<NuplanPlannerSettings, std::string> nuplan_settings_from_json(const JsonValue &settings);
std::expected<NuplanScenario, std::string> nuplan_scenario_from_json(const JsonValue &scenario);
std::expected<NuplanEgoState, std::string> nuplan_ego_from_json(const JsonValue &ego);
std::expected<NuplanInit, std::string> nuplan_init_from_json(const JsonValue &init);
std::expected<NuplanStepInput, std::string> nuplan_step_from_json(const JsonValue &step);

// The message loop of one scenario: model_path is the run's model file; policy: nullopt = the run's network.
// Returns once the scenario finished or the planner closed the socket; an error has been answered to the planner
// (best effort) when it is returned.
std::expected<void, std::string> nuplan_serve(int fd, const std::string &model_path,
                                              std::optional<CosimPolicyFunction> policy = std::nullopt);

}  // namespace spc
