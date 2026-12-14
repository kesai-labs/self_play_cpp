// spc_cosim_server: the CARLA leaderboard agents' policy server (src/cosim/README.md), the C++ replacement of the
// reference's opengigaflow/ocean/cosim/carla/lb1/policy_server.py with the same command line:
//
//   spc_cosim_server --checkpoint <run>/final_model.safetensors --socket-fd <fd> --route-tag <tag>
//   spc_cosim_server --checkpoint <run>/final_model.safetensors --print-settings
//
// --print-settings (what the job scripts record in run_info.txt, as they did with the reference's ShadowEgo): checks
// the COSIM_* settings against the run and prints "<setting> <value>" for each of shadow_ego.py's COSIM_EVAL_DEFAULTS,
// the environment's text or the default.
// The agent starts one per route with a socket it inherits (fd); the options of the shadow env come from the
// COSIM_* environment variables (src/cosim/cosim_shadow.hpp CosimSettings). Exit code 0 when the route finished or
// the agent closed the connection, 1 on any error (the message on stderr).
#include "cosim/cosim_server.hpp"
#include "env/env_config.hpp"

#include <cctype>
#include <cstdlib>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {

struct Arguments {
    std::string checkpoint, route_tag;
    int socket_fd = -1;
    bool print_settings = false;
};

// the 8 CARLA towns of this repository (maps/carla, resolve_resource_path)
std::string default_town_bin_dir() { return spc::resolve_resource_path("maps/carla"); }

std::expected<Arguments, std::string> parse_arguments(int argc, char **argv) {
    Arguments arguments;
    for (int i = 1; i < argc; ++i) {
        std::string_view option = argv[i];
        if (option == "--print-settings") {
            arguments.print_settings = true;
            continue;
        }
        std::string value;
        if (const size_t equals = option.find('='); equals != std::string_view::npos) {
            value = std::string(option.substr(equals + 1));
            option = option.substr(0, equals);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            return std::unexpected(std::format("{} needs a value", option));
        }
        if (option == "--checkpoint") {
            arguments.checkpoint = value;
        } else if (option == "--route-tag") {
            arguments.route_tag = value;
        } else if (option == "--socket-fd") {
            char *end = nullptr;
            const long fd = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end != '\0' || fd < 0) return std::unexpected("--socket-fd: an integer");
            arguments.socket_fd = static_cast<int>(fd);
        } else {
            return std::unexpected(std::format("unknown option {}", option));
        }
    }
    if (arguments.print_settings && !arguments.checkpoint.empty()) return arguments;
    if (arguments.checkpoint.empty() || arguments.route_tag.empty() || arguments.socket_fd < 0) {
        return std::unexpected("usage: spc_cosim_server --checkpoint <model file> --socket-fd <fd> --route-tag <tag> | "
                               "--checkpoint <model file> --print-settings");
    }
    return arguments;
}

}  // namespace

int main(int argc, char **argv) {
    auto arguments = parse_arguments(argc, argv);
    if (!arguments) {
        std::println(stderr, "[policy_server] {}", arguments.error());
        return 1;
    }
    if (arguments->print_settings) {
        auto settings = spc::cosim_settings_from_environment(default_town_bin_dir());
        auto shadow = settings ? spc::ShadowEgo::create(arguments->checkpoint, "settings", *settings)
                               : std::expected<std::unique_ptr<spc::ShadowEgo>, std::string>(
                                     std::unexpected(settings.error()));
        if (!shadow) {
            std::println(stderr, "[policy_server] error: {}", shadow.error());
            return 1;
        }
        // shadow_ego.py COSIM_EVAL_DEFAULTS, in its order
        const std::pair<const char *, std::string> defaults[] = {
            {"COSIM_MAX_SPEED_MPS", "30"},       {"COSIM_ZERO_PARTNER_STOPPED_TIME", "1"},
            {"COSIM_VRU_SIZE_PAD_M", "0.8"},     {"COSIM_OBS_SLOTS_PARTNERS_N", "40"},
            {"COSIM_PEDAL_YELLOW_MARGIN", "1"},  {"COSIM_PEDAL_REVERSE", "0"},
            {"COSIM_SLIP_FORWARD_ONLY", "0"},    // ours; 0: the reference's travel heading at every speed
            {"COSIM_STOP_SIGN_LANE_LINES", "0"},  // ours; 0: the reference's lines as wide as the trigger volumes
            {"COSIM_BRAKE_LIMIT_MPS2", ""},      // ours; empty: the reference's 5 m/s^2
            {"COSIM_STEER_LIMIT_RAD", ""},       // ours; empty: the reference's 0.55 rad
            {"COSIM_LATERAL_LIMIT_MPS2", ""},    // ours; empty: the reference's 4 m/s^2
            {"COSIM_ACCEL_LIMIT_MPS2", ""},      // ours; empty: the reference's C_acc 1, 2.5 m/s^2
            {"COSIM_GOAL_RADIUS_M", "10"},       // ours; unset: the reference's (cosim_env.cpp kCleanEvalOverrides)
            {"COSIM_ROUTE_GOAL_LANES", "0"},     // ours; 0: the reference's lane nearest to each route goal
            {"COSIM_GATE_GOAL_RADIUS_M", ""},    // ours; empty: no turn gates, as in the reference
            {"COSIM_TWO_WHEELER_SIZE_PAD_M", "0"},  // ours; the reference pads a two-wheeler as a walker (0.8)
            // ours; unset: the reference's (cosim_env.hpp)
            {"COSIM_PERCEIVED_SIZE_MARGIN_M", std::format("{:g}", spc::kCosimPerceivedSizeMarginM)},
            {"COSIM_STANDSTILL_JERK_DEADBAND_MPS3", std::format("{:g}", spc::kCosimStandstillJerkDeadbandMps3)},
            {"COSIM_TOWN_BIN_DIR", default_town_bin_dir()},
        };
        for (const auto &[name, fallback] : defaults) {
            std::string setting = std::string(name).substr(std::string("COSIM_").size());
            for (char &character : setting) character = static_cast<char>(std::tolower(character));
            const char *value = std::getenv(name);
            std::println("{} {}", setting, value != nullptr ? std::string(value) : fallback);
        }
        return 0;
    }
    auto run = [&]() -> std::expected<void, std::string> {
        auto settings = spc::cosim_settings_from_environment(default_town_bin_dir());
        if (!settings) return std::unexpected(settings.error());
        auto shadow = spc::ShadowEgo::create(arguments->checkpoint, arguments->route_tag, *settings);
        if (!shadow) return std::unexpected(shadow.error());
        return spc::cosim_serve(arguments->socket_fd, **shadow);
    };
    auto served = run();
    ::close(arguments->socket_fd);
    if (!served) {
        std::println(stderr, "[policy_server] error: {}", served.error());
        return 1;
    }
    return 0;
}
