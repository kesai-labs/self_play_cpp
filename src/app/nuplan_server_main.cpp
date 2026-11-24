// spc_nuplan_server: the nuPlan planner's server (src/cosim/README.md), one process per scenario:
//
//   spc_nuplan_server --checkpoint <run>/final_model.safetensors --socket-fd <fd> --scenario-tag <scenario token>
//   spc_nuplan_server --check-settings '<the planner's settings as JSON>'
//
// The planner (eval/cosim/nuplan_planner.py) starts it with a socket it inherits and sends the scenario's messages
// (the protocol is written out there). --check-settings checks the planner's settings with the reference planner's
// messages (the planner runs it once per process when it is built, before any scenario). Exit code 0 when the
// scenario finished or the planner closed the connection, 1 on any error (the message on stderr, and to the planner).
#include "cosim/nuplan_server.hpp"

#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <unistd.h>

namespace {

struct Arguments {
    std::string checkpoint, scenario_tag, check_settings;
    int socket_fd = -1;
};

std::expected<Arguments, std::string> parse_arguments(int argc, char **argv) {
    Arguments arguments;
    for (int i = 1; i < argc; ++i) {
        std::string_view option = argv[i];
        std::string value;
        if (const size_t equals = option.find('='); equals != std::string_view::npos && option.starts_with("--")) {
            value = std::string(option.substr(equals + 1));
            option = option.substr(0, equals);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            return std::unexpected(std::format("{} needs a value", option));
        }
        if (option == "--checkpoint") {
            arguments.checkpoint = value;
        } else if (option == "--scenario-tag") {
            arguments.scenario_tag = value;
        } else if (option == "--check-settings") {
            arguments.check_settings = value;
        } else if (option == "--socket-fd") {
            char *end = nullptr;
            const long fd = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end != '\0' || fd < 0) return std::unexpected("--socket-fd: an integer");
            arguments.socket_fd = static_cast<int>(fd);
        } else {
            return std::unexpected(std::format("unknown option {}", option));
        }
    }
    if (!arguments.check_settings.empty()) return arguments;
    if (arguments.checkpoint.empty() || arguments.scenario_tag.empty() || arguments.socket_fd < 0) {
        return std::unexpected("usage: spc_nuplan_server --checkpoint <model file> --socket-fd <fd> --scenario-tag "
                               "<tag> | --check-settings <settings JSON>");
    }
    return arguments;
}

}  // namespace

int main(int argc, char **argv) {
    auto arguments = parse_arguments(argc, argv);
    if (!arguments) {
        std::println(stderr, "[nuplan_server] {}", arguments.error());
        return 1;
    }
    if (!arguments->check_settings.empty()) {
        auto parsed = spc::json_parse(arguments->check_settings);
        if (!parsed) {
            std::println(stderr, "settings: {}", spc::json_format_parse_error(parsed.error()));
            return 1;
        }
        if (auto settings = spc::nuplan_settings_from_json(*parsed); !settings) {
            std::println(stderr, "{}", settings.error());
            return 1;
        }
        return 0;
    }
    auto served = spc::nuplan_serve(arguments->socket_fd, arguments->checkpoint);
    ::close(arguments->socket_fd);
    if (!served) {
        std::println(stderr, "[nuplan_server] {} error: {}", arguments->scenario_tag, served.error());
        return 1;
    }
    std::fflush(stdout);
    return 0;
}
