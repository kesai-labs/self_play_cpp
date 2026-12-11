// Development tool: a route a leaderboard agent recorded (COSIM_RECORD_DIR: <tag>.messages.jsonl, .replies.jsonl)
// through the C++ shadow ego with the reference server's actions in place of the network, compared reply by reply.
// With the reference's own actions every pedal command must be the reference server's bit for bit: what is left
// between the two servers is then only the network's float32 rounding (src/cosim/README.md).
//
//   cosim_recording_probe <messages.jsonl> <replies.jsonl> <actions.f32> <model.safetensors>
//
// actions.f32: the reference server's actions, float32 [ticks][2] (the raw_action chunk of its COSIM_OBS_HTML replay
// of the same route). The COSIM_* settings come from the environment, as for spc_cosim_server: set them as the
// recorded run had them (its run_info.txt). A run of the reference server, whose run_info.txt has no line
// two_wheeler_size_pad_m, padded two-wheelers as walkers: COSIM_TWO_WHEELER_SIZE_PAD_M=0.8 (this server's default
// is 0 since 2026-12-11). Exit code 0 when every reply matched.
#include "cosim/cosim_server.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <print>
#include <sstream>

namespace {

std::vector<std::string> lines_of(const std::string &path) {
    std::ifstream file(path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 5) {
        std::println(stderr, "usage: cosim_recording_probe <messages.jsonl> <replies.jsonl> <actions.f32> <model>");
        return 2;
    }
    std::ifstream action_file(argv[3], std::ios::binary);
    const std::vector<char> action_bytes((std::istreambuf_iterator<char>(action_file)), std::istreambuf_iterator<char>());
    std::vector<float> actions(action_bytes.size() / sizeof(float));
    std::memcpy(actions.data(), action_bytes.data(), actions.size() * sizeof(float));
    std::vector<std::array<double, 3>> replies;
    for (const std::string &line : lines_of(argv[2])) {
        auto reply = spc::json_parse(line);
        if (!reply) return 2;
        const spc::JsonValue *control = spc::json_find(*reply, "control");
        if (control == nullptr) continue;
        replies.push_back({control->array_items[0].number_value, control->array_items[1].number_value,
                           control->array_items[2].number_value});
    }
    auto settings = spc::cosim_settings_from_environment(std::string(SPC_REPO_ROOT) + "/maps/carla");
    if (!settings) {
        std::println(stderr, "{}", settings.error());
        return 2;
    }
    size_t tick = 0;
    auto shadow = spc::ShadowEgo::create(argv[4], "probe", *settings, [&](std::span<const float>, bool) {
        spc::CosimPolicyStep step;
        step.action = {actions.at(2 * tick), actions.at(2 * tick + 1)};
        step.probs.assign(12, 0.0f);
        return step;
    });
    if (!shadow) {
        std::println(stderr, "{}", shadow.error());
        return 2;
    }
    std::optional<spc::LeaderboardOneGroundTruth> ground_truth;
    size_t mismatches = 0;
    for (const std::string &line : lines_of(argv[1])) {
        auto message = spc::json_parse(line);
        if (!message) return 2;
        const std::string type = spc::json_find(*message, "type")->string_value;
        if (type == "init") {
            auto route = spc::cosim_route_from_json(*spc::json_find(*message, "route"));
            if (!route || !(*shadow)->init_route(*route)) {
                std::println(stderr, "init failed");
                return 2;
            }
            if (route->ground_truth) ground_truth.emplace(route->lights, route->stop_signs, route->ego.extent[0]);
        } else if (type == "tick") {
            auto snapshot = spc::cosim_snapshot_from_json(*spc::json_find(*message, "snapshot"));
            if (!snapshot) return 2;
            auto result = (*shadow)->step(*snapshot);
            if (!result) {
                std::println(stderr, "tick {}: {}", tick, result.error());
                return 2;
            }
            if (tick >= replies.size()) {
                std::println(stderr, "more ticks than recorded replies");
                return 2;
            }
            if (result->control != replies[tick]) {
                if (mismatches < 5) {
                    std::println("tick {}: C++ ({}, {}, {}), recorded ({}, {}, {})", tick, result->control[0],
                                 result->control[1], result->control[2], replies[tick][0], replies[tick][1],
                                 replies[tick][2]);
                }
                ++mismatches;
            }
            ++tick;
        } else if (type == "finish") {
            if (!(*shadow)->finish()) return 2;
        }
    }
    std::println("{} ticks, {} replies differ from the recorded ones", tick, mismatches);
    return mismatches == 0 ? 0 : 1;
}
