// Development tool: recorded AlpaSim rollouts through the C++ driver in goal mode alpasim_route with a run's own
// network, open loop: the ego's poses, the actors and the routes are the logged run's, the driver's integrator state
// follows its own commands. Per rollout it prints how far the commands are from the ones the logged driver sent (the
// trace's "return" lines) and, where <scene>.expected.txt lies beside the trace, from the reference teacher's on the
// CPU (tools/make_alpasim_route_goldens.py). With the logged run's weights and bins both are the networks' float32
// rounding (PyTorch on a GPU, PyTorch on the CPU, this trainer's forward): what is left between this driver and the
// one that produced the log (src/cosim/README.md, "AlpaSim").
//
//   alpasim_trace_probe <final_model.safetensors> <bins dir> <scene>.trace.jsonl.gz [<scene>.trace.jsonl.gz ...]
//
// The traces: tools/alpasim_asl_trace.py from a run's rollout.asl logs. The driver's settings are the evaluation's
// (goal radius 2 m, VRU pad 0.8 m, partner split 7 m, init_step 17). Exit code 0 when every rollout was driven.
#include "config/trainer_config.hpp"
#include "cosim/alpasim_driver.hpp"
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_policy.hpp"
#include "env/env_config.hpp"
#include "eval/eval_config.hpp"
#include "tests/cosim/alpasim_trace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <print>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

// The largest and the mean distance of the commands from a reference's, and how many ticks had one.
struct Deviation {
    double steering_max = 0.0, steering_sum = 0.0, accel_max = 0.0, accel_sum = 0.0;
    int ticks = 0, first_accel_over = -1;  // the first tick whose acceleration is more than 0.01 m/s^2 off

    void add(int tick, const spc::AlpasimCommand &command, const std::array<double, 2> &reference) {
        const double steering = std::fabs(command.steering_rad - reference[0]);
        const double accel = std::fabs(command.accel_mps2 - reference[1]);
        steering_max = std::max(steering_max, steering);
        accel_max = std::max(accel_max, accel);
        steering_sum += steering;
        accel_sum += accel;
        if (accel > 0.01 && first_accel_over < 0) first_accel_over = tick;
        ++ticks;
    }
    std::string text() const {
        if (ticks == 0) return "none recorded";
        return std::format("steering max {:.3e} mean {:.3e} rad, accel max {:.3e} mean {:.3e} m/s^2 over {} ticks{}",
                           steering_max, steering_sum / ticks, accel_max, accel_sum / ticks, ticks,
                           first_accel_over < 0 ? std::string() : std::format(" (accel first off by > 0.01 at tick {})", first_accel_over));
    }
};

// The reference teacher's commands of <scene>.expected.txt (the tick lines' float.hex() steering and acceleration).
std::vector<std::array<double, 2>> expected_commands(const std::string &path) {
    std::vector<std::array<double, 2>> commands;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        if (!line.starts_with("tick ")) continue;
        std::stringstream stream(line);
        std::vector<std::string> tokens;
        for (std::string token; stream >> token;) tokens.push_back(token);
        if (tokens.size() > 7) commands.push_back({std::strtod(tokens[5].c_str(), nullptr), std::strtod(tokens[7].c_str(), nullptr)});
    }
    return commands;
}

int fail(const std::string &message) {
    std::println(stderr, "alpasim_trace_probe: {}", message);
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 4) return fail("usage: alpasim_trace_probe <final_model.safetensors> <bins dir> <scene>.trace.jsonl.gz ...");
    const std::string checkpoint = fs::absolute(argv[1]).string(), bins = argv[2];
    auto run_settings = spc::config_load_run_settings(spc::eval_resolve_run_dir(checkpoint));
    if (!run_settings) return fail(std::format("the run's settings: {}", run_settings.error()));
    const spc::TrainerConfig &run = run_settings->config;
    auto manifest = spc::alpasim_manifest_read(bins);
    if (!manifest) return fail(manifest.error());
    auto mode = spc::alpasim_goal_mode_parse("alpasim_route");
    if (!mode) return fail(mode.error());
    const spc::AlpasimDriverSettings settings{.goal_mode = *mode,
                                              .goal_radius = 2.0,
                                              .init_step = 17,
                                              .vru_size_pad_m = 0.8,
                                              .partner_split_length_m = 7.0,
                                              .obs_replay_dir = ""};
    std::optional<spc::CosimPolicy> network;  // loaded for the first scene's observation layout (the same for all)
    for (int argument = 3; argument < argc; ++argument) {
        const std::string trace_path = argv[argument];
        const std::string file_name = fs::path(trace_path).filename().string();
        const std::string suffix = ".trace.jsonl.gz";
        if (!file_name.ends_with(suffix)) return fail(std::format("{}: not a <scene>{} file", trace_path, suffix));
        const std::string scene_id = file_name.substr(0, file_name.size() - suffix.size());
        auto bin_path = spc::alpasim_scene_bin(bins, scene_id);
        if (!bin_path) return fail(bin_path.error());
        const auto row = manifest->find(fs::path(*bin_path).filename().string());
        if (row == manifest->end()) return fail(std::format("{} is not in the bins' scene_manifest.jsonl", *bin_path));
        if (!network) {
            auto setup = spc::cosim_alpasim_env_setup(run, spc::CosimAlpasimSettings{.scene_bin = *bin_path,
                                                                                     .route_goals = false,
                                                                                     .goal_radius = settings.goal_radius,
                                                                                     .init_step = settings.init_step,
                                                                                     .partner_split_length_m = settings.partner_split_length_m});
            if (!setup) return fail(setup.error());
            auto loaded = spc::cosim_policy_load(run, spc::observation_layout(setup->env), checkpoint);
            if (!loaded) return fail(loaded.error());
            network = std::move(*loaded);
        }
        std::vector<alpasim_trace::Message> trace;
        try {
            trace = alpasim_trace::read(trace_path);
        } catch (const std::exception &error) {
            return fail(error.what());
        }
        const std::vector<spc::AlpasimTick> ticks = alpasim_trace::ticks(trace);
        std::vector<std::optional<std::array<double, 2>>> logged;  // per drive: the command the logged driver returned
        for (const alpasim_trace::Message &message : trace) {
            if (message.kind == "drive") logged.emplace_back();
            if (message.kind == "return" && !logged.empty()) logged.back() = {message.steering, message.accel};
        }
        const std::vector<std::array<double, 2>> reference =
            expected_commands((fs::path(trace_path).parent_path() / (scene_id + ".expected.txt")).string());
        auto driver = spc::AlpasimDriver::create(run, *bin_path, row->second, settings, spc::cosim_policy_function(*network));
        if (!driver) return fail(std::format("{}: {}", scene_id, driver.error()));
        Deviation from_logged, from_reference;
        for (size_t k = 0; k < ticks.size(); ++k) {
            auto command = (*driver)->step(ticks[k]);
            if (!command) return fail(std::format("{} drive {}: {}", scene_id, k, command.error()));
            if (k < logged.size() && logged[k]) from_logged.add(static_cast<int>(k), *command, *logged[k]);
            if (k < reference.size()) from_reference.add(static_cast<int>(k), *command, reference[k]);
        }
        std::println("{}: {} drives", scene_id, ticks.size());
        std::println("  against the logged driver:        {}", from_logged.text());
        std::println("  against the reference on the CPU: {}", from_reference.text());
    }
    return 0;
}
