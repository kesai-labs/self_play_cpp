// spc_alpasim: the AlpaSim evaluation's driver and client (src/cosim/README.md, "AlpaSim"), in place of
// alpasim-training's host and teacher (alpagym_host.evaluate --model_kind teacher):
//
//   spc_alpasim select --bins <dir> [--scene-list <file>] [--n-scenes <n>] [--checks require|ignore]
//       the scenes to evaluate, one per line (the counts on stderr). --checks require (default): the manifest's scenes
//       that passed the conversion checks, of a list the usable ones; ignore: every scene of the manifest, of a list
//       every scene (one without a manifest row is an error)
//   spc_alpasim cameras --out <file> --width <w> --height <h> [--render-video 0|1]
//   spc_alpasim cameras --out <file> --headless 1
//       the Wizard's camera group (+cameras=<name> with <dir>/cameras/<name>.yaml on its search path); --headless 1:
//       the group without a camera, for AlpaSim's headless rollouts (a skipped renderer, the evaluation's RENDERER=0)
//   spc_alpasim evaluate --checkpoint <run>/final_model.safetensors --bins <dir> --runtime <host:port>
//                        --run-dir <dir> --wizard-dir <dir> --scene-file <file> --parallel <n>
//                        [--goal-mode gt_time:5|gt|route|alpasim_route] [--goal-radius <m>] [--vru-size-pad-m <m>]
//                        [--partner-split-length-m <m>] [--correct-commands 0|1] [--init-step <k>] [--obs-replay-dir <dir>]
//                        [--startup-timeout-s 1200] [--simulation-timeout-s 600] [--aggregation-python <python>]
//                        [--results <file>] [--shut-down-runtime 0|1]
//       serves the egodriver service on localhost, runs the scenes in the runtime and writes evaluation.yaml,
//       failed_rollouts.json, AlpaSim's aggregate (with --aggregation-python) and results.txt. --goal-mode is the
//       teacher (src/cosim/alpasim_driver.hpp): gt_time:<s>, gt and route are alpasim-training 3b8a0b0's (goals from
//       the logged drive or the bin's route; --goal-radius defaults to 6), alpasim_route is 2469b83's (three goals
//       from AlpaSim's route every step, a takeover that continues the ego's motion; --goal-radius defaults to 2;
//       the runtime must send its route from 40 m ahead: runtime.simulation_config.route_start_offset_m=40.0).
//       --correct-commands 1: steering and acceleration commands that make AlpaSim's car drive what the policy's car
//       would (alpasim_correct_command); 0, the default, sends the policy's own
//   spc_alpasim shut-down --runtime <host:port>
//
// Exit code 0 when the evaluation completed, 1 on any error (the message on stderr).
#include "config/trainer_config.hpp"
#include "cosim/alpasim_eval.hpp"
#include "cosim/alpasim_grpc.hpp"
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_policy.hpp"
#include "env/env_config.hpp"
#include "eval/eval_config.hpp"
#include "io/file_util.hpp"

#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

using Options = std::map<std::string, std::string>;

std::expected<Options, std::string> parse_options(int argc, char **argv, int first) {
    Options options;
    for (int i = first; i < argc; ++i) {
        std::string_view option = argv[i];
        if (!option.starts_with("--")) return std::unexpected(std::format("unexpected argument {}", option));
        std::string value;
        if (const size_t equals = option.find('='); equals != std::string_view::npos) {
            value = std::string(option.substr(equals + 1));
            option = option.substr(0, equals);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            return std::unexpected(std::format("{} needs a value", option));
        }
        options[std::string(option.substr(2))] = value;
    }
    return options;
}

std::string take(Options &options, const std::string &name, const std::string &fallback = "") {
    const auto found = options.find(name);
    if (found == options.end()) return fallback;
    std::string value = found->second;
    options.erase(found);
    return value;
}

std::expected<std::string, std::string> required(Options &options, const std::string &name) {
    std::string value = take(options, name);
    if (value.empty()) return std::unexpected(std::format("--{} is required", name));
    return value;
}

std::expected<double, std::string> number(const std::string &name, const std::string &text) {
    char *end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0') return std::unexpected(std::format("--{}: a number, got '{}'", name, text));
    return value;
}

std::expected<void, std::string> no_leftovers(const Options &options) {
    if (options.empty()) return {};
    return std::unexpected(std::format("unknown option --{}", options.begin()->first));
}

int fail(const std::string &message) {
    std::println(stderr, "spc_alpasim: {}", message);
    return 1;
}

int run_select(Options options) {
    auto bins = required(options, "bins");
    if (!bins) return fail(bins.error());
    const std::string scene_list = take(options, "scene-list");
    auto n_scenes = number("n-scenes", take(options, "n-scenes", "0"));
    if (!n_scenes) return fail(n_scenes.error());
    const std::string checks = take(options, "checks", "require");
    if (checks != "require" && checks != "ignore") return fail(std::format("--checks: require or ignore, got '{}'", checks));
    if (auto rest = no_leftovers(options); !rest) return fail(rest.error());
    auto selection = spc::alpasim_select_scenes((fs::path(*bins) / "scene_manifest.jsonl").string(), scene_list,
                                                static_cast<int>(*n_scenes), /*require_checks=*/checks == "require");
    if (!selection) return fail(selection.error());
    for (const std::string &note : selection->notes) std::println(stderr, "{}", note);
    for (const std::string &scene : selection->scene_ids) std::println("{}", scene);
    return 0;
}

int run_cameras(Options options) {
    auto out = required(options, "out");
    if (!out) return fail(out.error());
    const std::string headless = take(options, "headless", "0");
    if (headless != "0" && headless != "1") return fail(std::format("--headless: 0 or 1, got '{}'", headless));
    std::string group;
    if (headless == "1") {
        if (options.contains("width") || options.contains("height") || options.contains("render-video")) {
            return fail("--headless 1 declares no camera: it takes no --width, --height or --render-video");
        }
        if (auto rest = no_leftovers(options); !rest) return fail(rest.error());
        group = spc::alpasim_headless_camera_config_yaml();
    } else {
        auto width = number("width", take(options, "width"));
        auto height = number("height", take(options, "height"));
        if (!width || !height) return fail(!width ? width.error() : height.error());
        const bool render_video = take(options, "render-video", "0") == "1";
        if (auto rest = no_leftovers(options); !rest) return fail(rest.error());
        // GlobalConfig's checks: a 16:9 size
        if (static_cast<int>(*width) * 9 != static_cast<int>(*height) * 16) {
            return fail(std::format("the camera size must be 16:9, got {}x{}", *width, *height));
        }
        group = spc::alpasim_camera_config_yaml(static_cast<int>(*width), static_cast<int>(*height), render_video);
    }
    if (auto created = spc::create_directories(fs::path(*out).parent_path().string()); !created) return fail(created.error());
    std::FILE *file = std::fopen(out->c_str(), "w");
    if (file == nullptr) return fail(std::format("cannot write {}", *out));
    std::fputs(group.c_str(), file);
    std::fclose(file);
    return 0;
}

int run_shut_down(Options options) {
    auto runtime = required(options, "runtime");
    if (!runtime) return fail(runtime.error());
    if (auto rest = no_leftovers(options); !rest) return fail(rest.error());
    if (auto done = spc::alpasim_shut_down_runtime(*runtime, 60.0); !done) return fail(done.error());
    return 0;
}

int run_evaluate(Options options) {
    std::map<std::string, std::string> text;
    for (const char *name : {"checkpoint", "bins", "runtime", "run-dir", "wizard-dir", "scene-file"}) {
        auto value = required(options, name);
        if (!value) return fail(value.error());
        text[name] = *value;
    }
    auto parallel = number("parallel", take(options, "parallel"));
    auto goal_mode = spc::alpasim_goal_mode_parse(take(options, "goal-mode", "gt_time:5"));
    const std::string goal_radius_text = take(options, "goal-radius");
    auto vru_pad = number("vru-size-pad-m", take(options, "vru-size-pad-m", "0"));
    auto split = number("partner-split-length-m", take(options, "partner-split-length-m", "0"));
    const std::string correct_commands = take(options, "correct-commands", "0");
    if (correct_commands != "0" && correct_commands != "1") return fail("--correct-commands must be 0 or 1, got " + correct_commands);
    auto init_step = number("init-step", take(options, "init-step", "17"));
    auto startup_timeout = number("startup-timeout-s", take(options, "startup-timeout-s", "1200"));
    auto simulation_timeout = number("simulation-timeout-s", take(options, "simulation-timeout-s", "600"));
    for (const auto *checked : {&parallel, &vru_pad, &split, &init_step, &startup_timeout, &simulation_timeout}) {
        if (!*checked) return fail(checked->error());
    }
    if (!goal_mode) return fail(goal_mode.error());
    std::optional<double> goal_radius;
    if (!goal_radius_text.empty()) {
        auto radius = number("goal-radius", goal_radius_text);
        if (!radius) return fail(radius.error());
        goal_radius = *radius;
    }
    const std::string obs_replay_dir = take(options, "obs-replay-dir");
    const std::string aggregation_python = take(options, "aggregation-python");
    const std::string results = take(options, "results");
    const bool shut_down = take(options, "shut-down-runtime", "0") == "1";
    if (auto rest = no_leftovers(options); !rest) return fail(rest.error());
    if (*parallel < 1) return fail("--parallel must be positive");

    // the scenes (one id per line, as `spc_alpasim select` writes them)
    auto scene_file = spc::read_file(text["scene-file"]);
    if (!scene_file) return fail(scene_file.error());
    std::vector<std::string> scene_ids;
    for (size_t at = 0; at < scene_file->size();) {
        size_t end = scene_file->find('\n', at);
        if (end == std::string::npos) end = scene_file->size();
        if (end > at) scene_ids.emplace_back(scene_file->substr(at, end - at));
        at = end + 1;
    }
    if (scene_ids.empty()) return fail("no scenes to evaluate");

    // the run: its settings (config_full.yaml beside the model, else config.yaml) and its network on the CPU, for the
    // observation layout of the shadow env (the same for every scene: the first scene's bin stands for all)
    std::error_code error;
    const std::string checkpoint = fs::weakly_canonical(fs::absolute(text["checkpoint"]), error).string();
    if (error || !fs::is_regular_file(checkpoint)) return fail(std::format("no checkpoint file at {}", text["checkpoint"]));
    auto run_settings = spc::config_load_run_settings(spc::eval_resolve_run_dir(checkpoint));
    if (!run_settings) return fail(std::format("the run's settings: {}", run_settings.error()));
    const spc::TrainerConfig &run = run_settings->config;
    auto manifest = spc::alpasim_manifest_read(text["bins"]);
    if (!manifest) return fail(manifest.error());
    auto first_bin = spc::alpasim_scene_bin(text["bins"], scene_ids.front());
    if (!first_bin) return fail(first_bin.error());
    if (!goal_radius) goal_radius = spc::alpasim_default_goal_radius(*goal_mode);
    auto setup = spc::cosim_alpasim_env_setup(run, spc::CosimAlpasimSettings{.scene_bin = *first_bin,
                                                                             .route_goals = goal_mode->route,
                                                                             .goal_radius = goal_radius,
                                                                             .init_step = static_cast<int>(*init_step),
                                                                             .partner_split_length_m = *split});
    if (!setup) return fail(setup.error());
    auto network = spc::cosim_policy_load(run, spc::observation_layout(setup->env), checkpoint);
    if (!network) return fail(network.error());

    spc::AlpasimServiceSettings service_settings;
    service_settings.bins_dir = text["bins"];
    service_settings.driver = spc::AlpasimDriverSettings{.goal_mode = *goal_mode,
                                                         .goal_radius = goal_radius,
                                                         .init_step = static_cast<int>(*init_step),
                                                         .vru_size_pad_m = *vru_pad,
                                                         .partner_split_length_m = *split,
                                                         .correct_commands = correct_commands == "1",
                                                         .obs_replay_dir = obs_replay_dir};
    if (!obs_replay_dir.empty()) {
        if (auto created = spc::create_directories(obs_replay_dir); !created) return fail(created.error());
    }
    spc::AlpasimService service(run, *manifest, service_settings, spc::cosim_policy_function(*network));
    auto server = spc::AlpasimDriverServer::start(service, static_cast<int>(*parallel));
    if (!server) return fail(server.error());
    std::println(stderr, "Teacher driver ready: checkpoint={} bins={} port={} scenes={}", checkpoint, text["bins"],
                 (*server)->port(), scene_ids.size());
    const spc::AlpasimEvaluationSettings settings{.runtime_target = text["runtime"],
                                                  .scene_ids = scene_ids,
                                                  .parallel = static_cast<int>(*parallel),
                                                  .startup_timeout_s = *startup_timeout,
                                                  .simulation_timeout_s = *simulation_timeout,
                                                  .run_dir = text["run-dir"],
                                                  .wizard_dir = text["wizard-dir"],
                                                  .aggregation_python = aggregation_python,
                                                  .results_path = results};
    auto evaluation = spc::alpasim_run_evaluation(service, **server, settings);
    (*server)->stop(30.0);
    if (shut_down) {
        if (auto done = spc::alpasim_shut_down_runtime(text["runtime"], 60.0); !done) {
            std::println(stderr, "spc_alpasim: {}", done.error());
        }
    }
    if (!evaluation) return fail(evaluation.error());
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string usage = "usage: spc_alpasim select|cameras|evaluate|shut-down --<option> <value> ...";
    if (argc < 2) return fail(usage);
    const std::string command = argv[1];
    auto options = parse_options(argc, argv, 2);
    if (!options) return fail(options.error());
    if (command == "select") return run_select(std::move(*options));
    if (command == "cameras") return run_cameras(std::move(*options));
    if (command == "evaluate") return run_evaluate(std::move(*options));
    if (command == "shut-down") return run_shut_down(std::move(*options));
    return fail(usage);
}
