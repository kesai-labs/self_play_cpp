// spc_wandb: uploads a run folder of this trainer to a Weights & Biases server, and reports evaluation results into
// the run.
//
//   spc_wandb check                     logs in and prints the user and the teams of the key
//   spc_wandb upload <run folder>       sends what the folder holds and reports how the run stands; repeatable
//   spc_wandb follow <run folder>       keeps sending while the trainer runs; the trainer starts this itself when
//                                       its `wandb` setting is on (src/wandb/follower.hpp)
//   spc_wandb config <run folder>       prints the settings as they would be uploaded (no request is made)
//   spc_wandb report <evaluation> <result file> --run-dir <run folder> [--expected-episode-count N]
//                                       reports an evaluation's headline number into the run that trained the
//                                       checkpoint, as the reference's eval_wandb_report.py does
//                                       (src/wandb/eval_report.hpp)
//
// Where things go is never guessed: the server (--base-url or WANDB_BASE_URL) and the entity (--entity or
// WANDB_ENTITY) must be given, because the default entity of a key can be a team the runs do not belong in.
// The key comes from WANDB_API_KEY, WANDB_API_KEY_FILE or the netrc file (src/wandb/credentials.hpp) and is never
// printed. Everything else is documented in src/wandb/README.md.
#include "base/check.hpp"
#include "wandb/credentials.hpp"
#include "wandb/eval_report.hpp"
#include "wandb/run_data.hpp"
#include "wandb/uploader.hpp"

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {

constexpr int exit_ok = 0;
constexpr int exit_failed = 1;
constexpr int exit_usage = 2;
constexpr int exit_unsent = 3;  // the run is on the server only in part, or not at all: upload the folder again later

volatile std::sig_atomic_t stop_requested = 0;

void handle_stop_signal(int) { stop_requested = 1; }

const char *const usage_text =
    "usage: spc_wandb check                    [--base-url URL] [--entity NAME]\n"
    "       spc_wandb upload <run folder>      [options]\n"
    "       spc_wandb follow <run folder>      [options]\n"
    "       spc_wandb config <run folder>\n"
    "       spc_wandb report <evaluation> <result file> --run-dir <run folder> [--expected-episode-count N]\n"
    "                                          [--base-url URL] [--entity NAME] [--project NAME]\n"
    "options:\n"
    "  --base-url URL    the server, for example https://api.wandb.ai   (else WANDB_BASE_URL; required)\n"
    "  --entity NAME     the team or user the project belongs to        (else WANDB_ENTITY; required)\n"
    "  --project NAME    (else WANDB_PROJECT, else wandb_project of a run that was trained with wandb=true;\n"
    "                    report: else wandb_project of the run's config.yaml)\n"
    "  --run-id ID       the run's id on the server                     (else run_name of the run's settings)\n"
    "  --name TEXT       the name shown for the run                     (else the run id)\n"
    "  --group TEXT      (else wandb_group of a run that was trained with wandb=true)\n"
    "  --tag TEXT        may be given several times                     (else tag of the run's settings)\n"
    "  --mark STATE      upload: report the run as finished, stopped, failed or open instead of what the folder shows\n"
    "  --idle-seconds S  follow without a trainer: no new line for this long reports the run as stopped (900)\n"
    "  --status-fd N --ready-fd N   follow: the pipes of the trainer that started this program\n"
    "  --run-dir DIR     report: the folder of the training run; its config.yaml names the run (run_name)\n"
    "  --expected-episode-count N   report: route runs, scenarios or scenes of the complete benchmark (not selfplay)\n"
    "evaluations: alpasim, longest6_v1, longest6_v2, nuplan_nonreactive, nuplan_reactive, selfplay, town13_1_0,\n"
    "             town13_val\n"
    "The key is read from WANDB_API_KEY, the file WANDB_API_KEY_FILE, or the netrc file; it is never printed.\n";

struct Arguments {
    std::string command;
    std::vector<std::string> positionals;  // the arguments that are no option, in order
    std::vector<std::string> options;      // the options given, for example "--project", for the check of what fits
    std::string run_dir;                   // upload, follow, config: the one positional; report: --run-dir
    std::optional<std::string> base_url, entity, project, run_id, name, group, mark;
    std::vector<std::string> tags;
    std::optional<double> idle_seconds;
    std::optional<int64_t> expected_episode_count;
    int status_fd = -1;
    int ready_fd = -1;
};

[[noreturn]] void usage_error(std::string_view message) {
    std::println(stderr, "spc_wandb: {}\n{}", message, usage_text);
    std::exit(exit_usage);
}

template <class Number>
Number parse_number(std::string_view option, std::string_view text) {
    Number value{};
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) usage_error(std::format("{} needs a number, got '{}'", option, text));
    return value;
}

Arguments parse_arguments(int argc, char **argv) {
    Arguments arguments;
    if (argc < 2) usage_error("no command");
    arguments.command = argv[1];
    for (int index = 2; index < argc; ++index) {
        std::string_view argument = argv[index];
        if (!argument.starts_with("--")) {
            arguments.positionals.emplace_back(argument);
            continue;
        }
        if (index + 1 >= argc) usage_error(std::format("{} needs a value", argument));
        arguments.options.emplace_back(argument);
        std::string value = argv[++index];
        if (argument == "--base-url") {
            arguments.base_url = value;
        } else if (argument == "--entity") {
            arguments.entity = value;
        } else if (argument == "--project") {
            arguments.project = value;
        } else if (argument == "--run-id") {
            arguments.run_id = value;
        } else if (argument == "--name") {
            arguments.name = value;
        } else if (argument == "--group") {
            arguments.group = value;
        } else if (argument == "--tag") {
            arguments.tags.push_back(value);
        } else if (argument == "--mark") {
            arguments.mark = value;
        } else if (argument == "--idle-seconds") {
            arguments.idle_seconds = parse_number<double>(argument, value);
        } else if (argument == "--status-fd") {
            arguments.status_fd = parse_number<int>(argument, value);
        } else if (argument == "--ready-fd") {
            arguments.ready_fd = parse_number<int>(argument, value);
        } else if (argument == "--run-dir") {
            arguments.run_dir = value;
        } else if (argument == "--expected-episode-count") {
            arguments.expected_episode_count = parse_number<int64_t>(argument, value);
        } else {
            usage_error(std::format("unknown option '{}'", argument));
        }
    }

    // what each command takes
    bool is_report = arguments.command == "report";
    size_t positional_count = arguments.command == "check" ? 0 : is_report ? 2 : 1;
    if (arguments.positionals.size() > positional_count) {
        usage_error(std::format("unexpected argument '{}'", arguments.positionals[positional_count]));
    }
    const std::vector<std::string_view> report_options = {"--base-url", "--entity", "--project", "--run-dir", "--expected-episode-count"};
    for (const std::string &option : arguments.options) {
        bool for_report_only = option == "--run-dir" || option == "--expected-episode-count";
        bool fits = is_report ? std::find(report_options.begin(), report_options.end(), option) != report_options.end() : !for_report_only;
        if (!fits) usage_error(std::format("{} is not an option of {}", option, arguments.command));
    }
    if (!is_report && arguments.positionals.size() == 1) arguments.run_dir = arguments.positionals[0];
    return arguments;
}

// Tells the trainer that waits on the ready pipe why there will be no upload, then ends the program.
[[noreturn]] void fail(const Arguments &arguments, std::string_view message) {
    std::println(stderr, "spc_wandb: {}", message);
    if (arguments.ready_fd >= 0) {
        std::string line = std::format("error {}\n", message);
        for (size_t index = 0; index + 1 < line.size(); ++index) {
            if (line[index] == '\n') line[index] = ' ';  // one line, whatever the reason holds
        }
        if (::write(arguments.ready_fd, line.data(), line.size()) < 0) std::println(stderr, "spc_wandb: the ready pipe is closed");
        ::close(arguments.ready_fd);
    }
    std::exit(exit_failed);
}

std::optional<std::string> read_file(const std::string &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) return std::nullopt;
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// The text of the run's settings file: config_full.yaml, else config.yaml.
std::string settings_text(const Arguments &arguments) {
    for (const char *name : {"/config_full.yaml", "/config.yaml"}) {
        if (std::optional<std::string> text = read_file(arguments.run_dir + name)) return *text;
    }
    fail(arguments, std::format("{} has neither config_full.yaml nor config.yaml: not a run folder", arguments.run_dir));
}

// A setting of the run as text, or std::nullopt when it is not there or null.
std::optional<std::string> text_setting(const Arguments &arguments, std::string_view yaml_text, std::string_view path) {
    std::expected<std::optional<spc::JsonValue>, std::string> value = spc::wandb_setting_from_yaml(yaml_text, path);
    if (!value) fail(arguments, std::format("the run's settings: {}", value.error()));
    if (!value->has_value() || (**value).kind == spc::JsonKind::null) return std::nullopt;
    if ((**value).kind == spc::JsonKind::string) return (**value).string_value;
    return spc::json_write(**value);  // a name that reads as a number or a boolean
}

spc::WandbServer server_of(const Arguments &arguments, const spc::WandbEnvironment &environment) {
    spc::WandbServer server;
    std::optional<std::string> base_url = arguments.base_url ? arguments.base_url : environment.base_url;
    if (!base_url) fail(arguments, "no server: give --base-url or set WANDB_BASE_URL (for example https://api.wandb.ai)");
    server.base_url = *base_url;
    std::expected<std::string, std::string> host = spc::wandb_host_of_url(server.base_url);
    if (!host) fail(arguments, host.error());
    std::expected<spc::WandbApiKey, std::string> key = spc::wandb_find_api_key(environment, *host);
    if (!key) fail(arguments, key.error());
    server.api_key = std::move(key->secret);
    std::println("wandb: server {}, key from {}", server.base_url, key->source);
    return server;
}

int run_check(const Arguments &arguments, const spc::WandbEnvironment &environment) {
    spc::WandbServer server = server_of(arguments, environment);
    std::expected<spc::WandbViewer, spc::WandbError> viewer = spc::wandb_viewer(server);
    if (!viewer) fail(arguments, viewer.error().message);
    std::string teams;
    for (const std::string &team : viewer->teams) teams += (teams.empty() ? "" : ", ") + team;
    std::println("wandb: user {}, default entity {}, teams: {}", viewer->username, viewer->default_entity, teams);
    std::optional<std::string> entity = arguments.entity ? arguments.entity : environment.entity;
    if (entity) {
        bool member = std::find(viewer->teams.begin(), viewer->teams.end(), *entity) != viewer->teams.end() ||
                      *entity == viewer->username;
        std::println("wandb: entity {}: {}", *entity, member ? "the user is a member" : "NOT among the user's teams");
        if (!member) return exit_failed;
    }
    return exit_ok;
}

std::optional<spc::WandbRunEnd> mark_of(const Arguments &arguments) {
    if (!arguments.mark) return std::nullopt;
    for (spc::WandbRunEnd end : {spc::WandbRunEnd::open, spc::WandbRunEnd::finished, spc::WandbRunEnd::stopped, spc::WandbRunEnd::failed}) {
        if (*arguments.mark == spc::wandb_run_end_name(end)) return end;
    }
    usage_error(std::format("--mark takes finished, stopped, failed or open, not '{}'", *arguments.mark));
}

int run_upload(const Arguments &arguments, const spc::WandbEnvironment &environment, spc::WandbUploadMode mode) {
    std::string yaml_text = settings_text(arguments);
    spc::WandbRunTarget target;
    target.run_dir = arguments.run_dir;

    std::optional<std::string> entity = arguments.entity ? arguments.entity : environment.entity;
    if (!entity) fail(arguments, "no entity: give --entity or set WANDB_ENTITY (the team or user the project belongs to)");
    target.address.entity = *entity;

    // wandb_project and wandb_group of a run that was trained without wandb are only the defaults of the settings
    // file, not somebody's choice of a place
    std::expected<std::optional<spc::JsonValue>, std::string> trained_with_wandb = spc::wandb_setting_from_yaml(yaml_text, "wandb");
    if (!trained_with_wandb) fail(arguments, std::format("the run's settings: {}", trained_with_wandb.error()));
    bool settings_name_the_place = trained_with_wandb->has_value() && (**trained_with_wandb).kind == spc::JsonKind::boolean &&
                                   (**trained_with_wandb).boolean_value;
    std::optional<std::string> project = arguments.project ? arguments.project : environment.project;
    if (!project && settings_name_the_place) project = text_setting(arguments, yaml_text, "wandb_project");
    if (!project) {
        fail(arguments, "no project: give --project or set WANDB_PROJECT (the run was trained without wandb, so its settings name none)");
    }
    target.address.project = *project;

    std::optional<std::string> run_id = arguments.run_id ? arguments.run_id : text_setting(arguments, yaml_text, "run_name");
    if (!run_id) fail(arguments, "no run id: give --run-id (the run's settings have no run_name)");
    target.address.run_id = *run_id;
    target.display_name = arguments.name.value_or(*run_id);
    if (arguments.group) {
        target.group = *arguments.group;
    } else if (settings_name_the_place) {
        target.group = text_setting(arguments, yaml_text, "wandb_group").value_or("");
    }
    target.tags = arguments.tags;
    if (target.tags.empty()) {
        if (std::optional<std::string> tag = text_setting(arguments, yaml_text, "tag")) target.tags.push_back(*tag);
    }

    spc::WandbServer server = server_of(arguments, environment);
    spc::WandbUploadOptions options;
    options.mode = mode;
    options.mark = mark_of(arguments);
    options.status_fd = arguments.status_fd;
    options.ready_fd = arguments.ready_fd;
    options.stop_requested = &stop_requested;
    if (arguments.idle_seconds) options.timing.idle_before_stopped = *arguments.idle_seconds;
    options.log = [](std::string_view line) {
        std::println("{}", line);
        std::fflush(stdout);
    };
    std::fflush(stdout);
    std::expected<spc::WandbUploadReport, std::string> report = spc::wandb_upload_run(server, target, options);
    if (!report) {
        // the uploader has told a waiting trainer itself
        std::println(stderr, "spc_wandb: {}", report.error());
        return exit_failed;
    }
    if (report->skipped_lines > 0) {
        std::println("wandb: {} lines of metrics.jsonl were not usable and are not part of the run on the server", report->skipped_lines);
    }
    return report->unsent_lines > 0 ? exit_unsent : exit_ok;
}

// The report of one evaluation result (src/wandb/eval_report.hpp). Everything that can refuse the result is checked
// before the key is looked for or the server is asked.
int run_report(const Arguments &arguments, const spc::WandbEnvironment &environment) {
    if (arguments.positionals.size() != 2) usage_error("report needs an evaluation and its result file");
    std::optional<spc::WandbEvalType> type = spc::wandb_eval_type_of(arguments.positionals[0]);
    if (!type) usage_error(std::format("unknown evaluation '{}'", arguments.positionals[0]));
    if (arguments.run_dir.empty()) usage_error("report needs --run-dir, the folder of the training run");
    spc::WandbReportRequest request;
    request.type = *type;
    request.result_path = arguments.positionals[1];
    request.run_dir = arguments.run_dir;
    request.expected_episode_count = arguments.expected_episode_count;
    std::optional<std::string> entity = arguments.entity ? arguments.entity : environment.entity;
    if (!entity) fail(arguments, "no entity: give --entity or set WANDB_ENTITY (the team or user the project belongs to)");
    request.entity = *entity;
    request.project_override = arguments.project ? arguments.project : environment.project;

    std::expected<spc::WandbPreparedReport, std::string> report = spc::wandb_prepare_report(request);
    if (!report) fail(arguments, report.error());
    for (const std::string &note : report->notes) std::println("{}", note);
    spc::WandbServer server = server_of(arguments, environment);
    spc::WandbReportOptions options;
    options.log = [](std::string_view line) {
        std::println("{}", line);
        std::fflush(stdout);
    };
    std::fflush(stdout);
    std::expected<spc::WandbReportOutcome, std::string> outcome = spc::wandb_send_report(server, *report, request.run_dir, options);
    if (!outcome) fail(arguments, outcome.error());
    std::string values;
    for (const spc::WandbEvalMetric &metric : report->metrics) {
        values += std::format("{}{} = {}", values.empty() ? "" : ", ", metric.key, spc::wandb_number_text(metric.value));
    }
    std::println("wandb run {}/{}/{}: {} ({})", report->address.entity, report->address.project, report->address.run_id, values,
                 report->source);
    return exit_ok;
}

}  // namespace

int main(int argc, char **argv) {
    // The key is in this process's memory: no core file, and no other process of the user reads the memory.
    rlimit no_core{0, 0};
    ::setrlimit(RLIMIT_CORE, &no_core);
    ::prctl(PR_SET_DUMPABLE, 0);
    std::signal(SIGPIPE, SIG_IGN);

    Arguments arguments = parse_arguments(argc, argv);
    spc::WandbEnvironment environment = spc::wandb_environment_from_process();
    if (arguments.command == "check") return run_check(arguments, environment);
    if (arguments.command == "report") return run_report(arguments, environment);
    if (arguments.command != "upload" && arguments.command != "follow" && arguments.command != "config") {
        usage_error(std::format("unknown command '{}'", arguments.command));
    }
    if (arguments.run_dir.empty()) usage_error(std::format("{} needs a run folder", arguments.command));
    if (arguments.command == "config") {
        std::expected<std::string, std::string> config = spc::wandb_config_json_from_yaml(settings_text(arguments));
        if (!config) fail(arguments, config.error());
        std::println("{}", *config);
        return exit_ok;
    }
    if (arguments.command == "upload") return run_upload(arguments, environment, spc::WandbUploadMode::upload);

    // A follower runs next to a trainer whose workers want every core: it yields to them. It ends on SIGTERM and
    // SIGINT, after it has sent what it read.
    std::signal(SIGTERM, handle_stop_signal);
    std::signal(SIGINT, handle_stop_signal);
    if (::setpriority(PRIO_PROCESS, 0, 19) != 0) std::println(stderr, "spc_wandb: could not lower its priority");
    return run_upload(arguments, environment, spc::WandbUploadMode::follow);
}
