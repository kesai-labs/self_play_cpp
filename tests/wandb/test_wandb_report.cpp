// Tests of src/wandb/eval_report (`spc_wandb report`) against the in-memory wandb server: what a report leaves on
// the server (one history line at the next step, the merged summary with the _source entries, the run finished),
// that it sends nothing else of the run, the refusals (a running run, a run that is not there), the read-back with
// its patience and its findings (a damaged summary, a value that reached only the summary), busy servers and lost
// answers, the lock of a run's reports, and the program's command line. The cases mirror the reference's tests of
// eval_wandb_report.py (eval/tests/unit_tests/test_eval_wandb_reporting.py).
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/fake_wandb_server.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/eval_report.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <thread>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SPC_WANDB_PROGRAM_FOR_TESTS
#error "tests/wandb/CMakeLists.txt defines SPC_WANDB_PROGRAM_FOR_TESTS, the path of the built spc_wandb"
#endif

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

constexpr int64_t training_last_step = 1000190509056;
constexpr std::string_view selfplay_key = "final_eval/selfplay_km_per_infraction";
// The training run's summary on the server: training values, an earlier evaluation's result, wandb's bookkeeping.
constexpr std::string_view trained_summary =
    "{\"environment/score\":0.3,\"early_stop\":false,\"final_eval/nuplan_reactive_CLS\":0.81,"
    "\"final_eval/nuplan_reactive_CLS_source\":\"eval/nuplan_val14_20261122_002343_6824/overview.csv\","
    "\"_step\":1000190509056,\"_runtime\":3600.75,\"_timestamp\":1700003600.5,\"_wandb\":{\"runtime\":3600}}";

spc::WandbReportTiming fast_timing() {
    spc::WandbReportTiming timing;
    timing.first_retry = 0.01;
    timing.longest_retry = 0.05;
    timing.read_patience = 3.0;
    timing.post_patience = 3.0;
    timing.read_back_attempts = 12;
    timing.read_back_backoff = 0.002;
    return timing;
}

// A run on the fake server as a training's upload leaves it: three history lines and the summary, then the end of
// the run (finished, or nothing: running).
void put_trained_run(wandb_test::FakeWandb &fake, const std::string &run_id, bool finished = true) {
    spc::WandbServer server = fake.client();
    spc::WandbRunAddress address{"team", "proj", run_id};
    spc::WandbRunSettings settings;
    settings.display_name = run_id + " name";
    settings.group = "grp";
    settings.tags = {"cpp"};
    settings.config_json = "{\"run_name\":{\"value\":\"" + run_id + "\"}}";
    settings.host = "rtx-02";
    settings.program = "spc_train";
    REQUIRE(spc::wandb_upsert_run(server, address, settings).has_value());
    spc::WandbStreamPost post;
    post.history_lines = {"{\"environment/score\":0.1,\"_step\":1000,\"_runtime\":10.5,\"_timestamp\":1700000000.0}",
                          "{\"environment/score\":0.2,\"_step\":2000,\"_runtime\":20.25,\"_timestamp\":1700000010.0}",
                          "{\"environment/score\":0.3,\"_step\":1000190509056,\"_runtime\":3600.75,\"_timestamp\":1700003600.5}"};
    post.summary_line = std::string(trained_summary);
    REQUIRE(spc::wandb_stream_post(server, address, post).has_value());
    if (finished) {
        spc::WandbStreamPost end;
        end.exit_code = 0;
        REQUIRE(spc::wandb_stream_post(server, address, end).has_value());
    }
}

void write(const std::string &path, std::string_view text) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    wandb_test::write_file(path, text);
}

// A run folder whose config.yaml names the run (with the default project, as a run trained without wandb=true).
std::string new_run_dir(std::string_view name, std::string_view run_id = "run_a") {
    std::string run_dir = wandb_test::fresh_directory(name);
    write(run_dir + "/config.yaml", std::format("run_name: {}\nwandb: false\nwandb_project: opengigaflow\n", run_id));
    return run_dir;
}

// A complete self-play result in the run folder.
std::string add_selfplay_result(const std::string &run_dir, std::string_view distance_meters = "244218962.33697918",
                                std::string_view folder = "selfplay_run_a/20261122_021500") {
    std::string path = std::format("{}/eval/{}/evaluation_summary.json", run_dir, folder);
    write(path, std::format("{{\"num_scenarios\": 5, \"num_episodes\": 5, \"metrics_mean\": {{\"avg_distance_per_infraction\": {}}}}}",
                            distance_meters));
    return path;
}

spc::WandbReportRequest selfplay_request(const std::string &run_dir, const std::string &result) {
    spc::WandbReportRequest request;
    request.type = spc::WandbEvalType::selfplay;
    request.result_path = result;
    request.run_dir = run_dir;
    request.entity = "team";
    request.project_override = "proj";
    return request;
}

struct Reported {
    std::expected<spc::WandbReportOutcome, std::string> outcome = std::unexpected(std::string("not run"));
    std::vector<std::string> log;
    double started_at = 0.0;  // seconds since 1970 around the report
    double ended_at = 0.0;
};

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

Reported send(wandb_test::FakeWandb &fake, const spc::WandbReportRequest &request,
              const std::function<void(spc::WandbReportTiming &)> &adjust = {}) {
    Reported reported;
    std::expected<spc::WandbPreparedReport, std::string> prepared = spc::wandb_prepare_report(request);
    if (!prepared) test::note(prepared.error());
    REQUIRE(prepared.has_value());
    spc::WandbReportOptions options;
    options.timing = fast_timing();
    if (adjust) adjust(options.timing);
    options.log = [&](std::string_view line) { reported.log.emplace_back(line); };
    reported.started_at = now_seconds();
    reported.outcome = spc::wandb_send_report(fake.client(), *prepared, request.run_dir, options);
    reported.ended_at = now_seconds();
    if (!reported.outcome) test::note(reported.outcome.error());
    return reported;
}

// The requests the server got since `from` (an index into its log).
std::vector<std::string> log_since(wandb_test::FakeWandb &fake, size_t from) {
    std::vector<std::string> log = fake.log();
    return std::vector<std::string>(log.begin() + (std::ptrdiff_t) std::min(from, log.size()), log.end());
}

spc::JsonValue parsed(const std::string &text) { return spc::json_parse(text).value(); }

double number_member(const spc::JsonValue &object, std::string_view key) {
    const spc::JsonValue *value = spc::json_find(object, key);
    if (value == nullptr) return std::nan("");
    return value->kind == spc::JsonKind::integer ? (double) value->integer_value : value->number_value;
}

}  // namespace

// ---- what a report leaves on the server

TEST_CASE(each_eval_type_adds_one_line_and_merges_the_summary) {
    // the result files of every type, as the reader tests write them (smaller here: one route run, one scenario)
    struct Case {
        spc::WandbEvalType type;
        std::string relative_path;
        std::string text;
        std::optional<int64_t> count;
        std::vector<std::pair<std::string, double>> metrics;
    };
    std::vector<Case> cases = {
        {spc::WandbEvalType::selfplay, "eval/selfplay_x/20261122_021500/evaluation_summary.json",
         "{\"num_scenarios\": 5, \"num_episodes\": 5, \"metrics_mean\": {\"avg_distance_per_infraction\": 244218962.33697918}}",
         std::nullopt, {{"final_eval/selfplay_km_per_infraction", 244218.96233697918}}},
        {spc::WandbEvalType::nuplan_reactive, "eval/nuplan_val14_x/overview.csv", "CLS,NAC\n0.9028013951163436,0.98\n", 1,
         {{"final_eval/nuplan_reactive_CLS", 0.9028013951163436}}},
        {spc::WandbEvalType::nuplan_nonreactive, "eval/nuplan_val14_nonreactive_x/overview.csv", "CLS\n0.5\n", 1,
         {{"final_eval/nuplan_nonreactive_CLS", 0.5}}},
        {spc::WandbEvalType::longest6_v1, "eval/carla_longest6_v1_x/aggregate/results.csv", "Avg. driving score,80.00001\n", 1,
         {{"final_eval/longest6_v1_DS", 80.00001}}},
        {spc::WandbEvalType::longest6_v2, "eval/carla_longest6_v2_x/results.csv", "Avg. driving score,61.5\n", 1,
         {{"final_eval/longest6_v2_DS", 61.5}}},
        {spc::WandbEvalType::town13_val, "eval/carla_town13_val_x/results.csv", "Avg. driving score,42.25\n", 1,
         {{"final_eval/town13_val_DS", 42.25}}},
        {spc::WandbEvalType::town13_1_0, "eval/carla_town13_1_0_x/results.csv", "Avg. driving score,13.5\n", 1,
         {{"final_eval/town13_1_0_DS", 13.5}}},
        {spc::WandbEvalType::alpasim, "eval/alpasim_x/results.txt",
         "official_score 0.7832  scenes 4  failed 0\navg_dist_between_incidents_at_fault    6.4502 km  (0.1550 incidents/km)\n", 4,
         {{"final_eval/alpasim_score", 0.7832}, {"final_eval/alpasim_km_per_at_fault_incident", 6.4502}}},
    };
    wandb_test::FakeWandb fake;
    for (const Case &item : cases) {
        std::string name(spc::wandb_eval_type_info(item.type).name);
        std::string run_id = "run_" + name;
        std::string run_dir = new_run_dir("each_" + name, run_id);
        std::string result = run_dir + "/" + item.relative_path;
        write(result, item.text);
        if (item.type == spc::WandbEvalType::nuplan_reactive || item.type == spc::WandbEvalType::nuplan_nonreactive) {
            write((std::filesystem::path(result).parent_path() / "scenarios.csv").string(), "scenario,log_name,score\ntoken0,log,1.0\n");
        }
        if (item.type == spc::WandbEvalType::longest6_v1 || item.type == spc::WandbEvalType::longest6_v2 ||
            item.type == spc::WandbEvalType::town13_val || item.type == spc::WandbEvalType::town13_1_0) {
            write((std::filesystem::path(result).parent_path() / "s0/route.json").string(),
                  std::format("{{\"_checkpoint\": {{\"records\": [{{\"scores\": {{\"score_composed\": {}}}}}]}}}}",
                              spc::wandb_number_text(item.metrics[0].second)));
        }
        put_trained_run(fake, run_id);
        size_t log_before = fake.log().size();
        spc::WandbReportRequest request = selfplay_request(run_dir, result);
        request.type = item.type;
        request.expected_episode_count = item.count;
        Reported reported = send(fake, request);
        REQUIRE(reported.outcome.has_value());
        CHECK_EQ(reported.outcome->history_offset, 3);
        CHECK_EQ(reported.outcome->step, training_last_step + 1);
        CHECK_EQ(reported.outcome->state_before, "finished");

        wandb_test::FakeRun stored = fake.run("team/proj/" + run_id);
        CHECK_EQ(stored.state, "finished");
        // the values are one history line, which is what the charts plot; the sources stay out of the history
        REQUIRE(stored.history.size() == 4u);
        spc::JsonValue line = parsed(stored.history[3]);
        CHECK_EQ(line.object_members.size(), item.metrics.size() + 3);
        for (const auto &[key, value] : item.metrics) CHECK_EQ(number_member(line, key), value);
        CHECK_EQ(spc::json_find(line, "_step")->integer_value, training_last_step + 1);
        // the run's time so far in whole seconds (3600 of 3600.75), and the moments of the report
        double runtime = number_member(line, "_runtime");
        CHECK(runtime >= 3600.0 && runtime < 3600.0 + (reported.ended_at - reported.started_at) + 0.5);
        double timestamp = number_member(line, "_timestamp");
        CHECK(timestamp >= std::floor(reported.started_at) && timestamp <= reported.ended_at + 0.001);
        CHECK_EQ(spc::json_find(line, "_runtime")->kind, spc::JsonKind::number);
        CHECK_EQ(spc::json_find(line, "_timestamp")->kind, spc::JsonKind::number);

        // the training's own summary values stay as they were, the earlier evaluation's too; wandb's bookkeeping
        // follows the new line
        spc::JsonValue expected = parsed(std::string(trained_summary));
        for (const auto &[key, value] : item.metrics) spc::json_object_set(expected, key, spc::json_number(value));
        for (const auto &[key, value] : item.metrics) spc::json_object_set(expected, key + "_source", spc::json_string(item.relative_path));
        spc::json_object_set(expected, "_step", spc::json_integer(training_last_step + 1));
        spc::json_object_set(expected, "_runtime", *spc::json_find(line, "_runtime"));
        spc::json_object_set(expected, "_timestamp", *spc::json_find(line, "_timestamp"));
        spc::JsonValue own = spc::json_object();
        spc::json_object_set(own, "runtime", spc::json_integer((int64_t) std::floor(runtime)));
        spc::json_object_set(expected, "_wandb", own);
        CHECK_EQ(stored.summary, spc::json_write(expected));

        // one read, one post with the line and the summary, the end of the session, one read back
        CHECK_EQ(log_since(fake, log_before),
                 (std::vector<std::string>{"report status team/proj/" + run_id, "stream team/proj/" + run_id + " offset=3 lines=1 summary",
                                           "stream team/proj/" + run_id + " complete exitcode=0", "report status team/proj/" + run_id}));
        // a lock file next to the run's config, as the Python report leaves one
        CHECK(std::filesystem::exists(run_dir + "/.eval_wandb_report.lock"));
    }
}

TEST_CASE(a_report_sends_nothing_else_of_the_run) {
    // name, group, tags, settings, host and program are not sent again: the training run keeps its own
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    wandb_test::FakeRun before = fake.run("team/proj/run_a");
    std::string run_dir = new_run_dir("nothing_else");
    size_t log_before = fake.log().size();
    REQUIRE(send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir))).outcome.has_value());
    wandb_test::FakeRun after = fake.run("team/proj/run_a");
    CHECK_EQ(after.display_name, before.display_name);
    CHECK_EQ(after.group, before.group);
    CHECK_EQ(after.tags, before.tags);
    CHECK_EQ(after.config_json, before.config_json);
    CHECK_EQ(after.host, before.host);
    CHECK_EQ(after.program, before.program);
    CHECK_EQ(after.upserts, 1);
    for (const std::string &entry : log_since(fake, log_before)) CHECK(!contains(entry, "upsert"));
}

TEST_CASE(a_repeated_report_becomes_the_runs_value) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    std::string run_dir = new_run_dir("repeated");
    std::string first = add_selfplay_result(run_dir, "691229300.0", "carla_k_exp_0002_1000/20261105-081916");
    REQUIRE(send(fake, selfplay_request(run_dir, first)).outcome.has_value());
    std::string second = add_selfplay_result(run_dir, "200820400.0", "carla_k_exp_0002_1000_redlight");
    Reported again = send(fake, selfplay_request(run_dir, second));
    REQUIRE(again.outcome.has_value());
    CHECK_EQ(again.outcome->step, training_last_step + 2);
    // one summary value per run and evaluation type, and the source names the result the value came from
    wandb_test::FakeRun stored = fake.run("team/proj/run_a");
    spc::JsonValue summary = parsed(stored.summary);
    CHECK_EQ(number_member(summary, selfplay_key), 200820.4);
    CHECK_EQ(spc::json_find(summary, "final_eval/selfplay_km_per_infraction_source")->string_value,
             "eval/carla_k_exp_0002_1000_redlight/evaluation_summary.json");
    CHECK_EQ(number_member(summary, "final_eval/nuplan_reactive_CLS"), 0.81);
    // the history keeps both reports, the later one on the later step
    REQUIRE(stored.history.size() == 5u);
    CHECK_EQ(number_member(parsed(stored.history[3]), selfplay_key), 691229.3);
    CHECK_EQ(number_member(parsed(stored.history[4]), selfplay_key), 200820.4);
    CHECK_EQ(spc::json_find(parsed(stored.history[4]), "_step")->integer_value, training_last_step + 2);
}

// ---- refusals

TEST_CASE(a_running_training_run_is_refused_without_a_session) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a", /*finished=*/false);
    std::string run_dir = new_run_dir("running");
    size_t log_before = fake.log().size();
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a is still running and a second session would collide with its logger; "
                                       "report again once training has finished");
    CHECK_EQ(log_since(fake, log_before), (std::vector<std::string>{"report status team/proj/run_a"}));
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 3u);

    // a run that was stopped (and could go on) is reported into, and is finished afterwards, as with wandb's library
    spc::WandbStreamPost stopped;
    stopped.preempting = true;
    REQUIRE(spc::wandb_stream_post(fake.client(), {"team", "proj", "run_a"}, stopped).has_value());
    Reported into_stopped = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(into_stopped.outcome.has_value());
    CHECK_EQ(into_stopped.outcome->state_before, "preempting");
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
}

TEST_CASE(a_run_or_project_that_is_not_there_is_refused) {
    wandb_test::FakeWandb fake;
    std::string run_dir = new_run_dir("not_there");
    std::string result = add_selfplay_result(run_dir);
    Reported no_project = send(fake, selfplay_request(run_dir, result));
    REQUIRE(!no_project.outcome.has_value());
    CHECK_EQ(no_project.outcome.error(), "wandb run team/proj/run_a: the project team/proj does not exist on the server");
    put_trained_run(fake, "another_run");
    Reported no_run = send(fake, selfplay_request(run_dir, result));
    REQUIRE(!no_run.outcome.has_value());
    CHECK(contains(no_run.outcome.error(), "wandb run team/proj/run_a does not exist"));
    for (const std::string &entry : fake.log()) CHECK(!contains(entry, "stream team/proj/run_a"));
}

TEST_CASE(refusals_of_the_result_come_before_the_server_is_asked) {
    std::string run_dir = new_run_dir("refused_result");
    std::string result = add_selfplay_result(run_dir);
    write(result, "{\"num_scenarios\": 5, \"num_episodes\": 4, \"metrics_mean\": {\"avg_distance_per_infraction\": 1.0}}");
    std::expected<spc::WandbPreparedReport, std::string> prepared = spc::wandb_prepare_report(selfplay_request(run_dir, result));
    REQUIRE(!prepared.has_value());
    CHECK_EQ(prepared.error(), "incomplete self-play eval: 4 of 5 scenarios finished in " + result);
    // and the run must be named by its config
    write(result, "{\"num_scenarios\": 5, \"num_episodes\": 5, \"metrics_mean\": {\"avg_distance_per_infraction\": 1.0}}");
    write(run_dir + "/config.yaml", "wandb_project: opengigaflow\n");
    prepared = spc::wandb_prepare_report(selfplay_request(run_dir, result));
    REQUIRE(!prepared.has_value());
    CHECK(contains(prepared.error(), "is missing a usable run_name"));
    std::filesystem::remove(run_dir + "/config.yaml");
    CHECK_EQ(spc::wandb_prepare_report(selfplay_request(run_dir, result)).error(), "missing run config " + run_dir + "/config.yaml");
}

TEST_CASE(the_project_comes_from_the_config_unless_one_is_given) {
    std::string run_dir = new_run_dir("project_choice");
    std::string result = add_selfplay_result(run_dir);
    spc::WandbReportRequest request = selfplay_request(run_dir, result);
    request.project_override.reset();
    std::expected<spc::WandbPreparedReport, std::string> prepared = spc::wandb_prepare_report(request);
    REQUIRE(prepared.has_value());
    CHECK_EQ(prepared->address.entity, "team");
    CHECK_EQ(prepared->address.project, "opengigaflow");
    CHECK_EQ(prepared->address.run_id, "run_a");
    CHECK_EQ(prepared->source, "eval/selfplay_run_a/20261122_021500/evaluation_summary.json");
    request.project_override = " ";
    CHECK_EQ(spc::wandb_prepare_report(request).value().address.project, "opengigaflow");
    request.project_override = "self_play_cpp";
    CHECK_EQ(spc::wandb_prepare_report(request).value().address.project, "self_play_cpp");
}

// ---- the read-back

TEST_CASE(the_read_back_waits_for_the_server_to_show_the_report) {
    // the real server showed new summary values only after more than 6 s (2026-11-22, job 6928)
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.report_lag_after_next_post = 3; });
    std::string run_dir = new_run_dir("read_back_waits");
    size_t log_before = fake.log().size();
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(reported.outcome.has_value());
    CHECK_EQ(reported.outcome->read_backs, 4);
    std::vector<std::string> log = log_since(fake, log_before);
    CHECK_EQ(std::count(log.begin(), log.end(), "report status team/proj/run_a"), 5);
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 4u);  // nothing was sent twice

    // waiting 0, 1, 2, ... times the backoff before the reads
    fake.arrange([](wandb_test::FakeWandb &server) { server.report_lag_after_next_post = 2; });
    auto start = std::chrono::steady_clock::now();
    Reported slower = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)), [](spc::WandbReportTiming &timing) {
        timing.read_back_backoff = 0.1;
    });
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    REQUIRE(slower.outcome.has_value());
    CHECK_EQ(slower.outcome->read_backs, 3);
    CHECK(seconds >= 0.3 && seconds < 3.0);  // 0 + 0.1 + 0.2
}

TEST_CASE(a_report_the_server_never_shows_is_a_failure_that_names_the_keys) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.report_lag_after_next_post = 100; });
    std::string run_dir = new_run_dir("never_shown");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a: summary keys differ from the intended report, check them: "
                                       "['final_eval/selfplay_km_per_infraction', 'final_eval/selfplay_km_per_infraction_source']");
    std::vector<std::string> log = fake.log();
    CHECK_EQ(std::count(log.begin(), log.end(), "report status team/proj/run_a"), 13);  // the first read and 12 read-backs
}

TEST_CASE(a_summary_damaged_on_the_way_is_reported) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.summary_entry_lost = "environment/score"; });
    std::string run_dir = new_run_dir("damaged_summary");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a: summary keys differ from the intended report, check them: "
                                       "['environment/score']");
}

TEST_CASE(a_value_that_reaches_only_the_summary_is_reported) {
    // a summary value without a history line is in no chart: the state the reference's runs 0072 to 0077 were left in
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.history_lines_lost = true; });
    std::string run_dir = new_run_dir("only_summary");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a: ['final_eval/selfplay_km_per_infraction'] did not reach the run's "
                                       "history; the charts will not show it");
}

TEST_CASE(server_float_formatting_is_not_a_mismatch) {
    spc::JsonValue expected = parsed("{\"a\":244218.96233697918,\"b\":1,\"c\":\"x\",\"_step\":5}");
    // the value with 16 significant digits, as a server may print it; an integer for a whole float; bookkeeping differs
    CHECK(spc::wandb_summary_mismatches(expected, parsed("{\"a\":244218.9623369792,\"b\":1.0,\"c\":\"x\",\"_step\":6}")).empty());
    CHECK_EQ(spc::wandb_summary_mismatches(expected, parsed("{\"a\":244218.97,\"b\":1,\"c\":\"x\"}")), (std::vector<std::string>{"a"}));
}

// ---- busy servers, lost answers, refusals of posts

TEST_CASE(busy_servers_and_lost_answers_are_waited_out_and_the_line_arrives_once) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) {
        server.busy_graphql_answers = 2;
        server.busy_stream_answers = 1;
        server.lost_stream_answers = 2;  // the line and summary arrive, then the end of the session, unanswered
    });
    std::string run_dir = new_run_dir("busy");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(reported.outcome.has_value());
    wandb_test::FakeRun stored = fake.run("team/proj/run_a");
    CHECK_EQ(stored.history.size(), 4u);
    CHECK_EQ(stored.state, "finished");
    CHECK(std::any_of(reported.log.begin(), reported.log.end(), [](const std::string &line) { return contains(line, "trying again"); }));
}

TEST_CASE(a_server_that_stays_away_fails_the_report_and_sends_nothing) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 1000; });
    std::string run_dir = new_run_dir("away");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)), [](spc::WandbReportTiming &timing) {
        timing.read_patience = 0.2;
    });
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a: RunReportStatus: HTTP 503: the server is busy");
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 3u);
}

TEST_CASE(a_refused_post_still_ends_the_session) {
    // an open session keeps the training run running, which refuses every later report
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) { server.content_post_refusal = wandb_test::Reply{400, "{\"error\":\"bad line\"}"}; });
    std::string run_dir = new_run_dir("refused_post");
    size_t log_before = fake.log().size();
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!reported.outcome.has_value());
    CHECK_EQ(reported.outcome.error(), "wandb run team/proj/run_a: the report was not sent: stream: HTTP 400: bad line");
    CHECK_EQ(log_since(fake, log_before), (std::vector<std::string>{"report status team/proj/run_a", "refused content stream team/proj/run_a",
                                                                    "stream team/proj/run_a complete exitcode=0"}));
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");

    // when even that is refused, the message says so
    fake.arrange([](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{403, "{\"error\":\"no\"}"}; });
    Reported refused = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(!refused.outcome.has_value());
    CHECK(refused.outcome.error().ends_with("stream: HTTP 403: no; the run could not be reported as finished either"));
}

TEST_CASE(the_step_continues_after_the_largest_step_the_server_shows) {
    // right after lines arrived the server shows a placeholder as the last line (_step 0); the history index has the
    // step. wandb's library would log at step 1 here.
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    fake.arrange([](wandb_test::FakeWandb &server) {
        server.placeholder_tail_answers = 1;
        server.history_keys_as_text = true;  // and the index as text holding the object, which is read as well
    });
    std::string run_dir = new_run_dir("placeholder");
    Reported reported = send(fake, selfplay_request(run_dir, add_selfplay_result(run_dir)));
    REQUIRE(reported.outcome.has_value());
    CHECK_EQ(reported.outcome->step, training_last_step + 1);
}

// ---- one report of a run at a time

TEST_CASE(a_report_waits_for_the_runs_lock) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    std::string run_dir = new_run_dir("lock");
    std::string result = add_selfplay_result(run_dir);
    size_t log_before = fake.log().size();
    // another report of the run holds the lock (an flock on its own open file, as another process's)
    int held = ::open((run_dir + "/.eval_wandb_report.lock").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0666);
    REQUIRE(held >= 0);
    REQUIRE(::flock(held, LOCK_EX) == 0);
    std::expected<spc::WandbPreparedReport, std::string> prepared = spc::wandb_prepare_report(selfplay_request(run_dir, result));
    REQUIRE(prepared.has_value());
    spc::WandbServer server = fake.client();
    spc::WandbReportOptions options;
    options.timing = fast_timing();
    std::vector<std::string> log;  // written by the reporter's thread, read after it has ended
    options.log = [&](std::string_view line) { log.emplace_back(line); };
    std::expected<spc::WandbReportOutcome, std::string> outcome = std::unexpected(std::string("not run"));
    std::thread reporter([&] { outcome = spc::wandb_send_report(server, *prepared, run_dir, options); });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    CHECK(log_since(fake, log_before).empty());  // it has not asked the server yet
    ::close(held);                                // the other report ends
    reporter.join();
    if (!outcome) test::note(outcome.error());
    REQUIRE(outcome.has_value());
    CHECK(std::any_of(log.begin(), log.end(), [](const std::string &line) { return contains(line, "another report of this run holds"); }));
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 4u);
}

TEST_CASE(a_run_folder_without_room_for_the_lock_is_an_error) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    std::string run_dir = new_run_dir("no_lock");
    std::string result = add_selfplay_result(run_dir);
    std::expected<spc::WandbPreparedReport, std::string> prepared = spc::wandb_prepare_report(selfplay_request(run_dir, result));
    REQUIRE(prepared.has_value());
    spc::WandbReportOptions options;
    options.timing = fast_timing();
    std::expected<spc::WandbReportOutcome, std::string> outcome =
        spc::wandb_send_report(fake.client(), *prepared, run_dir + "/no_such_folder", options);
    REQUIRE(!outcome.has_value());
    CHECK(outcome.error().starts_with("the report lock " + run_dir + "/no_such_folder/.eval_wandb_report.lock cannot be opened"));
}

// ---- the parts without network

TEST_CASE(the_continuation_is_where_wandbs_library_resumes) {
    spc::WandbRunReportStatus status;
    status.status.run_exists = true;
    status.status.history_line_count = 3;
    status.status.last_step = 300;
    status.status.last_runtime = 59.9;
    status.status.summary = parsed("{\"_runtime\":60.5,\"_wandb\":{\"runtime\":61}}");
    status.keys_last_step = 300;
    spc::WandbReportContinuation continuation = spc::wandb_report_continuation(status).value();
    CHECK_EQ(continuation.step, 301);
    CHECK_EQ(continuation.runtime_seconds, 61);  // the largest of the three, whole seconds
    status.status.summary = parsed("{\"_runtime\":75.99}");
    CHECK_EQ(spc::wandb_report_continuation(status).value().runtime_seconds, 75);
    // the placeholder of the tail, and an index that lags: the larger step counts
    status.status.last_step = 0;
    CHECK_EQ(spc::wandb_report_continuation(status).value().step, 301);
    status.status.last_step = 400;
    CHECK_EQ(spc::wandb_report_continuation(status).value().step, 401);
    status.keys_last_step.reset();
    CHECK_EQ(spc::wandb_report_continuation(status).value().step, 401);
    // a run without history starts at step 0; lines without any step shown are an error
    status.status.last_step.reset();
    CHECK(!spc::wandb_report_continuation(status).has_value());
    status.status.history_line_count = 0;
    status.status.summary = spc::json_object();
    status.status.last_runtime.reset();
    CHECK_EQ(spc::wandb_report_continuation(status).value().step, 0);
    CHECK_EQ(spc::wandb_report_continuation(status).value().runtime_seconds, 0);
}

TEST_CASE(the_history_line_and_the_summary_are_exact) {
    std::vector<spc::WandbEvalMetric> metrics = {{"final_eval/alpasim_score", 0.7832}, {"final_eval/alpasim_km_per_at_fault_incident", 6.4502}};
    CHECK_EQ(spc::wandb_report_history_line(metrics, 1000190509057, 3600.25, 1763800000.123456),
             "{\"final_eval/alpasim_score\":0.7832,\"final_eval/alpasim_km_per_at_fault_incident\":6.4502,"
             "\"_step\":1000190509057,\"_runtime\":3600.25,\"_timestamp\":1763800000.123456}");
    // entries keep their place, new ones come behind; _wandb keeps its other members
    spc::JsonValue server = parsed("{\"final_eval/alpasim_score\":0.5,\"x\":1,\"_wandb\":{\"runtime\":10,\"other\":true},\"_step\":7}");
    CHECK_EQ(spc::json_write(spc::wandb_report_summary(server, metrics, "eval/a/results.txt", 8, 12.75, 1763800000.5)),
             "{\"final_eval/alpasim_score\":0.7832,\"x\":1,\"_wandb\":{\"runtime\":12,\"other\":true},\"_step\":8,"
             "\"final_eval/alpasim_km_per_at_fault_incident\":6.4502,\"final_eval/alpasim_score_source\":\"eval/a/results.txt\","
             "\"final_eval/alpasim_km_per_at_fault_incident_source\":\"eval/a/results.txt\",\"_runtime\":12.75,\"_timestamp\":1763800000.5}");
    CHECK_EQ(spc::json_write(spc::wandb_report_expected_summary(spc::json_array(), {metrics.data(), 1}, "s")),
             "{\"final_eval/alpasim_score\":0.7832,\"final_eval/alpasim_score_source\":\"s\"}");
}

TEST_CASE(summary_mismatches_are_found_as_the_python_report_finds_them) {
    spc::JsonValue expected = parsed("{\"n\":0.1,\"i\":3,\"s\":\"x\",\"o\":{\"a\":1,\"b\":[1,2]},\"t\":true,\"z\":null,\"_step\":1}");
    CHECK(spc::wandb_summary_mismatches(expected, parsed("{\"z\":null,\"o\":{\"b\":[1,2],\"a\":1},\"t\":true,\"s\":\"x\",\"i\":3.0,"
                                                         "\"n\":0.10000000001,\"_step\":2,\"_runtime\":5}"))
              .empty());
    // a name that one side lacks counts as null there; nested values must be the same exactly
    CHECK_EQ(spc::wandb_summary_mismatches(expected, parsed("{\"n\":0.1001,\"i\":3,\"s\":\"y\",\"o\":{\"a\":1.0,\"b\":[1,2]},\"t\":1,\"new\":1}")),
             (std::vector<std::string>{"n", "new", "o", "s"}));
    CHECK_EQ(spc::wandb_summary_mismatches(parsed("{\"a\":1}"), parsed("{}")), (std::vector<std::string>{"a"}));
    CHECK(spc::wandb_summary_mismatches(parsed("{}"), parsed("{\"a\":null}")).empty());
    // an infinity is close to nothing else
    spc::JsonValue infinite = spc::json_object();
    spc::json_object_set(infinite, "a", spc::json_number(std::numeric_limits<double>::infinity()));
    CHECK_EQ(spc::wandb_summary_mismatches(infinite, parsed("{\"a\":1e308}")), (std::vector<std::string>{"a"}));
    CHECK(spc::wandb_summary_mismatches(infinite, infinite).empty());
}

// ---- the program

namespace {

struct ProgramRun {
    int exit_code = -1;
    std::string output;  // standard output and standard error together
};

// Runs spc_wandb with exactly these arguments and environment variables.
ProgramRun run_program(const std::vector<std::string> &arguments, const std::vector<std::string> &environment) {
    std::vector<std::string> argument_texts = {SPC_WANDB_PROGRAM_FOR_TESTS};
    argument_texts.insert(argument_texts.end(), arguments.begin(), arguments.end());
    std::vector<char *> argv;
    for (std::string &text : argument_texts) argv.push_back(text.data());
    argv.push_back(nullptr);
    std::vector<std::string> environment_texts = environment;
    if (const char *path = std::getenv("PATH")) environment_texts.push_back(std::string("PATH=") + path);
    std::vector<char *> envp;
    for (std::string &text : environment_texts) envp.push_back(text.data());
    envp.push_back(nullptr);
    int output_pipe[2];
    REQUIRE(::pipe2(output_pipe, O_CLOEXEC) == 0);
    pid_t child = ::fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        ::dup2(output_pipe[1], 1);
        ::dup2(output_pipe[1], 2);
        ::execve(argv[0], argv.data(), envp.data());
        ::_exit(127);
    }
    ::close(output_pipe[1]);
    ProgramRun run;
    char buffer[4096];
    for (;;) {
        ssize_t count = ::read(output_pipe[0], buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        run.output.append(buffer, (size_t) count);
    }
    ::close(output_pipe[0]);
    int status = 0;
    ::waitpid(child, &status, 0);
    run.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return run;
}

// Checks that the program's output holds `part`; shows the output when it does not.
void check_output_has(const ProgramRun &run, std::string_view part, std::source_location where = std::source_location::current()) {
    bool found = contains(run.output, part);
    test::record_check(found, where, found ? std::string{} : std::format("the output lacks '{}'; it is:\n{}", part, run.output));
}

// The environment of a report on the fake server: its address, the team, and the key in a file of the user.
std::vector<std::string> report_environment(wandb_test::FakeWandb &fake, const std::string &directory) {
    std::string key_file = directory + "/the_key";
    wandb_test::write_file(key_file, fake.valid_key + "\n", 0600);
    return {"WANDB_BASE_URL=" + fake.server.base_url(), "WANDB_ENTITY=team", "WANDB_API_KEY_FILE=" + key_file, "HOME=" + directory};
}

}  // namespace

TEST_CASE(the_program_reports_a_result_and_says_what_it_did) {
    wandb_test::FakeWandb fake;
    put_trained_run(fake, "run_a");
    std::string run_dir = new_run_dir("program_reports");
    std::string result = add_selfplay_result(run_dir);
    std::vector<std::string> environment = report_environment(fake, run_dir);
    environment.push_back("WANDB_PROJECT=proj");  // the config names the default project, as for a run trained without wandb
    ProgramRun run = run_program({"report", "selfplay", result, "--run-dir", run_dir}, environment);
    CHECK_EQ(run.exit_code, 0);
    // the value as Python prints it too (repr of 244218962.33697918 / 1000: 244218.96233697917)
    check_output_has(run, "wandb run team/proj/run_a: final_eval/selfplay_km_per_infraction = 244218.96233697917 "
                          "(eval/selfplay_run_a/20261122_021500/evaluation_summary.json)\n");
    check_output_has(run, "key from the file " + run_dir + "/the_key");
    CHECK(!contains(run.output, fake.valid_key));
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 4u);

    // --project names the project as well, before WANDB_PROJECT and the config
    put_trained_run(fake, "run_a_elsewhere");
    fake.arrange([](wandb_test::FakeWandb &server) { server.projects.insert("team/other"); });
    write(run_dir + "/config.yaml", "run_name: run_a_elsewhere\nwandb_project: opengigaflow\n");
    ProgramRun elsewhere = run_program({"report", "selfplay", result, "--run-dir", run_dir, "--project", "other"}, environment);
    CHECK_EQ(elsewhere.exit_code, 1);  // the run is in "proj": in "other" it is not there
    check_output_has(elsewhere, "spc_wandb: wandb run team/other/run_a_elsewhere does not exist");
}

TEST_CASE(the_program_refuses_an_incomplete_result_before_it_looks_for_the_key) {
    wandb_test::FakeWandb fake;
    std::string run_dir = new_run_dir("program_refuses");
    std::string overview = run_dir + "/eval/nuplan_val14_x/overview.csv";
    write(overview, "CLS,NAC\n0.9028,0.98\n");
    write(run_dir + "/eval/nuplan_val14_x/scenarios.csv", "scenario\na\nb\nc\nd\n");
    // no key anywhere: the refusal comes first
    std::vector<std::string> environment = {"WANDB_BASE_URL=" + fake.server.base_url(), "WANDB_ENTITY=team", "HOME=" + run_dir};
    ProgramRun run = run_program({"report", "nuplan_reactive", overview, "--run-dir", run_dir, "--expected-episode-count", "5"}, environment);
    CHECK_EQ(run.exit_code, 1);
    check_output_has(run, "spc_wandb: incomplete nuPlan eval: 4 of 5 scenarios scored in " + run_dir + "/eval/nuplan_val14_x/scenarios.csv");
    CHECK(fake.log().empty());
    // a complete result without a key: the key is the next thing it needs
    ProgramRun no_key = run_program({"report", "nuplan_reactive", overview, "--run-dir", run_dir, "--expected-episode-count", "4"}, environment);
    CHECK_EQ(no_key.exit_code, 1);
    check_output_has(no_key, "spc_wandb: no API key");
    CHECK(fake.log().empty());
    // without the entity nothing is read at all
    ProgramRun no_entity = run_program({"report", "nuplan_reactive", overview, "--run-dir", run_dir, "--expected-episode-count", "4"},
                                       {"WANDB_BASE_URL=" + fake.server.base_url(), "HOME=" + run_dir});
    CHECK_EQ(no_entity.exit_code, 1);
    check_output_has(no_entity, "no entity");
}

TEST_CASE(wrong_arguments_of_report_are_usage_errors) {
    std::string run_dir = new_run_dir("program_usage");
    std::vector<std::vector<std::string>> wrong = {
        {"report", "longest6_v3", "r.csv", "--run-dir", run_dir},
        {"report", "selfplay", "--run-dir", run_dir},
        {"report", "selfplay", "s.json"},
        {"report", "selfplay", "s.json", "extra", "--run-dir", run_dir},
        {"report", "selfplay", "s.json", "--run-dir", run_dir, "--mark", "finished"},
        {"report", "selfplay", "s.json", "--run-dir", run_dir, "--run-id", "x"},
        {"report", "nuplan_reactive", "o.csv", "--run-dir", run_dir, "--expected-episode-count", "many"},
        {"upload", run_dir, "--run-dir", run_dir},
        {"upload", run_dir, "--expected-episode-count", "3"},
        {"check", "extra"},
    };
    for (const std::vector<std::string> &arguments : wrong) {
        ProgramRun run = run_program(arguments, {"HOME=" + run_dir});
        if (run.exit_code != 2) test::note(arguments[0] + " " + arguments[1]);
        CHECK_EQ(run.exit_code, 2);
        check_output_has(run, "usage: spc_wandb");
    }
    CHECK(contains(run_program({"report", "longest6_v3", "r.csv", "--run-dir", run_dir}, {}).output, "unknown evaluation 'longest6_v3'"));
    CHECK(contains(run_program({"report", "selfplay", "s.json"}, {}).output, "report needs --run-dir"));
    CHECK(contains(run_program({"upload", run_dir, "--run-dir", run_dir}, {}).output, "--run-dir is not an option of upload"));
    // `report` alone is how eval/scripts/kesai/report_run_evals.sh tells this program from one built before the report
    // command, which answers "unknown command 'report'" (src/app/wandb_main.cpp until 2026-11-23)
    ProgramRun bare = run_program({"report"}, {});
    CHECK_EQ(bare.exit_code, 2);
    check_output_has(bare, "spc_wandb: report needs an evaluation and its result file");
    CHECK(!contains(bare.output, "unknown command"));
    CHECK(contains(run_program({"publish"}, {}).output, "unknown command 'publish'"));
}
