// Tests of src/wandb/wandb_api against the in-memory wandb server of fake_wandb_server.hpp: what each request
// sends, what it makes of the answers the real server gives (recorded on 2026-11-22), and how failures are sorted
// into "try again", "refused" and "not understood".
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/fake_wandb_server.hpp"
#include "wandb/wandb_api.hpp"

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

const spc::WandbRunAddress run_a{"team", "proj", "run_a"};

// The "variables" object of the last GraphQL request the server received.
spc::JsonValue last_variables(wandb_test::FakeWandb &fake) {
    std::vector<wandb_test::ReceivedRequest> seen = fake.server.received();
    spc::JsonValue body = spc::json_parse(seen.back().body).value();
    return *spc::json_find(body, "variables");
}

std::string last_query(wandb_test::FakeWandb &fake) {
    std::vector<wandb_test::ReceivedRequest> seen = fake.server.received();
    spc::JsonValue body = spc::json_parse(seen.back().body).value();
    return spc::json_find(body, "query")->string_value;
}

const char *kind_name(spc::WandbErrorKind kind) {
    switch (kind) {
        case spc::WandbErrorKind::transient: return "transient";
        case spc::WandbErrorKind::refused: return "refused";
        case spc::WandbErrorKind::unexpected: return "unexpected";
    }
    return "?";
}

}  // namespace

TEST_CASE(stream_bodies_are_exact) {
    spc::WandbStreamPost heartbeat;
    CHECK_EQ(spc::wandb_stream_body(heartbeat), "{\"complete\":false,\"failed\":false}");

    spc::WandbStreamPost lines;
    lines.history_offset = 3;
    lines.history_lines = {"{\"a\":1,\"_step\":5}", "{\"a\":2,\"_step\":6}"};
    CHECK_EQ(spc::wandb_stream_body(lines),
             "{\"files\":{\"wandb-history.jsonl\":{\"offset\":3,\"content\":[\"{\\\"a\\\":1,\\\"_step\\\":5}\","
             "\"{\\\"a\\\":2,\\\"_step\\\":6}\"]}}}");

    spc::WandbStreamPost with_summary = lines;
    with_summary.summary_line = "{\"a\":2}";
    CHECK_EQ(spc::wandb_stream_body(with_summary),
             "{\"files\":{\"wandb-history.jsonl\":{\"offset\":3,\"content\":[\"{\\\"a\\\":1,\\\"_step\\\":5}\","
             "\"{\\\"a\\\":2,\\\"_step\\\":6}\"]},\"wandb-summary.json\":{\"offset\":0,\"content\":[\"{\\\"a\\\":2}\"]}}}");

    spc::WandbStreamPost summary_only;
    summary_only.summary_line = "{}";
    CHECK_EQ(spc::wandb_stream_body(summary_only), "{\"files\":{\"wandb-summary.json\":{\"offset\":0,\"content\":[\"{}\"]}}}");

    spc::WandbStreamPost finished;
    finished.exit_code = 0;
    CHECK_EQ(spc::wandb_stream_body(finished), "{\"complete\":true,\"exitcode\":0}");
    spc::WandbStreamPost failed;
    failed.exit_code = 137;
    CHECK_EQ(spc::wandb_stream_body(failed), "{\"complete\":true,\"exitcode\":137}");
    spc::WandbStreamPost stopped;
    stopped.preempting = true;
    CHECK_EQ(spc::wandb_stream_body(stopped), "{\"complete\":false,\"preempting\":true}");

    // the last lines of a run and its end can travel together
    spc::WandbStreamPost last = with_summary;
    last.exit_code = 0;
    CHECK(spc::wandb_stream_body(last).ends_with("]}},\"complete\":true,\"exitcode\":0}"));
    for (const spc::WandbStreamPost &post : {heartbeat, lines, with_summary, summary_only, finished, failed, stopped, last}) {
        CHECK(spc::json_parse(spc::wandb_stream_body(post)).has_value());
    }
}

TEST_CASE(path_segments_are_percent_encoded) {
    CHECK_EQ(spc::wandb_percent_encode("bern_jaeger-ke-sai"), "bern_jaeger-ke-sai");
    CHECK_EQ(spc::wandb_percent_encode("cpp_k_scaled_0085_1000"), "cpp_k_scaled_0085_1000");
    CHECK_EQ(spc::wandb_percent_encode("A.b~c"), "A.b~c");
    CHECK_EQ(spc::wandb_percent_encode("my project/x?y#z"), "my%20project%2Fx%3Fy%23z");
    CHECK_EQ(spc::wandb_percent_encode("\xc3\xa4%"), "%C3%A4%25");
    CHECK_EQ(spc::wandb_percent_encode(""), "");
}

TEST_CASE(viewer_names_the_user_and_the_teams) {
    wandb_test::FakeWandb fake;
    std::expected<spc::WandbViewer, spc::WandbError> viewer = spc::wandb_viewer(fake.client());
    if (!viewer) test::note(viewer.error().message);
    REQUIRE(viewer.has_value());
    CHECK_EQ(viewer->username, "tester");
    CHECK_EQ(viewer->default_entity, "wrong-team");
    CHECK_EQ(viewer->teams, (std::vector<std::string>{"wrong-team", "team"}));
    CHECK(last_query(fake).starts_with("query Viewer"));
    // nothing personal is asked for
    CHECK(!contains(last_query(fake), "email"));
}

TEST_CASE(a_wrong_key_is_refused_and_not_repeated_in_the_message) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    server.api_key = "wrong-s3cr3t";
    std::expected<spc::WandbViewer, spc::WandbError> viewer = spc::wandb_viewer(server);
    REQUIRE(!viewer.has_value());
    CHECK_EQ(kind_name(viewer.error().kind), "refused");
    CHECK_EQ(viewer.error().http_status, 401);
    CHECK_EQ(viewer.error().message, "Viewer: HTTP 401: not logged in");
    CHECK(!contains(viewer.error().message, "s3cr3t"));
}

TEST_CASE(status_tells_project_run_and_history_apart) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    std::expected<spc::WandbRunStatus, spc::WandbError> status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK(!status->project_exists);
    CHECK(!status->run_exists);
    CHECK(last_query(fake).starts_with("query RunResumeStatus"));
    CHECK_EQ(spc::json_write(last_variables(fake)), "{\"project\":\"proj\",\"entity\":\"team\",\"name\":\"run_a\"}");

    // the project exists through another run
    REQUIRE(spc::wandb_upsert_run(server, {"team", "proj", "other"}, {}).has_value());
    status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK(status->project_exists);
    CHECK(!status->run_exists);

    // a new run without history
    spc::WandbRunSettings settings;
    settings.display_name = "Run A";
    REQUIRE(spc::wandb_upsert_run(server, run_a, settings).has_value());
    status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK(status->run_exists);
    CHECK_EQ(status->display_name, "Run A");
    CHECK_EQ(status->history_line_count, 0);
    CHECK(!status->last_step.has_value());
    CHECK_EQ(spc::json_write(status->summary), "{}");

    // history: the count, and of the last line its step and runtime
    spc::WandbStreamPost post;
    post.history_lines = {"{\"x\":1.0,\"_step\":100,\"_runtime\":10.5,\"_timestamp\":1.7e+09}",
                          "{\"x\":2.0,\"_step\":1000022736896,\"_runtime\":21.25,\"_timestamp\":1.7e+09}"};
    post.summary_line = "{\"x\":2.0,\"final_eval/score\":0.5}";
    REQUIRE(spc::wandb_stream_post(server, run_a, post).has_value());
    status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK_EQ(status->history_line_count, 2);
    CHECK_EQ(status->last_step.value_or(-1), 1000022736896);
    CHECK_EQ(status->last_runtime.value_or(-1.0), 21.25);
    // the summary of a running run reads as empty on the real server; it is there once the run has ended
    CHECK_EQ(spc::json_write(status->summary), "{}");
    spc::WandbStreamPost finished;
    finished.exit_code = 0;
    REQUIRE(spc::wandb_stream_post(server, run_a, finished).has_value());
    status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK_EQ(spc::json_write(status->summary), "{\"x\":2.0,\"final_eval/score\":0.5}");

    // the placeholder the server shows right after it took lines
    fake.arrange([&](wandb_test::FakeWandb &server) { server.placeholder_tail_answers = 1; });
    status = spc::wandb_run_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK_EQ(status->history_line_count, 2);
    CHECK_EQ(status->last_step.value_or(-1), 0);
}

TEST_CASE(report_status_adds_the_state_and_the_history_index) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    std::expected<spc::WandbRunReportStatus, spc::WandbError> status = spc::wandb_run_report_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK(!status->status.project_exists);
    CHECK_EQ(status->state, "");
    CHECK(last_query(fake).starts_with("query RunReportStatus ($project: String, $entity: String, $name: String!) { "
                                       "model(name: $project, entityName: $entity) { name bucket(name: $name, missingOk: true) {"));
    CHECK(contains(last_query(fake), " state ") && contains(last_query(fake), " historyKeys "));
    CHECK_EQ(spc::json_write(last_variables(fake)), "{\"project\":\"proj\",\"entity\":\"team\",\"name\":\"run_a\"}");

    // a run without history: no index
    REQUIRE(spc::wandb_upsert_run(server, run_a, {}).has_value());
    status = spc::wandb_run_report_status(server, run_a);
    REQUIRE(status.has_value());
    CHECK(status->status.run_exists);
    CHECK_EQ(status->state, "running");
    CHECK(!status->keys_last_step.has_value());
    CHECK(status->history_keys.empty());

    // lines and the end of the run: everything of RunResumeStatus, and the state and index
    spc::WandbStreamPost post;
    post.history_lines = {"{\"x\":1.0,\"_step\":100,\"_runtime\":10.5}", "{\"y\":2.0,\"x\":3.0,\"_step\":1000022736896,\"_runtime\":21.25}"};
    post.summary_line = "{\"x\":3.0,\"y\":2.0}";
    REQUIRE(spc::wandb_stream_post(server, run_a, post).has_value());
    spc::WandbStreamPost finished;
    finished.exit_code = 0;
    REQUIRE(spc::wandb_stream_post(server, run_a, finished).has_value());
    for (bool as_text : {false, true}) {
        fake.arrange([&](wandb_test::FakeWandb &server) { server.history_keys_as_text = as_text; });
        status = spc::wandb_run_report_status(server, run_a);
        if (!status) test::note(status.error().message);
        REQUIRE(status.has_value());
        CHECK_EQ(status->state, "finished");
        CHECK_EQ(status->status.history_line_count, 2);
        CHECK_EQ(status->status.last_step.value_or(-1), 1000022736896);
        CHECK_EQ(status->status.last_runtime.value_or(-1.0), 21.25);
        CHECK_EQ(spc::json_write(status->status.summary), "{\"x\":3.0,\"y\":2.0}");
        CHECK_EQ(status->keys_last_step.value_or(-1), 1000022736896);
        CHECK_EQ(status->history_keys, (std::vector<std::string>{"x", "y"}));
    }
    // the resume query of the uploader is unchanged
    CHECK(spc::wandb_run_status(server, run_a).has_value());
    CHECK(last_query(fake).starts_with("query RunResumeStatus"));
    CHECK(!contains(last_query(fake), "historyKeys"));
}

TEST_CASE(report_status_answers_that_do_not_fit_are_unexpected) {
    // a server whose answers to RunReportStatus have the wrong shapes; the answer is set by this thread and read by
    // the server's, so it is guarded
    std::mutex answer_mutex;
    std::string answer;
    auto set_answer = [&](std::string text) {
        std::lock_guard<std::mutex> lock(answer_mutex);
        answer = std::move(text);
    };
    wandb_test::StandInServer stand_in([&](const wandb_test::ReceivedRequest &) {
        std::lock_guard<std::mutex> lock(answer_mutex);
        return wandb_test::Reply{200, answer};
    });
    spc::WandbServer server;
    server.base_url = stand_in.base_url();
    server.api_key = "k";
    server.timeout_seconds = 10;
    auto with_bucket = [](std::string_view fields) {
        return std::format("{{\"data\":{{\"model\":{{\"name\":\"proj\",\"bucket\":{{\"name\":\"run_a\",\"historyLineCount\":0{}}}}}}}}}", fields);
    };
    struct Case {
        std::string fields;
        std::string message;
    };
    for (const Case &item : std::vector<Case>{
             {",\"state\":5", "RunReportStatus: state is not a string"},
             {",\"historyKeys\":[1]", "RunReportStatus: historyKeys is not a JSON object"},
             {",\"historyKeys\":\"{nope\"", "RunReportStatus: historyKeys is text that is not JSON"},
             {",\"historyKeys\":{\"lastStep\":\"7\"}", "RunReportStatus: historyKeys.lastStep is not a whole number"},
             {",\"historyKeys\":{\"lastStep\":7.5}", "RunReportStatus: historyKeys.lastStep is not a whole number"},
             {",\"historyKeys\":{\"keys\":[\"x\"]}", "RunReportStatus: historyKeys.keys is not a JSON object"},
         }) {
        set_answer(with_bucket(item.fields));
        std::expected<spc::WandbRunReportStatus, spc::WandbError> status = spc::wandb_run_report_status(server, run_a);
        REQUIRE(!status.has_value());
        CHECK_EQ(kind_name(status.error().kind), "unexpected");
        CHECK_EQ(status.error().message, item.message);
    }
    // what may be missing: the state, the index, its step (a run without history), lastStep written as 7.0
    for (std::string_view fields : {"", ",\"state\":null,\"historyKeys\":null", ",\"historyKeys\":\"null\"", ",\"historyKeys\":{}",
                                    ",\"historyKeys\":{\"lastStep\":7.0,\"keys\":{}}"}) {
        set_answer(with_bucket(fields));
        std::expected<spc::WandbRunReportStatus, spc::WandbError> status = spc::wandb_run_report_status(server, run_a);
        if (!status) test::note(status.error().message);
        CHECK(status.has_value());
    }
    set_answer(with_bucket(",\"historyKeys\":{\"lastStep\":7.0,\"keys\":{}}"));
    CHECK_EQ(spc::wandb_run_report_status(server, run_a).value().keys_last_step.value_or(-1), 7);
}

TEST_CASE(upsert_creates_a_run_and_then_attaches_to_it) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    spc::WandbRunSettings settings;
    settings.display_name = "cpp run \"A\"";
    settings.group = "k_scaled_0085";
    settings.tags = {"cpp", "reference_design"};
    settings.config_json = "{\"run_name\":{\"value\":\"run_a\"},\"train\":{\"value\":{\"seed\":1000}}}";
    settings.host = "rtx-02";
    settings.program = "spc_train";
    std::expected<spc::WandbUpsertResult, spc::WandbError> created = spc::wandb_upsert_run(server, run_a, settings);
    if (!created) test::note(created.error().message);
    REQUIRE(created.has_value());
    CHECK(created->inserted);
    CHECK_EQ(created->entity, "team");
    CHECK_EQ(created->project, "proj");
    CHECK_EQ(created->run_id, "run_a");
    CHECK_EQ(created->display_name, "cpp run \"A\"");
    CHECK_EQ(created->history_line_count, 0);

    CHECK(last_query(fake).starts_with("mutation UpsertBucket ($id: String, $name: String, $project: String, $entity: String,"));
    CHECK_EQ(spc::json_write(last_variables(fake)),
             "{\"project\":\"proj\",\"entity\":\"team\",\"name\":\"run_a\",\"displayName\":\"cpp run \\\"A\\\"\","
             "\"groupName\":\"k_scaled_0085\",\"tags\":[\"cpp\",\"reference_design\"],"
             "\"config\":\"{\\\"run_name\\\":{\\\"value\\\":\\\"run_a\\\"},\\\"train\\\":{\\\"value\\\":{\\\"seed\\\":1000}}}\","
             "\"host\":\"rtx-02\",\"program\":\"spc_train\"}");
    wandb_test::FakeRun stored = fake.run("team/proj/run_a");
    CHECK_EQ(stored.display_name, "cpp run \"A\"");
    CHECK_EQ(stored.group, "k_scaled_0085");
    CHECK_EQ(stored.tags, (std::vector<std::string>{"cpp", "reference_design"}));
    CHECK_EQ(stored.config_json, settings.config_json);
    CHECK_EQ(stored.host, "rtx-02");

    // the same id again: attached, and settings that are not given stay as they are on the server
    spc::WandbStreamPost post;
    post.history_lines = {"{\"_step\":1,\"_runtime\":1.0}"};
    REQUIRE(spc::wandb_stream_post(server, run_a, post).has_value());
    std::expected<spc::WandbUpsertResult, spc::WandbError> attached = spc::wandb_upsert_run(server, run_a, {});
    REQUIRE(attached.has_value());
    CHECK(!attached->inserted);
    CHECK_EQ(attached->history_line_count, 1);
    CHECK_EQ(spc::json_write(last_variables(fake)), "{\"project\":\"proj\",\"entity\":\"team\",\"name\":\"run_a\"}");
    stored = fake.run("team/proj/run_a");
    CHECK_EQ(stored.display_name, "cpp run \"A\"");
    CHECK_EQ(stored.config_json, settings.config_json);
    CHECK_EQ(stored.upserts, 2);
}

TEST_CASE(a_team_the_key_cannot_write_to_is_a_refusal) {
    // the answer the real server gave on 2026-11-22 for a team the key had only read access to
    wandb_test::FakeWandb fake;
    std::expected<spc::WandbUpsertResult, spc::WandbError> refused =
        spc::wandb_upsert_run(fake.client(), {"emerge", "proj", "run_a"}, {});
    REQUIRE(!refused.has_value());
    CHECK_EQ(kind_name(refused.error().kind), "refused");
    CHECK_EQ(refused.error().http_status, 403);
    CHECK_EQ(refused.error().message,
             "UpsertBucket: HTTP 403: the provided API key cannot access this resource, check credentials");
    CHECK_EQ(fake.run("emerge/proj/run_a").state, "absent");
}

TEST_CASE(a_run_that_the_server_puts_elsewhere_is_not_written_to) {
    wandb_test::FakeWandb fake;
    fake.arrange([&](wandb_test::FakeWandb &server) { server.upsert_lands_in = "wrong-team"; });
    std::expected<spc::WandbUpsertResult, spc::WandbError> result = spc::wandb_upsert_run(fake.client(), run_a, {});
    REQUIRE(!result.has_value());
    CHECK_EQ(kind_name(result.error().kind), "unexpected");
    CHECK_EQ(result.error().message, "UpsertBucket: the server put the run at wrong-team/proj/run_a instead of team/proj/run_a");
}

TEST_CASE(a_busy_server_is_worth_another_try_and_nonsense_is_not) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 1; });
    std::expected<spc::WandbRunStatus, spc::WandbError> busy = spc::wandb_run_status(server, run_a);
    REQUIRE(!busy.has_value());
    CHECK_EQ(kind_name(busy.error().kind), "transient");
    CHECK_EQ(busy.error().http_status, 503);
    CHECK_EQ(busy.error().message, "RunResumeStatus: HTTP 503: the server is busy");
    CHECK(spc::wandb_run_status(server, run_a).has_value());

    fake.arrange([&](wandb_test::FakeWandb &server) { server.garbage_graphql_answers = true; });
    std::expected<spc::WandbRunStatus, spc::WandbError> garbage = spc::wandb_run_status(server, run_a);
    REQUIRE(!garbage.has_value());
    CHECK_EQ(kind_name(garbage.error().kind), "unexpected");
    CHECK(garbage.error().message.starts_with("RunResumeStatus: the answer is not JSON"));
}

TEST_CASE(a_server_that_is_not_there_is_worth_another_try) {
    spc::WandbServer server;
    server.base_url = std::format("http://127.0.0.1:{}/", wandb_test::unused_port());
    server.api_key = "s3cr3t-key";
    server.timeout_seconds = 5;
    std::expected<spc::WandbViewer, spc::WandbError> viewer = spc::wandb_viewer(server);
    REQUIRE(!viewer.has_value());
    CHECK_EQ(kind_name(viewer.error().kind), "transient");
    CHECK_EQ(viewer.error().http_status, 0);
    CHECK(viewer.error().message.starts_with("Viewer: curl exit code 7"));
    CHECK(!contains(viewer.error().message, "s3cr3t"));
    std::expected<void, spc::WandbError> post = spc::wandb_stream_post(server, run_a, {});
    REQUIRE(!post.has_value());
    CHECK_EQ(kind_name(post.error().kind), "transient");
    CHECK(post.error().message.starts_with("stream: curl exit code 7"));

    // a program that cannot be started is not a matter of patience
    server.http.curl_program = "/no/such/curl";
    viewer = spc::wandb_viewer(server);
    REQUIRE(!viewer.has_value());
    CHECK_EQ(kind_name(viewer.error().kind), "unexpected");
}

TEST_CASE(stream_posts_store_lines_by_position) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    REQUIRE(spc::wandb_upsert_run(server, run_a, {}).has_value());
    spc::WandbStreamPost first;
    first.history_lines = {"{\"_step\":1}", "{\"_step\":2}", "{\"_step\":3}"};
    REQUIRE(spc::wandb_stream_post(server, run_a, first).has_value());
    // the same lines once more (an answer that got lost), then the next ones
    REQUIRE(spc::wandb_stream_post(server, run_a, first).has_value());
    spc::WandbStreamPost second;
    second.history_offset = 3;
    second.history_lines = {"{\"_step\":4}"};
    second.summary_line = "{\"_step\":4}";
    REQUIRE(spc::wandb_stream_post(server, run_a, second).has_value());
    wandb_test::FakeRun stored = fake.run("team/proj/run_a");
    CHECK_EQ(stored.history, (std::vector<std::string>{"{\"_step\":1}", "{\"_step\":2}", "{\"_step\":3}", "{\"_step\":4}"}));
    CHECK_EQ(stored.summary, "{\"_step\":4}");
    CHECK_EQ(stored.state, "running");

    REQUIRE(spc::wandb_stream_post(server, run_a, {}).has_value());
    CHECK_EQ(fake.run("team/proj/run_a").heartbeats, 1);
    spc::WandbStreamPost stopped;
    stopped.preempting = true;
    REQUIRE(spc::wandb_stream_post(server, run_a, stopped).has_value());
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    spc::WandbStreamPost failed;
    failed.exit_code = 9;
    REQUIRE(spc::wandb_stream_post(server, run_a, failed).has_value());
    CHECK_EQ(fake.run("team/proj/run_a").state, "failed");
    CHECK_EQ(fake.run("team/proj/run_a").exit_code, 9);
}

TEST_CASE(stream_failures_are_sorted) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    // the answer of the real server for a run that was never created
    std::expected<void, spc::WandbError> unknown = spc::wandb_stream_post(server, run_a, {});
    REQUIRE(!unknown.has_value());
    CHECK_EQ(kind_name(unknown.error().kind), "refused");
    CHECK_EQ(unknown.error().http_status, 404);
    CHECK_EQ(unknown.error().message, "stream: HTTP 404: project team/proj/run_a not found while streaming file");

    REQUIRE(spc::wandb_upsert_run(server, run_a, {}).has_value());
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 1; });
    std::expected<void, spc::WandbError> busy = spc::wandb_stream_post(server, run_a, {});
    REQUIRE(!busy.has_value());
    CHECK_EQ(kind_name(busy.error().kind), "transient");
    CHECK_EQ(busy.error().message, "stream: HTTP 503: the server is busy");

    for (int status : {408, 429, 500, 502, 504}) {
        fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{status, "slow down"}; });
        std::expected<void, spc::WandbError> again = spc::wandb_stream_post(server, run_a, {});
        REQUIRE(!again.has_value());
        CHECK_EQ(kind_name(again.error().kind), "transient");
        CHECK_EQ(again.error().http_status, status);
    }
    for (int status : {400, 401, 403, 404, 422}) {
        fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{status, "{\"error\":\"no\"}"}; });
        std::expected<void, spc::WandbError> never = spc::wandb_stream_post(server, run_a, {});
        REQUIRE(!never.has_value());
        CHECK_EQ(kind_name(never.error().kind), "refused");
        CHECK_EQ(never.error().message, std::format("stream: HTTP {}: no", status));
    }
    // an answer without a reason, and one with a long text of several lines
    fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{400, ""}; });
    CHECK_EQ(spc::wandb_stream_post(server, run_a, {}).error().message, "stream: HTTP 400: no reason given");
    fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{400, "line one\nline two\n" + std::string(1000, 'x')}; });
    std::string long_message = spc::wandb_stream_post(server, run_a, {}).error().message;
    CHECK(long_message.find('\n') == std::string::npos);
    CHECK(long_message.size() < 400u);
}

TEST_CASE(names_with_other_characters_reach_their_run) {
    wandb_test::FakeWandb fake;
    fake.arrange([&](wandb_test::FakeWandb &server) { server.teams.push_back("my team"); });
    spc::WandbServer server = fake.client();
    spc::WandbRunAddress odd{"my team", "proj/with slash", "run #1?"};
    REQUIRE(spc::wandb_upsert_run(server, odd, {}).has_value());
    spc::WandbStreamPost post;
    post.history_lines = {"{\"_step\":1}"};
    std::expected<void, spc::WandbError> sent = spc::wandb_stream_post(server, odd, post);
    if (!sent) test::note(sent.error().message);
    REQUIRE(sent.has_value());
    CHECK_EQ(fake.run("my team/proj/with slash/run #1?").history.size(), 1u);
    CHECK_EQ(fake.server.received().back().path, "/files/my%20team/proj%2Fwith%20slash/run%20%231%3F/file_stream");
}

TEST_CASE(a_server_address_with_a_slash_at_the_end_works) {
    wandb_test::FakeWandb fake;
    spc::WandbServer server = fake.client();
    server.base_url += "/";
    CHECK(spc::wandb_viewer(server).has_value());
    CHECK_EQ(fake.server.received().back().path, "/graphql");
}
