// Tests of src/wandb/uploader against the in-memory wandb server: every line of a run folder arrives exactly once
// and in its place, whatever happens on the way (an upload in pieces, a server that is busy, an answer that gets
// lost, a second upload, lines that are not usable), runs end in the right state, a folder that does not belong to
// the run on the server is refused, and a follower keeps up with a trainer and ends with it.
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/fake_wandb_server.hpp"
#include "tests/wandb/run_folder_util.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/run_data.hpp"
#include "wandb/uploader.hpp"

#include <atomic>
#include <functional>
#include <sstream>

#include <fcntl.h>
#include <pthread.h>
#include <signal.h>

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

// Times short enough for tests; the order of magnitude between them is as in real use.
spc::WandbUploadTiming fast_timing() {
    spc::WandbUploadTiming timing;
    timing.file_poll = 0.01;
    timing.transmit_interval = 0.03;
    timing.heartbeat_interval = 0.06;
    timing.between_posts = 0.002;
    timing.first_retry = 0.01;
    timing.longest_retry = 0.05;
    timing.start_patience = 3.0;
    timing.tail_patience = 0.5;
    timing.end_patience = 3.0;
    timing.upload_patience = 3.0;
    timing.stop_grace = 0.4;
    timing.idle_before_stopped = 1000.0;
    timing.lines_per_post = 10;
    return timing;
}

// The history a folder's file stands for, made with the conversion functions alone: what the server must hold
// after any sequence of uploads of that folder.
std::vector<std::string> history_of(const std::string &folder) {
    std::vector<std::string> history;
    spc::WandbRuntimeClock clock;
    int64_t last_step = std::numeric_limits<int64_t>::min();
    std::istringstream stream(wandb_test::read_file(folder + "/metrics.jsonl"));
    for (std::string line; std::getline(stream, line);) {
        std::expected<spc::MetricsRow, std::string> row = spc::wandb_parse_metrics_line(line);
        if (!row || row->step <= last_step) continue;
        last_step = row->step;
        history.push_back(spc::wandb_history_line(*row, spc::wandb_runtime_advance(clock, *row)));
    }
    return history;
}

spc::WandbRunTarget target_of(const std::string &folder, std::string_view run_id = "run_a") {
    spc::WandbRunTarget target;
    target.run_dir = folder;
    target.address = {"team", "proj", std::string(run_id)};
    target.group = "grp";
    target.tags = {"cpp"};
    return target;
}

struct Outcome {
    std::expected<spc::WandbUploadReport, std::string> result = std::unexpected(std::string("not run"));
    std::vector<std::string> log;
};

Outcome upload(wandb_test::FakeWandb &fake, const std::string &folder,
               const std::function<void(spc::WandbUploadOptions &)> &adjust = {}, std::string_view run_id = "run_a") {
    Outcome outcome;
    spc::WandbUploadOptions options;
    options.timing = fast_timing();
    options.log = [&](std::string_view line) { outcome.log.emplace_back(line); };
    if (adjust) adjust(options);
    outcome.result = spc::wandb_upload_run(fake.client(), target_of(folder, run_id), options);
    if (!outcome.result) test::note(outcome.result.error());
    return outcome;
}

int count_of(const std::vector<std::string> &entries, std::string_view part) {
    return (int) std::count_if(entries.begin(), entries.end(), [&](const std::string &entry) { return contains(entry, part); });
}

bool wait_until(const std::function<bool()> &condition, double seconds = 5.0) {
    auto give_up = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < give_up) {
        if (condition()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }
    return condition();
}

// A follower on its own thread, with the two pipes a trainer would hold.
struct Follower {
    int status_write = -1;  // the trainer's end: what it writes here ends the run
    int status_read = -1;
    int ready_read = -1;    // the trainer's end: the follower's "ready" or "error ..." line arrives here
    // The stop request is a flag that a signal handler sets, as in spc_wandb: the signal is sent to the
    // follower's thread, so the flag is written by the thread that reads it (and interrupts its system calls, as
    // a real SIGTERM does).
    static inline volatile std::sig_atomic_t stop = 0;
    static void handle_stop_signal(int) { stop = 1; }
    Outcome outcome;
    std::thread thread;

    Follower(wandb_test::FakeWandb &fake, const std::string &folder, bool with_trainer,
             const std::function<void(spc::WandbUploadOptions &)> &adjust = {}) {
        int ready_write = -1;
        if (with_trainer) {
            int status_pipe[2];
            int ready_pipe[2];
            REQUIRE(::pipe2(status_pipe, O_CLOEXEC) == 0);
            REQUIRE(::pipe2(ready_pipe, O_CLOEXEC) == 0);
            status_read = status_pipe[0];
            status_write = status_pipe[1];
            ready_read = ready_pipe[0];
            ready_write = ready_pipe[1];
        }
        stop = 0;
        struct sigaction action {};
        action.sa_handler = handle_stop_signal;
        sigemptyset(&action.sa_mask);
        ::sigaction(SIGUSR1, &action, nullptr);
        thread = std::thread([this, &fake, folder, ready_write, adjust] {
            spc::WandbUploadOptions options;
            options.mode = spc::WandbUploadMode::follow;
            options.timing = fast_timing();
            options.status_fd = status_read;
            options.ready_fd = ready_write;
            options.stop_requested = &stop;
            options.log = [this](std::string_view line) { outcome.log.emplace_back(line); };
            if (adjust) adjust(options);
            outcome.result = spc::wandb_upload_run(fake.client(), target_of(folder), options);
        });
    }
    Follower(const Follower &) = delete;
    Follower &operator=(const Follower &) = delete;
    ~Follower() {
        if (thread.joinable()) thread.join();
        for (int file_descriptor : {status_write, status_read, ready_read}) {
            if (file_descriptor >= 0) ::close(file_descriptor);
        }
    }

    // The line the follower sends when it is under way (blocks until it arrives or the pipe closes).
    std::string ready_line() {
        std::string line;
        char character = 0;
        while (::read(ready_read, &character, 1) == 1 && character != '\n') line += character;
        return line;
    }

    void say(std::string_view word) {
        REQUIRE(::write(status_write, word.data(), word.size()) == (ssize_t) word.size());
    }

    void hang_up() {
        ::close(status_write);
        status_write = -1;
    }

    void request_stop() { ::pthread_kill(thread.native_handle(), SIGUSR1); }

    void join() { thread.join(); }
};

}  // namespace

TEST_CASE(a_finished_run_arrives_complete_and_in_order) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("finished");
    wandb_test::write_epochs(folder, 1, 25);
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    CHECK(outcome.result->created);
    CHECK_EQ(outcome.result->usable_lines, 25);
    CHECK_EQ(outcome.result->skipped_lines, 0);
    CHECK_EQ(outcome.result->sent_lines, 25);
    CHECK_EQ(outcome.result->unsent_lines, 0);
    CHECK_EQ(outcome.result->server_lines, 25);
    CHECK(outcome.result->reported_end == spc::WandbRunEnd::finished);

    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    REQUIRE(run.history.size() == 25u);
    CHECK_EQ(run.state, "finished");
    CHECK_EQ(run.exit_code, 0);
    CHECK_EQ(run.history_posts, 3);  // 10 + 10 + 5 lines
    CHECK_EQ(run.display_name, "run_a");
    CHECK_EQ(run.group, "grp");
    CHECK_EQ(run.tags, (std::vector<std::string>{"cpp"}));
    CHECK_EQ(run.program, "spc_train");
    CHECK(!run.host.empty());
    CHECK_EQ(run.config_json, wandb_test::uploaded_config_of(folder));
    // the trainer's settings, then the entry wandb's own library needs to attach to the run later
    CHECK(run.config_json.starts_with("{\"wandb\":{\"value\":true},\"wandb_project\":{\"value\":\"proj\"},"));
    CHECK(run.config_json.ends_with(",\"_wandb\":{\"value\":{\"cli_version\":\"0.31.0\",\"t\":{\"5\":\"0.31.0\",\"13\":\"linux-x86_64\"}}}}"));

    // the first and the last line as the server holds them
    CHECK_EQ(run.history.front(),
             "{\"SPS\":1001.0,\"environment/score\":0.01,\"profile/rollout_seconds\":3.0,\"profile/update_seconds\":6.0,"
             "\"_step\":100,\"_runtime\":9.0,\"_timestamp\":1700000010.0}");
    spc::JsonValue last = spc::json_parse(run.history.back()).value();
    CHECK_EQ(spc::json_find(last, "_step")->integer_value, 2500);
    CHECK_EQ(spc::json_find(last, "_runtime")->number_value, 9.0 + 24 * 10.0);
    // the summary is the last line's values, and it travelled with the last line
    spc::JsonValue summary = spc::json_parse(run.summary).value();
    CHECK_EQ(spc::json_find(summary, "SPS")->number_value, 1025.0);
    CHECK_EQ(spc::json_find(summary, "_step")->integer_value, 2500);
    CHECK_EQ(spc::json_write(*spc::json_find(summary, "_wandb")), "{\"runtime\":249}");
    std::vector<std::string> requests = fake.log();
    CHECK_EQ(requests, (std::vector<std::string>{
                           "status team/proj/run_a", "upsert team/proj/run_a", "stream team/proj/run_a offset=0 lines=10",
                           "stream team/proj/run_a offset=10 lines=10", "stream team/proj/run_a offset=20 lines=5 summary",
                           "stream team/proj/run_a complete exitcode=0"}));
}

TEST_CASE(a_run_that_stopped_early_is_reported_as_stopped) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("stopped");
    wandb_test::write_epochs(folder, 1, 12);
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    CHECK(outcome.result->reported_end == spc::WandbRunEnd::stopped);
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 12u);
    CHECK(contains(outcome.log.back(), "12 lines on the server, run reported as stopped"));
}

// train.total_timesteps counts self-play steps, and a line's step counts the log-replay rows too: with a quarter as
// many replay rows the step passes the budget's number (2,500) at epoch 20 of 25. The run is not finished there.
TEST_CASE(a_run_with_log_replay_is_finished_by_its_self_play_steps) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("replay_stopped");
    wandb_test::write_replay_epochs(folder, 1, 24);  // step 3,000, self-play steps 2,400
    Outcome stopped = upload(fake, folder);
    REQUIRE(stopped.result.has_value());
    CHECK(stopped.result->reported_end == spc::WandbRunEnd::stopped);
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 24u);
    CHECK(contains(fake.run("team/proj/run_a").history.back(), "\"_step\":3000"));

    wandb_test::write_replay_epochs(folder, 25, 25);  // step 3,125, self-play steps 2,500
    Outcome finished = upload(fake, folder);
    REQUIRE(finished.result.has_value());
    CHECK(finished.result->reported_end == spc::WandbRunEnd::finished);
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
    CHECK(contains(fake.run("team/proj/run_a").history.back(), "\"_step\":3125"));

    // a follower without a trainer waits for the same line
    wandb_test::FakeWandb followed;
    std::string followed_folder = wandb_test::new_run_folder("replay_followed");
    wandb_test::write_replay_epochs(followed_folder, 1, 24);
    Follower follower(followed, followed_folder, false);
    REQUIRE(wait_until([&] { return followed.run("team/proj/run_a").history.size() == 24u; }));
    CHECK_EQ(followed.run("team/proj/run_a").state, "running");
    wandb_test::write_replay_epochs(followed_folder, 25, 25);
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::finished);
    CHECK_EQ(followed.run("team/proj/run_a").state, "finished");
}

TEST_CASE(the_reported_state_can_be_given) {
    for (auto [mark, state, exit_code] : {std::tuple{spc::WandbRunEnd::failed, "failed", 1},
                                           std::tuple{spc::WandbRunEnd::finished, "finished", 0},
                                           std::tuple{spc::WandbRunEnd::stopped, "preempting", 0},
                                           std::tuple{spc::WandbRunEnd::open, "running", 0}}) {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("marked");
        wandb_test::write_epochs(folder, 1, 12);
        Outcome outcome = upload(fake, folder, [&](spc::WandbUploadOptions &options) { options.mark = mark; });
        REQUIRE(outcome.result.has_value());
        CHECK(outcome.result->reported_end == mark);
        CHECK_EQ(fake.run("team/proj/run_a").state, state);
        CHECK_EQ(fake.run("team/proj/run_a").exit_code, exit_code);
    }
}

TEST_CASE(a_second_upload_sends_nothing_again) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("twice");
    wandb_test::write_epochs(folder, 1, 25);
    REQUIRE(upload(fake, folder).result.has_value());
    wandb_test::FakeRun first = fake.run("team/proj/run_a");
    Outcome second = upload(fake, folder);
    REQUIRE(second.result.has_value());
    CHECK(!second.result->created);
    CHECK_EQ(second.result->sent_lines, 0);
    CHECK_EQ(second.result->server_lines, 25);
    wandb_test::FakeRun after = fake.run("team/proj/run_a");
    CHECK(after.history == first.history);
    CHECK_EQ(after.summary, first.summary);
    CHECK_EQ(after.history_posts, first.history_posts);
    CHECK_EQ(after.state, "finished");
}

TEST_CASE(an_upload_goes_on_where_the_one_before_it_ended) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("in_pieces");
    wandb_test::write_epochs(folder, 1, 7);
    REQUIRE(upload(fake, folder).result.has_value());
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    // the job comes back two hours later and writes more epochs
    wandb_test::write_epochs(folder, 8, 19, 100, 7200.0);
    Outcome second = upload(fake, folder);
    REQUIRE(second.result.has_value());
    CHECK_EQ(second.result->sent_lines, 12);
    wandb_test::write_epochs(folder, 20, 25, 100, 7200.0);
    Outcome third = upload(fake, folder);
    REQUIRE(third.result.has_value());
    CHECK_EQ(third.result->sent_lines, 6);

    // what three uploads left on the server is what one upload of the whole file leaves
    wandb_test::FakeRun in_pieces = fake.run("team/proj/run_a");
    CHECK(in_pieces.history == history_of(folder));
    CHECK_EQ(in_pieces.state, "finished");
    Outcome whole = upload(fake, folder, {}, "run_whole");
    REQUIRE(whole.result.has_value());
    wandb_test::FakeRun at_once = fake.run("team/proj/run_whole");
    CHECK(at_once.history == in_pieces.history);
    CHECK_EQ(at_once.summary, in_pieces.summary);
    // the two hours between the jobs are not run time: 7 epochs, then 18 more of 10 s each
    spc::JsonValue last = spc::json_parse(in_pieces.history.back()).value();
    CHECK_EQ(spc::json_find(last, "_runtime")->number_value, 9.0 + 6 * 10.0 + 9.0 + 17 * 10.0);
}

TEST_CASE(a_busy_server_is_tried_again_and_no_line_is_sent_twice) {
    wandb_test::FakeWandb fake;
    // the status query and its repetition
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 2; });
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 3; });
    std::string folder = wandb_test::new_run_folder("busy");
    wandb_test::write_epochs(folder, 1, 25);
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    CHECK_EQ(outcome.result->sent_lines, 25);
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    CHECK_EQ(run.state, "finished");
    // the outage is said once, and so is its end
    CHECK_EQ(count_of(outcome.log, "no answer from the server"), 2);
    CHECK_EQ(count_of(outcome.log, "the server answers again"), 2);
}

TEST_CASE(posts_that_come_too_fast_for_the_server_are_sent_again_later) {
    // the answer of the real server on 2026-11-22 to the eleventh post of a run within two seconds
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("rate_limited");
    wandb_test::write_epochs(folder, 1, 25);
    fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{429, "{\"error\":\"rate limit exceeded: per_run limit on filestream requests\"}"}; });
    std::thread server_recovers([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal.reset(); });
    });
    Outcome outcome = upload(fake, folder);
    server_recovers.join();
    REQUIRE(outcome.result.has_value());
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
    CHECK(count_of(outcome.log, "HTTP 429: rate limit exceeded: per_run limit on filestream requests") == 1);
}

TEST_CASE(a_post_whose_answer_got_lost_is_sent_again_to_the_same_place) {
    wandb_test::FakeWandb fake;
    fake.arrange([&](wandb_test::FakeWandb &server) { server.lost_stream_answers = 2; });
    std::string folder = wandb_test::new_run_folder("lost_answer");
    wandb_test::write_epochs(folder, 1, 25);
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    CHECK_EQ(run.history.size(), 25u);
    std::vector<std::string> requests = fake.log();
    // the first post was stored twice at the same offset, never at a later one
    CHECK_EQ(count_of(requests, "offset=0 lines=10"), 3);
    CHECK_EQ(count_of(requests, "REFUSED"), 0);
}

TEST_CASE(a_refusal_ends_the_upload_with_the_servers_reason) {
    wandb_test::FakeWandb fake;
    fake.arrange([&](wandb_test::FakeWandb &server) { server.stream_refusal = wandb_test::Reply{403, "{\"error\":\"the provided API key cannot access this resource\"}"}; });
    std::string folder = wandb_test::new_run_folder("refused");
    wandb_test::write_epochs(folder, 1, 25);
    Outcome outcome = upload(fake, folder);
    REQUIRE(!outcome.result.has_value());
    CHECK_EQ(outcome.result.error(),
             "wandb team/proj/run_a: stream: HTTP 403: the provided API key cannot access this resource (25 lines are not on "
             "the server; upload the folder again)");
    // one attempt, no retries of a refusal
    CHECK_EQ(count_of(fake.log(), "refused stream"), 1);

    // a team the key cannot write to: nothing is created
    wandb_test::FakeWandb other;
    spc::WandbRunTarget target = target_of(folder);
    target.address.entity = "emerge";
    spc::WandbUploadOptions options;
    options.timing = fast_timing();
    std::expected<spc::WandbUploadReport, std::string> result = spc::wandb_upload_run(other.client(), target, options);
    REQUIRE(!result.has_value());
    CHECK(contains(result.error(), "UpsertBucket: HTTP 403"));
    CHECK_EQ(other.run("emerge/proj/run_a").state, "absent");
}

TEST_CASE(a_server_that_stays_away_gives_up_after_its_patience) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("away");
    wandb_test::write_epochs(folder, 1, 25);
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 1000000; });
    auto begin = std::chrono::steady_clock::now();
    Outcome outcome = upload(fake, folder, [](spc::WandbUploadOptions &options) { options.timing.upload_patience = 0.3; });
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    REQUIRE(!outcome.result.has_value());
    CHECK(contains(outcome.result.error(), "HTTP 503"));
    CHECK(contains(outcome.result.error(), "25 lines are not on the server"));
    CHECK(seconds < 2.0);
    // the run is there, empty; the next upload brings everything
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 0; });
    REQUIRE(upload(fake, folder).result.has_value());
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
}

TEST_CASE(lines_that_are_not_usable_are_skipped_and_counted) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("unusable", 12);
    wandb_test::write_epochs(folder, 1, 5);
    // the trainer was killed in the middle of a line; when it came back it ended that line and wrote on
    std::string cut_off = wandb_test::epoch_line(6);
    wandb_test::append_file(folder + "/metrics.jsonl", cut_off.substr(0, cut_off.size() / 2) + "\n");
    // it had saved its state at epoch 3, so it runs epochs 4 and 5 again
    wandb_test::write_epochs(folder, 4, 9);
    wandb_test::append_file(folder + "/metrics.jsonl", "\n   \n{\"step\":950,\"SPS\":1.0}\n[1,2,3]\n");
    wandb_test::write_epochs(folder, 10, 12);
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    CHECK_EQ(outcome.result->usable_lines, 12);
    CHECK_EQ(outcome.result->skipped_lines, 5);  // the cut-off line, epochs 4 and 5 again, two lines of other things
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    REQUIRE(run.history.size() == 12u);
    CHECK(run.history == history_of(folder));
    for (size_t index = 0; index < run.history.size(); ++index) {
        CHECK_EQ(spc::json_find(spc::json_parse(run.history[index]).value(), "_step")->integer_value, (int64_t) (index + 1) * 100);
    }
    CHECK_EQ(count_of(outcome.log, "a line of metrics.jsonl is skipped"), 5);
    CHECK(count_of(outcome.log, "step 400 does not come after step 500") == 1);
    CHECK_EQ(run.state, "finished");
}

TEST_CASE(a_line_without_its_line_break_is_not_taken_yet) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("half_line");
    wandb_test::write_epochs(folder, 1, 3);
    std::string fourth = wandb_test::epoch_line(4);
    wandb_test::append_file(folder + "/metrics.jsonl", fourth.substr(0, fourth.size() - 1));  // complete JSON, no '\n'
    Outcome first = upload(fake, folder);
    REQUIRE(first.result.has_value());
    CHECK_EQ(first.result->usable_lines, 3);
    CHECK_EQ(first.result->skipped_lines, 0);
    wandb_test::append_file(folder + "/metrics.jsonl", "\n");
    Outcome second = upload(fake, folder);
    REQUIRE(second.result.has_value());
    CHECK_EQ(second.result->sent_lines, 1);
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
}

TEST_CASE(a_folder_that_is_not_the_run_on_the_server_is_refused) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("the_run");
    wandb_test::write_epochs(folder, 1, 10);
    REQUIRE(upload(fake, folder).result.has_value());
    wandb_test::FakeRun before = fake.run("team/proj/run_a");

    // another run that was given the same id: its 10th line has another step
    std::string other = wandb_test::new_run_folder("another_run");
    wandb_test::write_epochs(other, 1, 20, 70);
    Outcome outcome = upload(fake, other);
    REQUIRE(!outcome.result.has_value());
    CHECK_EQ(outcome.result.error(),
             "wandb team/proj/run_a: the run on the server does not fit this folder: its line 10 has step 1000, the folder's "
             "has step 700. A run id belongs to one run folder; nothing was sent.");
    wandb_test::FakeRun after = fake.run("team/proj/run_a");
    CHECK(after.history == before.history);
    CHECK_EQ(after.summary, before.summary);
    CHECK_EQ(after.history_posts, before.history_posts);
}

TEST_CASE(the_server_may_take_a_moment_to_show_its_last_line) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("late_tail");
    wandb_test::write_epochs(folder, 1, 10);
    REQUIRE(upload(fake, folder).result.has_value());
    wandb_test::write_epochs(folder, 11, 25);
    // the status still shows {"_step":0,"_runtime":0}
    fake.arrange([&](wandb_test::FakeWandb &server) { server.placeholder_tail_answers = 3; });
    Outcome outcome = upload(fake, folder);
    REQUIRE(outcome.result.has_value());
    CHECK_EQ(outcome.result->sent_lines, 15);
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    CHECK_EQ(count_of(fake.log(), "status team/proj/run_a"), 1 + 4);  // the first upload's, then one with each placeholder and the good one
}

TEST_CASE(lines_an_evaluation_added_to_the_finished_run_stay_untouched) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("with_evaluation");
    wandb_test::write_epochs(folder, 1, 25);
    REQUIRE(upload(fake, folder).result.has_value());
    // what the evaluations' report does with wandb's own library: one more history line, one more summary value
    fake.arrange([&](wandb_test::FakeWandb &server) {
        wandb_test::FakeRun &run = server.runs["team/proj/run_a"];
        run.history.push_back("{\"final_eval/nuplan_reactive_CLS\":0.9122,\"_step\":2501,\"_runtime\":250}");
        spc::JsonValue summary = spc::json_parse(run.summary).value();
        spc::json_object_set(summary, "final_eval/nuplan_reactive_CLS", spc::json_number(0.9122));
        run.summary = spc::json_write(summary);
    });
    wandb_test::FakeRun before = fake.run("team/proj/run_a");
    Outcome again = upload(fake, folder);
    REQUIRE(again.result.has_value());
    CHECK_EQ(again.result->sent_lines, 0);
    CHECK_EQ(again.result->server_lines, 26);
    CHECK(contains(again.log.front(), "the server holds 26 history lines, the folder 25: nothing of the folder is sent"));
    wandb_test::FakeRun after = fake.run("team/proj/run_a");
    CHECK(after.history == before.history);
    CHECK_EQ(after.summary, before.summary);
    CHECK_EQ(after.state, "finished");
}

TEST_CASE(folders_that_are_not_run_folders_are_named) {
    wandb_test::FakeWandb fake;
    std::string empty = wandb_test::fresh_directory("no_run");
    Outcome no_settings = upload(fake, empty);
    REQUIRE(!no_settings.result.has_value());
    CHECK_EQ(no_settings.result.error(), empty + " has neither config_full.yaml nor config.yaml: not a run folder");
    CHECK(fake.log().empty());  // no request was made

    std::string no_metrics = wandb_test::new_run_folder("no_metrics");
    Outcome nothing = upload(fake, no_metrics);
    REQUIRE(!nothing.result.has_value());
    CHECK_EQ(nothing.result.error(), no_metrics + "/metrics.jsonl does not exist: nothing to upload");

    // settings that cannot be read name the file and the line
    std::string bad_settings = wandb_test::new_run_folder("bad_settings");
    wandb_test::append_file(bad_settings + "/config_full.yaml", "  seed: 0x10\n");
    wandb_test::write_epochs(bad_settings, 1, 3);
    Outcome bad = upload(fake, bad_settings);
    REQUIRE(!bad.result.has_value());
    CHECK(bad.result.error().starts_with(bad_settings + "/config_full.yaml: line 9 (train.seed): '0x10'"));

    // config.yaml alone is enough
    std::string old_layout = wandb_test::new_run_folder("only_config_yaml");
    std::filesystem::rename(old_layout + "/config_full.yaml", old_layout + "/config.yaml");
    wandb_test::write_epochs(old_layout, 1, 25);
    REQUIRE(upload(fake, old_layout).result.has_value());
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
}

TEST_CASE(a_file_that_shrinks_or_is_replaced_is_an_error) {
    // a follower would otherwise wait for ever at a place in the file that no longer exists
    struct Case {
        const char *name;
        const char *expected_error;
    };
    for (Case expected : {Case{"cut", "became shorter while it was being uploaded"},
                          Case{"replaced", "was replaced by another file while it was being uploaded"},
                          Case{"removed", "is gone while it was being uploaded"}}) {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder(expected.name, 1000);
        wandb_test::write_epochs(folder, 1, 30);
        Follower follower(fake, folder, false);
        REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 30u; }));
        std::string metrics = folder + "/metrics.jsonl";
        if (std::string_view(expected.name) == "cut") {
            REQUIRE(::truncate(metrics.c_str(), 100) == 0);
        } else if (std::string_view(expected.name) == "replaced") {
            wandb_test::write_file(metrics, wandb_test::read_file(metrics) + wandb_test::epoch_line(31));  // a new file of that name
        } else {
            std::filesystem::remove(metrics);
        }
        follower.join();
        REQUIRE(!follower.outcome.result.has_value());
        CHECK(contains(follower.outcome.result.error(), expected.expected_error));
        // what was sent before stays as it is
        CHECK_EQ(fake.run("team/proj/run_a").history.size(), 30u);
    }
}

TEST_CASE(a_follower_keeps_up_with_the_trainer_and_ends_with_its_word) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("followed");
    wandb_test::write_file(folder + "/metrics.jsonl", "");
    Follower follower(fake, folder, true);
    CHECK_EQ(follower.ready_line(), "ready");
    CHECK_EQ(fake.run("team/proj/run_a").state, "running");
    for (int epoch = 1; epoch <= 24; ++epoch) {
        wandb_test::write_epochs(folder, epoch, epoch);
        if (epoch % 6 == 0) {
            // the lines written so far reach the server while the trainer runs
            REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == (size_t) epoch; }));
            CHECK_EQ(fake.run("team/proj/run_a").state, "running");
        }
    }
    // the trainer writes its last line, closes the file and says how the run ended
    wandb_test::write_epochs(folder, 25, 25);
    follower.say("finished\n");
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::finished);
    CHECK_EQ(follower.outcome.result->sent_lines, 25);
    CHECK_EQ(follower.outcome.result->unsent_lines, 0);
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    CHECK_EQ(run.state, "finished");
    CHECK_EQ(spc::json_find(spc::json_parse(run.summary).value(), "_step")->integer_value, 2500);
}

TEST_CASE(a_follower_reports_the_end_the_trainer_names) {
    struct Case {
        const char *word;
        const char *state;
        int exit_code;
    };
    for (Case expected : {Case{"stopped\n", "preempting", 0}, Case{"failed 7\n", "failed", 7}, Case{"finished", "finished", 0},
                          Case{"something else\n", "failed", 1}, Case{"", "failed", 1}}) {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("ends");
        wandb_test::write_epochs(folder, 1, 4);
        Follower follower(fake, folder, true);
        CHECK_EQ(follower.ready_line(), "ready");
        if (expected.word[0] != '\0') follower.say(expected.word);
        follower.hang_up();  // without a word: the trainer died
        follower.join();
        REQUIRE(follower.outcome.result.has_value());
        wandb_test::FakeRun run = fake.run("team/proj/run_a");
        CHECK_EQ(run.state, expected.state);
        CHECK_EQ(run.exit_code, expected.exit_code);
        CHECK_EQ(run.history.size(), 4u);
    }
}

TEST_CASE(a_follower_without_a_trainer_ends_when_the_run_is_complete) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("attached_later");
    wandb_test::write_epochs(folder, 1, 9);  // the trainer had been running for a while when the follower was started
    Follower follower(fake, folder, false);
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 9u; }));
    wandb_test::write_epochs(folder, 10, 24);
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 24u; }));
    CHECK_EQ(fake.run("team/proj/run_a").state, "running");
    wandb_test::write_epochs(folder, 25, 25);
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::finished);
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
}

TEST_CASE(a_follower_waits_for_a_file_that_is_not_there_yet) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("no_file_yet", 3);
    Follower follower(fake, folder, false);
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").state == "running"; }));
    wandb_test::write_epochs(folder, 1, 3);
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 3u);
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
}

TEST_CASE(a_quiet_trainer_shows_as_stopped_until_it_writes_again) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("quiet");
    wandb_test::write_epochs(folder, 1, 5);
    Follower follower(fake, folder, false, [](spc::WandbUploadOptions &options) { options.timing.idle_before_stopped = 0.25; });
    // the job was preempted: no more lines
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").state == "preempting"; }));
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 5u);
    int heartbeats_when_stopped = fake.run("team/proj/run_a").heartbeats;
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    // no heartbeat turns a stopped run back into a running one
    CHECK_EQ(fake.run("team/proj/run_a").heartbeats, heartbeats_when_stopped);
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    // the job is back
    wandb_test::write_epochs(folder, 6, 20, 100, 7200.0);
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 20u; }));
    CHECK_EQ(fake.run("team/proj/run_a").state, "running");
    wandb_test::write_epochs(folder, 21, 25, 100, 7200.0);
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
    CHECK_EQ(count_of(follower.outcome.log, "run reported as stopped; waiting for the trainer"), 1);
    CHECK_EQ(count_of(follower.outcome.log, "the trainer writes lines again"), 1);
}

TEST_CASE(a_follower_keeps_the_run_alive_between_lines) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("heartbeats");
    wandb_test::write_epochs(folder, 1, 2);
    Follower follower(fake, folder, true);
    CHECK_EQ(follower.ready_line(), "ready");
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").heartbeats >= 3; }));
    CHECK_EQ(fake.run("team/proj/run_a").state, "running");
    follower.say("stopped\n");
    follower.join();
    CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
}

TEST_CASE(a_follower_rides_out_an_outage_without_losing_or_repeating_lines) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("outage");
    wandb_test::write_epochs(folder, 1, 3);
    Follower follower(fake, folder, true);
    CHECK_EQ(follower.ready_line(), "ready");
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 3u; }));
    fake.arrange([&](wandb_test::FakeWandb &server) {
        server.busy_stream_answers = 12;
        server.lost_stream_answers = 2;
    });
    // the trainer writes on while the server is away
    for (int epoch = 4; epoch <= 25; ++epoch) {
        wandb_test::write_epochs(folder, epoch, epoch);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    follower.say("finished\n");
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK_EQ(follower.outcome.result->unsent_lines, 0);
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    CHECK_EQ(run.state, "finished");
    CHECK_EQ(count_of(fake.log(), "REFUSED"), 0);
    CHECK(count_of(follower.outcome.log, "no answer from the server") >= 1);
}

TEST_CASE(a_follower_that_cannot_reach_the_server_at_the_end_says_what_is_missing) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("gone_at_the_end");
    wandb_test::write_epochs(folder, 1, 3);
    Follower follower(fake, folder, true, [](spc::WandbUploadOptions &options) { options.timing.end_patience = 0.2; });
    CHECK_EQ(follower.ready_line(), "ready");
    REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 3u; }));
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 1000000; });
    wandb_test::write_epochs(folder, 4, 25);
    follower.say("finished\n");
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK_EQ(follower.outcome.result->unsent_lines, 22);
    CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::open);
    CHECK(contains(follower.outcome.log.back(), "22 lines and the end of the run (finished) are not on the server"));
    // the upload that is run later brings the rest and the end
    fake.arrange([&](wandb_test::FakeWandb &server) { server.busy_stream_answers = 0; });
    REQUIRE(upload(fake, folder).result.has_value());
    CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    CHECK_EQ(fake.run("team/proj/run_a").state, "finished");
}

// wandb never stops a training (user, 2026-11-23): a follower whose server is away at the start asks again for as
// long as the run goes on, far beyond start_patience (which only an upload uses), and the run arrives complete.
TEST_CASE(a_follower_waits_out_an_outage_at_its_start) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("outage_at_start");
    wandb_test::write_epochs(folder, 1, 3);
    fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 40; });  // about 2 s of retries
    Follower follower(fake, folder, true, [](spc::WandbUploadOptions &options) { options.timing.start_patience = 0.05; });
    wandb_test::write_epochs(folder, 4, 12);  // the trainer trains meanwhile
    CHECK_EQ(follower.ready_line(), "ready");
    wandb_test::write_epochs(folder, 13, 25);
    follower.say("finished\n");
    follower.join();
    REQUIRE(follower.outcome.result.has_value());
    CHECK_EQ(follower.outcome.result->unsent_lines, 0);
    CHECK(follower.outcome.result->created);
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK(run.history == history_of(folder));
    CHECK_EQ(run.state, "finished");
    CHECK_EQ(count_of(fake.log(), "busy graphql"), 40);
    CHECK_EQ(count_of(follower.outcome.log, "no answer from the server"), 1);
    CHECK_EQ(count_of(follower.outcome.log, "the server answers again"), 1);
}

// A server that never answers: the follower asks until the run is over (the trainer's word, a stop request), then
// for end_patience more, and ends as for lines it could not send: what is missing is named, and the trainer's
// ready pipe gets the reason. An upload of the folder later brings everything.
TEST_CASE(a_follower_whose_server_never_answers_ends_with_the_run) {
    // with a trainer: its word ends the waiting
    {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("never_answers");
        wandb_test::write_epochs(folder, 1, 3);
        fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 1000000; });
        Follower follower(fake, folder, true, [](spc::WandbUploadOptions &options) { options.timing.end_patience = 0.2; });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK_EQ(fake.run("team/proj/run_a").state, "absent");
        wandb_test::write_epochs(folder, 4, 5);
        auto begin = std::chrono::steady_clock::now();
        follower.say("finished\n");
        CHECK(follower.ready_line().starts_with("error wandb team/proj/run_a: RunResumeStatus: HTTP 503"));
        follower.join();
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        CHECK(seconds < 2.0);
        REQUIRE(follower.outcome.result.has_value());
        CHECK_EQ(follower.outcome.result->unsent_lines, 5);
        CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::open);
        REQUIRE(!follower.outcome.log.empty());
        CHECK(contains(follower.outcome.log.back(), "the run is over, and 5 of its lines are not on the server. Upload the folder later."));
        fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 0; });
        REQUIRE(upload(fake, folder).result.has_value());
        CHECK(fake.run("team/proj/run_a").history == history_of(folder));
    }
    // without a trainer: a stop request ends the waiting
    {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("never_answers_alone");
        wandb_test::write_epochs(folder, 1, 3);
        fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 1000000; });
        Follower follower(fake, folder, false, [](spc::WandbUploadOptions &options) { options.timing.end_patience = 0.2; });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        follower.request_stop();
        follower.join();
        REQUIRE(follower.outcome.result.has_value());
        CHECK_EQ(follower.outcome.result->unsent_lines, 3);
        CHECK_EQ(fake.run("team/proj/run_a").state, "absent");
    }
}

TEST_CASE(a_stop_request_ends_a_follower_after_it_sent_what_it_read) {
    // without a trainer: at once
    {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("stop_alone");
        wandb_test::write_epochs(folder, 1, 8);
        Follower follower(fake, folder, false);
        REQUIRE(wait_until([&] { return fake.run("team/proj/run_a").history.size() == 8u; }));
        wandb_test::write_epochs(folder, 9, 11);
        follower.request_stop();
        follower.join();
        REQUIRE(follower.outcome.result.has_value());
        CHECK(follower.outcome.result->reported_end == spc::WandbRunEnd::stopped);
        CHECK(fake.run("team/proj/run_a").history == history_of(folder));
        CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    }
    // with a trainer that got the same signal: it finishes its epoch and reports, and the follower waits for that
    {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("stop_with_trainer");
        wandb_test::write_epochs(folder, 1, 8);
        Follower follower(fake, folder, true);
        CHECK_EQ(follower.ready_line(), "ready");
        follower.request_stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        wandb_test::write_epochs(folder, 9, 9);
        follower.say("stopped\n");
        follower.join();
        REQUIRE(follower.outcome.result.has_value());
        CHECK_EQ(fake.run("team/proj/run_a").history.size(), 9u);
        CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    }
    // with a trainer that never reports: after the grace time
    {
        wandb_test::FakeWandb fake;
        std::string folder = wandb_test::new_run_folder("stop_silent_trainer");
        wandb_test::write_epochs(folder, 1, 8);
        Follower follower(fake, folder, true);
        CHECK_EQ(follower.ready_line(), "ready");
        auto begin = std::chrono::steady_clock::now();
        follower.request_stop();
        follower.join();
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        REQUIRE(follower.outcome.result.has_value());
        CHECK(seconds >= 0.35);
        CHECK(seconds < 2.0);
        CHECK_EQ(fake.run("team/proj/run_a").state, "preempting");
    }
}

TEST_CASE(a_follower_that_cannot_start_tells_the_trainer_why) {
    wandb_test::FakeWandb fake;
    // the key has no access to "team"
    fake.arrange([&](wandb_test::FakeWandb &server) { server.teams = {"wrong-team"}; });
    std::string folder = wandb_test::new_run_folder("cannot_start");
    wandb_test::write_epochs(folder, 1, 3);
    Follower follower(fake, folder, true);
    CHECK_EQ(follower.ready_line(),
             "error wandb team/proj/run_a: UpsertBucket: HTTP 403: the provided API key cannot access this resource, check "
             "credentials");
    follower.join();
    CHECK(!follower.outcome.result.has_value());

    // a folder without settings
    wandb_test::FakeWandb other;
    std::string empty = wandb_test::fresh_directory("cannot_start_empty");
    Follower no_folder(other, empty, true);
    CHECK(no_folder.ready_line().starts_with("error " + empty + " has neither config_full.yaml nor config.yaml"));
    no_folder.join();
}

TEST_CASE(status_lines_of_the_trainer_pipe) {
    CHECK_EQ(spc::wandb_status_line(spc::WandbRunEnd::finished, 0), "finished\n");
    CHECK_EQ(spc::wandb_status_line(spc::WandbRunEnd::stopped, 0), "stopped\n");
    CHECK_EQ(spc::wandb_status_line(spc::WandbRunEnd::failed, 139), "failed 139\n");
    for (auto [end, code] : {std::pair{spc::WandbRunEnd::finished, 0}, std::pair{spc::WandbRunEnd::stopped, 0},
                             std::pair{spc::WandbRunEnd::failed, 139}, std::pair{spc::WandbRunEnd::failed, -6}}) {
        std::optional<std::pair<spc::WandbRunEnd, int>> parsed = spc::wandb_parse_status_line(spc::wandb_status_line(end, code));
        REQUIRE(parsed.has_value());
        CHECK(parsed->first == end);
        CHECK_EQ(parsed->second, code);
    }
    for (const char *text : {"", "open", "failed", "failed x", "failed 1 2", "Finished", "finished now"}) {
        CHECK(!spc::wandb_parse_status_line(text).has_value());
    }
}
