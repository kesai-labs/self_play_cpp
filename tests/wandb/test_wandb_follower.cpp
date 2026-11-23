// Tests of src/wandb/follower, the trainer's side of the upload, with the real spc_wandb program as the follower
// and the in-memory wandb server: a run from "ready" to its reported end, starts that fail (and leave no process
// behind), and a follower that dies while the trainer runs.
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/fake_wandb_server.hpp"
#include "tests/wandb/run_folder_util.hpp"
#include "wandb/follower.hpp"
#include "wandb/run_data.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>

#ifndef SPC_WANDB_PROGRAM_FOR_TESTS
#error "tests/wandb/CMakeLists.txt defines SPC_WANDB_PROGRAM_FOR_TESTS, the path of the built spc_wandb"
#endif

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

// The environment the follower inherits: where the server is, the entity, the key. Nothing else may decide.
void point_environment_at(wandb_test::FakeWandb &fake, const char *entity = "team") {
    ::setenv("WANDB_BASE_URL", fake.server.base_url().c_str(), 1);
    ::setenv("WANDB_ENTITY", entity, 1);
    ::setenv("WANDB_API_KEY", fake.valid_key.c_str(), 1);
    for (const char *name : {"WANDB_API_KEY_FILE", "WANDB_PROJECT", "NETRC", "SPC_WANDB_PROGRAM"}) ::unsetenv(name);
}

spc::WandbFollowerSettings settings_for(const std::string &folder) {
    spc::WandbFollowerSettings settings;
    settings.program = SPC_WANDB_PROGRAM_FOR_TESTS;
    settings.run_dir = folder;
    settings.project = "proj";
    settings.run_id = "run_a";
    settings.group = "grp";
    settings.tag = "t1";
    settings.ready_timeout_seconds = 30.0;
    return settings;
}

// True when this process has no child left (nothing to wait for).
bool no_child_is_left() {
    int wait_status = 0;
    return ::waitpid(-1, &wait_status, WNOHANG) == -1 && errno == ECHILD;
}

// A program for the follower's place that does what the script says. Returns its path.
std::string script(const std::string &directory, std::string_view name, std::string_view body) {
    std::string path = directory + "/" + std::string(name);
    wandb_test::write_file(path, "#!/bin/sh\n" + std::string(body), 0755);
    return path;
}

}  // namespace

TEST_CASE(a_run_from_ready_to_its_end) {
    struct Case {
        spc::WandbRunEnd end;
        int exit_code;
        const char *state;
        const char *line;
    };
    for (Case expected : {Case{spc::WandbRunEnd::finished, 0, "finished", "wandb: the run is on the server, reported as finished"},
                          Case{spc::WandbRunEnd::stopped, 0, "preempting", "wandb: the run is on the server, reported as stopped"},
                          Case{spc::WandbRunEnd::failed, 5, "failed", "wandb: the run is on the server, reported as failed"}}) {
        wandb_test::FakeWandb fake;
        point_environment_at(fake);
        std::string folder = wandb_test::new_run_folder("from_ready_to_end");
        wandb_test::write_epochs(folder, 1, 3);
        std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings_for(folder));
        if (!follower) test::note(follower.error());
        REQUIRE(follower.has_value());
        CHECK(follower->process_id > 0);
        // "ready" means the run exists on the server
        wandb_test::FakeRun at_start = fake.run("team/proj/run_a");
        CHECK_EQ(at_start.state, "running");
        CHECK_EQ(at_start.group, "grp");
        CHECK_EQ(at_start.tags, (std::vector<std::string>{"t1"}));
        CHECK_EQ(at_start.display_name, "run_a");
        CHECK_EQ(at_start.config_json, wandb_test::uploaded_config_of(folder));

        // the trainer trains, writes its last line, and reports
        wandb_test::write_epochs(folder, 4, 25);
        std::string line = spc::wandb_follower_finish(*follower, expected.end, expected.exit_code, 30.0);
        CHECK_EQ(line, expected.line);
        CHECK_EQ(follower->process_id, -1);
        wandb_test::FakeRun run = fake.run("team/proj/run_a");
        CHECK_EQ(run.history.size(), 25u);
        CHECK_EQ(run.state, expected.state);
        CHECK_EQ(run.exit_code, expected.exit_code);
        CHECK_EQ(spc::json_find(spc::json_parse(run.summary).value(), "_step")->integer_value, 2500);
        CHECK(no_child_is_left());
    }
}

TEST_CASE(a_start_that_the_server_refuses_gives_the_servers_reason) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake, "emerge");  // a team the key cannot write to
    std::string folder = wandb_test::new_run_folder("refused_start");
    wandb_test::write_epochs(folder, 1, 3);
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(!follower.has_value());
    CHECK_EQ(follower.error(), "wandb emerge/proj/run_a: UpsertBucket: HTTP 403: the provided API key cannot access this "
                               "resource, check credentials");
    CHECK(no_child_is_left());
    CHECK_EQ(fake.run("emerge/proj/run_a").state, "absent");
}

TEST_CASE(a_start_without_the_settings_it_needs_says_which) {
    wandb_test::FakeWandb fake;
    std::string folder = wandb_test::new_run_folder("incomplete_environment");
    wandb_test::write_epochs(folder, 1, 3);

    point_environment_at(fake);
    ::unsetenv("WANDB_ENTITY");
    std::expected<spc::WandbFollower, std::string> no_entity = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(!no_entity.has_value());
    CHECK_EQ(no_entity.error(), "no entity: give --entity or set WANDB_ENTITY (the team or user the project belongs to)");

    point_environment_at(fake);
    ::unsetenv("WANDB_BASE_URL");
    std::expected<spc::WandbFollower, std::string> no_server = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(!no_server.has_value());
    CHECK(no_server.error().starts_with("no server: give --base-url or set WANDB_BASE_URL"));

    point_environment_at(fake);
    ::unsetenv("WANDB_API_KEY");
    ::setenv("HOME", folder.c_str(), 1);  // a home without a netrc file
    std::expected<spc::WandbFollower, std::string> no_key = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(!no_key.has_value());
    CHECK(no_key.error().starts_with("no API key for 127.0.0.1: WANDB_API_KEY and WANDB_API_KEY_FILE are not set"));

    point_environment_at(fake);
    ::setenv("WANDB_API_KEY", "wrong-s3cr3t", 1);
    std::expected<spc::WandbFollower, std::string> wrong_key = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(!wrong_key.has_value());
    CHECK_EQ(wrong_key.error(), "wandb team/proj/run_a: RunResumeStatus: HTTP 401: not logged in");
    CHECK(!contains(wrong_key.error(), "s3cr3t"));
    CHECK(no_child_is_left());
    CHECK(fake.log().size() == 1u);  // only the refused request with the wrong key reached the server
}

TEST_CASE(programs_that_cannot_be_the_follower) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    std::string folder = wandb_test::new_run_folder("bad_programs");
    wandb_test::write_epochs(folder, 1, 3);

    spc::WandbFollowerSettings missing = settings_for(folder);
    missing.program = folder + "/no_such_program";
    std::expected<spc::WandbFollower, std::string> not_there = spc::wandb_follower_start(missing);
    REQUIRE(!not_there.has_value());
    CHECK(not_there.error().starts_with("the wandb upload program " + missing.program + " cannot be started: "));

    spc::WandbFollowerSettings dies = settings_for(folder);
    dies.program = script(folder, "dies", "echo something went wrong >&2\nexit 7\n");
    std::expected<spc::WandbFollower, std::string> died = spc::wandb_follower_start(dies);
    REQUIRE(!died.has_value());
    CHECK_EQ(died.error(), "the wandb upload program " + dies.program + " ended before it was ready (exit code 7)");

    // half a line and then silence: not a follower the trainer can talk to; it is ended after the timeout
    spc::WandbFollowerSettings mumbles = settings_for(folder);
    mumbles.program = script(folder, "mumbles", "printf rea >&4\nexec sleep 600\n");
    mumbles.ready_timeout_seconds = 0.3;
    std::expected<spc::WandbFollower, std::string> mumbled = spc::wandb_follower_start(mumbles);
    REQUIRE(!mumbled.has_value());
    CHECK_EQ(mumbled.error(), "the wandb upload program " + mumbles.program + " wrote no complete line within 0 seconds: rea");
    CHECK(no_child_is_left());
}

// wandb never stops a training (user, 2026-11-23): a follower that has not answered when the trainer stops waiting
// is still waiting for the server. The trainer trains, the follower goes on next to it, and the end works as for any
// follower: the trainer's word reaches it, and its exit code says what is on the server.
TEST_CASE(a_follower_that_does_not_answer_in_time_goes_on_next_to_the_training) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    std::string folder = wandb_test::new_run_folder("no_answer_in_time");

    // it never gets through: exit code 3, nothing or not everything on the server
    spc::WandbFollowerSettings never = settings_for(folder);
    never.program = script(folder, "never", "read word <&3\necho \"$word\" > \"$2/word.txt\"\nexit 3\n");
    never.ready_timeout_seconds = 0.3;
    auto begin = std::chrono::steady_clock::now();
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(never);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    REQUIRE(follower.has_value());
    CHECK(!follower->answered);
    CHECK(seconds < 5.0);
    std::string line = spc::wandb_follower_finish(*follower, spc::WandbRunEnd::finished, 0, 10.0);
    CHECK_EQ(line, "wandb: the server could not be reached, the run is not completely on it; send the rest later "
                   "with: spc_wandb upload " + folder);
    CHECK_EQ(wandb_test::read_file(folder + "/word.txt"), "finished\n");
    CHECK(no_child_is_left());

    // it gets through after the trainer stopped waiting: its late "ready" still finds a reader (a closed pipe would
    // end the shell with SIGPIPE)
    spc::WandbFollowerSettings late = settings_for(folder);
    late.program = script(folder, "late", "sleep 0.6\necho ready >&4\nread word <&3\nexit 0\n");
    late.ready_timeout_seconds = 0.2;
    std::expected<spc::WandbFollower, std::string> late_follower = spc::wandb_follower_start(late);
    REQUIRE(late_follower.has_value());
    CHECK(!late_follower->answered);
    std::this_thread::sleep_for(std::chrono::milliseconds(900));  // the late answer is written meanwhile
    CHECK_EQ(spc::wandb_follower_finish(*late_follower, spc::WandbRunEnd::stopped, 0, 10.0),
             "wandb: the run is on the server, reported as stopped");
    CHECK(no_child_is_left());
}

// The real follower, with a server that is away when the run starts (two busy answers: it answers after about six
// seconds of the follower's own retries). The trainer stops waiting after its timeout, and the run arrives
// complete once the server answers.
TEST_CASE(a_run_that_starts_during_an_outage_arrives_when_the_server_answers) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    fake.arrange([](wandb_test::FakeWandb &server) { server.busy_graphql_answers = 2; });
    std::string folder = wandb_test::new_run_folder("outage_at_start");
    wandb_test::write_epochs(folder, 1, 3);
    spc::WandbFollowerSettings settings = settings_for(folder);
    settings.ready_timeout_seconds = 0.5;
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings);
    REQUIRE(follower.has_value());
    CHECK(!follower->answered);
    CHECK_EQ(fake.run("team/proj/run_a").state, "absent");
    wandb_test::write_epochs(folder, 4, 10);  // the trainer trains meanwhile
    auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (fake.run("team/proj/run_a").history.size() < 10u && std::chrono::steady_clock::now() < give_up) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    CHECK_EQ(fake.run("team/proj/run_a").history.size(), 10u);
    wandb_test::write_epochs(folder, 11, 25);
    CHECK_EQ(spc::wandb_follower_finish(*follower, spc::WandbRunEnd::finished, 0, 60.0),
             "wandb: the run is on the server, reported as finished");
    wandb_test::FakeRun run = fake.run("team/proj/run_a");
    CHECK_EQ(run.history.size(), 25u);
    CHECK_EQ(run.state, "finished");
    CHECK_EQ(run.group, "grp");
    CHECK(no_child_is_left());
}

TEST_CASE(a_follower_that_dies_does_not_take_the_trainer_with_it) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    std::string folder = wandb_test::new_run_folder("follower_dies");
    wandb_test::write_epochs(folder, 1, 3);
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings_for(folder));
    REQUIRE(follower.has_value());
    ::kill(follower->process_id, SIGKILL);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    wandb_test::write_epochs(folder, 4, 25);
    // the trainer writes its report into a pipe nobody reads any more: that must be a message, not a signal
    std::string line = spc::wandb_follower_finish(*follower, spc::WandbRunEnd::finished, 0, 10.0);
    CHECK_EQ(line, "wandb: the upload ended with signal 9 before the run did; send the rest later with: spc_wandb upload " + folder);
    CHECK(no_child_is_left());
    sigset_t pending;
    sigpending(&pending);
    CHECK(sigismember(&pending, SIGPIPE) == 0);
}

TEST_CASE(a_follower_that_is_slow_at_the_end_is_left_to_finish) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    std::string folder = wandb_test::new_run_folder("slow_end");
    // answers "ready", then takes its time after the trainer's word
    spc::WandbFollowerSettings settings = settings_for(folder);
    settings.program = script(folder, "slow", "echo ready >&4\nread word <&3\nsleep 2\nexit 0\n");
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings);
    if (!follower) test::note(follower.error());
    REQUIRE(follower.has_value());
    pid_t process_id = follower->process_id;
    std::string line = spc::wandb_follower_finish(*follower, spc::WandbRunEnd::finished, 0, 0.2);
    CHECK(line.starts_with(std::format("wandb: the upload (process {}) is still sending after 0 seconds and is left to finish", process_id)));
    int wait_status = 0;
    CHECK_EQ(::waitpid(process_id, &wait_status, 0), process_id);  // it does finish on its own
    CHECK(WIFEXITED(wait_status) && WEXITSTATUS(wait_status) == 0);
}

TEST_CASE(the_follower_gets_its_two_pipes_and_nothing_else_of_the_trainer) {
    wandb_test::FakeWandb fake;
    point_environment_at(fake);
    std::string folder = wandb_test::new_run_folder("descriptors");
    // descriptors of the "trainer" that are not marked close-on-exec, one of them where the follower's pipes go
    int low = ::open("/dev/null", O_RDONLY);
    int high = ::fcntl(low, F_DUPFD, 57);
    REQUIRE(low >= 0 && high == 57);
    spc::WandbFollowerSettings settings = settings_for(folder);
    settings.program = script(folder, "lists_descriptors",
                              "ls /proc/$$/fd > \"$2/descriptors.txt\"\necho \"$*\" > \"$2/arguments.txt\"\necho ready >&4\nread word <&3\n"
                              "echo \"$word\" > \"$2/word.txt\"\nexit 0\n");
    std::expected<spc::WandbFollower, std::string> follower = spc::wandb_follower_start(settings);
    if (!follower) test::note(follower.error());
    REQUIRE(follower.has_value());
    std::string line = spc::wandb_follower_finish(*follower, spc::WandbRunEnd::failed, 139, 10.0);
    CHECK_EQ(line, "wandb: the run is on the server, reported as failed");
    ::close(low);
    ::close(high);

    std::string descriptors = "\n" + wandb_test::read_file(folder + "/descriptors.txt");
    for (const char *expected : {"\n0\n", "\n1\n", "\n2\n", "\n3\n", "\n4\n"}) CHECK(contains(descriptors, expected));
    CHECK(!contains(descriptors, "\n57\n"));
    CHECK(!contains(descriptors, std::format("\n{}\n", low)) || low <= 4);
    CHECK_EQ(wandb_test::read_file(folder + "/arguments.txt"),
             "follow " + folder + " --project proj --run-id run_a --status-fd 3 --ready-fd 4 --group grp --tag t1\n");
    CHECK_EQ(wandb_test::read_file(folder + "/word.txt"), "failed 139\n");
}

TEST_CASE(the_program_is_the_one_next_to_the_trainer_unless_named) {
    ::setenv("SPC_WANDB_PROGRAM", "/somewhere/else/spc_wandb", 1);
    CHECK_EQ(spc::wandb_follower_default_program(), "/somewhere/else/spc_wandb");
    ::setenv("SPC_WANDB_PROGRAM", "", 1);
    std::string next_to_this_test = spc::wandb_follower_default_program();
    CHECK(next_to_this_test.ends_with("/tests/wandb/spc_wandb"));
    ::unsetenv("SPC_WANDB_PROGRAM");
    CHECK_EQ(spc::wandb_follower_default_program(), next_to_this_test);
}
