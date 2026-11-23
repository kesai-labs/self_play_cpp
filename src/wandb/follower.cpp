// Starting and ending the follower process; the protocol is documented in follower.hpp.
#include "wandb/follower.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"
#include "wandb/sigpipe.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace spc {

namespace {

// The descriptors the follower finds its two pipes at (its --status-fd and --ready-fd).
constexpr int follower_status_fd = 3;
constexpr int follower_ready_fd = 4;
// Pipe ends are moved up here before the follower is started, so that putting them at 3 and 4 in the child cannot
// overwrite one of them with the other.
constexpr int first_parked_fd = 10;

void close_if_open(int &file_descriptor) {
    if (file_descriptor >= 0) ::close(file_descriptor);
    file_descriptor = -1;
}

// Makes a pipe whose two ends are descriptors of at least first_parked_fd, closed on exec.
bool open_parked_pipe(int &read_end, int &write_end) {
    int ends[2];
    if (::pipe2(ends, O_CLOEXEC) != 0) return false;
    read_end = ::fcntl(ends[0], F_DUPFD_CLOEXEC, first_parked_fd);
    write_end = ::fcntl(ends[1], F_DUPFD_CLOEXEC, first_parked_fd);
    ::close(ends[0]);
    ::close(ends[1]);
    if (read_end >= 0 && write_end >= 0) return true;
    close_if_open(read_end);
    close_if_open(write_end);
    return false;
}

// How a process ended, for messages: "exit code 3", "signal 9".
std::string ending_text(int wait_status) {
    if (WIFEXITED(wait_status)) return std::format("exit code {}", WEXITSTATUS(wait_status));
    if (WIFSIGNALED(wait_status)) return std::format("signal {}", WTERMSIG(wait_status));
    return "an unknown end";
}

// Waits for the process for up to `seconds`. Returns its wait status, or std::nullopt when it is still running.
std::optional<int> wait_for_exit(pid_t process_id, double seconds) {
    auto give_up = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    for (;;) {
        int wait_status = 0;
        pid_t ended = ::waitpid(process_id, &wait_status, WNOHANG);
        if (ended == process_id) return wait_status;
        if (ended < 0 && errno != EINTR) return 0;  // not our child any more: nothing to wait for
        if (std::chrono::steady_clock::now() >= give_up) return std::nullopt;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

void kill_and_reap(pid_t process_id) {
    ::kill(process_id, SIGKILL);
    int wait_status = 0;
    while (::waitpid(process_id, &wait_status, 0) < 0 && errno == EINTR) {
    }
}

}  // namespace

std::string wandb_follower_default_program() {
    if (const char *program = std::getenv("SPC_WANDB_PROGRAM"); program != nullptr && program[0] != '\0') return program;
    std::error_code error;
    std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error) return "spc_wandb";
    return (self.parent_path() / "spc_wandb").string();
}

std::expected<WandbFollower, std::string> wandb_follower_start(const WandbFollowerSettings &settings) {
    SPC_CHECK(!settings.program.empty() && !settings.run_dir.empty() && !settings.project.empty() && !settings.run_id.empty(),
              "the follower needs a program, a run folder, a project and a run id");
    int status_read = -1, status_write = -1, ready_read = -1, ready_write = -1;
    if (!open_parked_pipe(status_read, status_write) || !open_parked_pipe(ready_read, ready_write)) {
        std::string reason = errno_message(errno);
        for (int *end : {&status_read, &status_write, &ready_read, &ready_write}) close_if_open(*end);
        return std::unexpected(std::format("creating the pipes for the wandb upload failed: {}", reason));
    }

    std::vector<std::string> words = {settings.program, "follow",   settings.run_dir, "--project", settings.project,
                                      "--run-id",       settings.run_id, "--status-fd", std::to_string(follower_status_fd),
                                      "--ready-fd",     std::to_string(follower_ready_fd)};
    if (!settings.group.empty()) words.insert(words.end(), {"--group", settings.group});
    if (settings.tag) words.insert(words.end(), {"--tag", *settings.tag});
    std::vector<char *> arguments;
    for (std::string &word : words) arguments.push_back(word.data());
    arguments.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, status_read, follower_status_fd);
    posix_spawn_file_actions_adddup2(&actions, ready_write, follower_ready_fd);
    // The trainer's other descriptors (devices, sockets of the MPI and NCCL libraries, its own files) are none of
    // the follower's business, and one of them held open by it could keep a peer waiting.
    posix_spawn_file_actions_addclosefrom_np(&actions, follower_ready_fd + 1);
    pid_t child = -1;
    int spawn_error = ::posix_spawn(&child, settings.program.c_str(), &actions, nullptr, arguments.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    close_if_open(status_read);
    close_if_open(ready_write);
    if (spawn_error != 0) {
        close_if_open(status_write);
        close_if_open(ready_read);
        return std::unexpected(std::format("the wandb upload program {} cannot be started: {}", settings.program,
                                           errno_message(spawn_error)));
    }

    // its line: "ready", or "error <reason>"; a pipe that closes without one means it died
    std::string line;
    bool line_complete = false;
    bool timed_out = false;
    auto give_up = std::chrono::steady_clock::now() + std::chrono::duration<double>(settings.ready_timeout_seconds);
    while (!line_complete) {
        int64_t left_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(give_up - std::chrono::steady_clock::now()).count();
        if (left_ms <= 0) {
            timed_out = true;
            break;
        }
        pollfd waiting{ready_read, POLLIN, 0};
        int ready = ::poll(&waiting, 1, (int) std::min<int64_t>(left_ms, 200));
        if (ready < 0 && errno != EINTR) break;
        if (ready <= 0) continue;
        char buffer[512];
        ssize_t count = ::read(ready_read, buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;  // closed
        line.append(buffer, (size_t) count);
        if (size_t line_end = line.find('\n'); line_end != std::string::npos) {
            line.resize(line_end);
            line_complete = true;
        }
    }
    if ((line_complete && line == "ready") || (timed_out && line.empty())) {
        // under way, or still waiting for the server: either way the follower goes on next to the training
        WandbFollower follower;
        follower.process_id = child;
        follower.status_fd = status_write;
        follower.answered = !timed_out;
        if (timed_out) follower.ready_fd = ready_read;  // its late line must find a reader
        else close_if_open(ready_read);
        follower.run_dir = settings.run_dir;
        return follower;
    }
    close_if_open(ready_read);

    // no upload: leave nothing behind
    close_if_open(status_write);
    if (timed_out) {
        // half a line within the time, and nothing more: not the follower this trainer can talk to
        kill_and_reap(child);
        return std::unexpected(std::format("the wandb upload program {} wrote no complete line within {:.0f} seconds: {}",
                                           settings.program, settings.ready_timeout_seconds, line));
    }
    std::optional<int> wait_status = wait_for_exit(child, 10.0);
    if (!wait_status) kill_and_reap(child);
    if (line_complete && line.starts_with("error ")) return std::unexpected(line.substr(6));
    return std::unexpected(std::format("the wandb upload program {} ended before it was ready ({}){}{}", settings.program,
                                       wait_status ? ending_text(*wait_status) : "it had to be ended",
                                       line.empty() ? "" : ": ", line));
}

std::string wandb_follower_finish(WandbFollower &follower, WandbRunEnd end, int exit_code, double timeout_seconds) {
    SPC_CHECK(follower.process_id > 0, "there is no follower to finish");
    SPC_CHECK(end != WandbRunEnd::open, "a run that ends is finished, stopped or failed");
    const std::string later = std::format("send the rest later with: spc_wandb upload {}", follower.run_dir);
    bool told = false;
    {
        SigpipeBlocked sigpipe_blocked;  // the follower may have ended on its own
        std::string line = wandb_status_line(end, exit_code);
        told = write_all(follower.status_fd, line.data(), line.size(), "the follower's pipe").has_value();
    }
    close_if_open(follower.status_fd);
    std::optional<int> wait_status = wait_for_exit(follower.process_id, timeout_seconds);
    close_if_open(follower.ready_fd);  // after the wait: a follower that answers late still finds a reader
    pid_t process_id = std::exchange(follower.process_id, -1);
    if (!wait_status) {
        return std::format("wandb: the upload (process {}) is still sending after {:.0f} seconds and is left to finish; if "
                           "it is cut off, {}", process_id, timeout_seconds, later);
    }
    if (WIFEXITED(*wait_status) && WEXITSTATUS(*wait_status) == 0 && told) {
        return std::format("wandb: the run is on the server, reported as {}", wandb_run_end_name(end));
    }
    if (WIFEXITED(*wait_status) && WEXITSTATUS(*wait_status) == 3) {
        return std::format("wandb: the server could not be reached, the run is not completely on it; {}", later);
    }
    return std::format("wandb: the upload ended with {}{}; {}", ending_text(*wait_status),
                       told ? "" : " before the run did", later);
}

}  // namespace spc
