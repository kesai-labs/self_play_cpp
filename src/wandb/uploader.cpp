// The upload of one run folder; what it does and why is documented in uploader.hpp.
#include "wandb/uploader.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"
#include "wandb/run_data.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <deque>
#include <format>
#include <limits>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spc {

namespace {

using SteadyClock = std::chrono::steady_clock;
using TimePoint = SteadyClock::time_point;

constexpr size_t max_line_bytes = size_t{16} << 20;
constexpr size_t max_config_bytes = size_t{16} << 20;
constexpr int max_skipped_lines_logged = 5;

TimePoint after(TimePoint from, double seconds) {
    return from + std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double>(seconds));
}

double seconds_between(TimePoint from, TimePoint to) { return std::chrono::duration<double>(to - from).count(); }

// What the trainer has said on the status pipe: nothing yet, how the run ended, or that it is gone without a word.
enum class TrainerWord { none, end_reported, gone };

// Everything one call of wandb_upload_run keeps track of.
struct Session {
    const WandbServer &server;
    const WandbRunTarget &target;
    const WandbUploadOptions &options;
    WandbUploadReport report;
    std::string run_text;  // "<entity>/<project>/<run id>", for messages

    // ---- the file
    std::string metrics_path;
    int metrics_fd = -1;                // open metrics.jsonl, or -1 while it does not exist
    int64_t file_offset = 0;            // bytes of the file read so far
    std::string unfinished_line;        // what was read behind the last line break
    int64_t last_step = std::numeric_limits<int64_t>::min();  // step of the last usable line
    double last_self_play_steps = 0.0;  // its self-play steps (wandb_self_play_steps): what total_timesteps counts
    WandbRuntimeClock clock;
    JsonValue summary = json_object();  // the run's summary after the last usable line
    std::optional<double> total_timesteps;  // train.total_timesteps of the run's settings
    TimePoint last_usable_line_time;

    // ---- the server
    int64_t first_new_line = 0;         // usable lines with a lower index are on the server already
    std::optional<int64_t> step_before_first_new_line;  // step of usable line first_new_line - 1
    std::deque<std::string> pending;    // history lines for the positions report.server_lines, +1, ...

    // ---- the pipes of a follower that the trainer started
    std::string status_text;            // what was read from status_fd so far
    bool ready_line_owed = false;       // ready_fd is open and has not got its line yet
    TrainerWord trainer_word = TrainerWord::none;  // read once, kept: it may come while the start still waits
    WandbRunEnd trainer_end = WandbRunEnd::open;   // with TrainerWord::end_reported: how the run ended
    int trainer_exit_code = 0;

    bool server_unreachable = false;    // an outage was logged and no request has succeeded since

    Session(const WandbServer &the_server, const WandbRunTarget &the_target, const WandbUploadOptions &the_options)
        : server(the_server), target(the_target), options(the_options) {}
};

void log(const Session &session, std::string_view message) {
    if (session.options.log) session.options.log(message);
}

bool stop_requested(const Session &session) {
    return session.options.stop_requested != nullptr && *session.options.stop_requested != 0;
}

// Sleeps for `seconds` in short pieces. With `give_way_to_stop` it returns false as soon as a stop is requested.
bool sleep_for(const Session &session, double seconds, bool give_way_to_stop) {
    TimePoint end = after(SteadyClock::now(), seconds);
    for (;;) {
        if (give_way_to_stop && stop_requested(session)) return false;
        double left = seconds_between(SteadyClock::now(), end);
        if (left <= 0.0) return true;
        std::this_thread::sleep_for(std::chrono::duration<double>(std::min(left, 0.1)));
    }
}

void note_outage(Session &session, std::string_view reason) {
    if (session.server_unreachable) return;
    session.server_unreachable = true;
    log(session, std::format("wandb {}: no answer from the server ({}); trying again", session.run_text, reason));
}

void note_answer(Session &session) {
    if (!session.server_unreachable) return;
    session.server_unreachable = false;
    log(session, std::format("wandb {}: the server answers again", session.run_text));
}

// Makes `request` until it succeeds or fails for good, for at most `patience` seconds of an unreachable server.
template <class Request>
auto with_patience(Session &session, double patience, bool give_way_to_stop, Request request) -> decltype(request()) {
    TimePoint begin = SteadyClock::now();
    double wait = session.options.timing.first_retry;
    for (;;) {
        auto result = request();
        if (result) {
            note_answer(session);
            return result;
        }
        if (result.error().kind != WandbErrorKind::transient) return result;
        note_outage(session, result.error().message);
        if (seconds_between(begin, SteadyClock::now()) + wait > patience) return result;
        if (!sleep_for(session, wait, give_way_to_stop)) return result;
        wait = std::min(wait * 2.0, session.options.timing.longest_retry);
    }
}

struct SmallFile {
    bool exists = false;
    std::string text;
};

std::expected<SmallFile, std::string> read_small_file(const std::string &path) {
    int file_descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0) {
        if (errno == ENOENT) return SmallFile{};
        return std::unexpected(std::format("{} cannot be opened: {}", path, errno_message(errno)));
    }
    SmallFile file;
    file.exists = true;
    char buffer[65536];
    for (;;) {
        ssize_t count = ::read(file_descriptor, buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0 || file.text.size() + (size_t) std::max<ssize_t>(count, 0) > max_config_bytes) {
            std::string reason = count < 0 ? errno_message(errno) : "the file is too large";
            ::close(file_descriptor);
            return std::unexpected(std::format("reading {} failed: {}", path, reason));
        }
        if (count == 0) break;
        file.text.append(buffer, (size_t) count);
    }
    ::close(file_descriptor);
    return file;
}

bool is_blank_line(std::string_view line) { return line.find_first_not_of(" \t\r") == std::string_view::npos; }

// Takes in one complete line of metrics.jsonl. Returns true when it became a history line.
bool take_line(Session &session, std::string_view line) {
    if (is_blank_line(line)) return false;
    std::expected<MetricsRow, std::string> row = wandb_parse_metrics_line(line);
    if (!row || row->step <= session.last_step) {
        if (++session.report.skipped_lines <= max_skipped_lines_logged) {
            log(session, std::format("wandb {}: a line of metrics.jsonl is skipped ({})", session.run_text,
                                     row ? std::format("step {} does not come after step {}", row->step, session.last_step)
                                         : row.error()));
        }
        return false;
    }
    session.last_step = row->step;
    session.last_self_play_steps = wandb_self_play_steps(*row);
    double runtime_seconds = wandb_runtime_advance(session.clock, *row);
    wandb_summary_update(session.summary, *row, runtime_seconds);
    int64_t index = session.report.usable_lines++;
    if (index == session.first_new_line - 1) session.step_before_first_new_line = row->step;
    if (index >= session.first_new_line) session.pending.push_back(wandb_history_line(*row, runtime_seconds));
    session.last_usable_line_time = SteadyClock::now();
    return true;
}

// Reads what was appended to metrics.jsonl since the last call and takes in every complete line. Returns how
// many lines became history lines. A file that does not exist yet is not an error (0 lines).
std::expected<int64_t, std::string> read_new_lines(Session &session) {
    if (session.metrics_fd < 0) {
        session.metrics_fd = ::open(session.metrics_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (session.metrics_fd < 0) {
            if (errno == ENOENT) return 0;
            return std::unexpected(std::format("{} cannot be opened: {}", session.metrics_path, errno_message(errno)));
        }
    }
    struct stat status {};
    if (::fstat(session.metrics_fd, &status) != 0) {
        return std::unexpected(std::format("fstat of {} failed: {}", session.metrics_path, errno_message(errno)));
    }
    if (status.st_size < session.file_offset) {
        return std::unexpected(std::format("{} became shorter while it was being uploaded ({} bytes, {} were read)",
                                           session.metrics_path, (int64_t) status.st_size, session.file_offset));
    }
    // the open file must still be the one of that name: a file that was replaced would never be read again
    struct stat at_path {};
    if (::stat(session.metrics_path.c_str(), &at_path) != 0) {
        return std::unexpected(std::format("{} is gone while it was being uploaded: {}", session.metrics_path, errno_message(errno)));
    }
    if (at_path.st_ino != status.st_ino || at_path.st_dev != status.st_dev) {
        return std::unexpected(std::format("{} was replaced by another file while it was being uploaded", session.metrics_path));
    }
    int64_t new_history_lines = 0;
    char buffer[65536];
    for (;;) {
        ssize_t count = ::pread(session.metrics_fd, buffer, sizeof buffer, session.file_offset);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) {
            return std::unexpected(std::format("reading {} failed: {}", session.metrics_path, errno_message(errno)));
        }
        if (count == 0) break;
        session.file_offset += count;
        size_t piece_begin = 0;
        for (size_t index = 0; index < (size_t) count; ++index) {
            if (buffer[index] != '\n') continue;
            session.unfinished_line.append(buffer + piece_begin, index - piece_begin);
            if (take_line(session, session.unfinished_line)) ++new_history_lines;
            session.unfinished_line.clear();
            piece_begin = index + 1;
        }
        session.unfinished_line.append(buffer + piece_begin, (size_t) count - piece_begin);
        if (session.unfinished_line.size() > max_line_bytes) {
            return std::unexpected(std::format("{} has a line of more than {} bytes", session.metrics_path, max_line_bytes));
        }
    }
    return new_history_lines;
}

// Sends the pending lines, in as many posts as it takes, the summary with the last of them. Stops at the first
// post that fails; what was sent before it stays sent.
std::expected<void, WandbError> send_pending(Session &session) {
    const WandbUploadTiming &timing = session.options.timing;
    while (!session.pending.empty()) {
        size_t count = 0;
        size_t bytes = 0;
        while (count < session.pending.size() && count < timing.lines_per_post) {
            size_t line_bytes = session.pending[count].size();
            if (count > 0 && bytes + line_bytes > timing.bytes_per_post) break;
            bytes += line_bytes;
            ++count;
        }
        WandbStreamPost post;
        post.history_offset = session.report.server_lines;
        post.history_lines.assign(session.pending.begin(), session.pending.begin() + (std::ptrdiff_t) count);
        // the summary describes the run after its last line, so it travels with that line
        if (count == session.pending.size()) post.summary_line = json_write(session.summary);
        std::expected<void, WandbError> sent = wandb_stream_post(session.server, session.target.address, post);
        if (!sent) return sent;
        session.pending.erase(session.pending.begin(), session.pending.begin() + (std::ptrdiff_t) count);
        session.report.server_lines += (int64_t) count;
        session.report.sent_lines += (int64_t) count;
        if (!session.pending.empty()) sleep_for(session, timing.between_posts, false);
    }
    return {};
}

std::expected<void, WandbError> post_end(Session &session, WandbRunEnd end, int exit_code) {
    WandbStreamPost post;
    switch (end) {
        case WandbRunEnd::open: return {};
        case WandbRunEnd::finished: post.exit_code = 0; break;
        case WandbRunEnd::failed: post.exit_code = exit_code != 0 ? exit_code : 1; break;
        case WandbRunEnd::stopped: post.preempting = true; break;
    }
    return wandb_stream_post(session.server, session.target.address, post);
}

// The budget is in self-play steps. A line's step also counts the log-replay rows, which would reach the budget's
// number before the run's end.
bool run_is_complete(const Session &session) {
    return session.total_timesteps && session.report.usable_lines > 0 &&
           session.last_self_play_steps >= *session.total_timesteps;
}

// Writes the line the trainer waits for and closes the pipe.
void send_ready_line(Session &session, std::string_view line) {
    if (!session.ready_line_owed) return;
    session.ready_line_owed = false;
    std::string text = std::string(line) + "\n";
    std::expected<void, std::string> written = write_all(session.options.ready_fd, text.data(), text.size(), "the ready pipe");
    if (!written) log(session, std::format("wandb {}: {}", session.run_text, written.error()));
    ::close(session.options.ready_fd);
}

// Reads the status pipe: what the trainer has said so far (TrainerWord). Called until it is not none; the caller
// keeps the answer (Session::trainer_word).
TrainerWord read_trainer_word(Session &session, WandbRunEnd &end, int &exit_code) {
    char buffer[256];
    for (;;) {
        ssize_t count = ::read(session.options.status_fd, buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return (errno == EAGAIN || errno == EWOULDBLOCK) ? TrainerWord::none : TrainerWord::gone;
        if (count > 0) session.status_text.append(buffer, (size_t) count);
        size_t line_end = session.status_text.find('\n');
        if (line_end == std::string::npos && count > 0 && session.status_text.size() < 4096) continue;
        // a complete line, or the end of the pipe
        std::string_view line = std::string_view(session.status_text).substr(0, line_end);
        if (std::optional<std::pair<WandbRunEnd, int>> word = wandb_parse_status_line(line)) {
            end = word->first;
            exit_code = word->second;
            return TrainerWord::end_reported;
        }
        if (line_end == std::string::npos && session.status_text.empty()) return TrainerWord::gone;
        // words this program does not know: the trainer meant to say something, and it was not "all is well"
        end = WandbRunEnd::failed;
        exit_code = 1;
        return TrainerWord::end_reported;
    }
}

// The trainer's word, read once and kept: none while the trainer still trains.
TrainerWord trainer_word(Session &session) {
    if (session.trainer_word == TrainerWord::none) {
        session.trainer_word = read_trainer_word(session, session.trainer_end, session.trainer_exit_code);
    }
    return session.trainer_word;
}

// Follow mode, for a start that still waits for the server: whether the run is over (the trainer has said how it
// ended or is gone, or a stop is requested). Without a trainer only a stop request ends a run here.
bool run_is_over(Session &session) {
    if (stop_requested(session)) return true;
    return session.options.status_fd >= 0 && trainer_word(session) != TrainerWord::none;
}

// Sleeps for up to `seconds`, less when the run is over before that.
void pause_while_the_run_goes_on(Session &session, double seconds) {
    TimePoint end = after(SteadyClock::now(), seconds);
    while (!run_is_over(session)) {
        double left = seconds_between(SteadyClock::now(), end);
        if (left <= 0.0) return;
        std::this_thread::sleep_for(std::chrono::duration<double>(std::min(left, 0.1)));
    }
}

// The first requests of a follower (the run's status, creating the run). wandb never stops a training (user,
// 2026-11-23), and a run that starts while the server is away arrives once it is back: a server that does not
// answer is asked again for as long as the run goes on, and after its end for end_patience seconds more. A refusal
// ends it at once.
template <class Request>
auto with_patience_while_the_run_goes_on(Session &session, Request request) -> decltype(request()) {
    const WandbUploadTiming &timing = session.options.timing;
    double wait = timing.first_retry;
    std::optional<TimePoint> give_up;
    for (;;) {
        auto result = request();
        if (result) {
            note_answer(session);
            return result;
        }
        if (result.error().kind != WandbErrorKind::transient) return result;
        note_outage(session, result.error().message);
        if (!give_up && run_is_over(session)) {
            give_up = after(SteadyClock::now(), timing.end_patience);
            wait = timing.first_retry;  // quick tries again: the end_patience is short
        }
        if (give_up) {
            if (seconds_between(SteadyClock::now(), *give_up) < wait) return result;
            sleep_for(session, wait, false);
        } else {
            pause_while_the_run_goes_on(session, wait);
        }
        wait = std::min(wait * 2.0, timing.longest_retry);
    }
}

// The first requests of an upload: upload mode tries them for start_patience seconds, follow mode for as long as
// the run goes on.
template <class Request>
auto start_request(Session &session, Request request) -> decltype(request()) {
    if (session.options.mode == WandbUploadMode::follow) return with_patience_while_the_run_goes_on(session, request);
    return with_patience(session, session.options.timing.start_patience, true, request);
}

// Waits up to `seconds` for the trainer to say something (or just waits when no trainer is attached).
void wait_a_moment(const Session &session, double seconds) {
    if (session.options.status_fd < 0) {
        sleep_for(session, seconds, true);
        return;
    }
    pollfd waiting{session.options.status_fd, POLLIN, 0};
    ::poll(&waiting, 1, std::max(1, (int) (seconds * 1000.0)));
}

std::string end_text(WandbRunEnd end, int exit_code) {
    if (end == WandbRunEnd::failed) return std::format("failed (exit code {})", exit_code != 0 ? exit_code : 1);
    return wandb_run_end_name(end);
}

// Sends what is pending and tells the server how the run ended, with `patience` for a server that does not answer.
// Returns an error only for a refusal; a server that stays unreachable leaves unsent_lines in the report.
std::expected<void, std::string> finish(Session &session, WandbRunEnd end, int exit_code, double patience) {
    std::expected<void, WandbError> sent =
        with_patience(session, patience, false, [&] { return send_pending(session); });
    if (sent) {
        sent = with_patience(session, patience, false, [&] { return post_end(session, end, exit_code); });
    }
    session.report.unsent_lines = (int64_t) session.pending.size();
    if (!sent) {
        std::string message = std::format("wandb {}: {}", session.run_text, sent.error().message);
        if (sent.error().kind != WandbErrorKind::transient) return std::unexpected(message);
        log(session, std::format("{}; {} lines and the end of the run ({}) are not on the server. Upload the folder again later.",
                                 message, session.report.unsent_lines, end_text(end, exit_code)));
        return {};
    }
    session.report.reported_end = end;
    if (end != WandbRunEnd::open) {
        log(session, std::format("wandb {}: {} lines on the server, run reported as {}", session.run_text,
                                 session.report.server_lines, end_text(end, exit_code)));
    } else {
        log(session, std::format("wandb {}: {} lines on the server", session.run_text, session.report.server_lines));
    }
    return {};
}

// Follow mode after the start: sends lines as they appear until the run is over, then finishes.
std::expected<void, std::string> follow(Session &session) {
    const WandbUploadTiming &timing = session.options.timing;
    const bool trainer_attached = session.options.status_fd >= 0;
    TimePoint now = SteadyClock::now();
    TimePoint next_transmit = now;  // what the start found goes out at once
    TimePoint next_heartbeat = after(now, timing.heartbeat_interval);
    double retry_wait = timing.first_retry;
    bool reported_idle = false;
    std::optional<TimePoint> stop_seen;
    WandbRunEnd end = WandbRunEnd::open;
    int exit_code = 0;
    session.last_usable_line_time = now;

    for (;;) {
        std::expected<int64_t, std::string> new_lines = read_new_lines(session);
        if (!new_lines) return std::unexpected(new_lines.error());
        if (*new_lines > 0 && reported_idle) {
            reported_idle = false;
            log(session, std::format("wandb {}: the trainer writes lines again", session.run_text));
        }
        now = SteadyClock::now();

        // is the run over? (the trainer's word may have come while the start waited for the server)
        if (trainer_attached) {
            TrainerWord word = trainer_word(session);
            if (word == TrainerWord::end_reported) {
                end = session.trainer_end;
                exit_code = session.trainer_exit_code;
                break;
            }
            if (word == TrainerWord::gone) {
                // no word: after a stop request the job was taken away before the trainer could report; without
                // one the trainer died
                end = stop_seen || stop_requested(session) ? WandbRunEnd::stopped : WandbRunEnd::failed;
                exit_code = end == WandbRunEnd::failed ? 1 : 0;
                log(session, std::format("wandb {}: the trainer is gone without reporting how the run ended", session.run_text));
                break;
            }
        } else if (run_is_complete(session)) {
            end = WandbRunEnd::finished;
            break;
        }
        if (stop_requested(session)) {
            if (!stop_seen) stop_seen = now;
            // a trainer that got the same signal finishes its epoch, saves and reports: give it time to
            if (!trainer_attached || seconds_between(*stop_seen, now) > timing.stop_grace) {
                end = run_is_complete(session) ? WandbRunEnd::finished : WandbRunEnd::stopped;
                break;
            }
        }

        if (!session.pending.empty() && now >= next_transmit) {
            std::expected<void, WandbError> sent = send_pending(session);
            now = SteadyClock::now();
            if (sent) {
                note_answer(session);
                retry_wait = timing.first_retry;
                next_transmit = after(now, timing.transmit_interval);
                next_heartbeat = after(now, timing.heartbeat_interval);
            } else if (sent.error().kind == WandbErrorKind::transient) {
                // the lines stay pending, and the file is still read: nothing is lost while the server is away
                note_outage(session, sent.error().message);
                next_transmit = after(now, retry_wait);
                retry_wait = std::min(retry_wait * 2.0, timing.longest_retry);
            } else {
                return std::unexpected(std::format("wandb {}: {}", session.run_text, sent.error().message));
            }
        } else if (!reported_idle && now >= next_heartbeat) {
            std::expected<void, WandbError> beat = wandb_stream_post(session.server, session.target.address, WandbStreamPost{});
            now = SteadyClock::now();
            next_heartbeat = after(now, timing.heartbeat_interval);
            if (beat) {
                note_answer(session);
            } else if (beat.error().kind == WandbErrorKind::transient) {
                note_outage(session, beat.error().message);
            } else {
                return std::unexpected(std::format("wandb {}: {}", session.run_text, beat.error().message));
            }
        }

        // Nobody tells a follower without a trainer that the job was preempted or cancelled. Lines that stop
        // coming are the sign; the run shows as stopped until they come again.
        if (!trainer_attached && !reported_idle && session.pending.empty() &&
            seconds_between(session.last_usable_line_time, now) > timing.idle_before_stopped) {
            std::expected<void, WandbError> told = post_end(session, WandbRunEnd::stopped, 0);
            if (told) {
                reported_idle = true;
                log(session, std::format("wandb {}: no new line for {:.0f} s, run reported as stopped; waiting for the trainer",
                                         session.run_text, timing.idle_before_stopped));
            } else if (told.error().kind != WandbErrorKind::transient) {
                return std::unexpected(std::format("wandb {}: {}", session.run_text, told.error().message));
            }
        }
        wait_a_moment(session, timing.file_poll);
    }

    // the trainer closes metrics.jsonl before it reports, so this read sees the run's last line
    std::expected<int64_t, std::string> last_lines = read_new_lines(session);
    if (!last_lines) return std::unexpected(last_lines.error());
    return finish(session, end, exit_code, timing.end_patience);
}

// A start whose request failed. A refusal, and anything in upload mode, is an error. A follower gives up on a
// server that does not answer only once the run is over (with_patience_while_the_run_goes_on): then nothing of the
// run is on the server, which ends the program as lines it could not send do ("upload the folder again", exit
// code 3), not as an error.
std::expected<void, std::string> start_failed(Session &session, const WandbError &error) {
    std::string message = std::format("wandb {}: {}", session.run_text, error.message);
    if (session.options.mode != WandbUploadMode::follow || error.kind != WandbErrorKind::transient) {
        return std::unexpected(message);
    }
    std::expected<int64_t, std::string> lines = read_new_lines(session);
    if (!lines) return std::unexpected(lines.error());
    session.report.unsent_lines = (int64_t) session.pending.size();
    log(session, std::format("{}; the run is over, and {} of its lines are not on the server. Upload the folder later.",
                             message, session.report.unsent_lines));
    send_ready_line(session, "error " + message);
    return {};
}

std::expected<void, std::string> run_session(Session &session) {
    const WandbUploadTiming &timing = session.options.timing;
    const WandbRunAddress &address = session.target.address;
    if (address.entity.empty() || address.project.empty() || address.run_id.empty()) {
        return std::unexpected("an upload needs an entity, a project and a run id");
    }
    session.run_text = std::format("{}/{}/{}", address.entity, address.project, address.run_id);
    session.metrics_path = session.target.run_dir + "/metrics.jsonl";

    // ---- the run's settings
    std::string config_path = session.target.run_dir + "/config_full.yaml";
    std::expected<SmallFile, std::string> config_file = read_small_file(config_path);
    if (config_file && !config_file->exists) {
        config_path = session.target.run_dir + "/config.yaml";
        config_file = read_small_file(config_path);
    }
    if (!config_file) return std::unexpected(config_file.error());
    if (!config_file->exists) {
        return std::unexpected(std::format("{} has neither config_full.yaml nor config.yaml: not a run folder", session.target.run_dir));
    }
    std::expected<std::string, std::string> config_json = wandb_config_json_from_yaml(config_file->text);
    if (!config_json) return std::unexpected(std::format("{}: {}", config_path, config_json.error()));
    std::expected<std::optional<JsonValue>, std::string> total = wandb_setting_from_yaml(config_file->text, "train.total_timesteps");
    if (total && total->has_value()) {
        if ((**total).kind == JsonKind::integer) session.total_timesteps = (double) (**total).integer_value;
        if ((**total).kind == JsonKind::number) session.total_timesteps = (**total).number_value;
    }

    // ---- what the server has of the run, then create it or attach to it
    std::expected<WandbRunStatus, WandbError> status =
        start_request(session, [&] { return wandb_run_status(session.server, address); });
    if (!status) return start_failed(session, status.error());
    WandbRunSettings settings;
    settings.display_name = session.target.display_name.empty() ? address.run_id : session.target.display_name;
    settings.group = session.target.group;
    settings.tags = session.target.tags;
    // the trainer's settings, and wandb's own entry next to them (without it wandb's library cannot attach to the run)
    JsonValue config = json_parse(*config_json).value();
    json_object_set(config, "_wandb", wandb_own_settings_entry());
    settings.config_json = json_write(config);
    settings.program = "spc_train";
    char host_name[256] = {};
    if (::gethostname(host_name, sizeof host_name - 1) == 0) settings.host = host_name;
    std::expected<WandbUpsertResult, WandbError> upsert =
        start_request(session, [&] { return wandb_upsert_run(session.server, address, settings); });
    if (!upsert) return start_failed(session, upsert.error());
    session.report.created = upsert->inserted;
    session.report.server_lines = status->run_exists ? status->history_line_count : 0;
    if (upsert->history_line_count != session.report.server_lines) {
        return std::unexpected(std::format(
            "wandb {}: the run's history grew from {} to {} lines while this upload started: another program is writing to it",
            session.run_text, session.report.server_lines, upsert->history_line_count));
    }
    session.summary = std::move(status->summary);
    session.first_new_line = session.report.server_lines;

    // ---- the folder's lines as they are now
    std::expected<int64_t, std::string> lines = read_new_lines(session);
    if (!lines) return std::unexpected(lines.error());
    if (session.options.mode == WandbUploadMode::upload && session.metrics_fd < 0) {
        return std::unexpected(std::format("{} does not exist: nothing to upload", session.metrics_path));
    }
    if (session.report.usable_lines < session.first_new_line) {
        // More lines on the server than in the folder: an evaluation added its results to the finished run. The
        // folder's lines are all there; lines the trainer writes from now on go behind what the server has.
        log(session, std::format("wandb {}: the server holds {} history lines, the folder {}: nothing of the folder is sent",
                                 session.run_text, session.first_new_line, session.report.usable_lines));
        session.first_new_line = session.report.usable_lines;
    } else if (session.first_new_line > 0) {
        // The server's last line must be this folder's line of that position. The server shows a line's values
        // some seconds after it took the line, so a mismatch is looked at again before it counts.
        SPC_CHECK(session.step_before_first_new_line.has_value(), "the step of line {} was not recorded", session.first_new_line - 1);
        int64_t expected_step = *session.step_before_first_new_line;
        TimePoint give_up = after(SteadyClock::now(), timing.tail_patience);
        while (status->last_step != expected_step) {
            if (SteadyClock::now() >= give_up) {
                return std::unexpected(std::format(
                    "wandb {}: the run on the server does not fit this folder: its line {} has step {}, the folder's has step {}. "
                    "A run id belongs to one run folder; nothing was sent.",
                    session.run_text, session.first_new_line,
                    status->last_step ? std::to_string(*status->last_step) : "(not shown)", expected_step));
            }
            if (!sleep_for(session, std::min(5.0, std::max(0.05, timing.tail_patience / 10.0)), true)) {
                return std::unexpected(std::format("wandb {}: stopped while checking the run on the server", session.run_text));
            }
            status = start_request(session, [&] { return wandb_run_status(session.server, address); });
            if (!status) return start_failed(session, status.error());
            if (status->history_line_count != session.report.server_lines) {
                return std::unexpected(std::format("wandb {}: the run's history changed while this upload started: another program is writing to it",
                                                   session.run_text));
            }
        }
    }
    log(session, std::format("wandb {}: {}, {} history lines on the server, {} to send", session.run_text,
                             session.report.created ? "run created" : "attached to the run", session.report.server_lines,
                             session.pending.size()));
    send_ready_line(session, "ready");

    if (session.options.mode == WandbUploadMode::follow) return follow(session);

    // ---- upload: everything now, then the state of the run
    std::expected<void, WandbError> sent =
        with_patience(session, timing.upload_patience, true, [&] { return send_pending(session); });
    session.report.unsent_lines = (int64_t) session.pending.size();
    if (!sent) {
        return std::unexpected(std::format("wandb {}: {} ({} lines are not on the server; upload the folder again)",
                                           session.run_text, sent.error().message, session.report.unsent_lines));
    }
    WandbRunEnd end = session.options.mark.value_or(run_is_complete(session) ? WandbRunEnd::finished : WandbRunEnd::stopped);
    return finish(session, end, end == WandbRunEnd::failed ? 1 : 0, timing.upload_patience);
}

}  // namespace

const char *wandb_run_end_name(WandbRunEnd end) {
    switch (end) {
        case WandbRunEnd::open: return "open";
        case WandbRunEnd::finished: return "finished";
        case WandbRunEnd::stopped: return "stopped";
        case WandbRunEnd::failed: return "failed";
    }
    return "?";
}

std::string wandb_status_line(WandbRunEnd end, int exit_code) {
    SPC_CHECK(end != WandbRunEnd::open, "the trainer reports how a run ended, not that it is open");
    if (end == WandbRunEnd::failed) return std::format("failed {}\n", exit_code);
    return std::format("{}\n", wandb_run_end_name(end));
}

std::optional<std::pair<WandbRunEnd, int>> wandb_parse_status_line(std::string_view line) {
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
    if (line == "finished") return std::pair{WandbRunEnd::finished, 0};
    if (line == "stopped") return std::pair{WandbRunEnd::stopped, 0};
    if (line.starts_with("failed ")) {
        std::string_view code_text = line.substr(7);
        int exit_code = 0;
        auto [end, error] = std::from_chars(code_text.data(), code_text.data() + code_text.size(), exit_code);
        if (error == std::errc{} && end == code_text.data() + code_text.size()) return std::pair{WandbRunEnd::failed, exit_code};
    }
    return std::nullopt;
}

std::expected<WandbUploadReport, std::string> wandb_upload_run(const WandbServer &server, const WandbRunTarget &target,
                                                               const WandbUploadOptions &options) {
    Session session(server, target, options);
    session.ready_line_owed = options.ready_fd >= 0;
    if (options.status_fd >= 0) {
        int flags = ::fcntl(options.status_fd, F_GETFL);
        if (flags >= 0) ::fcntl(options.status_fd, F_SETFL, flags | O_NONBLOCK);
    }
    std::expected<void, std::string> result = run_session(session);
    if (session.metrics_fd >= 0) ::close(session.metrics_fd);
    if (!result) {
        // one line, whatever the reason holds
        std::string reason = result.error();
        std::replace(reason.begin(), reason.end(), '\n', ' ');
        send_ready_line(session, "error " + reason);
        return std::unexpected(result.error());
    }
    return session.report;
}

}  // namespace spc
