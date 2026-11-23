// The report of an evaluation result into its training run; what it sends and why is documented in eval_report.hpp.
#include "wandb/eval_report.hpp"

#include "base/check.hpp"
#include "io/file_util.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <set>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace spc {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr double stored_number_relative_tolerance = 1e-9;  // STORED_FLOAT_REL_TOLERANCE of the Python report

double seconds_since(SteadyClock::time_point start) {
    return std::chrono::duration<double>(SteadyClock::now() - start).count();
}

void sleep_seconds(double seconds) {
    if (seconds > 0.0) std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

void log(const WandbReportOptions &options, std::string_view message) {
    if (options.log) options.log(message);
}

// Seconds since 1970 to the microsecond, as wandb's library stamps a line.
double timestamp_now() {
    int64_t microseconds = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
    return (double) microseconds / 1e6;
}

// Makes `request` until it succeeds or fails for good. A server that does not answer or is busy (a transient error)
// is asked again, first_retry, 2 x first_retry, ... longest_retry seconds apart, for at most `patience` seconds.
template <class Request>
auto with_patience(const WandbReportOptions &options, double patience, std::string_view what, Request request)
    -> decltype(request()) {
    const WandbReportTiming &timing = options.timing;
    SteadyClock::time_point begin = SteadyClock::now();
    double wait = timing.first_retry;
    for (;;) {
        auto result = request();
        if (result || result.error().kind != WandbErrorKind::transient) return result;
        if (seconds_since(begin) + wait > patience) return result;
        log(options, std::format("wandb: {}: {}; trying again in {:.0f} s", what, result.error().message, wait));
        sleep_seconds(wait);
        wait = std::min(wait * 2.0, timing.longest_retry);
    }
}

// The lock of a run's reports: an open file with an flock on it; closing the file releases the lock.
struct ReportLock {
    int file_descriptor = -1;
    ReportLock() = default;
    ReportLock(const ReportLock &) = delete;
    ReportLock &operator=(const ReportLock &) = delete;
    ~ReportLock() {
        if (file_descriptor >= 0) ::close(file_descriptor);
    }
};

// Waits for the lock as long as another report of the run holds it (Python: open(..., "w") and fcntl.flock).
std::expected<void, std::string> take_report_lock(const std::string &run_dir, ReportLock &lock, const WandbReportOptions &options) {
    std::string path = (std::filesystem::path(run_dir) / wandb_report_lock_file_name).string();
    lock.file_descriptor = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (lock.file_descriptor < 0) {
        return std::unexpected(std::format("the report lock {} cannot be opened: {}", path, errno_message(errno)));
    }
    if (::flock(lock.file_descriptor, LOCK_EX | LOCK_NB) == 0) return {};
    if (errno != EWOULDBLOCK) return std::unexpected(std::format("the report lock {} cannot be taken: {}", path, errno_message(errno)));
    log(options, std::format("wandb: another report of this run holds {}; waiting for it", path));
    while (::flock(lock.file_descriptor, LOCK_EX) != 0) {
        if (errno != EINTR) return std::unexpected(std::format("the report lock {} cannot be taken: {}", path, errno_message(errno)));
    }
    return {};
}

const JsonValue *member_of(const JsonValue *object, std::string_view key) {
    if (object == nullptr || object->kind != JsonKind::object) return nullptr;
    return json_find(*object, key);
}

std::optional<double> number_of(const JsonValue *value) {
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::integer) return (double) value->integer_value;
    if (value->kind == JsonKind::number) return value->number_value;
    return std::nullopt;
}

bool is_numeric(const JsonValue &value) {
    return value.kind == JsonKind::integer || value.kind == JsonKind::number || value.kind == JsonKind::boolean;
}

// stored_value_matches of the Python report: numbers (bool is one in Python) within a relative tolerance
// (math.isclose), else json.dumps(sort_keys=True) of both alike.
bool stored_value_matches(const JsonValue &expected, const JsonValue &stored) {
    if (is_numeric(expected) && is_numeric(stored)) {
        double left = python_float_of(expected).value();
        double right = python_float_of(stored).value();
        if (left == right) return true;
        if (!std::isinf(left) && !std::isinf(right) &&
            std::fabs(left - right) <= stored_number_relative_tolerance * std::max(std::fabs(left), std::fabs(right))) {
            return true;
        }
    }
    return wandb_python_dumps_equal(expected, stored);
}

// ['a', 'b'], as Python prints a list of names.
std::string python_list_text(const std::vector<std::string> &names) {
    std::string text = "[";
    for (size_t index = 0; index < names.size(); ++index) text += std::format("{}'{}'", index > 0 ? ", " : "", names[index]);
    return text + "]";
}

std::string metrics_text(std::span<const WandbEvalMetric> metrics) {
    std::string text;
    for (const WandbEvalMetric &metric : metrics) {
        text += std::format("{}{} = {}", text.empty() ? "" : ", ", metric.key, wandb_number_text(metric.value));
    }
    return text;
}

}  // namespace

// ---- without network

std::expected<WandbReportContinuation, std::string> wandb_report_continuation(const WandbRunReportStatus &status) {
    WandbReportContinuation continuation;
    std::optional<int64_t> last_step = status.status.last_step;
    if (status.keys_last_step) last_step = last_step ? std::max(*last_step, *status.keys_last_step) : *status.keys_last_step;
    if (last_step) {
        if (*last_step == std::numeric_limits<int64_t>::max()) return std::unexpected("the run's last step is the largest step there is");
        continuation.step = *last_step + 1;
    } else if (status.status.history_line_count > 0) {
        return std::unexpected(std::format("the server shows {} history lines of the run, but no step of the last one",
                                           status.status.history_line_count));
    }
    double runtime_seconds = 0.0;
    for (std::optional<double> candidate : {number_of(member_of(member_of(&status.status.summary, "_wandb"), "runtime")),
                                            number_of(member_of(&status.status.summary, "_runtime")), status.status.last_runtime}) {
        if (candidate && std::isfinite(*candidate)) runtime_seconds = std::max(runtime_seconds, *candidate);
    }
    // whole seconds, as RunRecord.runtime (int32) keeps them
    continuation.runtime_seconds = (int64_t) std::floor(std::min(runtime_seconds, (double) std::numeric_limits<int32_t>::max()));
    return continuation;
}

std::string wandb_report_history_line(std::span<const WandbEvalMetric> metrics, int64_t step, double runtime_seconds,
                                      double timestamp_seconds) {
    JsonValue line = json_object();
    for (const WandbEvalMetric &metric : metrics) {
        SPC_CHECK(std::isfinite(metric.value), "a reported value must be finite ({} = {})", metric.key, metric.value);
        json_object_set(line, metric.key, json_number(metric.value));
    }
    json_object_set(line, "_step", json_integer(step));
    json_object_set(line, "_runtime", json_number(runtime_seconds));
    json_object_set(line, "_timestamp", json_number(timestamp_seconds));
    return json_write(line);
}

JsonValue wandb_report_expected_summary(const JsonValue &server_summary, std::span<const WandbEvalMetric> metrics,
                                        std::string_view source) {
    JsonValue summary = server_summary.kind == JsonKind::object ? server_summary : json_object();
    for (const WandbEvalMetric &metric : metrics) json_object_set(summary, metric.key, json_number(metric.value));
    for (const WandbEvalMetric &metric : metrics) {
        json_object_set(summary, metric.key + std::string(wandb_eval_source_suffix), json_string(std::string(source)));
    }
    return summary;
}

JsonValue wandb_report_summary(const JsonValue &server_summary, std::span<const WandbEvalMetric> metrics,
                               std::string_view source, int64_t step, double runtime_seconds, double timestamp_seconds) {
    JsonValue summary = wandb_report_expected_summary(server_summary, metrics, source);
    json_object_set(summary, "_step", json_integer(step));
    json_object_set(summary, "_runtime", json_number(runtime_seconds));
    json_object_set(summary, "_timestamp", json_number(timestamp_seconds));
    const JsonValue *own = json_find(summary, "_wandb");
    JsonValue wandb_own = own != nullptr && own->kind == JsonKind::object ? *own : json_object();
    json_object_set(wandb_own, "runtime", json_integer((int64_t) std::floor(runtime_seconds)));
    json_object_set(summary, "_wandb", std::move(wandb_own));
    return summary;
}

std::vector<std::string> wandb_summary_mismatches(const JsonValue &expected, const JsonValue &stored) {
    std::set<std::string> names;  // sorted, as the Python report lists them
    for (const JsonValue *summary : {&expected, &stored}) {
        if (summary->kind != JsonKind::object) continue;
        for (const JsonMember &member : summary->object_members) {
            if (!member.key.starts_with('_')) names.insert(member.key);  // wandb's own bookkeeping advances with every session
        }
    }
    const JsonValue absent = json_null();  // Python: summary.get(name) is None
    std::vector<std::string> mismatched;
    for (const std::string &name : names) {
        const JsonValue *expected_value = member_of(&expected, name);
        const JsonValue *stored_value = member_of(&stored, name);
        if (!stored_value_matches(expected_value ? *expected_value : absent, stored_value ? *stored_value : absent)) {
            mismatched.push_back(name);
        }
    }
    return mismatched;
}

// ---- the report

std::expected<WandbPreparedReport, std::string> wandb_prepare_report(const WandbReportRequest &request) {
    std::expected<WandbEvalResult, std::string> result =
        wandb_read_eval_result(request.type, request.result_path, request.expected_episode_count);
    if (!result) return std::unexpected(result.error());
    std::expected<WandbEvalRun, std::string> run = wandb_read_eval_run(request.run_dir, request.project_override);
    if (!run) return std::unexpected(run.error());
    WandbPreparedReport report;
    report.address = {request.entity, run->project, run->run_name};
    report.metrics = std::move(result->metrics);
    report.notes = std::move(result->notes);
    report.source = wandb_eval_result_source(request.result_path, request.run_dir);
    return report;
}

std::expected<WandbReportOutcome, std::string> wandb_send_report(const WandbServer &server, const WandbPreparedReport &report,
                                                               const std::string &run_dir, const WandbReportOptions &options) {
    const WandbReportTiming &timing = options.timing;
    const WandbRunAddress &address = report.address;
    SPC_CHECK(!report.metrics.empty(), "a report needs at least one metric");
    if (address.entity.empty() || address.project.empty() || address.run_id.empty()) {
        return std::unexpected("a report needs an entity, a project and a run id");
    }
    std::string run_text = std::format("{}/{}/{}", address.entity, address.project, address.run_id);

    // a session appends at the history position and with the summary it read: reports of one run must not overlap
    ReportLock lock;
    std::expected<void, std::string> locked = take_report_lock(run_dir, lock, options);
    if (!locked) return std::unexpected(locked.error());

    // ---- the run as the server holds it
    std::expected<WandbRunReportStatus, WandbError> status =
        with_patience(options, timing.read_patience, "reading the run", [&] { return wandb_run_report_status(server, address); });
    if (!status) return std::unexpected(std::format("wandb run {}: {}", run_text, status.error().message));
    SteadyClock::time_point session_start = SteadyClock::now();
    if (!status->status.project_exists) {
        return std::unexpected(std::format("wandb run {}: the project {}/{} does not exist on the server", run_text,
                                           address.entity, address.project));
    }
    if (!status->status.run_exists) {
        return std::unexpected(std::format("wandb run {} does not exist; a result is reported into the run that trained the "
                                           "checkpoint", run_text));
    }
    if (status->state == "running") {
        return std::unexpected(std::format("wandb run {} is still running and a second session would collide with its logger; "
                                           "report again once training has finished", run_text));
    }
    std::expected<WandbReportContinuation, std::string> continuation = wandb_report_continuation(*status);
    if (!continuation) return std::unexpected(std::format("wandb run {}: {}", run_text, continuation.error()));
    JsonValue expected_summary = wandb_report_expected_summary(status->status.summary, report.metrics, report.source);
    std::optional<int64_t> last_step_before = status->keys_last_step;

    WandbReportOutcome outcome;
    outcome.history_offset = status->status.history_line_count;
    outcome.step = continuation->step;
    outcome.state_before = status->state;

    // ---- the line and the summary, then the end of the session
    double runtime_seconds = (double) continuation->runtime_seconds + seconds_since(session_start);
    double timestamp_seconds = timestamp_now();
    WandbStreamPost line_and_summary;
    line_and_summary.history_offset = outcome.history_offset;
    line_and_summary.history_lines = {wandb_report_history_line(report.metrics, outcome.step, runtime_seconds, timestamp_seconds)};
    line_and_summary.summary_line = json_write(
        wandb_report_summary(status->status.summary, report.metrics, report.source, outcome.step, runtime_seconds, timestamp_seconds));
    log(options, std::format("wandb {}: {}, {} history lines; {} as line {} at step {}", run_text,
                             outcome.state_before.empty() ? "state not shown" : outcome.state_before, outcome.history_offset,
                             metrics_text(report.metrics), outcome.history_offset, outcome.step));
    WandbStreamPost finished;
    finished.exit_code = 0;
    std::expected<void, WandbError> sent = with_patience(options, timing.post_patience, "sending the report", [&] {
        return wandb_stream_post(server, address, line_and_summary);
    });
    if (!sent) {
        // Part of it may have arrived (an answer that got lost), and a run with new lines is running again: end the
        // session all the same, as the Python report's finish() in its finally does, or every later report is refused.
        std::expected<void, WandbError> closed = with_patience(options, timing.read_patience, "reporting the run as finished", [&] {
            return wandb_stream_post(server, address, finished);
        });
        return std::unexpected(std::format("wandb run {}: the report was not sent: {}{}", run_text, sent.error().message,
                                           closed ? "" : "; the run could not be reported as finished either"));
    }
    std::expected<void, WandbError> ended = with_patience(options, timing.post_patience, "reporting the run as finished", [&] {
        return wandb_stream_post(server, address, finished);
    });
    if (!ended) {
        return std::unexpected(std::format(
            "wandb run {}: the report's line and summary are on the server, but the run could not be reported as finished ({}); "
            "it shows as running until it is (`spc_wandb upload <run folder> --mark finished` does that for a run of this "
            "trainer, and report_run_evals.sh uploads the run before its next report)",
            run_text, ended.error().message));
    }

    // ---- read back: the index of the history, not the history itself, which trails a finished session by seconds
    std::vector<std::string> mismatched;
    std::optional<std::string> read_error;
    bool read_once = false;
    for (int attempt = 0; attempt < timing.read_back_attempts; ++attempt) {
        sleep_seconds(attempt * timing.read_back_backoff);
        std::expected<WandbRunReportStatus, WandbError> stored = wandb_run_report_status(server, address);
        if (!stored) {
            if (stored.error().kind != WandbErrorKind::transient) {
                return std::unexpected(std::format("wandb run {}: reading the report back failed: {}", run_text, stored.error().message));
            }
            read_error = stored.error().message;
            continue;
        }
        read_once = true;
        mismatched = wandb_summary_mismatches(expected_summary, stored->status.summary);
        bool history_has_the_line =
            stored->keys_last_step.has_value() && (!last_step_before || *stored->keys_last_step > *last_step_before) &&
            std::all_of(report.metrics.begin(), report.metrics.end(), [&](const WandbEvalMetric &metric) {
                return std::find(stored->history_keys.begin(), stored->history_keys.end(), metric.key) != stored->history_keys.end();
            });
        if (mismatched.empty() && history_has_the_line) {
            outcome.read_backs = attempt + 1;
            log(options, std::format("wandb {}: the server shows the report (read back {} time{})", run_text, outcome.read_backs,
                                     outcome.read_backs == 1 ? "" : "s"));
            return outcome;
        }
    }
    if (!read_once) {
        return std::unexpected(std::format("wandb run {}: the run could not be read back after the report: {}", run_text,
                                           read_error.value_or("no read")));
    }
    if (!mismatched.empty()) {
        return std::unexpected(std::format("wandb run {}: summary keys differ from the intended report, check them: {}", run_text,
                                           python_list_text(mismatched)));
    }
    std::vector<std::string> metric_keys;
    for (const WandbEvalMetric &metric : report.metrics) metric_keys.push_back(metric.key);
    std::sort(metric_keys.begin(), metric_keys.end());
    return std::unexpected(std::format("wandb run {}: {} did not reach the run's history; the charts will not show it", run_text,
                                       python_list_text(metric_keys)));
}

}  // namespace spc
