// A wandb server for tests, on top of the stand-in HTTP server: it keeps runs in memory and answers the requests
// the uploader and the evaluation report make the way the real server was seen to answer them on 2026-11-22
// (PLAN.md, section 10):
//
//   query Viewer             the user and teams of the key
//   query RunResumeStatus    {"model":null} for an unknown project, "bucket":null for an unknown run, else the
//                            line count, the summary, and of the last line only _step and _runtime
//   query RunReportStatus    the same, and the run's state and its history index (historyKeys: every name with a
//                            value in the history, and lastStep, the largest _step)
//   mutation UpsertBucket    creates the project and the run, or attaches to the run with that id
//   POST .../file_stream     stores history lines BY POSITION, replaces the summary, sets the run's state
//
// It is stricter than the real server in one point, to catch mistakes of the uploader: history lines whose offset
// lies behind the end of the history are refused (a gap would mean lost lines).
//
// Failures can be ordered in advance: answers of "busy", posts that are stored but whose answer gets lost, a
// refusal, status answers that still show the placeholder line (the real server shows a line's values some
// seconds after it took the line), report-status answers that still show the run as it was before its last post
// (the real server shows a new summary and index entry some seconds late), and posts whose summary loses an entry
// or whose history lines get lost although the post is answered.
#pragma once

#include "io/json.hpp"
#include "tests/wandb/stand_in_server.hpp"
#include "wandb/http.hpp"
#include "wandb/wandb_api.hpp"

#include <map>
#include <optional>
#include <set>

namespace wandb_test {

struct FakeRun {
    std::string display_name;
    std::string group;
    std::vector<std::string> tags;
    std::string config_json = "{}";
    std::string host;
    std::string program;
    std::vector<std::string> history;  // history lines by position
    std::string summary = "{}";
    std::string state = "running";     // running, finished, failed, preempting
    int exit_code = 0;
    int upserts = 0;
    int history_posts = 0;             // stream posts that carried history lines
    int heartbeats = 0;                // stream posts that carried nothing
    // the run as it was before its last stream post with history lines or a summary (lagging_report_answers)
    bool has_earlier_view = false;
    std::vector<std::string> earlier_history;
    std::string earlier_summary = "{}";
    std::string earlier_state = "running";
};

struct FakeWandb {
    std::string valid_key = "test-key";
    std::string username = "tester";
    std::string default_entity = "wrong-team";  // the uploader must never end up here
    std::vector<std::string> teams = {"wrong-team", "team"};

    // ---- failures to come; each counter is used up by the requests it applies to. Set them with arrange().
    int busy_graphql_answers = 0;       // HTTP 503 instead of an answer
    int busy_stream_answers = 0;        // HTTP 503, nothing stored
    int lost_stream_answers = 0;        // the post is stored, then the connection is dropped
    int placeholder_tail_answers = 0;   // status answers show {"_step":0,"_runtime":0} as the last line
    int report_lag_after_next_post = 0; // once the next post with content has arrived, this many RunReportStatus
                                        // answers show summary, state and index of the run as they were before that
                                        // post (the line count is current)
    int lagging_report_answers = 0;     // the same, from now on
    std::optional<Reply> stream_refusal;         // every stream post gets this answer, nothing stored
    std::optional<Reply> content_post_refusal;   // every stream post with history lines or a summary gets this answer
    std::optional<std::string> upsert_lands_in;  // the upsert answers with this entity instead of the one asked for
    bool garbage_graphql_answers = false;        // answers that are not JSON
    std::optional<std::string> summary_entry_lost;  // a summary that a post brings loses this entry
    bool history_lines_lost = false;                // history lines of posts are answered but not stored
    bool history_keys_as_text = false;              // historyKeys comes as text holding the object, not as an object

    // ---- state; guarded by `mutex` (the handler runs on the server's thread)
    std::mutex mutex;
    std::set<std::string> projects;        // "entity/project"
    std::map<std::string, FakeRun> runs;   // "entity/project/run"
    std::vector<std::string> request_log;  // "status e/p/r", "upsert e/p/r", "stream e/p/r offset=0 lines=3 summary", ...

    StandInServer server{[this](const ReceivedRequest &request) { return handle(request); }};

    spc::WandbServer client() {
        spc::WandbServer client;
        client.base_url = server.base_url();
        client.api_key = valid_key;
        client.timeout_seconds = 10;
        return client;
    }

    // Changes the server from the test's thread: its settings ("failures to come") and its state are read by the
    // handler on the server's thread, so every change after construction goes through here, under the lock.
    //     fake.arrange([](wandb_test::FakeWandb &server) { server.busy_stream_answers = 3; });
    template <class Change>
    void arrange(Change change) {
        std::lock_guard<std::mutex> lock(mutex);
        change(*this);
    }

    // A copy of a run as it is now; a run that does not exist comes back with state "absent".
    FakeRun run(const std::string &key) {
        std::lock_guard<std::mutex> lock(mutex);
        auto found = runs.find(key);
        if (found != runs.end()) return found->second;
        FakeRun absent;
        absent.state = "absent";
        return absent;
    }

    std::vector<std::string> log() {
        std::lock_guard<std::mutex> lock(mutex);
        return request_log;
    }

    // ---- the handler

    static std::string text_of(const spc::JsonValue *value) {
        return value != nullptr && value->kind == spc::JsonKind::string ? value->string_value : std::string{};
    }

    static const spc::JsonValue *find(const spc::JsonValue *object, std::string_view key) {
        return object != nullptr && object->kind == spc::JsonKind::object ? spc::json_find(*object, key) : nullptr;
    }

    static std::string quoted(std::string_view text) {
        std::string out;
        spc::json_write_string_to(out, text);
        return out;
    }

    // historyKeys of a history: {"keys":{<name>:{...},...},"lastStep":<largest _step>}; null without lines.
    static std::string history_keys_of(const std::vector<std::string> &history) {
        if (history.empty()) return "null";
        std::vector<std::string> names;
        std::optional<int64_t> last_step;
        for (const std::string &text : history) {
            std::expected<spc::JsonValue, spc::JsonParseError> line = spc::json_parse(text);
            if (!line || line->kind != spc::JsonKind::object) continue;
            for (const spc::JsonMember &member : line->object_members) {
                if (member.key == "_step" && member.value.kind == spc::JsonKind::integer) {
                    last_step = std::max(last_step.value_or(member.value.integer_value), member.value.integer_value);
                }
                if (!member.key.starts_with('_') && std::find(names.begin(), names.end(), member.key) == names.end()) {
                    names.push_back(member.key);
                }
            }
        }
        std::string keys;
        for (const std::string &key : names) {
            keys += (keys.empty() ? "" : ",") + quoted(key) + ":{\"typeCounts\":[{\"type\":\"number\",\"count\":1}]}";
        }
        std::string index = "{\"keys\":{" + keys + "}";
        if (last_step) index += ",\"lastStep\":" + std::to_string(*last_step);
        return index + "}";
    }

    static std::string percent_decode(std::string_view text) {
        std::string decoded;
        for (size_t index = 0; index < text.size(); ++index) {
            if (text[index] == '%' && index + 2 < text.size()) {
                int value = 0;
                std::from_chars(text.data() + index + 1, text.data() + index + 3, value, 16);
                decoded += (char) value;
                index += 2;
            } else {
                decoded += text[index];
            }
        }
        return decoded;
    }

    Reply handle(const ReceivedRequest &request) {
        std::lock_guard<std::mutex> lock(mutex);
        if (header_of(request, "authorization") != "Basic " + spc::base64_encode("api:" + valid_key)) {
            request_log.push_back("unauthorized " + request.path);
            return {401, "{\"errors\":[{\"message\":\"not logged in\"}]}"};
        }
        if (request.path == "/graphql") return handle_graphql(request);
        if (request.path.starts_with("/files/") && request.path.ends_with("/file_stream")) return handle_stream(request);
        request_log.push_back("unknown " + request.path);
        return {404, "{\"error\":\"no such page\"}"};
    }

    Reply handle_graphql(const ReceivedRequest &request) {
        std::expected<spc::JsonValue, spc::JsonParseError> body = spc::json_parse(request.body);
        if (!body) return {400, "{\"errors\":[{\"message\":\"the request is not JSON\"}]}"};
        std::string query = text_of(find(&*body, "query"));
        const spc::JsonValue *variables = find(&*body, "variables");
        if (busy_graphql_answers > 0) {
            --busy_graphql_answers;
            request_log.push_back("busy graphql");
            return {503, "{\"errors\":[{\"message\":\"the server is busy\"}]}"};
        }
        if (garbage_graphql_answers) return {200, "<html>maintenance</html>"};
        if (query.starts_with("query Viewer")) {
            request_log.push_back("viewer");
            std::string edges;
            for (const std::string &team : teams) edges += (edges.empty() ? "" : ",") + ("{\"node\":{\"name\":" + quoted(team) + "}}");
            return {200, "{\"data\":{\"viewer\":{\"username\":" + quoted(username) + ",\"entity\":" + quoted(default_entity) +
                             ",\"teams\":{\"edges\":[" + edges + "]}}}}"};
        }
        std::string entity = text_of(find(variables, "entity"));
        std::string project = text_of(find(variables, "project"));
        std::string name = text_of(find(variables, "name"));
        std::string project_key = entity + "/" + project;
        std::string run_key = project_key + "/" + name;
        bool report_status = query.starts_with("query RunReportStatus");
        if (query.starts_with("query RunResumeStatus") || report_status) {
            request_log.push_back((report_status ? "report status " : "status ") + run_key);
            if (!projects.contains(project_key)) return {200, "{\"data\":{\"model\":null}}"};
            auto found = runs.find(run_key);
            if (found == runs.end()) return {200, "{\"data\":{\"model\":{\"name\":" + quoted(project) + ",\"bucket\":null}}}"};
            const FakeRun &run = found->second;
            // a lagging report answer shows the run as it was before its last post with content
            bool lagging = report_status && lagging_report_answers > 0 && run.has_earlier_view;
            if (report_status && lagging_report_answers > 0) --lagging_report_answers;
            const std::vector<std::string> &shown_history = lagging ? run.earlier_history : run.history;
            const std::string &shown_state = lagging ? run.earlier_state : run.state;
            std::string tail = "[]";
            if (!shown_history.empty()) {
                std::string last = "{\"_step\":0,\"_runtime\":0}";
                if (placeholder_tail_answers > 0) {
                    --placeholder_tail_answers;
                } else {
                    spc::JsonValue line = spc::json_parse(shown_history.back()).value();
                    spc::JsonValue shown = spc::json_object();
                    spc::json_object_set(shown, "_step", *spc::json_find(line, "_step"));
                    spc::json_object_set(shown, "_runtime", *spc::json_find(line, "_runtime"));
                    last = spc::json_write(shown);
                }
                tail = "[" + quoted(last) + "]";
            }
            // the real server shows the summary of a run only once the run is no longer running
            std::string summary = shown_state == "running" ? "{}" : (lagging ? run.earlier_summary : run.summary);
            std::string bucket = "{\"name\":" + quoted(name) + ",\"displayName\":" + quoted(run.display_name) +
                                 ",\"historyLineCount\":" + std::to_string(run.history.size()) + ",\"historyTail\":" + quoted(tail) +
                                 ",\"summaryMetrics\":" + quoted(summary);
            if (report_status) {
                std::string index = history_keys_of(shown_history);
                bucket += ",\"state\":" + quoted(shown_state) + ",\"historyKeys\":" + (history_keys_as_text ? quoted(index) : index);
            }
            return {200, "{\"data\":{\"model\":{\"name\":" + quoted(project) + ",\"bucket\":" + bucket + "}}}}"};
        }
        if (query.starts_with("mutation UpsertBucket")) {
            request_log.push_back("upsert " + run_key);
            if (std::find(teams.begin(), teams.end(), entity) == teams.end()) {
                return {403, "{\"errors\":[{\"message\":\"the provided API key cannot access this resource, check credentials\","
                             "\"path\":[\"upsertBucket\"]}],\"data\":{\"upsertBucket\":null}}"};
            }
            projects.insert(project_key);
            bool inserted = !runs.contains(run_key);
            FakeRun &run = runs[run_key];
            ++run.upserts;
            if (const spc::JsonValue *value = find(variables, "displayName")) run.display_name = text_of(value);
            if (const spc::JsonValue *value = find(variables, "groupName")) run.group = text_of(value);
            if (const spc::JsonValue *value = find(variables, "config")) run.config_json = text_of(value);
            if (const spc::JsonValue *value = find(variables, "host")) run.host = text_of(value);
            if (const spc::JsonValue *value = find(variables, "program")) run.program = text_of(value);
            if (const spc::JsonValue *value = find(variables, "tags"); value != nullptr && value->kind == spc::JsonKind::array) {
                run.tags.clear();
                for (const spc::JsonValue &tag : value->array_items) run.tags.push_back(text_of(&tag));
            }
            return {200, "{\"data\":{\"upsertBucket\":{\"bucket\":{\"name\":" + quoted(name) + ",\"displayName\":" +
                             quoted(run.display_name) + ",\"historyLineCount\":" + std::to_string(run.history.size()) +
                             ",\"project\":{\"name\":" + quoted(project) + ",\"entity\":{\"name\":" +
                             quoted(upsert_lands_in.value_or(entity)) + "}}},\"inserted\":" + (inserted ? "true" : "false") + "}}}"};
        }
        request_log.push_back("unknown graphql");
        return {400, "{\"errors\":[{\"message\":\"unknown operation\"}]}"};
    }

    Reply handle_stream(const ReceivedRequest &request) {
        // /files/<entity>/<project>/<run>/file_stream
        std::string_view middle = std::string_view(request.path).substr(7, request.path.size() - 7 - 12);
        size_t first_slash = middle.find('/');
        size_t second_slash = middle.find('/', first_slash + 1);
        std::string run_key = percent_decode(middle.substr(0, first_slash)) + "/" +
                              percent_decode(middle.substr(first_slash + 1, second_slash - first_slash - 1)) + "/" +
                              percent_decode(middle.substr(second_slash + 1));
        if (stream_refusal) {
            request_log.push_back("refused stream " + run_key);
            return *stream_refusal;
        }
        if (busy_stream_answers > 0) {
            --busy_stream_answers;
            request_log.push_back("busy stream " + run_key);
            return {503, "{\"error\":\"the server is busy\"}"};
        }
        auto found = runs.find(run_key);
        if (found == runs.end()) {
            request_log.push_back("stream to an unknown run " + run_key);
            return {404, "{\"error\":\"project " + run_key + " not found while streaming file\"}"};
        }
        FakeRun &run = found->second;
        std::expected<spc::JsonValue, spc::JsonParseError> body = spc::json_parse(request.body);
        if (!body || body->kind != spc::JsonKind::object) return {400, "{\"error\":\"the post is not a JSON object\"}"};
        std::string entry = "stream " + run_key;
        const spc::JsonValue *files = find(&*body, "files");
        const spc::JsonValue *history = find(files, "wandb-history.jsonl");
        bool has_content = false;
        if (history != nullptr || find(files, "wandb-summary.json") != nullptr) {
            if (content_post_refusal) {
                request_log.push_back("refused content stream " + run_key);
                return *content_post_refusal;
            }
            run.has_earlier_view = true;
            run.earlier_history = run.history;
            run.earlier_summary = run.summary;
            run.earlier_state = run.state;
            if (report_lag_after_next_post > 0) {
                lagging_report_answers = report_lag_after_next_post;
                report_lag_after_next_post = 0;
            }
        }
        if (history != nullptr) {
            const spc::JsonValue *offset = find(history, "offset");
            const spc::JsonValue *content = find(history, "content");
            if (offset == nullptr || offset->kind != spc::JsonKind::integer || content == nullptr || content->kind != spc::JsonKind::array) {
                return {400, "{\"error\":\"history needs an offset and a content list\"}"};
            }
            if (offset->integer_value < 0 || (size_t) offset->integer_value > run.history.size()) {
                request_log.push_back(entry + " REFUSED: offset " + std::to_string(offset->integer_value) + " with " +
                                      std::to_string(run.history.size()) + " lines stored");
                return {400, "{\"error\":\"offset beyond the end of the history\"}"};
            }
            for (size_t index = 0; index < content->array_items.size() && !history_lines_lost; ++index) {
                size_t position = (size_t) offset->integer_value + index;
                if (position == run.history.size()) run.history.emplace_back();
                run.history[position] = text_of(&content->array_items[index]);
            }
            entry += " offset=" + std::to_string(offset->integer_value) + " lines=" + std::to_string(content->array_items.size());
            if (history_lines_lost) entry += " LOST";
            ++run.history_posts;
            has_content = true;
        }
        if (const spc::JsonValue *summary = find(files, "wandb-summary.json")) {
            const spc::JsonValue *content = find(summary, "content");
            if (content == nullptr || content->kind != spc::JsonKind::array || content->array_items.size() != 1) {
                return {400, "{\"error\":\"the summary is one line\"}"};
            }
            run.summary = text_of(&content->array_items[0]);
            if (summary_entry_lost) {
                spc::JsonValue stored = spc::json_parse(run.summary).value();
                spc::JsonValue kept = spc::json_object();
                for (const spc::JsonMember &member : stored.object_members) {
                    if (member.key != *summary_entry_lost) spc::json_object_set(kept, member.key, member.value);
                }
                run.summary = spc::json_write(kept);
            }
            entry += " summary";
            has_content = true;
        }
        const spc::JsonValue *complete = find(&*body, "complete");
        const spc::JsonValue *preempting = find(&*body, "preempting");
        bool is_complete = complete != nullptr && complete->kind == spc::JsonKind::boolean && complete->boolean_value;
        bool is_preempting = preempting != nullptr && preempting->kind == spc::JsonKind::boolean && preempting->boolean_value;
        if (is_complete) {
            const spc::JsonValue *exit_code = find(&*body, "exitcode");
            run.exit_code = exit_code != nullptr && exit_code->kind == spc::JsonKind::integer ? (int) exit_code->integer_value : 0;
            run.state = run.exit_code == 0 ? "finished" : "failed";
            entry += " complete exitcode=" + std::to_string(run.exit_code);
        } else if (is_preempting) {
            run.state = "preempting";
            entry += " preempting";
        } else if (has_content) {
            run.state = "running";  // lines for a run that had ended: it runs again
        } else {
            ++run.heartbeats;
            if (run.state != "preempting") run.state = "running";
            entry += " heartbeat";
        }
        request_log.push_back(entry);
        if (lost_stream_answers > 0) {
            --lost_stream_answers;
            Reply lost;
            lost.drop_connection = true;
            return lost;
        }
        return {200, "{\"exitcode\":null,\"limits\":{\"name\":\"default\",\"rate_limit\":\"400/s\"}}"};
    }
};

}  // namespace wandb_test
