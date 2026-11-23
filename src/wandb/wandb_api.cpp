// The uploader's requests to a wandb server; the interface is documented in wandb_api.hpp.
#include "wandb/wandb_api.hpp"

#include "base/check.hpp"

#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <utility>

namespace spc {

namespace {

// ---- the GraphQL operations. Operation names, arguments and field names are the ones wandb-core 0.31.0 sends
// (strings of the binary); the selections are cut down to the fields this code reads.

constexpr std::string_view viewer_query = "query Viewer { viewer { username entity teams { edges { node { name } } } } }";

constexpr std::string_view run_status_query =
    "query RunResumeStatus ($project: String, $entity: String, $name: String!) { "
    "model(name: $project, entityName: $entity) { "
    "name bucket(name: $name, missingOk: true) { name displayName historyLineCount historyTail summaryMetrics } } }";

// RunResumeStatus with the two fields of wandb's public API that the evaluation report needs (wandb_api.hpp)
constexpr std::string_view run_report_status_query =
    "query RunReportStatus ($project: String, $entity: String, $name: String!) { "
    "model(name: $project, entityName: $entity) { "
    "name bucket(name: $name, missingOk: true) { name displayName state historyLineCount historyTail historyKeys "
    "summaryMetrics } } }";

constexpr std::string_view upsert_mutation =
    "mutation UpsertBucket ($id: String, $name: String, $project: String, $entity: String, $groupName: String, "
    "$description: String, $displayName: String, $notes: String, $commit: String, $config: JSONString, $host: String, "
    "$debug: Boolean, $program: String, $repo: String, $jobType: String, $state: String, $sweep: String, "
    "$tags: [String!], $summaryMetrics: JSONString) { "
    "upsertBucket(input: {id:$id,name:$name,groupName:$groupName,modelName:$project,entityName:$entity,"
    "description:$description,displayName:$displayName,notes:$notes,config:$config,commit:$commit,host:$host,"
    "debug:$debug,jobProgram:$program,jobRepo:$repo,jobType:$jobType,state:$state,sweep:$sweep,tags:$tags,"
    "summaryMetrics:$summaryMetrics}) { "
    "bucket { name displayName historyLineCount project { name entity { name } } } inserted } }";

// ---- small readers of parsed JSON; a null pointer or the wrong kind reads as "not there"

const JsonValue *member_of(const JsonValue *object, std::string_view key) {
    if (object == nullptr || object->kind != JsonKind::object) return nullptr;
    return json_find(*object, key);
}

bool is_absent(const JsonValue *value) { return value == nullptr || value->kind == JsonKind::null; }

std::optional<std::string> as_string(const JsonValue *value) {
    if (value == nullptr || value->kind != JsonKind::string) return std::nullopt;
    return value->string_value;
}

std::optional<double> as_number(const JsonValue *value) {
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::integer) return (double) value->integer_value;
    if (value->kind == JsonKind::number) return value->number_value;
    return std::nullopt;
}

// An integer, also when the server wrote it as a number without a fraction (1000.0).
std::optional<int64_t> as_integer(const JsonValue *value) {
    if (value == nullptr) return std::nullopt;
    if (value->kind == JsonKind::integer) return value->integer_value;
    if (value->kind == JsonKind::number) {
        double number = value->number_value;
        // 2^63 is the first double above the int64 range
        if (std::trunc(number) == number && number >= -9223372036854775808.0 && number < 9223372036854775808.0) {
            return (int64_t) number;
        }
    }
    return std::nullopt;
}

// `text` cut to one printable line, for error messages.
std::string one_line(std::string_view text, size_t limit = 300) {
    std::string line;
    for (char character : text.substr(0, limit)) line += ((unsigned char) character < 0x20) ? ' ' : character;
    if (text.size() > limit) line += " ...";
    return line;
}

// The reason a failed answer gives: errors[0].message of a GraphQL answer, "error" of a stream answer, else the
// start of the body.
std::string reason_in(std::string_view body) {
    std::expected<JsonValue, JsonParseError> parsed = json_parse(body);
    if (parsed) {
        const JsonValue *errors = member_of(&*parsed, "errors");
        if (errors != nullptr && errors->kind == JsonKind::array && !errors->array_items.empty()) {
            if (std::optional<std::string> message = as_string(member_of(&errors->array_items[0], "message"))) {
                return one_line(*message);
            }
        }
        if (std::optional<std::string> message = as_string(member_of(&*parsed, "error"))) return one_line(*message);
    }
    return body.empty() ? "no reason given" : one_line(body);
}

WandbErrorKind kind_of_status(int status) {
    return (status == 408 || status == 429 || status >= 500) ? WandbErrorKind::transient : WandbErrorKind::refused;
}

std::string_view without_trailing_slashes(std::string_view base_url) {
    while (base_url.ends_with('/')) base_url.remove_suffix(1);
    return base_url;
}

std::expected<HttpResponse, WandbError> post(const WandbServer &server, std::string_view path, std::string body) {
    SPC_CHECK(!server.api_key.empty(), "a request to the wandb server needs an API key");
    HttpRequest request;
    request.url = std::string(without_trailing_slashes(server.base_url)) + std::string(path);
    request.body = std::move(body);
    request.basic_login = "api:" + server.api_key;
    request.timeout_seconds = server.timeout_seconds;
    std::expected<HttpResponse, HttpFailure> response = http_post_json(server.http, request);
    explicit_bzero(request.basic_login.data(), request.basic_login.size());
    if (!response) {
        return std::unexpected(WandbError{
            response.error().worth_retrying ? WandbErrorKind::transient : WandbErrorKind::unexpected, 0,
            response.error().message});
    }
    return std::move(*response);
}

// Sends a GraphQL operation and returns the "data" object of the answer.
std::expected<JsonValue, WandbError> graphql(const WandbServer &server, std::string_view operation, std::string_view query,
                                             JsonValue variables) {
    JsonValue body = json_object();
    json_object_set(body, "query", json_string(std::string(query)));
    json_object_set(body, "variables", std::move(variables));
    std::expected<HttpResponse, WandbError> response = post(server, "/graphql", json_write(body));
    if (!response) {
        WandbError error = response.error();
        error.message = std::format("{}: {}", operation, error.message);
        return std::unexpected(std::move(error));
    }
    if (response->status < 200 || response->status > 299) {
        return std::unexpected(WandbError{kind_of_status(response->status), response->status,
                                          std::format("{}: HTTP {}: {}", operation, response->status, reason_in(response->body))});
    }
    std::expected<JsonValue, JsonParseError> parsed = json_parse(response->body);
    if (!parsed) {
        return std::unexpected(WandbError{WandbErrorKind::unexpected, response->status,
                                          std::format("{}: the answer is not JSON ({}): {}", operation,
                                                      json_format_parse_error(parsed.error()), one_line(response->body, 120))});
    }
    const JsonValue *errors = member_of(&*parsed, "errors");
    if (errors != nullptr && errors->kind == JsonKind::array && !errors->array_items.empty()) {
        return std::unexpected(
            WandbError{WandbErrorKind::refused, response->status, std::format("{}: {}", operation, reason_in(response->body))});
    }
    const JsonValue *data = member_of(&*parsed, "data");
    if (data == nullptr || data->kind != JsonKind::object) {
        return std::unexpected(WandbError{WandbErrorKind::unexpected, response->status,
                                          std::format("{}: the answer has no data: {}", operation, one_line(response->body, 120))});
    }
    return *data;
}

WandbError unexpected_answer(std::string_view operation, std::string_view what) {
    return WandbError{WandbErrorKind::unexpected, 200, std::format("{}: {}", operation, what)};
}

void check_address(const WandbRunAddress &run) {
    SPC_CHECK(!run.entity.empty() && !run.project.empty() && !run.run_id.empty(),
              "a run address needs an entity, a project and a run id (got '{}', '{}', '{}')", run.entity, run.project,
              run.run_id);
}

JsonValue address_variables(const WandbRunAddress &run) {
    JsonValue variables = json_object();
    json_object_set(variables, "project", json_string(run.project));
    json_object_set(variables, "entity", json_string(run.entity));
    json_object_set(variables, "name", json_string(run.run_id));
    return variables;
}

}  // namespace

std::string wandb_percent_encode(std::string_view text) {
    static constexpr char hex_digits[] = "0123456789ABCDEF";
    std::string encoded;
    for (char character : text) {
        unsigned char byte = (unsigned char) character;
        bool unreserved = (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9') ||
                          byte == '-' || byte == '.' || byte == '_' || byte == '~';
        if (unreserved) {
            encoded += character;
        } else {
            encoded += '%';
            encoded += hex_digits[byte >> 4];
            encoded += hex_digits[byte & 15];
        }
    }
    return encoded;
}

std::expected<WandbViewer, WandbError> wandb_viewer(const WandbServer &server) {
    std::expected<JsonValue, WandbError> data = graphql(server, "Viewer", viewer_query, json_object());
    if (!data) return std::unexpected(data.error());
    const JsonValue *viewer = member_of(&*data, "viewer");
    if (is_absent(viewer)) {
        return std::unexpected(WandbError{WandbErrorKind::refused, 200, "Viewer: the server does not know this API key"});
    }
    WandbViewer result;
    result.username = as_string(member_of(viewer, "username")).value_or("");
    result.default_entity = as_string(member_of(viewer, "entity")).value_or("");
    const JsonValue *edges = member_of(member_of(viewer, "teams"), "edges");
    if (edges != nullptr && edges->kind == JsonKind::array) {
        for (const JsonValue &edge : edges->array_items) {
            if (std::optional<std::string> name = as_string(member_of(member_of(&edge, "node"), "name"))) {
                result.teams.push_back(std::move(*name));
            }
        }
    }
    return result;
}

namespace {

// The fields both status queries share, from the "data" object of their answer. `bucket` is set to the run's
// object, or to nullptr when the project or the run does not exist.
std::expected<WandbRunStatus, WandbError> status_from_answer(const JsonValue &data, const char *operation,
                                                             const JsonValue *&bucket) {
    WandbRunStatus status;
    bucket = nullptr;
    const JsonValue *project = member_of(&data, "model");
    if (is_absent(project)) return status;
    status.project_exists = true;
    const JsonValue *run_object = member_of(project, "bucket");
    if (is_absent(run_object)) return status;
    bucket = run_object;
    status.run_exists = true;
    status.display_name = as_string(member_of(bucket, "displayName")).value_or("");

    const JsonValue *line_count = member_of(bucket, "historyLineCount");
    if (!is_absent(line_count)) {
        std::optional<int64_t> count = as_integer(line_count);
        if (!count || *count < 0) return std::unexpected(unexpected_answer(operation, "historyLineCount is not a count"));
        status.history_line_count = *count;
    }

    // historyTail: a string that holds a JSON list of the last history lines, each again a string of JSON
    const JsonValue *tail = member_of(bucket, "historyTail");
    if (!is_absent(tail)) {
        std::optional<std::string> tail_text = as_string(tail);
        if (!tail_text) return std::unexpected(unexpected_answer(operation, "historyTail is not a string"));
        std::expected<JsonValue, JsonParseError> lines = json_parse(*tail_text);
        if (!lines || lines->kind != JsonKind::array) {
            return std::unexpected(unexpected_answer(operation, "historyTail does not hold a list"));
        }
        if (!lines->array_items.empty()) {
            std::optional<std::string> last_text = as_string(&lines->array_items.back());
            if (!last_text) return std::unexpected(unexpected_answer(operation, "historyTail does not hold lines of text"));
            std::expected<JsonValue, JsonParseError> last = json_parse(*last_text);
            if (!last || last->kind != JsonKind::object) {
                return std::unexpected(unexpected_answer(operation, "the last history line is not a JSON object"));
            }
            // the server shows only _step and _runtime of the line here
            status.last_step = as_integer(json_find(*last, "_step"));
            status.last_runtime = as_number(json_find(*last, "_runtime"));
            if (!status.last_step) {
                return std::unexpected(unexpected_answer(operation, "the last history line has no whole-numbered _step"));
            }
        }
    }

    // summaryMetrics: a string that holds a JSON object
    const JsonValue *summary = member_of(bucket, "summaryMetrics");
    if (!is_absent(summary)) {
        std::optional<std::string> summary_text = as_string(summary);
        if (!summary_text) return std::unexpected(unexpected_answer(operation, "summaryMetrics is not a string"));
        if (!summary_text->empty()) {
            std::expected<JsonValue, JsonParseError> parsed = json_parse(*summary_text);
            if (!parsed || parsed->kind != JsonKind::object) {
                return std::unexpected(unexpected_answer(operation, "summaryMetrics does not hold a JSON object"));
            }
            status.summary = std::move(*parsed);
        }
    }
    return status;
}

// historyKeys of a run: {"keys":{<name>:{...},...},"lastStep":N}, as a JSON object or as text holding one.
std::expected<void, WandbError> read_history_keys(const JsonValue *bucket, const char *operation, WandbRunReportStatus &report) {
    const JsonValue *index = member_of(bucket, "historyKeys");
    if (is_absent(index)) return {};
    std::expected<JsonValue, JsonParseError> parsed_text;
    if (index->kind == JsonKind::string) {
        parsed_text = json_parse(index->string_value);
        if (!parsed_text) return std::unexpected(unexpected_answer(operation, "historyKeys is text that is not JSON"));
        index = &*parsed_text;
    }
    if (index->kind == JsonKind::null) return {};
    if (index->kind != JsonKind::object) return std::unexpected(unexpected_answer(operation, "historyKeys is not a JSON object"));
    const JsonValue *last_step = json_find(*index, "lastStep");
    if (!is_absent(last_step)) {
        report.keys_last_step = as_integer(last_step);
        if (!report.keys_last_step) return std::unexpected(unexpected_answer(operation, "historyKeys.lastStep is not a whole number"));
    }
    const JsonValue *keys = json_find(*index, "keys");
    if (!is_absent(keys)) {
        if (keys->kind != JsonKind::object) return std::unexpected(unexpected_answer(operation, "historyKeys.keys is not a JSON object"));
        for (const JsonMember &member : keys->object_members) report.history_keys.push_back(member.key);
    }
    return {};
}

}  // namespace

std::expected<WandbRunStatus, WandbError> wandb_run_status(const WandbServer &server, const WandbRunAddress &run) {
    check_address(run);
    const char *operation = "RunResumeStatus";
    std::expected<JsonValue, WandbError> data = graphql(server, operation, run_status_query, address_variables(run));
    if (!data) return std::unexpected(data.error());
    const JsonValue *bucket = nullptr;
    return status_from_answer(*data, operation, bucket);
}

std::expected<WandbRunReportStatus, WandbError> wandb_run_report_status(const WandbServer &server, const WandbRunAddress &run) {
    check_address(run);
    const char *operation = "RunReportStatus";
    std::expected<JsonValue, WandbError> data = graphql(server, operation, run_report_status_query, address_variables(run));
    if (!data) return std::unexpected(data.error());
    const JsonValue *bucket = nullptr;
    std::expected<WandbRunStatus, WandbError> status = status_from_answer(*data, operation, bucket);
    if (!status) return std::unexpected(status.error());
    WandbRunReportStatus report;
    report.status = std::move(*status);
    if (bucket == nullptr) return report;
    const JsonValue *state = member_of(bucket, "state");
    if (!is_absent(state)) {
        std::optional<std::string> state_text = as_string(state);
        if (!state_text) return std::unexpected(unexpected_answer(operation, "state is not a string"));
        report.state = std::move(*state_text);
    }
    std::expected<void, WandbError> keys = read_history_keys(bucket, operation, report);
    if (!keys) return std::unexpected(keys.error());
    return report;
}

std::expected<WandbUpsertResult, WandbError> wandb_upsert_run(const WandbServer &server, const WandbRunAddress &run,
                                                              const WandbRunSettings &settings) {
    check_address(run);
    const char *operation = "UpsertBucket";
    JsonValue variables = address_variables(run);
    if (!settings.display_name.empty()) json_object_set(variables, "displayName", json_string(settings.display_name));
    if (!settings.group.empty()) json_object_set(variables, "groupName", json_string(settings.group));
    if (!settings.tags.empty()) {
        JsonValue tags = json_array();
        for (const std::string &tag : settings.tags) json_array_append(tags, json_string(tag));
        json_object_set(variables, "tags", std::move(tags));
    }
    if (!settings.config_json.empty()) json_object_set(variables, "config", json_string(settings.config_json));
    if (!settings.host.empty()) json_object_set(variables, "host", json_string(settings.host));
    if (!settings.program.empty()) json_object_set(variables, "program", json_string(settings.program));

    std::expected<JsonValue, WandbError> data = graphql(server, operation, upsert_mutation, std::move(variables));
    if (!data) return std::unexpected(data.error());
    const JsonValue *upsert = member_of(&*data, "upsertBucket");
    const JsonValue *bucket = member_of(upsert, "bucket");
    if (is_absent(bucket)) return std::unexpected(unexpected_answer(operation, "the answer names no run"));
    WandbUpsertResult result;
    const JsonValue *inserted = member_of(upsert, "inserted");
    result.inserted = inserted != nullptr && inserted->kind == JsonKind::boolean && inserted->boolean_value;
    result.run_id = as_string(member_of(bucket, "name")).value_or("");
    result.display_name = as_string(member_of(bucket, "displayName")).value_or("");
    result.history_line_count = as_integer(member_of(bucket, "historyLineCount")).value_or(0);
    const JsonValue *project = member_of(bucket, "project");
    result.project = as_string(member_of(project, "name")).value_or("");
    result.entity = as_string(member_of(member_of(project, "entity"), "name")).value_or("");
    // The server decides where a run lands. A run that landed anywhere but where it was sent must never be
    // written to: that is how runs end up in somebody else's project.
    if (result.run_id != run.run_id || result.project != run.project || result.entity != run.entity) {
        return std::unexpected(unexpected_answer(
            operation, std::format("the server put the run at {}/{}/{} instead of {}/{}/{}", result.entity, result.project,
                                   result.run_id, run.entity, run.project, run.run_id)));
    }
    return result;
}

std::string wandb_stream_body(const WandbStreamPost &post) {
    SPC_CHECK(post.history_offset >= 0, "a history offset cannot be negative ({})", post.history_offset);
    std::string body = "{";
    bool has_files = !post.history_lines.empty() || post.summary_line.has_value();
    if (has_files) {
        body += "\"files\":{";
        if (!post.history_lines.empty()) {
            body += "\"wandb-history.jsonl\":{\"offset\":";
            json_write_integer_to(body, post.history_offset);
            body += ",\"content\":[";
            for (size_t index = 0; index < post.history_lines.size(); ++index) {
                if (index > 0) body += ',';
                json_write_string_to(body, post.history_lines[index]);
            }
            body += "]}";
        }
        if (post.summary_line) {
            if (!post.history_lines.empty()) body += ',';
            body += "\"wandb-summary.json\":{\"offset\":0,\"content\":[";
            json_write_string_to(body, *post.summary_line);
            body += "]}";
        }
        body += '}';
    }
    auto add = [&](std::string_view member) {
        if (body.size() > 1) body += ',';
        body += member;
    };
    if (post.exit_code) {
        add("\"complete\":true,\"exitcode\":");
        json_write_integer_to(body, *post.exit_code);
    } else if (post.preempting) {
        add("\"complete\":false,\"preempting\":true");
    } else if (!has_files) {
        add("\"complete\":false,\"failed\":false");  // the heartbeat
    }
    body += '}';
    return body;
}

std::expected<void, WandbError> wandb_stream_post(const WandbServer &server, const WandbRunAddress &run,
                                                  const WandbStreamPost &post_content) {
    check_address(run);
    std::string path = std::format("/files/{}/{}/{}/file_stream", wandb_percent_encode(run.entity),
                                   wandb_percent_encode(run.project), wandb_percent_encode(run.run_id));
    std::expected<HttpResponse, WandbError> response = post(server, path, wandb_stream_body(post_content));
    if (!response) {
        WandbError error = response.error();
        error.message = std::format("stream: {}", error.message);
        return std::unexpected(std::move(error));
    }
    if (response->status < 200 || response->status > 299) {
        return std::unexpected(WandbError{kind_of_status(response->status), response->status,
                                          std::format("stream: HTTP {}: {}", response->status, reason_in(response->body))});
    }
    return {};
}

}  // namespace spc
