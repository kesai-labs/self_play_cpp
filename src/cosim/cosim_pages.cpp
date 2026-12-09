// The replay pages of a CARLA longest6 run; the rules are in cosim_pages.hpp. Each function names the Python it
// mirrors (the reference's scripts/eval/render_carla_obs_html.py, eval/scripts/eval/carla_run_layout.py,
// opengigaflow/viz.py).
// A record the leaderboard would not write (a score that is not a number, infractions that are not lists of text) is
// an error here, where the Python would stop with an exception or render something else.
#include "cosim/cosim_pages.hpp"

#include "cosim/cosim_bridge.hpp"
#include "eval/eval_replay.hpp"
#include "io/file_util.hpp"
#include "io/python_text.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <print>
#include <regex>
#include <set>
#include <thread>

namespace spc {

namespace fs = std::filesystem;

namespace {

// ---- carla_run_layout.py
constexpr std::string_view kRoutesDir = "routes";
constexpr std::string_view kObsHtmlDir = "obs_html";
constexpr std::string_view kRawResultName = "result.json";
constexpr std::string_view kResultSuffix = ".result.json";
constexpr std::string_view kReplaySuffix = ".replay.zlib";
// Not in the reference: a route longer than one replay file's frames (COSIM_OBS_HTML_MAX_STEPS) has one more file
// per further part, <stem>.replay.part<k>.zlib with k from 2 (cosim_obs_replay.hpp), and one page per part: part
// 1's is the reference's page name, part k's ends in _part<k>.
std::string replay_part_suffix(size_t part) { return std::format(".replay.part{}.zlib", part); }
std::string page_part_suffix(size_t part) { return part <= 1 ? std::string() : std::format("_part{}", part); }
constexpr std::pair<std::string_view, std::string_view> kRecordFileKinds[] = {
    {"telemetry", ".csv"}, {"world_log", ".npz"}, {"obs_html", kReplaySuffix}, {"carla_view", ".mp4"}};
constexpr std::string_view kCompletedStatuses[] = {"Completed", "Perfect"};
constexpr std::string_view kCollisionKeys[] = {"collisions_pedestrian", "collisions_vehicle", "collisions_layout"};
struct FlagInfraction {  // page-name flag -> leaderboard keys; min-speed and emergency-vehicle ones carry no flag
    std::string_view flag;
    std::vector<std::string_view> keys;
};
const FlagInfraction kFlagInfractions[] = {
    {"COL", {"collisions_pedestrian", "collisions_vehicle", "collisions_layout"}},
    {"RED", {"red_light"}},
    {"STOP", {"stop_infraction"}},
    {"OFF", {"outside_route_lanes"}},
    {"DEV", {"route_dev"}},
    {"BLOCK", {"vehicle_blocked"}},
    {"TIMEOUT", {"route_timeout", "scenario_timeouts"}},
};

// ---- render_carla_obs_html.py
constexpr std::pair<std::string_view, std::string_view> kPanelInfractions[] = {
    {"collisions_pedestrian", "pedestrian collisions"},
    {"collisions_vehicle", "vehicle collisions"},
    {"collisions_layout", "layout collisions"},
    {"red_light", "red lights"},
    {"stop_infraction", "stop signs"},
    {"outside_route_lanes", "outside route lanes"},
    {"route_dev", "route deviations"},
    {"vehicle_blocked", "blocked"},
    {"route_timeout", "route timeouts"},
    {"scenario_timeouts", "scenario timeouts"},
    {"min_speed_infractions", "min speed"},
    {"yield_emergency_vehicle_infractions", "emergency vehicles"},
};
constexpr size_t kMessageMaxChars = 120;
constexpr float kNearestStepMaxM = 5.0f;
constexpr std::string_view kRedLightFlagColumn = "carla_infr_red";  // telemetry: 1 on the step the shadow's test fired
constexpr size_t kEgoAgentIdx = 0;
constexpr int kMarkFrames = 40;  // 2 s at the leaderboards' 20 ticks per second
constexpr std::pair<std::string_view, std::string_view> kMarkNames[] = {
    {"collisions_pedestrian", "LEADERBOARD COLLISION"}, {"collisions_vehicle", "LEADERBOARD COLLISION"},
    {"collisions_layout", "LEADERBOARD COLLISION"},     {"red_light", "LEADERBOARD RED LIGHT"},
    {"stop_infraction", "LEADERBOARD STOP SIGN"},       {"route_dev", "LEADERBOARD ROUTE DEVIATION"},
    {"vehicle_blocked", "LEADERBOARD BLOCKED"},
};
constexpr std::string_view kGalleryIndex = "index.html";
constexpr std::string_view kReportLinkLabel = "Analysis report";
constexpr std::string_view kReportLinkHref = "../report/index.html";  // os.path.relpath(report, obs_dir)

// ---- viz.py
constexpr std::string_view kPayloadChunkOpen = "<script type=\"application/octet-stream\" class=\"payload-chunk\">";
constexpr std::string_view kPayloadChunkClose = "</script>";

const JsonValue *member(const JsonValue &object, std::string_view key) {
    return object.kind == JsonKind::object ? json_find(object, key) : nullptr;
}

// html.escape(text, quote=True)
std::string html_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (char character : text) {
        switch (character) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#x27;"; break;
            default: out += character;
        }
    }
    return out;
}

// text[:count] of Python for valid UTF-8 text: the first `count` code points
std::string first_code_points(const std::string &text, size_t count) {
    size_t end = 0;
    for (size_t points = 0; end < text.size() && points < count; ++points) {
        const auto lead = static_cast<unsigned char>(text[end]);
        end += lead < 0x80 ? 1 : (lead >> 5) == 0x6 ? 2 : (lead >> 4) == 0xe ? 3 : 4;
    }
    return text.substr(0, std::min(end, text.size()));
}

void append_utf8(std::string &out, uint32_t code) {
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else if (code < 0x800) {
        out += static_cast<char>(0xc0 | (code >> 6));
        out += static_cast<char>(0x80 | (code & 0x3f));
    } else if (code < 0x10000) {
        out += static_cast<char>(0xe0 | (code >> 12));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (code & 0x3f));
    } else {
        out += static_cast<char>(0xf0 | (code >> 18));
        out += static_cast<char>(0x80 | ((code >> 12) & 0x3f));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3f));
        out += static_cast<char>(0x80 | (code & 0x3f));
    }
}

bool is_unicode_scalar(uint32_t code) { return code <= 0x10ffff && (code < 0xd800 || code > 0xdfff); }

// int(text) of Python for ASCII text: surrounding whitespace, a sign, digits with single '_' between digits.
std::optional<long long> python_int(std::string_view text) {
    text = python_strip(text);
    bool negative = false;
    if (!text.empty() && (text[0] == '+' || text[0] == '-')) {
        negative = text[0] == '-';
        text.remove_prefix(1);
    }
    if (text.empty() || text.front() == '_' || text.back() == '_') return std::nullopt;
    long long value = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        const char character = text[index];
        if (character == '_' && text[index - 1] != '_') continue;  // index > 0: the text does not start with '_'
        if (character < '0' || character > '9') return std::nullopt;
        if (value > (std::numeric_limits<long long>::max() - 9) / 10) return std::nullopt;
        value = value * 10 + (character - '0');
    }
    return negative ? -value : value;
}

// ---- a leaderboard record, read once for what the pages use of it

struct Record {
    JsonValue json;
    std::map<std::string, std::vector<std::string>, std::less<>> infractions;  // infraction_messages
    std::string status;                        // str(record.get("status", ""))
    bool status_completed = false;             // in COMPLETED_STATUSES
    std::string route_id;                      // str(record.get("route_id")), as the "skipped" line prints it
    std::optional<std::pair<int, int>> route;  // route_index_rep; nullopt: no RouteScenario_<n>[_rep<m>]
};

std::expected<Record, std::string> record_of(const JsonValue &json) {
    if (json.kind != JsonKind::object) return std::unexpected("a leaderboard record that is not an object");
    Record record;
    record.json = json;
    if (const JsonValue *infractions = member(json, "infractions"); infractions != nullptr) {
        if (infractions->kind != JsonKind::object) return std::unexpected("record infractions that are not an object");
        for (const JsonMember &entry : infractions->object_members) {
            std::vector<std::string> &messages = record.infractions[entry.key];
            if (entry.value.kind == JsonKind::null) continue;  // `... or []`
            if (entry.value.kind != JsonKind::array) return std::unexpected(std::format("infractions.{} is not a list", entry.key));
            for (const JsonValue &message : entry.value.array_items) {
                if (message.kind != JsonKind::string) {
                    return std::unexpected(std::format("infractions.{} holds a message that is not text", entry.key));
                }
                messages.push_back(message.string_value);
            }
        }
    }
    if (const JsonValue *status = member(json, "status"); status == nullptr) {
        record.status = "";
    } else if (status->kind == JsonKind::string) {
        record.status = status->string_value;
        record.status_completed = std::ranges::find(kCompletedStatuses, record.status) != std::end(kCompletedStatuses);
    } else if (status->kind == JsonKind::null) {
        record.status = "None";
    } else {
        return std::unexpected(std::format("record status {} is not text", json_write(*status)));
    }
    const JsonValue *route_id = member(json, "route_id");
    record.route_id = route_id == nullptr                 ? "None"
                      : route_id->kind == JsonKind::string ? route_id->string_value
                                                           : json_write(*route_id);
    static const std::regex route_pattern(R"(RouteScenario_(\d+)(?:_rep(\d+))?)");
    std::smatch match;
    if (route_id != nullptr && route_id->kind == JsonKind::string && std::regex_match(route_id->string_value, match, route_pattern)) {
        const std::optional<long long> index = python_int(match[1].str());
        const std::optional<long long> rep = match[2].matched ? python_int(match[2].str()) : 0;
        if (!index || !rep || *index > std::numeric_limits<int>::max() || *rep > std::numeric_limits<int>::max()) {
            return std::unexpected(std::format("route_id {} is out of range", record.route_id));
        }
        record.route = std::pair<int, int>{static_cast<int>(*index), static_cast<int>(*rep)};
    }
    return record;
}

const std::vector<std::string> &messages_of(const Record &record, std::string_view key) {
    static const std::vector<std::string> none;
    auto found = record.infractions.find(key);
    return found != record.infractions.end() ? found->second : none;
}

std::expected<std::pair<int, int>, std::string> route_index_rep(const Record &record) {
    if (!record.route) return std::unexpected(std::format("unexpected route_id '{}'", record.route_id));
    return *record.route;
}

// float(record[object][key]), or the fallback when the key is not there (meta.get(key, 0))
std::expected<double, std::string> record_number(const JsonValue &json, std::string_view object, std::string_view key,
                                                 std::optional<double> fallback) {
    const JsonValue *parent = member(json, object);
    const JsonValue *value = parent != nullptr ? member(*parent, key) : nullptr;
    if (value == nullptr) {
        if (fallback) return *fallback;
        return std::unexpected(std::format("a record without {}.{}", object, key));
    }
    const std::optional<double> number = python_float_of(*value);
    if (!number) return std::unexpected(std::format("record {}.{} is not a number", object, key));
    return *number;
}

bool route_failed(const Record &record) {
    if (!record.status_completed) return true;
    for (const FlagInfraction &flag : kFlagInfractions) {
        for (std::string_view key : flag.keys) {
            if (!messages_of(record, key).empty()) return true;
        }
    }
    return false;
}

std::string page_key(std::pair<int, int> route, const std::optional<std::string> &seed) {
    return std::format("route{:02d}", route.first) + (route.second ? std::format("_rep{}", route.second) : "")
           + (seed ? std::format("_s{}", *seed) : "");
}

std::expected<std::string, std::string> page_name(const Record &record, const std::string &town,
                                                  const std::optional<std::string> &seed) {
    auto route = route_index_rep(record);
    if (!route) return std::unexpected(route.error());
    auto score = record_number(record.json, "scores", "score_composed", std::nullopt);
    if (!score) return std::unexpected(score.error());
    std::string name = "ds" + python_format_fixed(*score, 1, 5);
    for (const FlagInfraction &flag : kFlagInfractions) {
        if (std::ranges::any_of(flag.keys, [&](std::string_view key) { return !messages_of(record, key).empty(); })) {
            name += "_" + std::string(flag.flag);
        }
    }
    if (!town.empty()) name += "_" + town;
    return name + "_" + page_key(*route, seed) + ".html";
}

// ---- the run folder (carla_run_layout.py)

std::optional<std::string> seed_of(const std::string &route_run) {
    static const std::regex pattern(R"(_s(\d+)$)");
    std::smatch match;
    if (!std::regex_search(route_run, match, pattern)) return std::nullopt;
    return match[1].str();
}

std::string flat_stem(const std::string &route_run, size_t record_index) {
    if (record_index == 0) return route_run;
    static const std::regex pattern(R"(_s(\d+)$)");
    std::smatch match;
    if (!std::regex_search(route_run, match, pattern)) return std::format("{}_rep{}", route_run, record_index);
    return std::format("{}_rep{}{}", route_run.substr(0, static_cast<size_t>(match.position(0))), record_index,
                       match[0].str());
}

bool is_raw(const fs::path &result_path) { return result_path.filename() == kRawResultName; }

// route_runs: [(route run name, its record file)] sorted by name; a tidied run's flat record replaces a folder
std::vector<std::pair<std::string, fs::path>> route_runs(const fs::path &run_dir) {
    std::map<std::string, fs::path> runs;
    std::vector<fs::path> flat;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(run_dir / kRoutesDir, error)) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with("route_")) continue;
        if (fs::exists(entry.path() / kRawResultName)) runs[name] = entry.path() / kRawResultName;
        if (name.ends_with(kResultSuffix)) flat.push_back(entry.path());
    }
    for (const fs::path &path : flat) {
        const std::string name = path.filename().string();
        runs[name.substr(0, name.size() - kResultSuffix.size())] = path;
    }
    return {runs.begin(), runs.end()};
}

// record_stems: one file stem per record, oldest first: the newest attempt stems of a route folder
// (raw_attempt_stems; nullopt for attempts that crashed before writing a file), or the flat stems of a tidied run
std::vector<std::optional<std::string>> record_stems(const fs::path &result_path, size_t record_count) {
    std::vector<std::optional<std::string>> stems;
    if (!is_raw(result_path)) {
        const std::string name = result_path.filename().string();
        const std::string run = name.substr(0, name.size() - kResultSuffix.size());
        for (size_t k = 0; k < record_count; ++k) stems.emplace_back(flat_stem(run, k));
        return stems;
    }
    std::set<std::string> attempts;
    for (const auto &[kind, suffix] : kRecordFileKinds) {
        std::error_code error;
        for (const fs::directory_entry &entry : fs::directory_iterator(result_path.parent_path() / kind, error)) {
            const std::string name = entry.path().filename().string();
            if (name.ends_with(suffix)) attempts.insert(name.substr(0, name.size() - suffix.size()));
        }
    }
    const std::vector<std::string> sorted(attempts.begin(), attempts.end());
    const size_t kept = std::min(record_count, sorted.size());
    for (size_t k = kept; k < record_count; ++k) stems.emplace_back(std::nullopt);
    for (size_t k = sorted.size() - kept; k < sorted.size(); ++k) stems.emplace_back(sorted[k]);
    return stems;
}

// record_file: the `kind` file of a record, nullopt when it was not written or not kept
std::optional<fs::path> record_file(const fs::path &result_path, std::string_view kind, std::string_view suffix,
                                    const std::optional<std::string> &stem) {
    if (!stem) return std::nullopt;
    const fs::path path = is_raw(result_path) ? result_path.parent_path() / kind / (*stem + std::string(suffix))
                                              : result_path.parent_path() / std::format("{}.{}{}", *stem, kind, suffix);
    if (!fs::is_regular_file(path)) return std::nullopt;
    return path;
}

// ---- the files of a record

// The ego's positions (agent 0, x and y of every frame) of a replay: viz.read_replay_zlib(path,
// chunk_names=("agent_f32",)), which inflates the replay only through that chunk (the third, after the roads).
struct EgoTrack {
    std::vector<float> x, y;
};

std::expected<EgoTrack, std::string> ego_track(const fs::path &source) {
    auto agents = read_replay_chunk_f32(source, "agent_f32");
    if (!agents) return std::unexpected(agents.error());
    if (agents->agents < 1 || agents->fields < 2) {
        return std::unexpected(std::format("{}: agent_f32 chunk of shape [{}, {}, {}]", source.string(), agents->frames,
                                           agents->agents, agents->fields));
    }
    EgoTrack ego;
    ego.x.resize(agents->frames);
    ego.y.resize(agents->frames);
    for (size_t frame = 0; frame < agents->frames; ++frame) {
        ego.x[frame] = agents->at(frame, kEgoAgentIdx, 0);
        ego.y[frame] = agents->at(frame, kEgoAgentIdx, 1);
    }
    return ego;
}

// red_light_steps: the steps (the rows csv.DictReader gives of the telemetry CSV, = replay frames) on which the
// telemetry flagged a run red light
std::expected<std::vector<int>, std::string> red_light_steps(const fs::path &telemetry) {
    auto text = read_file(telemetry.string());
    if (!text) return std::unexpected(text.error());
    const std::vector<std::vector<std::string>> rows = python_csv_rows(*text);
    std::vector<int> steps;
    if (rows.empty()) return steps;
    const std::vector<std::string> &header = rows.front();
    const auto column = std::find(header.rbegin(), header.rend(), kRedLightFlagColumn);  // dict(zip(...)): the last
    int step = 0;
    for (size_t index = 1; index < rows.size(); ++index) {
        const std::vector<std::string> &row = rows[index];
        if (row.empty()) continue;  // DictReader skips empty rows
        if (column == header.rend()) return std::unexpected(std::format("{}: no column {}", telemetry.string(), kRedLightFlagColumn));
        const size_t at = header.size() - 1 - static_cast<size_t>(column - header.rbegin());
        const std::optional<double> flag = at < row.size() ? python_float(row[at]) : std::nullopt;
        if (!flag) return std::unexpected(std::format("{}: row {} has no number in {}", telemetry.string(), index, kRedLightFlagColumn));
        if (*flag > 0.0) steps.push_back(step);
        ++step;
    }
    return steps;
}

// json.loads(str(np.load(world_log)["meta"])), {} without a world log: what the pages use of it
struct WorldLogMeta {
    std::optional<std::array<double, 2>> offset;  // log_meta.get("offset"); nullopt when absent, null or []
    std::optional<double> tick_dt;
    std::string town;
};

std::expected<WorldLogMeta, std::string> world_log_meta(const std::optional<fs::path> &world_log) {
    WorldLogMeta meta;
    if (!world_log) return meta;
    auto text = npz_read_string(*world_log, "meta");
    if (!text) return std::unexpected(text.error());
    auto json = python_json_parse(*text);
    if (!json) return std::unexpected(std::format("{}: meta: {}", world_log->string(), json.error()));
    if (json->kind != JsonKind::object) return std::unexpected(std::format("{}: meta is not an object", world_log->string()));
    if (const JsonValue *offset = member(*json, "offset"); offset != nullptr && offset->kind != JsonKind::null) {
        if (offset->kind != JsonKind::array) return std::unexpected(std::format("{}: meta offset is not [x, y]", world_log->string()));
        if (!offset->array_items.empty()) {
            const std::optional<double> x = python_float_of(offset->array_items[0]);
            const std::optional<double> y =
                offset->array_items.size() > 1 ? python_float_of(offset->array_items[1]) : std::nullopt;
            if (!x || !y) return std::unexpected(std::format("{}: meta offset is not [x, y]", world_log->string()));
            meta.offset = std::array<double, 2>{*x, *y};
        }
    }
    if (const JsonValue *tick_dt = member(*json, "tick_dt"); tick_dt != nullptr && tick_dt->kind != JsonKind::null) {
        const std::optional<double> value = python_float_of(*tick_dt);
        if (!value) return std::unexpected(std::format("{}: meta tick_dt is not a number", world_log->string()));
        meta.tick_dt = *value;
    }
    if (const JsonValue *town = member(*json, "town"); town != nullptr && town->kind == JsonKind::string) {
        meta.town = town->string_value;
    }
    return meta;
}

// ---- one page

// {message: frame} in the order of the reference's dict
using MessageFrames = std::vector<std::pair<std::string, int>>;

void set_frame(MessageFrames &frames, const std::string &message, int frame) {
    for (auto &[text, value] : frames) {
        if (text == message) {
            value = frame;
            return;
        }
    }
    frames.emplace_back(message, frame);
}

std::optional<int> frame_of(const MessageFrames &frames, const std::string &message) {
    for (const auto &[text, value] : frames) {
        if (text == message) return value;
    }
    return std::nullopt;
}

struct Job {
    Record record;
    // one per part of the route, in order (the reference: one): a .replay.zlib and the later parts' files, or the
    // pages rendered before (a tidied run keeps only the pages)
    std::vector<fs::path> sources;
    std::string town;
    WorldLogMeta meta;
    std::optional<std::string> seed;
    std::optional<fs::path> telemetry;
    std::pair<int, int> route;
    std::vector<fs::path> pages;  // one per source
};

// Where the infractions of a route run happened: the route's frame of each message, the frames of all its parts
// together, and each part's first frame followed by frame_count (part p holds [part_starts[p], part_starts[p + 1])).
struct InfractionFrames {
    MessageFrames frames;
    int frame_count = 0;
    std::vector<int> part_starts;
};

// infraction_frames: red lights at the telemetry's flags (when there are as many flags as red-light messages), the
// others at the ego's nearest frame to the message's position (frame_count, after the replay, when never within 5 m)
std::expected<InfractionFrames, std::string> infraction_frames(const Job &job) {
    EgoTrack track;  // the parts' tracks one after the other: a frame's index is the route's tick
    std::vector<int> part_starts;
    for (const fs::path &source : job.sources) {
        auto part = ego_track(source);
        if (!part) return std::unexpected(part.error());
        part_starts.push_back(static_cast<int>(track.x.size()));
        track.x.insert(track.x.end(), part->x.begin(), part->x.end());
        track.y.insert(track.y.end(), part->y.begin(), part->y.end());
    }
    const int frame_count = static_cast<int>(track.x.size());
    part_starts.push_back(frame_count);
    MessageFrames frames;
    const std::vector<std::string> &red_messages = messages_of(job.record, "red_light");
    std::vector<int> flagged;
    if (job.telemetry && !red_messages.empty()) {
        auto steps = red_light_steps(*job.telemetry);
        if (!steps) return std::unexpected(steps.error());
        flagged = std::move(*steps);
    }
    if (flagged.size() == red_messages.size()) {
        for (size_t k = 0; k < flagged.size(); ++k) set_frame(frames, red_messages[k], flagged[k]);
    }
    std::optional<std::array<double, 2>> offset = job.meta.offset;
    if (!offset) {
        if (auto town_offset = carla_town_offset(job.town)) offset = std::array<double, 2>{town_offset->tx, town_offset->ty};
    }
    if (!offset) return InfractionFrames{std::move(frames), frame_count, std::move(part_starts)};
    static const std::regex position(R"(x=([-\d.]+), y=([-\d.]+))");
    for (const auto &[key, label] : kPanelInfractions) {
        if (key == "red_light") continue;
        for (const std::string &message : messages_of(job.record, key)) {
            std::smatch match;
            if (!std::regex_search(message, match, position)) continue;
            const std::optional<double> x = python_float(match[1].str());
            const std::optional<double> y = python_float(match[2].str());
            if (!x || !y) return std::unexpected(std::format("no position in the infraction message '{}'", message));
            if (frame_count == 0) return std::unexpected(std::format("{}: a replay without frames", job.sources.front().string()));
            // NumPy 2: the float32 track minus a Python float stays float32, and so does np.hypot
            const auto bin_x = static_cast<float>(*x + (*offset)[0]);
            const auto bin_y = static_cast<float>(-*y + (*offset)[1]);
            int nearest = 0;  // np.argmin: the first minimum, or the first NaN
            float nearest_m = std::hypot(track.x[0] - bin_x, track.y[0] - bin_y);
            for (int frame = 1; frame < frame_count && !std::isnan(nearest_m); ++frame) {
                const float distance =
                    std::hypot(track.x[static_cast<size_t>(frame)] - bin_x, track.y[static_cast<size_t>(frame)] - bin_y);
                if (distance < nearest_m || std::isnan(distance)) {
                    nearest = frame;
                    nearest_m = distance;
                }
            }
            set_frame(frames, message, nearest_m <= kNearestStepMaxM ? nearest : frame_count);
        }
    }
    return InfractionFrames{std::move(frames), frame_count, std::move(part_starts)};
}

// The link of a panel to a step of another part's page of the same route run ("part <n>, step <k> (<seconds> s)";
// not in the reference). The page opens at its first step: the viewer takes no step from its address.
std::string other_part_step_link(const fs::path &page, size_t part, int step, std::optional<double> seconds) {
    return std::format("<a href=\"{}\" style=\"color:inherit;text-decoration:underline dotted\">part {}, step {}{}</a>",
                       html_escape(page.filename().string()), part + 1, step,
                       seconds ? " (" + python_format_fixed(*seconds, 1) + " s)" : "");
}

// score_panel(record, town, step_links(frames, frame_count, tick_dt), seed) of the page of the route run's part
// `part` (0-based; the reference: the one part). A step is the page's own, counted from the part's first frame, the
// seconds are the route's.
std::expected<std::string, std::string> score_panel(const Job &job, const InfractionFrames &placed, size_t part) {
    const JsonValue &json = job.record.json;
    const MessageFrames &frames = placed.frames;
    const int frame_count = placed.frame_count;
    const size_t part_count = job.sources.size();
    const int part_start = placed.part_starts[part], part_end = placed.part_starts[part + 1];
    std::map<std::string, std::string, std::less<>> steps;
    for (const auto &[message, frame] : frames) {
        std::optional<double> seconds;
        if (job.meta.tick_dt) seconds = static_cast<double>(frame) * *job.meta.tick_dt;
        if (frame >= frame_count) {
            steps[message] = "beyond the replay";
        } else if (frame >= part_start && frame < part_end) {
            steps[message] = replay_step_link(frame - part_start, seconds);
        } else {
            size_t other = 0;
            while (other + 1 < part_count && frame >= placed.part_starts[other + 1]) ++other;
            steps[message] = other_part_step_link(job.pages[other], other, frame - placed.part_starts[other], seconds);
        }
    }
    std::string lines;
    for (const auto &[key, label] : kPanelInfractions) {
        const std::vector<std::string> &messages = messages_of(job.record, key);
        const char *color = messages.empty() ? "#7ed491" : "#ff6b6b";
        const char *mark = messages.empty() ? "&#10003;" : "&#10007;";
        lines += std::format("<div style=\"display:flex;justify-content:space-between;gap:16px\"><span style=\"color:{}\">"
                             "{} {}</span><span style=\"color:{}\">{}</span></div>",
                             color, mark, label, color, messages.size());
        for (const std::string &message : messages) {
            auto step = steps.find(message);
            lines += std::format("<div style=\"color:#ff6b6b;padding-left:14px\">&#8627; {}{}</div>",
                                 html_escape(first_code_points(message, kMessageMaxChars)),
                                 step != steps.end() ? " &middot; " + step->second : "");
        }
    }
    if (const JsonValue *meta = member(json, "meta"); meta != nullptr && meta->kind != JsonKind::null) {
        if (meta->kind != JsonKind::object) return std::unexpected("record meta is not an object");
        if (!meta->object_members.empty()) {  // `if meta:`
            auto route_length = record_number(json, "meta", "route_length", 0.0);
            auto duration_game = record_number(json, "meta", "duration_game", 0.0);
            auto duration_system = record_number(json, "meta", "duration_system", 0.0);
            if (!route_length) return std::unexpected(route_length.error());
            if (!duration_game) return std::unexpected(duration_game.error());
            if (!duration_system) return std::unexpected(duration_system.error());
            lines += std::format("<div style=\"color:#7f8ba0\">route {} m &middot; game {} s &middot; wall {} s</div>",
                                 python_format_fixed(*route_length, 0), python_format_fixed(*duration_game, 0),
                                 python_format_fixed(*duration_system, 0));
        }
    }
    if (part_count > 1) {  // not in the reference: where this page lies in the route run, and its neighbours
        std::string neighbours;
        for (size_t other = 0; other < part_count; ++other) {
            if (other == part) continue;
            neighbours += std::format(" &middot; <a href=\"{}\" style=\"color:inherit\">part {}</a>",
                                      html_escape(job.pages[other].filename().string()), other + 1);
        }
        lines += std::format("<div style=\"color:#7f8ba0\">part {} of {}: ticks {} to {} of the route's {}{}</div>",
                             part + 1, part_count, part_start, part_end - 1, frame_count, neighbours);
    }
    const std::string title = (job.town.empty() ? "" : job.town + " ") + std::format("route {}", job.route.first)
                              + (job.route.second ? std::format(" rep {}", job.route.second) : "")
                              + (job.seed ? std::format(" seed {}", *job.seed) : "")
                              + (part_count > 1 ? std::format(" part {} of {}", part + 1, part_count) : "");
    auto composed = record_number(json, "scores", "score_composed", std::nullopt);
    auto route_completion = record_number(json, "scores", "score_route", std::nullopt);
    auto penalty = record_number(json, "scores", "score_penalty", std::nullopt);
    if (!composed) return std::unexpected(composed.error());
    if (!route_completion) return std::unexpected(route_completion.error());
    if (!penalty) return std::unexpected(penalty.error());
    return std::format(
        "<details open style=\"position:fixed;top:8px;left:50%;transform:translateX(-50%);z-index:1000;"
        "background:rgba(13,20,32,.93);color:#c4cddc;font:12px/1.5 ui-monospace,monospace;padding:6px 12px;"
        "border-radius:8px;box-shadow:0 2px 12px rgba(0,0,0,.4);max-width:640px\">"
        "<summary style=\"cursor:pointer;font-weight:600\">driving score {} &middot; RC {}% &middot; IP {} &middot; {} "
        "&middot; {}</summary>{}</details>",
        python_format_fixed(*composed, 1), python_format_fixed(*route_completion, 0), python_format_fixed(*penalty, 3), html_escape(title),
        html_escape(job.record.status), lines);
}

// viz.replay_agent_marks(ego_marks(...)): the ego counts as infringing for kMarkFrames from each placed infraction on.
// Of the route run's part `part` (0-based): the marks that lie in its frames, in the page's own steps (a mark that
// began in the part before goes on from step 0).
std::string ego_marks_script(const Record &record, const InfractionFrames &placed, size_t part) {
    const int part_start = placed.part_starts[part], part_end = placed.part_starts[part + 1];
    std::string rows;
    for (const auto &[key, name] : kMarkNames) {
        for (const std::string &message : messages_of(record, key)) {
            const int first = frame_of(placed.frames, message).value_or(placed.frame_count);
            if (first >= part_end || first + kMarkFrames <= part_start) continue;  // one part: first >= frame_count
            rows += std::format("{}[{},{},{},\"{}\"]", rows.empty() ? "" : ",", kEgoAgentIdx,
                                std::max(first, part_start) - part_start, first + kMarkFrames - part_start, name);
        }
    }
    return "<script>window.REPLAY_AGENT_MARKS=[" + rows + "];</script>";
}

// gallery_metrics: infraction counts under the names the gallery filters on
std::vector<std::pair<std::string, double>> gallery_metrics(const Record &record) {
    size_t collisions = 0;
    for (std::string_view key : kCollisionKeys) collisions += messages_of(record, key).size();
    return {{"collision_rate", static_cast<double>(collisions)},
            {"red_light_violation_rate", static_cast<double>(messages_of(record, "red_light").size())},
            {"offroad_rate", static_cast<double>(messages_of(record, "outside_route_lanes").size())}};
}

// ---- the run's other files

// An XML attribute value with its references (&amp; &lt; &gt; &quot; &apos; &#n; &#xn;) replaced, as ElementTree
// reads it. nullopt: a reference ElementTree refuses.
std::optional<std::string> xml_unescape(std::string_view text) {
    std::string out;
    for (size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '&') {
            out += text[index];
            continue;
        }
        const size_t end = text.find(';', index);
        if (end == std::string_view::npos) return std::nullopt;
        const std::string_view entity = text.substr(index + 1, end - index - 1);
        index = end;
        if (entity == "amp") out += '&';
        else if (entity == "lt") out += '<';
        else if (entity == "gt") out += '>';
        else if (entity == "quot") out += '"';
        else if (entity == "apos") out += '\'';
        else if (entity.starts_with('#')) {
            const bool hex = entity.size() > 1 && entity[1] == 'x';
            const std::string_view digits = entity.substr(hex ? 2 : 1);
            uint32_t code = 0;
            const auto [rest, status] = std::from_chars(digits.data(), digits.data() + digits.size(), code, hex ? 16 : 10);
            if (digits.empty() || status != std::errc{} || rest != digits.data() + digits.size() || code == 0
                || !is_unicode_scalar(code)) {
                return std::nullopt;
            }
            append_utf8(out, code);
        } else {
            return std::nullopt;
        }
    }
    return out;
}

// route_towns: {int(id): town} of every <route> element of the routes file (a later route of the same id wins)
std::expected<std::map<int, std::string>, std::string> route_towns(const fs::path &routes_xml) {
    auto text = read_file(routes_xml.string());
    if (!text) return std::unexpected(text.error());
    std::string xml;  // without its comments, which ElementTree drops
    for (size_t at = 0; at < text->size();) {
        const size_t comment = text->find("<!--", at);
        xml.append(*text, at, comment == std::string::npos ? std::string::npos : comment - at);
        if (comment == std::string::npos) break;
        const size_t end = text->find("-->", comment + 4);
        if (end == std::string::npos) return std::unexpected(std::format("{}: an unterminated comment", routes_xml.string()));
        at = end + 3;
    }
    static const std::regex route_tag(R"(<route(\s[^>]*)?>)");
    static const std::regex attribute(R"re(([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)'))re");
    std::map<int, std::string> towns;
    for (auto tag = std::sregex_iterator(xml.begin(), xml.end(), route_tag); tag != std::sregex_iterator(); ++tag) {
        const std::string attributes = (*tag)[1].str();
        std::optional<std::string> id, town;
        for (auto it = std::sregex_iterator(attributes.begin(), attributes.end(), attribute); it != std::sregex_iterator(); ++it) {
            const std::string raw = (*it)[2].matched ? (*it)[2].str() : (*it)[3].str();
            std::optional<std::string> value = xml_unescape(raw);
            if (!value) return std::unexpected(std::format("{}: an unreadable attribute value '{}'", routes_xml.string(), raw));
            if ((*it)[1].str() == "id") id = std::move(value);
            if ((*it)[1].str() == "town") town = std::move(value);
        }
        if (!id) return std::unexpected(std::format("{}: a <route> without id", routes_xml.string()));
        const std::optional<long long> number = python_int(*id);
        if (!number || *number < std::numeric_limits<int>::min() || *number > std::numeric_limits<int>::max()) {
            return std::unexpected(std::format("{}: route id '{}' is not a number", routes_xml.string(), *id));
        }
        towns[static_cast<int>(*number)] = town.value_or("");
    }
    return towns;
}

// rendered_pages: page key -> the route run's page in obs_html (of several pages of one key the last by name). The
// page of a route run's part k from 2 on has the key with page_part_suffix(k).
std::map<std::string, fs::path> rendered_pages(const fs::path &obs_dir) {
    static const std::regex key_pattern(R"(route\d+(?:_rep\d+)?(?:_s\d+)?(?:_part\d+)?$)");
    std::vector<fs::path> pages;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(obs_dir, error)) {
        if (entry.path().filename().string().ends_with(".html")) pages.push_back(entry.path());
    }
    std::ranges::sort(pages);
    std::map<std::string, fs::path> by_key;
    for (const fs::path &page : pages) {
        const std::string stem = page.stem().string();
        std::smatch match;
        if (page.filename() != kGalleryIndex && std::regex_search(stem, match, key_pattern)) by_key[match[0].str()] = page;
    }
    return by_key;
}

}  // namespace

bool carla_route_failed(const JsonValue &json) {
    auto record = record_of(json);
    return !record || route_failed(*record);
}

std::expected<std::string, std::string> carla_page_name(const JsonValue &json, const std::string &town,
                                                        const std::optional<std::string> &seed) {
    auto record = record_of(json);
    if (!record) return std::unexpected(record.error());
    return page_name(*record, town, seed);
}

std::expected<std::vector<uint8_t>, std::string> read_replay_source(const fs::path &path) {
    auto data = read_file(path.string());
    if (!data) return std::unexpected(data.error());
    if (!path.string().ends_with(".html")) return std::vector<uint8_t>(data->begin(), data->end());
    auto sextet = [](char character) -> int {
        if (character >= 'A' && character <= 'Z') return character - 'A';
        if (character >= 'a' && character <= 'z') return character - 'a' + 26;
        if (character >= '0' && character <= '9') return character - '0' + 52;
        if (character == '+') return 62;
        if (character == '/') return 63;
        if (character == '=') return 64;
        return -1;
    };
    // PAYLOAD_CHUNK_PATTERN.findall: the chunks of [A-Za-z0-9+/=]* between the tags; then base64.b64decode of each.
    // Every chunk the page writer makes is canonical base64 (a multiple of 4 characters, '=' only at its end), which
    // every Python decodes alike; anything else is refused (Python 3.13 and 3.14 decode it differently).
    std::vector<uint8_t> payload;
    size_t chunk_count = 0;
    const std::string_view page = *data;
    for (size_t open = page.find(kPayloadChunkOpen); open != std::string_view::npos; open = page.find(kPayloadChunkOpen, open + 1)) {
        const size_t start = open + kPayloadChunkOpen.size();
        size_t end = start;
        while (end < page.size() && sextet(page[end]) >= 0) ++end;
        if (page.substr(end, kPayloadChunkClose.size()) != kPayloadChunkClose) continue;
        const std::string_view chunk = page.substr(start, end - start);
        const size_t padding = chunk.ends_with("==") ? 2 : chunk.ends_with('=') ? 1 : 0;
        if (chunk.size() % 4 != 0 || chunk.substr(0, chunk.size() - padding).find('=') != std::string_view::npos) {
            return std::unexpected(std::format("{}: a payload chunk that is not canonical base64", path.string()));
        }
        for (size_t quad = 0; quad < chunk.size(); quad += 4) {
            uint32_t bits = 0;
            for (size_t k = 0; k < 4; ++k) bits = bits << 6 | static_cast<uint32_t>(sextet(chunk[quad + k]) & 63);
            const size_t bytes = quad + 4 == chunk.size() ? 3 - padding : 3;
            for (size_t k = 0; k < bytes; ++k) payload.push_back(static_cast<uint8_t>(bits >> (16 - 8 * k)));
        }
        ++chunk_count;
        open = end;
    }
    if (chunk_count == 0) return std::unexpected(std::format("{}: no replay payload chunks in the page", path.string()));
    return payload;
}

float ReplayChunkF32::at(size_t frame, size_t agent, size_t field) const {
    float value = 0.0f;
    std::memcpy(&value, raw.data() + start + ((frame * agents + agent) * fields + field) * sizeof(float), sizeof value);
    return value;
}

std::expected<ReplayChunkF32, std::string> read_replay_chunk_f32(const fs::path &source, std::string_view name) {
    auto compressed = read_replay_source(source);
    if (!compressed) return std::unexpected(compressed.error());
    return read_replay_chunk_f32(*compressed, name, source.string());
}

std::expected<ReplayChunkF32, std::string> read_replay_chunk_f32(std::span<const uint8_t> compressed, std::string_view name,
                                                               const std::string &where) {
    if (compressed.size() > std::numeric_limits<uInt>::max()) return std::unexpected(std::format("{}: a replay above 4 GB", where));
    z_stream stream{};
    if (inflateInit(&stream) != Z_OK) return std::unexpected("inflateInit failed");
    stream.next_in = const_cast<Bytef *>(compressed.data());  // zlib's input is const in fact (ZLIB_CONST)
    stream.avail_in = static_cast<uInt>(compressed.size());
    ReplayChunkF32 chunk;
    std::vector<uint8_t> &raw = chunk.raw;
    bool stream_end = false;
    auto inflate_to = [&](size_t needed) -> bool {  // _inflate_through
        while (raw.size() < needed && !stream_end) {
            const size_t before = raw.size();  // below needed; zlib takes at most 4 GB of output per call
            const size_t grow = std::min(std::max(needed - before, size_t{1} << 20), size_t{std::numeric_limits<uInt>::max()});
            raw.resize(before + grow);
            stream.next_out = raw.data() + before;
            stream.avail_out = static_cast<uInt>(raw.size() - before);
            const int status = inflate(&stream, Z_NO_FLUSH);
            raw.resize(raw.size() - stream.avail_out);
            stream_end = status == Z_STREAM_END;
            if (status != Z_OK && status != Z_STREAM_END && status != Z_BUF_ERROR) return false;
            if (raw.size() == before && stream.avail_in == 0) break;
        }
        return raw.size() >= needed;
    };
    auto read = [&]() -> std::expected<void, std::string> {
        const std::string truncated = std::format("{}: truncated replay", where);
        if (!inflate_to(4)) return std::unexpected(truncated);
        uint32_t header_length = 0;
        std::memcpy(&header_length, raw.data(), 4);
        const size_t header_end = 4 + size_t{header_length};
        if (!inflate_to(header_end)) return std::unexpected(truncated);
        auto header = python_json_parse(std::string_view(reinterpret_cast<const char *>(raw.data()) + 4, header_length));
        if (!header) return std::unexpected(std::format("{}: replay header: {}", where, header.error()));
        const JsonValue *chunks = member(*header, "chunks");
        const JsonValue *entry = chunks != nullptr ? member(*chunks, name) : nullptr;
        const JsonValue *shape = entry != nullptr ? member(*entry, "shape") : nullptr;
        const JsonValue *dtype = entry != nullptr ? member(*entry, "dtype") : nullptr;
        const JsonValue *offset = entry != nullptr ? member(*entry, "offset") : nullptr;
        const JsonValue *nbytes = entry != nullptr ? member(*entry, "nbytes") : nullptr;
        const bool shape_ok = shape != nullptr && shape->kind == JsonKind::array && shape->array_items.size() == 3
                              && std::ranges::all_of(shape->array_items, [](const JsonValue &extent) {
                                     return extent.kind == JsonKind::integer && extent.integer_value >= 0
                                            && extent.integer_value < (int64_t{1} << 31);
                                 });
        if (!shape_ok || dtype == nullptr || dtype->kind != JsonKind::string || dtype->string_value != "float32"
            || offset == nullptr || offset->kind != JsonKind::integer || offset->integer_value < 0 || nbytes == nullptr
            || nbytes->kind != JsonKind::integer) {
            return std::unexpected(std::format("{}: no float32 {} chunk [frames, agents, fields]", where, name));
        }
        chunk.frames = static_cast<size_t>(shape->array_items[0].integer_value);
        chunk.agents = static_cast<size_t>(shape->array_items[1].integer_value);
        chunk.fields = static_cast<size_t>(shape->array_items[2].integer_value);
        const size_t cells = chunk.frames * chunk.agents;  // below 2^62: every extent is below 2^31
        const bool sized = chunk.fields == 0 || cells <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) / sizeof(float) / chunk.fields;
        if (!sized || nbytes->integer_value != static_cast<int64_t>(cells * chunk.fields * sizeof(float))) {
            return std::unexpected(std::format("{}: {} chunk of shape [{}, {}, {}] and {} bytes", where, name,
                                               chunk.frames, chunk.agents, chunk.fields, nbytes->integer_value));
        }
        const size_t data_start = header_end + (4 - header_end % 4) % 4;
        chunk.start = data_start + static_cast<size_t>(offset->integer_value);
        if (!inflate_to(chunk.start + static_cast<size_t>(nbytes->integer_value))) return std::unexpected(truncated);
        return {};
    }();
    inflateEnd(&stream);
    if (!read) return std::unexpected(read.error());
    return chunk;
}

std::string replay_step_link(int step, std::optional<double> seconds) {
    const std::string label = std::format("step {}", step) + (seconds ? " (" + python_format_fixed(*seconds, 1) + " s)" : "");
    return std::format("<a href=\"#\" style=\"color:inherit;text-decoration:underline dotted\" "
                       "onclick=\"step={};play=false;updateBtn();draw(true);return false\">{}</a>",
                       step, label);
}

std::expected<std::string, std::string> npz_read_string(const fs::path &path, const std::string &name) {
    auto archive = read_file(path.string());
    if (!archive) return std::unexpected(archive.error());
    const std::string &zip = *archive;
    const std::string where = path.string();
    auto u16 = [&](size_t at) {
        return static_cast<uint32_t>(static_cast<unsigned char>(zip[at]) | static_cast<unsigned char>(zip[at + 1]) << 8);
    };
    auto u32 = [&](size_t at) { return u16(at) | u16(at + 2) << 16; };
    // the end of central directory record (22 bytes and a comment of at most 65535), then the central entries
    if (zip.size() < 22) return std::unexpected(std::format("{}: not a ZIP archive", where));
    size_t end_record = std::string::npos;
    for (size_t at = zip.size() - 22;; --at) {
        if (u32(at) == 0x06054b50) {
            end_record = at;
            break;
        }
        if (at == 0 || zip.size() - at >= 22 + 65535) break;
    }
    if (end_record == std::string::npos) return std::unexpected(std::format("{}: not a ZIP archive", where));
    const uint32_t entry_count = u16(end_record + 10);
    size_t entry = u32(end_record + 16);
    const std::string member_name = name + ".npy";
    for (uint32_t k = 0; k < entry_count; ++k) {
        if (entry + 46 > zip.size() || u32(entry) != 0x02014b50) break;
        const uint32_t method = u16(entry + 10), compressed_size = u32(entry + 20), size = u32(entry + 24);
        const uint32_t name_length = u16(entry + 28), extra_length = u16(entry + 30), comment_length = u16(entry + 32);
        const size_t local = u32(entry + 42);
        if (entry + 46 + name_length > zip.size()) break;
        const std::string_view entry_name = std::string_view(zip).substr(entry + 46, name_length);
        entry += 46 + size_t{name_length} + extra_length + comment_length;
        if (entry_name != member_name) continue;
        if (compressed_size == 0xffffffffu || size == 0xffffffffu || local == 0xffffffffu) {
            return std::unexpected(std::format("{}: {} is a ZIP64 member", where, member_name));
        }
        if (local + 30 > zip.size() || u32(local) != 0x04034b50) return std::unexpected(std::format("{}: a bad local header", where));
        const size_t data = local + 30 + u16(local + 26) + u16(local + 28);
        if (data + compressed_size > zip.size()) return std::unexpected(std::format("{}: {} is truncated", where, member_name));
        std::string npy;
        if (method == 0) {
            npy = zip.substr(data, compressed_size);
        } else if (method == 8) {
            npy.resize(size);
            z_stream stream{};
            if (inflateInit2(&stream, -15) != Z_OK) return std::unexpected("inflateInit2 failed");
            stream.next_in = reinterpret_cast<Bytef *>(const_cast<char *>(zip.data() + data));
            stream.avail_in = compressed_size;
            stream.next_out = reinterpret_cast<Bytef *>(npy.data());
            stream.avail_out = size;
            const int status = inflate(&stream, Z_FINISH);
            const bool complete = status == Z_STREAM_END && stream.avail_out == 0;
            inflateEnd(&stream);
            if (!complete) return std::unexpected(std::format("{}: {} does not inflate", where, member_name));
        } else {
            return std::unexpected(std::format("{}: {} has compression method {}", where, member_name, method));
        }
        // the .npy: magic, version, the header length (2 bytes in version 1, 4 after), the header dict, the data
        const auto byte = [&](size_t at) { return static_cast<size_t>(static_cast<unsigned char>(npy[at])); };
        if (npy.size() < 12 || npy.compare(0, 6, "\x93NUMPY") != 0) return std::unexpected(std::format("{}: {} is no .npy", where, member_name));
        const bool version_one = byte(6) == 1;
        const size_t header_start = version_one ? 10 : 12;
        const size_t header_length = version_one ? byte(8) | byte(9) << 8 : byte(8) | byte(9) << 8 | byte(10) << 16 | byte(11) << 24;
        if (npy.size() < header_start + header_length) return std::unexpected(std::format("{}: {} is truncated", where, member_name));
        const std::string header = npy.substr(header_start, header_length);
        static const std::regex descr(R"('descr':\s*'<U(\d+)')");
        static const std::regex scalar_shape(R"('shape':\s*\(\))");
        std::smatch match;
        size_t points = 0;
        if (!std::regex_search(header, match, descr) || !std::regex_search(header, scalar_shape)
            || std::from_chars(header.data() + match.position(1), header.data() + match.position(1) + match.length(1), points).ec
                   != std::errc{}) {
            return std::unexpected(std::format("{}: {} is no 0-d unicode array", where, member_name));
        }
        const size_t start = header_start + header_length;
        if (points > (npy.size() - start) / 4) return std::unexpected(std::format("{}: {} is truncated", where, member_name));
        std::vector<uint32_t> codes(points);
        for (size_t p = 0; p < points; ++p) {
            const size_t at = start + 4 * p;
            codes[p] = static_cast<uint32_t>(byte(at) | byte(at + 1) << 8 | byte(at + 2) << 16 | byte(at + 3) << 24);
        }
        while (!codes.empty() && codes.back() == 0) codes.pop_back();  // numpy pads a shorter string with NULs
        std::string text;
        for (uint32_t code : codes) {
            if (!is_unicode_scalar(code)) return std::unexpected(std::format("{}: {} holds no text", where, member_name));
            append_utf8(text, code);
        }
        return text;
    }
    return std::unexpected(std::format("{}: no member {}", where, member_name));
}

std::expected<CosimPagesSummary, std::string> cosim_render_pages(const CosimPagesOptions &options) {
    const fs::path obs_dir = options.run_dir / kObsHtmlDir;
    std::map<int, std::string> towns;
    if (!options.routes_xml.empty()) {
        auto read = route_towns(options.routes_xml);
        if (!read) return std::unexpected(read.error());
        towns = std::move(*read);
    }
    // collect_jobs
    const std::map<std::string, fs::path> pages_before = rendered_pages(obs_dir);
    std::vector<Job> jobs;
    for (const auto &[route_run, result_path] : route_runs(options.run_dir)) {
        const std::optional<std::string> seed = seed_of(route_run);
        auto text = read_file(result_path.string());
        if (!text) return std::unexpected(text.error());
        auto json = python_json_parse(*text);
        if (!json) return std::unexpected(std::format("{}: {}", result_path.string(), json.error()));
        const JsonValue *checkpoint = member(*json, "_checkpoint");
        const JsonValue *records = checkpoint != nullptr ? member(*checkpoint, "records") : nullptr;
        if (records == nullptr || records->kind != JsonKind::array) {
            return std::unexpected(std::format("{}: no _checkpoint.records list", result_path.string()));
        }
        const std::vector<std::optional<std::string>> stems = record_stems(result_path, records->array_items.size());
        for (size_t k = 0; k < records->array_items.size(); ++k) {
            auto record = record_of(records->array_items[k]);
            if (!record) return std::unexpected(std::format("{}: {}", result_path.string(), record.error()));
            if (!options.all && !route_failed(*record)) continue;
            auto route = route_index_rep(*record);
            if (!route) return std::unexpected(std::format("{}: {}", result_path.string(), route.error()));
            // the replay of each part, or else the page of each part rendered before
            std::vector<fs::path> sources;
            if (auto replay = record_file(result_path, kObsHtmlDir, kReplaySuffix, stems[k])) {
                sources.push_back(*replay);
                while (auto next = record_file(result_path, kObsHtmlDir, replay_part_suffix(sources.size() + 1), stems[k])) {
                    sources.push_back(*next);
                }
            } else if (auto page = pages_before.find(page_key(*route, seed)); page != pages_before.end()) {
                sources.push_back(page->second);
                for (auto next = pages_before.find(page_key(*route, seed) + page_part_suffix(sources.size() + 1));
                     next != pages_before.end();
                     next = pages_before.find(page_key(*route, seed) + page_part_suffix(sources.size() + 1))) {
                    sources.push_back(next->second);
                }
            }
            if (sources.empty()) {
                std::println(options.log, "[{}] no replay for {}, skipped", route_run, record->route_id);
                continue;
            }
            auto meta = world_log_meta(record_file(result_path, "world_log", ".npz", stems[k]));
            if (!meta) return std::unexpected(meta.error());
            Job job;
            job.record = std::move(*record);
            job.sources = std::move(sources);
            job.meta = std::move(*meta);
            auto town = towns.find(route->first);
            job.town = town != towns.end() && !town->second.empty() ? town->second : job.meta.town;
            job.seed = seed;
            job.telemetry = record_file(result_path, "telemetry", ".csv", stems[k]);
            job.route = *route;
            jobs.push_back(std::move(job));
        }
    }
    if (jobs.empty()) {
        return std::unexpected(std::format("no selected route run with a replay or a rendered page under {}",
                                           options.run_dir.string()));
    }
    std::error_code error;
    fs::create_directory(obs_dir, error);
    if (!fs::is_directory(obs_dir)) return std::unexpected(std::format("{}: cannot be created", obs_dir.string()));
    size_t page_count = 0;
    for (Job &job : jobs) {
        auto name = page_name(job.record, job.town, job.seed);
        if (!name) return std::unexpected(name.error());
        const std::string stem = name->substr(0, name->size() - std::string_view(".html").size());
        for (size_t part = 1; part <= job.sources.size(); ++part) {
            job.pages.push_back(obs_dir / (stem + page_part_suffix(part) + ".html"));
        }
        page_count += job.pages.size();
    }

    // render: up to `workers` threads; the error of the first failed job (in job order) is the one reported
    std::vector<std::optional<std::string>> errors(jobs.size());
    std::atomic<size_t> next{0};
    auto render = [&] {
        for (size_t index = next++; index < jobs.size(); index = next++) {
            const Job &job = jobs[index];
            auto rendered = [&]() -> std::expected<void, std::string> {
                auto frames = infraction_frames(job);
                if (!frames) return std::unexpected(frames.error());
                for (size_t part = 0; part < job.sources.size(); ++part) {
                    auto panel = score_panel(job, *frames, part);
                    if (!panel) return std::unexpected(panel.error());
                    auto payload = read_replay_source(job.sources[part]);
                    if (!payload) return std::unexpected(payload.error());
                    const std::string prefix = *panel + ego_marks_script(job.record, *frames, part);
                    if (auto written = eval_write_replay_page(job.pages[part].string(), *payload, prefix); !written) {
                        return std::unexpected(written.error());
                    }
                }
                // the route run was driven again: its old pages (of every part) would stay in the gallery
                const std::string key = page_key(job.route, job.seed);
                for (const auto &[before_key, before_page] : pages_before) {
                    if (before_key != key && !before_key.starts_with(key + "_part")) continue;
                    if (std::ranges::find(job.pages, before_page) != job.pages.end()) continue;
                    std::error_code removed;
                    if (!fs::remove(before_page, removed)) {
                        return std::unexpected(std::format("{}: cannot be removed", before_page.string()));
                    }
                }
                return {};
            }();
            if (!rendered) errors[index] = rendered.error();
        }
    };
    {
        std::vector<std::jthread> workers;
        const size_t count = std::min(static_cast<size_t>(std::max(options.workers, 1)), jobs.size());
        for (size_t w = 0; w < count; ++w) workers.emplace_back(render);
    }
    for (const std::optional<std::string> &failure : errors) {
        if (failure) return std::unexpected(*failure);
    }

    // build_gallery_index over every page in obs_html, with the infraction filters of the pages rendered now
    std::map<std::string, std::vector<std::pair<std::string, double>>> metrics;
    for (const Job &job : jobs) {
        for (const fs::path &page : job.pages) metrics[page.filename().string()] = gallery_metrics(job.record);
    }
    std::vector<EvalGalleryPage> gallery;
    for (const fs::directory_entry &entry : fs::directory_iterator(obs_dir, error)) {
        const std::string name = entry.path().filename().string();
        if (name == kGalleryIndex || !name.ends_with(".html")) continue;
        auto known = metrics.find(name);
        gallery.push_back({name, known != metrics.end() ? known->second : std::vector<std::pair<std::string, double>>{}});
    }
    std::vector<std::pair<std::string, std::string>> links;
    if (fs::is_regular_file(options.run_dir / "report" / "index.html")) {
        links.emplace_back(kReportLinkLabel, kReportLinkHref);
    }
    if (auto written = eval_write_gallery_index(obs_dir.string(), std::move(gallery), links); !written) {
        return std::unexpected(written.error());
    }
    const fs::path index = obs_dir / kGalleryIndex;
    std::println(options.log, "[render_carla_obs_html] {} route pages rendered ({}) -> {}", page_count,
                 options.all ? "all" : "failures",
                 index.string());
    return CosimPagesSummary{static_cast<int>(page_count), index};
}

}  // namespace spc
