#include "cosim/nuplan_server.hpp"

#include "config/reflect.hpp"
#include "cosim/cosim_json.hpp"
#include "cosim/cosim_server.hpp"

#include <poll.h>

#include <cerrno>
#include <cstring>
#include <format>
#include <print>

namespace spc {

namespace {

using namespace cosim_json;

// A scenario has database_interval * iterations seconds of planning calls; this bounds a runaway client.
constexpr int kMaxMessages = 1'000'000;

std::expected<void, std::string> send(int fd, const JsonValue &message) { return lb1_send(fd, json_write(message)); }

JsonValue typed(std::string_view type) {
    JsonValue message = json_object();
    json_object_set(message, "type", json_string(std::string(type)));
    return message;
}

std::string message_type(const JsonValue &message) {
    const JsonValue *type = json_find(message, "type");
    return type != nullptr && type->kind == JsonKind::string ? type->string_value : std::string();
}

// An env_overrides value as the YAML scalar the config reads (Python's value: int, float, bool or str).
std::expected<std::string, std::string> yaml_scalar(const JsonValue &value, std::string_view where) {
    switch (value.kind) {
    case JsonKind::integer: return std::to_string(value.integer_value);
    case JsonKind::number: return cfg::format_scalar(value.number_value);
    case JsonKind::boolean: return std::string(value.boolean_value ? "true" : "false");
    case JsonKind::string: return value.string_value;
    default: return std::unexpected(std::format("{}: a number, bool or string expected", where));
    }
}

template <class Value, class Read>
std::expected<void, std::string> read_into(Value &target, const JsonValue &object, std::string_view key,
                                           std::string_view where, Read read) {
    COSIM_TRY(value, member(object, key, where));
    COSIM_TRY(parsed, read(*value, std::format("{}.{}", where, key)));
    target = static_cast<Value>(parsed);
    return {};
}

// Blocks until a message arrives or kNuplanServerIdleTimeoutS passes.
std::expected<void, std::string> wait_readable(int fd) {
    struct pollfd watched{.fd = fd, .events = POLLIN, .revents = 0};
    for (;;) {
        const int ready = ::poll(&watched, 1, kNuplanServerIdleTimeoutS * 1000);
        if (ready > 0) return {};
        if (ready == 0) return std::unexpected(std::format("no message for {} s: the planner is gone", kNuplanServerIdleTimeoutS));
        if (errno != EINTR) return std::unexpected(std::format("socket poll: {}", std::strerror(errno)));
    }
}

}  // namespace

std::expected<NuplanPlannerSettings, std::string> nuplan_settings_from_json(const JsonValue &json) {
    NuplanPlannerSettings settings;
    const std::string_view where = "settings";
    if (auto read = read_into(settings.city_bin_dir, json, "city_bin_dir", where, string); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.bin_cache_dir, json, "bin_cache_dir", where, string); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.num_agents, json, "num_agents", where, integer); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.sliding_goal_window, json, "sliding_goal_window", where, boolean); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.startup_jerk_cap_seconds, json, "startup_jerk_cap_seconds", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.startup_accel_jerk_cap_mps3, json, "startup_accel_jerk_cap_mps3", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.startup_brake_jerk_cap_mps3, json, "startup_brake_jerk_cap_mps3", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.vru_size_pad_m, json, "vru_size_pad_m", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.bicycle_min_speed_mps, json, "bicycle_min_speed_mps", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.bicycle_center_accel_cap, json, "bicycle_center_accel_cap", where, boolean); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.bicycle_center_accel_cap_margin, json, "bicycle_center_accel_cap_margin", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.obs_html_dir, json, "obs_html_dir", where, string); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.obs_html_max_steps, json, "obs_html_max_steps", where, integer); !read) return std::unexpected(read.error());
    if (auto read = read_into(settings.obs_html_render, json, "obs_html_render", where, boolean); !read) return std::unexpected(read.error());
    COSIM_TRY(overrides, member(json, "env_overrides", where));
    if (overrides->kind != JsonKind::object) return std::unexpected("settings.env_overrides: an object expected");
    for (const JsonMember &entry : overrides->object_members) {
        COSIM_TRY(text, yaml_scalar(entry.value, std::format("settings.env_overrides.{}", entry.key)));
        settings.env_overrides.emplace_back(entry.key, text);
    }
    if (settings.city_bin_dir.empty()) return std::unexpected("settings.city_bin_dir: the city bins' folder is required");
    if (auto checked = nuplan_planner_settings_check(settings); !checked) return std::unexpected(checked.error());
    return settings;
}

std::expected<NuplanScenario, std::string> nuplan_scenario_from_json(const JsonValue &json) {
    NuplanScenario scenario;
    const std::string_view where = "scenario";
    if (auto read = read_into(scenario.map_name, json, "map_name", where, string); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.token, json, "token", where, string); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.database_interval, json, "database_interval", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.iterations, json, "iterations", where, integer); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.length_m, json, "length_m", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.width_m, json, "width_m", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.wheel_base_m, json, "wheel_base_m", where, number); !read) return std::unexpected(read.error());
    if (auto read = read_into(scenario.rear_axle_to_center_m, json, "rear_axle_to_center_m", where, number); !read) return std::unexpected(read.error());
    if (scenario.map_name.empty() || scenario.map_name.find('/') != std::string::npos) {
        return std::unexpected(std::format("scenario.map_name '{}' names no city bin", scenario.map_name));
    }
    return scenario;
}

std::expected<NuplanEgoState, std::string> nuplan_ego_from_json(const JsonValue &json) {
    if (json.kind != JsonKind::array || json.array_items.size() != 8) {
        return std::unexpected("ego: [x, y, heading, speed, acceleration, yaw rate, steering, time_us] expected");
    }
    NuplanEgoState ego;
    double *fields[] = {&ego.x, &ego.y, &ego.heading, &ego.rear_axle_speed_mps, &ego.rear_axle_accel_mps2,
                        &ego.yaw_rate_radps, &ego.tire_steering_rad};
    for (size_t k = 0; k < 7; ++k) {
        COSIM_TRY(value, number(json.array_items[k], "ego"));
        *fields[k] = value;
    }
    if (json.array_items[7].kind != JsonKind::integer) return std::unexpected("ego: time_us must be an integer");
    ego.time_us = json.array_items[7].integer_value;
    return ego;
}

std::expected<NuplanInit, std::string> nuplan_init_from_json(const JsonValue &json) {
    NuplanInit init;
    COSIM_TRY(ego, member(json, "ego", "init"));
    COSIM_TRY(ego_state, nuplan_ego_from_json(*ego));
    init.ego = ego_state;
    COSIM_TRY(connectors, member(json, "light_connectors", "init"));
    if (connectors->kind != JsonKind::array) return std::unexpected("init.light_connectors: an array expected");
    for (const JsonValue &entry : connectors->array_items) {
        if (entry.kind != JsonKind::array || entry.array_items.size() != 4) {
            return std::unexpected("init.light_connectors: [id, x, y, heading] expected");
        }
        COSIM_TRY(id, string(entry.array_items[0], "init.light_connectors"));
        COSIM_TRY(x, number(entry.array_items[1], "init.light_connectors"));
        COSIM_TRY(y, number(entry.array_items[2], "init.light_connectors"));
        COSIM_TRY(heading, number(entry.array_items[3], "init.light_connectors"));
        init.light_connectors.push_back({id, x, y, heading});
    }
    COSIM_TRY(route, member(json, "route_connector_ids", "init"));
    if (route->kind != JsonKind::array) return std::unexpected("init.route_connector_ids: an array expected");
    for (const JsonValue &id : route->array_items) {
        COSIM_TRY(text, string(id, "init.route_connector_ids"));
        init.route_connector_ids.push_back(text);
    }
    COSIM_TRY(goals, member(json, "goals", "init"));
    COSIM_TRY(goal_rows, rows<2>(*goals, "init.goals"));
    init.goals = goal_rows;
    COSIM_TRY(logged, member(json, "logged_ego", "init"));
    COSIM_TRY(logged_rows, rows<5>(*logged, "init.logged_ego"));
    init.logged_ego = logged_rows;
    COSIM_TRY(history, member(json, "history", "init"));
    if (history->kind != JsonKind::array) return std::unexpected("init.history: an array expected");
    for (const JsonValue &observation : history->array_items) {
        if (observation.kind != JsonKind::array) return std::unexpected("init.history: arrays of [token, speed] expected");
        std::vector<NuplanTrackedSpeed> speeds;
        for (const JsonValue &object : observation.array_items) {
            if (object.kind != JsonKind::array || object.array_items.size() != 2) {
                return std::unexpected("init.history: [token, speed] expected");
            }
            COSIM_TRY(token, string(object.array_items[0], "init.history"));
            COSIM_TRY(speed, number(object.array_items[1], "init.history"));
            speeds.push_back({token, speed});
        }
        init.history.push_back(std::move(speeds));
    }
    return init;
}

std::expected<NuplanStepInput, std::string> nuplan_step_from_json(const JsonValue &json) {
    NuplanStepInput step;
    COSIM_TRY(iteration, member(json, "iteration", "step"));
    COSIM_TRY(iteration_value, integer(*iteration, "step.iteration"));
    step.iteration = static_cast<int>(iteration_value);
    COSIM_TRY(ego, member(json, "ego", "step"));
    COSIM_TRY(ego_state, nuplan_ego_from_json(*ego));
    step.ego = ego_state;
    COSIM_TRY(objects, member(json, "objects", "step"));
    if (objects->kind != JsonKind::array) return std::unexpected("step.objects: an array expected");
    step.objects.reserve(objects->array_items.size());
    for (const JsonValue &row : objects->array_items) {
        if (row.kind != JsonKind::array || row.array_items.size() != 11) {
            return std::unexpected("step.objects: [token, type, x, y, heading, vx, vy, speed, length, width, kept] expected");
        }
        NuplanTrackedObject object;
        COSIM_TRY(token, string(row.array_items[0], "step.objects"));
        COSIM_TRY(type_name, string(row.array_items[1], "step.objects"));
        object.token = token;
        object.type_name = type_name;
        double *fields[] = {&object.x, &object.y, &object.heading, &object.vx, &object.vy, &object.speed_mps,
                            &object.length, &object.width};
        for (size_t k = 0; k < 8; ++k) {
            COSIM_TRY(value, number(row.array_items[2 + k], "step.objects"));
            *fields[k] = value;
        }
        COSIM_TRY(kept, boolean(row.array_items[10], "step.objects"));
        object.kept = kept;
        step.objects.push_back(std::move(object));
    }
    COSIM_TRY(lights, member(json, "lights", "step"));
    if (lights->kind != JsonKind::array) return std::unexpected("step.lights: an array expected");
    for (const JsonValue &row : lights->array_items) {
        if (row.kind != JsonKind::array || row.array_items.size() != 2) {
            return std::unexpected("step.lights: [lane connector id, status] expected");
        }
        COSIM_TRY(id, string(row.array_items[0], "step.lights"));
        COSIM_TRY(status, string(row.array_items[1], "step.lights"));
        COSIM_TRY(state, nuplan_light_state_from_name(status));
        step.lights.push_back({id, state});
    }
    return step;
}

std::expected<void, std::string> nuplan_serve(int fd, const std::string &model_path,
                                              std::optional<CosimPolicyFunction> policy) {
    std::unique_ptr<NuplanPlanner> planner;
    // one message: its reply, or the error that ends the scenario
    auto handle = [&](const JsonValue &message) -> std::expected<std::optional<JsonValue>, std::string> {
        const std::string kind = message_type(message);
        if (kind == "setup") {
            if (planner) return std::unexpected("a second setup");
            COSIM_TRY(settings_json, member(message, "settings", "setup"));
            COSIM_TRY(settings, nuplan_settings_from_json(*settings_json));
            COSIM_TRY(scenario_json, member(message, "scenario", "setup"));
            COSIM_TRY(scenario, nuplan_scenario_from_json(*scenario_json));
            COSIM_TRY(created, NuplanPlanner::create(model_path, settings, policy));
            planner = std::move(created);
            COSIM_TRY(setup, planner->setup(scenario));
            JsonValue reply = typed("setup_done");
            json_object_set(reply, "goal_min_ahead_m", json_number(setup.goal_min_ahead_m));
            json_object_set(reply, "registration_needed", json_bool(setup.registration_needed));
            return reply;
        }
        if (!planner) return std::unexpected(std::format("'{}' before the setup", kind));
        if (kind == "registration") {
            COSIM_TRY(stops_json, member(message, "stop_polygon_centroids", "registration"));
            COSIM_TRY(stops, rows<2>(*stops_json, "registration.stop_polygon_centroids"));
            COSIM_TRY(baseline_json, member(message, "baseline_points", "registration"));
            COSIM_TRY(baseline, rows<2>(*baseline_json, "registration.baseline_points"));
            if (auto registered = planner->register_origin(stops, baseline); !registered) {
                return std::unexpected(registered.error());
            }
            return typed("registered");
        }
        if (kind == "init") {
            COSIM_TRY(init, nuplan_init_from_json(message));
            if (auto initialized = planner->init(init); !initialized) return std::unexpected(initialized.error());
            return typed("ready");
        }
        if (kind == "step") {
            COSIM_TRY(step, nuplan_step_from_json(message));
            COSIM_TRY(command, planner->step(step));
            JsonValue action = json_array();
            for (float value : command.action) json_array_append(action, json_number(value));
            JsonValue reply = typed("command");
            json_object_set(reply, "accel", json_number(command.accel_mps2));
            json_object_set(reply, "steering_rate", json_number(command.steering_rate_radps));
            json_object_set(reply, "action", std::move(action));
            return reply;
        }
        if (kind == "finish") {
            planner->finish();
            return std::optional<JsonValue>{};  // "done", then the server ends
        }
        return std::unexpected(std::format("unknown message type '{}'", kind));
    };

    if (auto sent = send(fd, typed("config")); !sent) return std::unexpected(sent.error());
    for (int message_index = 0; message_index < kMaxMessages; ++message_index) {
        if (auto waited = wait_readable(fd); !waited) return std::unexpected(waited.error());
        auto text = lb1_receive(fd);
        if (!text) return std::unexpected(text.error());
        if (!*text) return {};  // the planner closed the connection (an aborted scenario)
        std::expected<std::optional<JsonValue>, std::string> reply;
        if (auto parsed = json_parse(**text); !parsed) {
            reply = std::unexpected(std::format("message: {}", json_format_parse_error(parsed.error())));
        } else {
            reply = handle(*parsed);
        }
        if (!reply) {
            JsonValue error = typed("error");
            json_object_set(error, "message", json_string(reply.error()));
            (void)send(fd, error);  // best effort: the planner may be gone
            return std::unexpected(reply.error());
        }
        if (!*reply) return send(fd, typed("done"));
        if (auto sent = send(fd, **reply); !sent) return std::unexpected(sent.error());
    }
    return std::unexpected(std::format("more than {} messages in one scenario", kMaxMessages));
}

}  // namespace spc
