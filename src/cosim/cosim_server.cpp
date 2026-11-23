#include "cosim/cosim_server.hpp"

#include <cerrno>
#include <map>
#include <cstring>
#include <format>
#include <print>
#include <unistd.h>

namespace spc {

namespace {

constexpr int kMaxMessages = kCosimMaxPolicySteps + 16;  // policy_server.py MAX_MESSAGES: ticks plus the handshake
constexpr double kPartnerMaxAbsDzM = 20.0;  // shadow_ego.py PARTNER_MAX_ABS_DZ_M: farther above or below are props

// ---- reading the agents' JSON

std::expected<const JsonValue *, std::string> member(const JsonValue &object, std::string_view key,
                                                     std::string_view where) {
    if (object.kind != JsonKind::object) return std::unexpected(std::format("{}: not an object", where));
    const JsonValue *value = json_find(object, key);
    if (value == nullptr) return std::unexpected(std::format("{}: no '{}'", where, key));
    return value;
}

std::expected<double, std::string> number(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::number) return value.number_value;
    if (value.kind == JsonKind::integer) return static_cast<double>(value.integer_value);
    if (value.kind == JsonKind::boolean) return value.boolean_value ? 1.0 : 0.0;  // float(True) in the reference
    return std::unexpected(std::format("{}: a number expected, got {}", where, json_kind_name(value.kind)));
}

std::expected<int64_t, std::string> integer(const JsonValue &value, std::string_view where) {
    if (value.kind == JsonKind::integer) return value.integer_value;
    if (value.kind == JsonKind::number) return static_cast<int64_t>(value.number_value);  // int(x) truncates
    if (value.kind == JsonKind::boolean) return value.boolean_value ? 1 : 0;
    return std::unexpected(std::format("{}: an integer expected, got {}", where, json_kind_name(value.kind)));
}

std::expected<double, std::string> number_member(const JsonValue &object, std::string_view key, std::string_view where) {
    auto value = member(object, key, where);
    if (!value) return std::unexpected(value.error());
    return number(**value, std::format("{}.{}", where, key));
}

template <size_t N>
std::expected<std::array<double, N>, std::string> numbers(const JsonValue &value, std::string_view where) {
    if (value.kind != JsonKind::array || value.array_items.size() != N) {
        return std::unexpected(std::format("{}: an array of {} numbers expected", where, N));
    }
    std::array<double, N> out{};
    for (size_t k = 0; k < N; ++k) {
        auto item = number(value.array_items[k], where);
        if (!item) return std::unexpected(item.error());
        out[k] = *item;
    }
    return out;
}

template <size_t N>
std::expected<std::vector<std::array<double, N>>, std::string> rows(const JsonValue &value, std::string_view where) {
    if (value.kind != JsonKind::array) return std::unexpected(std::format("{}: an array expected", where));
    std::vector<std::array<double, N>> out;
    out.reserve(value.array_items.size());
    for (const JsonValue &item : value.array_items) {
        auto row = numbers<N>(item, where);
        if (!row) return std::unexpected(row.error());
        out.push_back(*row);
    }
    return out;
}

template <size_t N>
std::expected<std::vector<std::optional<std::array<double, N>>>, std::string> optional_rows(const JsonValue &value,
                                                                                         std::string_view where) {
    if (value.kind != JsonKind::array) return std::unexpected(std::format("{}: an array expected", where));
    std::vector<std::optional<std::array<double, N>>> out;
    for (const JsonValue &item : value.array_items) {
        if (item.kind == JsonKind::null) {
            out.emplace_back(std::nullopt);
            continue;
        }
        auto row = numbers<N>(item, where);
        if (!row) return std::unexpected(row.error());
        out.emplace_back(*row);
    }
    return out;
}

#define COSIM_TRY(target, expression)                                                                                 \
    auto target##_result = (expression);                                                                               \
    if (!target##_result) return std::unexpected(target##_result.error());                                              \
    auto &target = *target##_result

std::expected<CarlaLightGeometry, std::string> light_from_json(const JsonValue &light) {
    CarlaLightGeometry geometry;
    COSIM_TRY(id, member(light, "id", "light"));
    COSIM_TRY(id_value, integer(*id, "light.id"));
    geometry.id = id_value;
    COSIM_TRY(x, number_member(light, "x", "light"));
    COSIM_TRY(y, number_member(light, "y", "light"));
    COSIM_TRY(trigger_x, number_member(light, "trigger_x", "light"));
    COSIM_TRY(trigger_y, number_member(light, "trigger_y", "light"));
    geometry.x = x;
    geometry.y = y;
    geometry.trigger_x = trigger_x;
    geometry.trigger_y = trigger_y;
    COSIM_TRY(stops, member(light, "stop_waypoints", "light"));
    if (stops->kind != JsonKind::array) return std::unexpected("light.stop_waypoints: an array expected");
    for (const JsonValue &stop : stops->array_items) {
        CarlaStopWaypoint waypoint;
        COSIM_TRY(sx, number_member(stop, "x", "stop_waypoint"));
        COSIM_TRY(sy, number_member(stop, "y", "stop_waypoint"));
        COSIM_TRY(yaw, number_member(stop, "yaw_deg", "stop_waypoint"));
        COSIM_TRY(lane_width, number_member(stop, "lane_width", "stop_waypoint"));
        waypoint.x = sx;
        waypoint.y = sy;
        waypoint.yaw_deg = yaw;
        waypoint.lane_width = lane_width;
        COSIM_TRY(backward_json, member(stop, "backward", "stop_waypoint"));
        COSIM_TRY(backward, optional_rows<2>(*backward_json, "stop_waypoint.backward"));
        COSIM_TRY(forward_json, member(stop, "forward", "stop_waypoint"));
        COSIM_TRY(forward, optional_rows<3>(*forward_json, "stop_waypoint.forward"));
        waypoint.backward = std::move(backward);
        waypoint.forward = std::move(forward);
        geometry.stop_waypoints.push_back(std::move(waypoint));
    }
    return geometry;
}

std::expected<CarlaStopSignGeometry, std::string> stop_sign_from_json(const JsonValue &sign) {
    CarlaStopSignGeometry geometry;
    COSIM_TRY(id, member(sign, "id", "stop_sign"));
    COSIM_TRY(id_value, integer(*id, "stop_sign.id"));
    geometry.id = id_value;
    COSIM_TRY(center_json, member(sign, "center", "stop_sign"));
    COSIM_TRY(center, numbers<3>(*center_json, "stop_sign.center"));
    COSIM_TRY(extent_json, member(sign, "extent", "stop_sign"));
    COSIM_TRY(extent, numbers<3>(*extent_json, "stop_sign.extent"));
    COSIM_TRY(yaw, number_member(sign, "yaw_deg", "stop_sign"));
    COSIM_TRY(lane_json, member(sign, "lane", "stop_sign"));
    COSIM_TRY(lane, numbers<4>(*lane_json, "stop_sign.lane"));
    geometry.center = center;
    geometry.extent = extent;
    geometry.yaw_deg = yaw;
    geometry.lane = lane;
    return geometry;
}

std::string message_type(const JsonValue &message) {
    const JsonValue *type = json_find(message, "type");
    return type != nullptr && type->kind == JsonKind::string ? type->string_value : std::string();
}

std::expected<void, std::string> send(int fd, const JsonValue &message) { return lb1_send(fd, json_write(message)); }

}  // namespace

std::expected<std::optional<std::string>, std::string> lb1_receive(int fd) {
    auto read_exact = [fd](char *out, size_t count, bool at_message_start) -> std::expected<bool, std::string> {
        size_t done = 0;
        while (done < count) {
            const ssize_t got = ::read(fd, out + done, count - done);
            if (got < 0) {
                if (errno == EINTR) continue;
                return std::unexpected(std::format("socket read: {}", std::strerror(errno)));
            }
            if (got == 0) {
                if (at_message_start && done == 0) return false;
                return std::unexpected("peer closed the connection inside a message");
            }
            done += static_cast<size_t>(got);
        }
        return true;
    };
    unsigned char header[4];
    auto started = read_exact(reinterpret_cast<char *>(header), 4, true);
    if (!started) return std::unexpected(started.error());
    if (!*started) return std::optional<std::string>{};
    const size_t length = (static_cast<size_t>(header[0]) << 24) | (static_cast<size_t>(header[1]) << 16)
                          | (static_cast<size_t>(header[2]) << 8) | static_cast<size_t>(header[3]);
    if (length > kLb1MaxMessageBytes) {
        return std::unexpected(std::format("incoming message of {} bytes exceeds MAX_MESSAGE_BYTES", length));
    }
    std::string text(length, '\0');
    auto body = read_exact(text.data(), length, false);
    if (!body) return std::unexpected(body.error());
    return std::optional<std::string>{std::move(text)};
}

std::expected<void, std::string> lb1_send(int fd, std::string_view json_text) {
    if (json_text.size() > kLb1MaxMessageBytes) {
        return std::unexpected(std::format("message of {} bytes exceeds MAX_MESSAGE_BYTES", json_text.size()));
    }
    std::string frame(4, '\0');
    const auto length = static_cast<uint32_t>(json_text.size());
    frame[0] = static_cast<char>((length >> 24) & 0xff);
    frame[1] = static_cast<char>((length >> 16) & 0xff);
    frame[2] = static_cast<char>((length >> 8) & 0xff);
    frame[3] = static_cast<char>(length & 0xff);
    frame.append(json_text);
    size_t done = 0;
    while (done < frame.size()) {
        const ssize_t sent = ::write(fd, frame.data() + done, frame.size() - done);
        if (sent < 0) {
            if (errno == EINTR) continue;
            return std::unexpected(std::format("socket write: {}", std::strerror(errno)));
        }
        done += static_cast<size_t>(sent);
    }
    return {};
}

std::expected<CosimRoute, std::string> cosim_route_from_json(const JsonValue &json) {
    CosimRoute route;
    COSIM_TRY(town, member(json, "town", "route"));
    if (town->kind != JsonKind::string) return std::unexpected("route.town: a string expected");
    route.town = town->string_value;
    COSIM_TRY(tick_dt, number_member(json, "tick_dt", "route"));
    route.tick_dt = tick_dt;
    COSIM_TRY(ego, member(json, "ego", "route"));
    COSIM_TRY(extent_json, member(*ego, "extent", "route.ego"));
    COSIM_TRY(extent, numbers<3>(*extent_json, "route.ego.extent"));
    route.ego.extent = extent;
    COSIM_TRY(box_z, number_member(*ego, "box_z", "route.ego"));
    route.ego.box_z = box_z;
    COSIM_TRY(blueprint, member(*ego, "blueprint", "route.ego"));
    route.ego.blueprint = blueprint->kind == JsonKind::string ? blueprint->string_value : std::string();
    COSIM_TRY(state_json, member(*ego, "state", "route.ego"));
    COSIM_TRY(state, numbers<10>(*state_json, "route.ego.state"));
    route.ego.state = state;
    COSIM_TRY(sparse_json, member(json, "sparse_plan", "route"));
    COSIM_TRY(sparse, rows<3>(*sparse_json, "route.sparse_plan"));
    route.sparse_plan = std::move(sparse);
    COSIM_TRY(dense_json, member(json, "dense_plan", "route"));
    COSIM_TRY(dense, rows<3>(*dense_json, "route.dense_plan"));
    route.dense_plan = std::move(dense);
    COSIM_TRY(waypoints_json, member(json, "driving_waypoints", "route"));
    COSIM_TRY(waypoints, rows<5>(*waypoints_json, "route.driving_waypoints"));
    for (const auto &w : waypoints) route.driving_waypoints.push_back({w[0], w[1], w[2], w[3], w[4]});
    COSIM_TRY(lights, member(json, "lights", "route"));
    if (lights->kind != JsonKind::array) return std::unexpected("route.lights: an array expected");
    for (const JsonValue &light : lights->array_items) {
        COSIM_TRY(geometry, light_from_json(light));
        route.lights.push_back(std::move(geometry));
    }
    COSIM_TRY(signs, member(json, "stop_signs", "route"));
    if (signs->kind != JsonKind::array) return std::unexpected("route.stop_signs: an array expected");
    for (const JsonValue &sign : signs->array_items) {
        COSIM_TRY(geometry, stop_sign_from_json(sign));
        route.stop_signs.push_back(geometry);
    }
    const JsonValue *ground_truth = json_find(json, "ground_truth");
    route.ground_truth = ground_truth != nullptr && ground_truth->kind == JsonKind::boolean && ground_truth->boolean_value;
    return route;
}

std::expected<CosimSnapshot, std::string> cosim_snapshot_from_json(const JsonValue &json) {
    CosimSnapshot snapshot;
    COSIM_TRY(ego_json, member(json, "ego", "snapshot"));
    COSIM_TRY(ego, numbers<10>(*ego_json, "snapshot.ego"));
    snapshot.ego = ego;
    COSIM_TRY(gear_json, member(json, "ego_gear", "snapshot"));
    COSIM_TRY(gear, integer(*gear_json, "snapshot.ego_gear"));
    snapshot.ego_gear = static_cast<int>(gear);
    COSIM_TRY(partners_json, member(json, "partners", "snapshot"));
    COSIM_TRY(partners, rows<17>(*partners_json, "snapshot.partners"));
    snapshot.partners = std::move(partners);
    COSIM_TRY(states, member(json, "light_states", "snapshot"));
    if (states->kind != JsonKind::array) return std::unexpected("snapshot.light_states: an array expected");
    for (const JsonValue &entry : states->array_items) {
        if (entry.kind != JsonKind::array || entry.array_items.size() != 2
            || entry.array_items[1].kind != JsonKind::string) {
            return std::unexpected("snapshot.light_states: [id, state name] pairs expected");
        }
        COSIM_TRY(id, integer(entry.array_items[0], "snapshot.light_states id"));
        snapshot.light_states.push_back({id, entry.array_items[1].string_value});
    }
    COSIM_TRY(timers_json, member(json, "light_timers", "snapshot"));
    COSIM_TRY(timers, rows<3>(*timers_json, "snapshot.light_timers"));
    snapshot.light_timers = std::move(timers);
    COSIM_TRY(ego_light_json, member(json, "ego_light_id", "snapshot"));
    COSIM_TRY(ego_light, integer(*ego_light_json, "snapshot.ego_light_id"));
    snapshot.ego_light_id = ego_light;
    return snapshot;
}

std::expected<LeaderboardOneObservation, std::string> lb1_observation_from_json(const JsonValue &json) {
    LeaderboardOneObservation observation;
    const JsonValue *collisions = json_find(json, "collision");
    if (collisions != nullptr && collisions->kind == JsonKind::array) {
        for (const JsonValue &item : collisions->array_items) {
            observation.collisions.push_back(item.kind == JsonKind::string ? item.string_value : std::string("?"));
        }
    }
    COSIM_TRY(lane_json, member(json, "lane", "ground_truth"));
    COSIM_TRY(lane, numbers<6>(*lane_json, "ground_truth.lane"));
    observation.lane = lane;
    return observation;
}

std::expected<InfractionFlags, std::string> infraction_flags_from_json(const JsonValue &json) {
    InfractionFlags flags;
    COSIM_TRY(collision, number_member(json, "collision", "carla_flags"));
    COSIM_TRY(offroad, number_member(json, "offroad", "carla_flags"));
    COSIM_TRY(red_light, number_member(json, "red_light", "carla_flags"));
    COSIM_TRY(stop_sign, number_member(json, "stop_sign", "carla_flags"));
    flags.collision = collision;
    flags.offroad = offroad;
    flags.red_light = red_light;
    flags.stop_sign = stop_sign;
    return flags;
}

std::expected<void, std::string> cosim_serve(int fd, ShadowEgo &shadow) {
    JsonValue config = json_object();
    json_object_set(config, "type", json_string("config"));
    json_object_set(config, "partner_slots", json_integer(shadow.partner_slots()));
    json_object_set(config, "partner_max_abs_dz_m", json_number(kPartnerMaxAbsDzM));
    JsonValue probes = json_array();
    for (double step : kCarlaLightProbeStepsM) json_array_append(probes, json_number(step));
    json_object_set(config, "light_probe_steps_m", std::move(probes));
    if (auto sent = send(fd, config); !sent) return std::unexpected(sent.error());

    std::optional<LeaderboardOneGroundTruth> ground_truth;
    for (int message_index = 0; message_index < kMaxMessages; ++message_index) {
        auto text = lb1_receive(fd);
        if (!text) return std::unexpected(text.error());
        if (!*text) {
            std::println("[policy_server] client closed the connection");
            std::fflush(stdout);
            return {};
        }
        auto parsed = json_parse(**text);
        if (!parsed) return std::unexpected(std::format("message: {}", json_format_parse_error(parsed.error())));
        const JsonValue &message = *parsed;
        const std::string kind = message_type(message);
        if (kind == "init") {
            COSIM_TRY(route_json, member(message, "route", "init"));
            COSIM_TRY(route, cosim_route_from_json(*route_json));
            if (auto initialized = shadow.init_route(route); !initialized) return std::unexpected(initialized.error());
            if (route.ground_truth) ground_truth.emplace(route.lights, route.stop_signs, route.ego.extent[0]);
            JsonValue ready = json_object();
            json_object_set(ready, "type", json_string("ready"));
            if (auto sent = send(fd, ready); !sent) return std::unexpected(sent.error());
        } else if (kind == "tick") {
            COSIM_TRY(snapshot_json, member(message, "snapshot", "tick"));
            COSIM_TRY(snapshot, cosim_snapshot_from_json(*snapshot_json));
            COSIM_TRY(result, shadow.step(snapshot));
            std::optional<InfractionFlags> carla_flags;
            const JsonValue *observation = json_find(message, "ground_truth");
            const JsonValue *flags = json_find(message, "carla_flags");
            if (flags != nullptr && flags->kind != JsonKind::null) {
                COSIM_TRY(given, infraction_flags_from_json(*flags));
                carla_flags = given;
            } else if (ground_truth && observation != nullptr && observation->kind != JsonKind::null) {
                COSIM_TRY(parsed_observation, lb1_observation_from_json(*observation));
                std::map<int64_t, std::string> light_states;
                for (const auto &[id, name] : snapshot.light_states) light_states[id] = name;
                carla_flags = ground_truth->update(snapshot.ego, light_states, parsed_observation);
            }
            shadow.telemetry(result, carla_flags);
            JsonValue control = json_array();
            for (double value : result.control) json_array_append(control, json_number(value));
            JsonValue reply = json_object();
            json_object_set(reply, "type", json_string("control"));
            json_object_set(reply, "control", std::move(control));
            if (auto sent = send(fd, reply); !sent) return std::unexpected(sent.error());
        } else if (kind == "finish") {
            if (auto finished = shadow.finish(); !finished) return std::unexpected(finished.error());
            JsonValue done = json_object();
            json_object_set(done, "type", json_string("done"));
            return send(fd, done);
        } else {
            return std::unexpected(std::format("unknown message type '{}'", kind));
        }
    }
    return std::unexpected(std::format("more than MAX_MESSAGES={} messages on one route", kMaxMessages));
}

}  // namespace spc
