// A recorded AlpaSim rollout as the tests and the trace probe read it: <scene>.trace.jsonl.gz (tools/alpasim_asl_trace.py
// documents the lines), every message AlpaSim's runtime sent the driver, in its order, and what the logged driver
// answered. No test harness here (the probe is a program of its own): a file that cannot be read is an exception.
#pragma once
#include "cosim/alpasim_driver.hpp"
#include "cosim/alpasim_service.hpp"
#include "io/json.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alpasim_trace {

inline void require(bool condition, const std::string &path, const std::string &what) {
    if (!condition) throw std::runtime_error(path + ": " + what);
}

// The non-empty lines of a gzip file.
inline std::vector<std::string> gzip_lines(const std::string &path) {
    gzFile file = gzopen(path.c_str(), "rb");
    require(file != nullptr, path, "cannot be opened");
    std::string text;
    char buffer[1 << 16];
    for (int got; (got = gzread(file, buffer, sizeof buffer)) > 0;) text.append(buffer, static_cast<size_t>(got));
    gzclose(file);
    std::vector<std::string> lines;
    std::stringstream stream(text);
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

inline double number(const spc::JsonValue &value) {
    return value.kind == spc::JsonKind::integer ? static_cast<double>(value.integer_value) : value.number_value;
}

// One message of a recorded rollout.
struct Message {
    std::string kind;                                  // session | image | ego | route | gt | drive | return
    int64_t images = 0;                                // image: how many in a row
    std::vector<spc::AlpasimPose> poses;               // ego
    std::vector<spc::AlpasimDynamicState> states;      // ego
    spc::AlpasimRouteMessage route;                    // route (a null coordinate is the route's NaN padding)
    int64_t time_now_us = 0;                           // drive
    std::vector<spc::AlpasimActorObservation> actors;  // drive, converted as alpasim_grpc.cpp converts them
    std::vector<std::array<double, 4>> actor_quaternions_wxyz;  // drive: each actor's rotation as the wire has it
    double steering = 0.0, accel = 0.0;                // return: the logged run's command (its network ran on a GPU)
};

inline std::vector<Message> read(const std::string &path) {
    std::vector<Message> trace;
    for (const std::string &line : gzip_lines(path)) {
        auto parsed = spc::json_parse(line);
        require(parsed.has_value(), path, "a line is not JSON");
        auto member = [&parsed, &path](const char *name) {
            const spc::JsonValue *value = spc::json_find(*parsed, name);
            require(value != nullptr, path, std::string("a line without \"") + name + "\"");
            return value;
        };
        Message message;
        message.kind = member("k")->string_value;
        if (message.kind == "image") {
            message.images = member("n")->integer_value;
        } else if (message.kind == "ego") {
            for (const spc::JsonValue &pose : member("poses")->array_items) {
                const auto &p = pose.array_items;
                require(p.size() == 8, path, "a pose is not [t_us, x, y, z, qw, qx, qy, qz]");
                message.poses.push_back({.timestamp_us = p[0].integer_value,
                                         .position = {number(p[1]), number(p[2]), number(p[3])},
                                         .quaternion_wxyz = {number(p[4]), number(p[5]), number(p[6]), number(p[7])}});
            }
            for (const spc::JsonValue &state : member("states")->array_items) {
                const auto &v = state.array_items;
                require(v.size() == 6, path, "a dynamic state is not [vx, vy, vz, wx, wy, wz]");
                message.states.push_back({.linear_velocity = {number(v[0]), number(v[1]), number(v[2])},
                                          .angular_velocity = {number(v[3]), number(v[4]), number(v[5])}});
            }
        } else if (message.kind == "route") {
            message.route.timestamp_us = member("t")->integer_value;
            auto coordinate = [](const spc::JsonValue &value) {
                return value.kind == spc::JsonKind::null ? std::numeric_limits<double>::quiet_NaN() : number(value);
            };
            for (const spc::JsonValue &waypoint : member("wp")->array_items) {
                require(waypoint.array_items.size() == 3, path, "a waypoint is not [x, y, z]");
                message.route.waypoints_xy.push_back({coordinate(waypoint.array_items[0]), coordinate(waypoint.array_items[1])});
            }
        } else if (message.kind == "drive") {
            message.time_now_us = member("now")->integer_value;
            for (const spc::JsonValue &actor : member("actors")->array_items) {
                const auto &a = actor.array_items;
                require(a.size() == 12, path, "an actor is not [id, x, y, z, qw, qx, qy, qz, sx, sy, sz, label]");
                message.actors.push_back({.actor_id = a[0].string_value,
                                          .x = number(a[1]),
                                          .y = number(a[2]),
                                          .z = number(a[3]),
                                          .yaw = spc::alpasim_quaternion_yaw(number(a[4]), number(a[5]), number(a[6]), number(a[7])),
                                          .length = number(a[8]),
                                          .width = number(a[9]),
                                          .height = number(a[10]),
                                          .label = a[11].string_value});
                message.actor_quaternions_wxyz.push_back({number(a[4]), number(a[5]), number(a[6]), number(a[7])});
            }
        } else if (message.kind == "return") {
            message.steering = number(*member("steer"));
            message.accel = number(*member("accel"));
        } else {
            require(message.kind == "session" || message.kind == "gt", path, "unknown message kind " + message.kind);
        }
        trace.push_back(std::move(message));
    }
    return trace;
}

// The drive requests of a trace as the driver must be given them (driver_server.py consume_tick and
// proto_conversion.py policy_input_from_tick_buffer; alpasim_service.cpp does the same from the service's calls):
// the poses since the drive before in time order (stable), the last dynamic state to arrive, the latest route.
inline std::vector<spc::AlpasimTick> ticks(const std::vector<Message> &trace) {
    std::vector<spc::AlpasimTick> ticks;
    std::vector<spc::AlpasimPose> poses;
    std::vector<spc::AlpasimDynamicState> states;
    const spc::AlpasimRouteMessage *route = nullptr;
    for (const Message &message : trace) {
        if (message.kind == "ego") {
            poses.insert(poses.end(), message.poses.begin(), message.poses.end());
            states.insert(states.end(), message.states.begin(), message.states.end());
        } else if (message.kind == "route") {
            route = &message.route;
        } else if (message.kind == "drive") {
            require(!poses.empty() && !states.empty() && route != nullptr, "the trace",
                    "a drive without ego motion or a route before it");
            std::stable_sort(poses.begin(), poses.end(), [](const spc::AlpasimPose &a, const spc::AlpasimPose &b) {
                return a.timestamp_us < b.timestamp_us;
            });
            spc::AlpasimTick tick;
            tick.time_now_us = message.time_now_us;
            tick.ego.position = poses.back().position;
            tick.ego.quaternion_wxyz = poses.back().quaternion_wxyz;
            tick.ego.velocity_xy_rig = {states.back().linear_velocity[0], states.back().linear_velocity[1]};
            tick.ego.yaw_rate = states.back().angular_velocity[2];
            tick.actors = message.actors;
            tick.poses = poses;
            tick.route_timestamp_us = route->timestamp_us;
            tick.route_xy = route->waypoints_xy;
            ticks.push_back(std::move(tick));
            poses.clear();
            states.clear();
        }
    }
    return ticks;
}

}  // namespace alpasim_trace
