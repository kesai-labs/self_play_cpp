#include "cosim/alpasim_driver.hpp"

#include "cosim/cosim_json.hpp"
#include "cosim/cosim_numeric.hpp"
#include "env/env_config.hpp"
#include "io/file_util.hpp"
#include "io/json.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <set>
#include <utility>

namespace spc {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kClipPrefix = "clipgt-";
constexpr std::string_view kEgoStoppedKey = "EGO";  // ShadowScene._stopped's key of the ego

// The CRC32 chain of arrays' bytes (crc_of in the golden exporters).
template <class T>
uLong crc_chain(uLong crc, std::span<const T> values) {
    return crc32(crc, reinterpret_cast<const Bytef *>(values.data()), static_cast<uInt>(values.size_bytes()));
}
template <class T>
uLong crc_chain(uLong crc, const std::vector<T> &values) { return crc_chain(crc, std::span<const T>(values)); }
std::string crc_text(uLong crc) { return std::format("{:08x}", crc); }

std::expected<std::array<double, 3>, std::string> three_numbers(const JsonValue &object, std::string_view key,
                                                                std::string_view where) {
    auto value = cosim_json::member(object, key, where);
    if (!value) return std::unexpected(value.error());
    return cosim_json::numbers<3>(**value, std::format("{}.{}", where, key));
}

std::expected<AlpasimSceneRow, std::string> scene_row(const JsonValue &row, const std::string &where) {
    AlpasimSceneRow scene;
    auto bin = cosim_json::member(row, "bin_path", where);
    if (!bin) return std::unexpected(bin.error());
    auto bin_path = cosim_json::string(**bin, where + ".bin_path");
    if (!bin_path) return std::unexpected(bin_path.error());
    scene.bin_path = *bin_path;
    // manifest.get("alpasim_scene_id", bin_path.stem)
    if (const JsonValue *id = json_find(row, "alpasim_scene_id"); id != nullptr && id->kind != JsonKind::null) {
        auto text = cosim_json::string(*id, where + ".alpasim_scene_id");
        if (!text) return std::unexpected(text.error());
        scene.scene_id = *text;
    } else {
        scene.scene_id = fs::path(scene.bin_path).stem().string();
    }
    if (const JsonValue *t0 = json_find(row, "rig_t0_us"); t0 != nullptr && t0->kind != JsonKind::null) {
        auto value = cosim_json::integer(*t0, where + ".rig_t0_us");
        if (!value) return std::unexpected(value.error());
        scene.rig_t0_us = *value;
    }
    if (const JsonValue *dt = json_find(row, "dt"); dt != nullptr && dt->kind != JsonKind::null) {
        auto value = cosim_json::number(*dt, where + ".dt");
        if (!value) return std::unexpected(value.error());
        scene.dt = *value;
    }
    auto centroid = three_numbers(row, "centroid", where);
    if (!centroid) return std::unexpected(centroid.error());
    scene.centroid = *centroid;
    auto ego = cosim_json::member(row, "ego", where);
    if (!ego) return std::unexpected(ego.error());
    auto dims = three_numbers(**ego, "dims", where + ".ego");
    if (!dims) return std::unexpected(dims.error());
    scene.ego_dims = *dims;
    auto rig_to_aabb = three_numbers(**ego, "rig_to_aabb", where + ".ego");
    if (!rig_to_aabb) return std::unexpected(rig_to_aabb.error());
    scene.rig_to_aabb = *rig_to_aabb;
    return scene;
}

}  // namespace

std::expected<std::map<std::string, AlpasimSceneRow>, std::string> alpasim_manifest_read(const std::string &bins_dir) {
    const std::string path = (fs::path(bins_dir) / "scene_manifest.jsonl").string();
    auto read = read_file(path);
    if (!read) return std::unexpected(read.error());
    const std::string &text = *read;
    std::map<std::string, AlpasimSceneRow> rows;
    size_t start = 0;
    for (int line_number = 1; start < text.size(); ++line_number) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) end = text.size();
        const std::string_view line(text.data() + start, end - start);
        start = end + 1;
        if (line_number == 1) continue;  // the header
        const std::string where = std::format("{} line {}", path, line_number);
        auto parsed = json_parse(line);
        if (!parsed) return std::unexpected(std::format("{}: {}", where, json_format_parse_error(parsed.error())));
        auto row = scene_row(*parsed, where);
        if (!row) return std::unexpected(row.error());
        rows[row->bin_path] = std::move(*row);
    }
    return rows;
}

std::expected<std::string, std::string> alpasim_scene_bin(const std::string &bins_dir, std::string_view scene_id) {
    std::string_view uuid = scene_id;
    if (uuid.starts_with(kClipPrefix)) uuid.remove_prefix(kClipPrefix.size());
    const std::string prefix = std::format("nurec__{}__", uuid);
    std::vector<std::string> matches;
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(bins_dir, error)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with(prefix) && name.ends_with(".bin")) matches.push_back(entry.path().string());
    }
    if (error) return std::unexpected(std::format("{}: {}", bins_dir, error.message()));
    if (matches.size() != 1) {
        return std::unexpected(std::format("1 scenes have no unique converted bin in {}: ['{}'] ({} matches)", bins_dir,
                                           scene_id, matches.size()));
    }
    return matches[0];
}

std::expected<AlpasimGoalMode, std::string> alpasim_goal_mode_parse(std::string_view text) {
    AlpasimGoalMode mode;
    std::string_view name = text;
    constexpr std::string_view kTimePrefix = "gt_time:";
    if (name.starts_with(kTimePrefix)) {
        const std::string spacing(name.substr(kTimePrefix.size()));
        char *end = nullptr;
        const double value = std::strtod(spacing.c_str(), &end);
        if (spacing.empty() || end != spacing.c_str() + spacing.size()) {
            return std::unexpected(std::format("could not convert string to float: '{}'", spacing));
        }
        mode.time_spacing_s = value;
        name = "gt";
    }
    if (name == "route") {
        mode.route = true;
    } else if (name == "alpasim_route") {
        mode.alpasim_route = true;
    } else if (name != "gt") {
        return std::unexpected(std::format("goal_mode must be 'alpasim_route', 'gt', 'gt_time:<seconds>' or 'route'. "
                                           "Got: '{}'",
                                           name));
    }
    return mode;
}

std::expected<std::unique_ptr<AlpasimDriver>, std::string> AlpasimDriver::create(const TrainerConfig &run,
                                                                                  const std::string &bin_path,
                                                                                  const AlpasimSceneRow &row,
                                                                                  const AlpasimDriverSettings &settings,
                                                                                  CosimPolicyFunction policy) {
    std::unique_ptr<AlpasimDriver> driver(new AlpasimDriver());
    driver->row_ = row;
    driver->settings_ = settings;
    driver->policy_ = std::move(policy);
    sim_cosim_constants(&driver->constants_);
    // TeacherDriver.__init__: the manifest's geometry
    driver->ego_length_ = row.ego_dims[0];
    driver->ego_width_ = row.ego_dims[1];
    driver->converter_.emplace(row.centroid, row.rig_to_aabb, row.ego_dims[2]);
    // ShadowScene.__init__
    if (settings.vru_size_pad_m < 0.0) {
        return std::unexpected(std::format("vru_size_pad_m must be >= 0, got {}", settings.vru_size_pad_m));
    }
    if (!(settings.partner_split_length_m >= 0.0)) {
        return std::unexpected(std::format("partner_split_length_m must be >= 0, got {}", settings.partner_split_length_m));
    }
    auto bin = town_map_read(bin_path, /*with_agents=*/true);
    if (!bin) return std::unexpected(bin.error());
    driver->bin_ = std::move(*bin);
    driver->slot_count_ = static_cast<int>(driver->bin_.agents.size());
    if (driver->slot_count_ < 1) return std::unexpected(std::format("{}: the bin has no agents (no ego)", bin_path));
    // alpasim_route reads nothing of the bin's route: its goals come from AlpaSim (ShadowScene at 2469b83 keeps the
    // gt_map goal source and overwrites the goals every tick)
    driver->gt_goals_ = !settings.goal_mode.route && !settings.goal_mode.alpasim_route;
    if (driver->gt_goals_) {
        driver->route_ = alpasim_route(driver->bin_);
        if (driver->route_.points.empty()) {
            return std::unexpected(std::format("{}: the ego's route has no lane points", bin_path));
        }
    }
    driver->goal_radius_ = settings.goal_radius.value_or(alpasim_default_goal_radius(settings.goal_mode));
    auto setup = cosim_alpasim_env_setup(run, CosimAlpasimSettings{.scene_bin = bin_path,
                                                                   .route_goals = settings.goal_mode.route,
                                                                   .goal_radius = driver->goal_radius_,
                                                                   .init_step = settings.init_step,
                                                                   .scenario_length = kAlpasimScenarioLength,
                                                                   .dt = kAlpasimControlDt,
                                                                   .partner_split_length_m = settings.partner_split_length_m,
                                                                   .ego_length_m = driver->ego_length_,
                                                                   .understeer_s2pm2 = settings.correct_commands
                                                                                           ? 0.0
                                                                                           : kAlpasimUndersteerS2pm2});
    if (!setup) return std::unexpected(setup.error());
    driver->env_setup_ = std::move(*setup);
    const ObservationLayout layout = observation_layout(driver->env_setup_.env);
    driver->row_float_count_ = layout.row_float_count;
    driver->observations_.assign(static_cast<size_t>(driver->row_float_count_), 0.0f);
    driver->actions_.assign(2, 0.0f);
    driver->rewards_.assign(1, 0.0f);
    driver->terminals_.assign(1, 0);
    driver->truncations_.assign(1, 0);
    driver->masks_.assign(1, 0);
    SimAgentBuffers buffers{driver->observations_.data(), driver->actions_.data(), driver->rewards_.data(),
                            driver->terminals_.data(),    driver->truncations_.data(), driver->masks_.data()};
    try {
        driver->worker_ = drive_worker_create(driver->env_setup_.env, list_map_files(driver->env_setup_.env),
                                              uint64_t{1}, std::nullopt, buffers, nullptr, false, driver->env_setup_.cosim);
        drive_worker_reset(*driver->worker_, std::nullopt);
    } catch (const std::exception &failure) {
        return std::unexpected(std::format("shadow env: {}", failure.what()));
    }
    SimVecEnv *vec = driver->vec_env();
    if (sim_cosim_total_agent_count(vec) < driver->slot_count_) {
        return std::unexpected(std::format("{}: the shadow env holds {} agents, the bin {}", bin_path,
                                           sim_cosim_total_agent_count(vec), driver->slot_count_));
    }
    char error[SIM_ERROR_CAPACITY] = {};
    const int ego_index = 0;
    const float ego_length = static_cast<float>(driver->ego_length_), ego_width = static_cast<float>(driver->ego_width_);
    if (sim_cosim_set_agent_sizes(vec, 1, &ego_index, &ego_length, &ego_width, error, sizeof error) != 0) {
        return std::unexpected(error);
    }
    driver->ego_wheelbase_ = kDriveWheelbasePerLength * driver->ego_length_;
    if (settings.goal_mode.time_spacing_s) {
        const std::vector<std::array<double, 5>> goals = alpasim_time_goals(
            driver->bin_, settings.init_step, *settings.goal_mode.time_spacing_s, kAlpasimControlDt, driver->route_);
        if (!goals.empty()) {
            std::vector<RouteGoal> route_goals;
            route_goals.reserve(goals.size());
            for (const auto &goal : goals) {
                route_goals.push_back({static_cast<float>(goal[0]), static_cast<float>(goal[1]), static_cast<float>(goal[2]),
                                       static_cast<float>(goal[3]), static_cast<float>(goal[4])});
            }
            driver->goal_window_ = std::make_unique<RouteGoalWindow>(std::move(route_goals), driver->num_goals(),
                                                                     driver->goal_radius_, /*sliding=*/true);
        } else {
            std::fprintf(stderr, "gt_time: no lane-snapped goal in %s; keeping the gt_map goals\n",
                         fs::path(bin_path).filename().c_str());
        }
    }
    if (!settings.obs_replay_dir.empty()) {
        if (!row.rig_t0_us) {
            return std::unexpected(std::format("{}: manifest has no rig_t0_us to time the obs replay ghost",
                                               fs::path(bin_path).filename().string()));
        }
        driver->obs_replay_ = cosim_obs_replay_begin(vec, driver->num_goals(), settings.obs_replay_max_steps);
    }
    return driver;
}

AlpasimDriver::~AlpasimDriver() { drive_worker_destroy(worker_); }

SimVecEnv *AlpasimDriver::vec_env() const { return worker_ == nullptr ? nullptr : worker_->vec_env; }

std::span<const float> AlpasimDriver::observation_row() const {
    return std::span<const float>(observations_.data(), static_cast<size_t>(row_float_count_));
}

std::expected<void, std::string> AlpasimDriver::sync(const AlpasimEgoState &ego, std::vector<AlpasimActorState> actors,
                                                     const AlpasimGoalPoints *goals_bin) {
    last_writes_ = AlpasimWriteLog{};
    const int n = slot_count_;
    const size_t slots = static_cast<size_t>(n);
    std::vector<float> x(slots, kAlpasimFarAway), y(slots, kAlpasimFarAway), z(slots, kAlpasimFarAway);
    std::vector<float> heading(slots, 0.0f), vx(slots, 0.0f), vy(slots, 0.0f), yaw_rate(slots, 0.0f),
        accel_long(slots, 0.0f);
    x[0] = static_cast<float>(ego.x);
    y[0] = static_cast<float>(ego.y);
    z[0] = static_cast<float>(ego.z);
    heading[0] = static_cast<float>(ego.heading);
    vx[0] = static_cast<float>(ego.vx);
    vy[0] = static_cast<float>(ego.vy);
    yaw_rate[0] = static_cast<float>(ego.yaw_rate);
    accel_long[0] = static_cast<float>(ego.accel_long);

    std::set<std::string, std::less<>> ids;
    for (const AlpasimActorState &a : actors) {
        if (!ids.insert(a.actor_id).second) return std::unexpected("duplicate actor_id in one tick's actors");
    }
    if (static_cast<int>(actors.size()) > n - 1) {  // the nearest n - 1 (squared distance, then id)
        std::sort(actors.begin(), actors.end(), [&ego](const AlpasimActorState &a, const AlpasimActorState &b) {
            const double da = (a.x - ego.x) * (a.x - ego.x) + (a.y - ego.y) * (a.y - ego.y);
            const double db = (b.x - ego.x) * (b.x - ego.x) + (b.y - ego.y) * (b.y - ego.y);
            if (da != db) return da < db;
            return a.actor_id < b.actor_id;
        });
        actors.resize(static_cast<size_t>(std::max(n - 1, 0)));
        ids.clear();
        for (const AlpasimActorState &a : actors) ids.insert(a.actor_id);
    }
    std::set<std::string, std::less<>> new_ids;  // sorted: sorted(new_ids)
    for (const std::string &id : ids) {
        if (!slots_.contains(id)) new_ids.insert(id);
    }
    std::set<int> taken;
    for (const auto &[id, slot] : slots_) taken.insert(slot);
    std::vector<int> free;
    for (int s = 1; s < n; ++s) {
        if (!taken.contains(s)) free.push_back(s);
    }
    if (new_ids.size() > free.size()) {  // reuse the slots of departed actors, in actor-id order
        for (auto it = slots_.begin(); it != slots_.end();) {
            if (ids.contains(it->first)) {
                ++it;
                continue;
            }
            free.push_back(it->second);
            it = slots_.erase(it);
            if (new_ids.size() <= free.size()) break;
        }
    }
    if (new_ids.size() > free.size()) {
        return std::unexpected(std::format("{} new actors but only {} free slots (bin has {} agent slots)",
                                           new_ids.size(), free.size(), n));
    }
    size_t next_free = 0;
    for (const std::string &id : new_ids) slots_[id] = free[next_free++];

    SimVecEnv *vec = vec_env();
    char error[SIM_ERROR_CAPACITY] = {};
    if (!actors.empty()) {
        std::vector<int> idx;
        std::vector<float> length, width;
        for (const AlpasimActorState &a : actors) {
            const float pad = alpasim_is_vru_label(a.label) ? static_cast<float>(settings_.vru_size_pad_m) : 0.0f;
            idx.push_back(slots_.find(a.actor_id)->second);
            length.push_back(static_cast<float>(a.length) + pad);
            width.push_back(static_cast<float>(a.width) + pad);
        }
        if (sim_cosim_set_agent_sizes(vec, static_cast<int>(idx.size()), idx.data(), length.data(), width.data(), error,
                                      sizeof error) != 0) {
            return std::unexpected(error);
        }
        if (log_writes_) {
            last_writes_.sizes = crc_text(crc_chain(crc_chain(crc_chain(crc32(0L, Z_NULL, 0), idx), length), width));
        }
    }
    for (const AlpasimActorState &a : actors) {
        const size_t s = static_cast<size_t>(slots_.find(a.actor_id)->second);
        x[s] = static_cast<float>(a.x);
        y[s] = static_cast<float>(a.y);
        z[s] = static_cast<float>(a.z);
        heading[s] = static_cast<float>(a.heading);
        vx[s] = static_cast<float>(a.vx);
        vy[s] = static_cast<float>(a.vy);
    }

    const double threshold = constants_.agent_stopped_speed_threshold;
    std::vector<float> seconds_stopped(slots, 0.0f);
    auto stopped_before = [this](std::string_view key) {
        const auto found = stopped_s_.find(key);
        return found == stopped_s_.end() ? 0.0 : found->second;
    };
    std::map<std::string, double, std::less<>> stopped;  // {"EGO", *ids}: departed actors drop out
    const bool ego_moving = py::hypot(ego.vx, ego.vy) >= threshold;
    stopped[std::string(kEgoStoppedKey)] = ego_moving ? 0.0 : stopped_before(kEgoStoppedKey) + kAlpasimControlDt;
    seconds_stopped[0] = static_cast<float>(stopped[std::string(kEgoStoppedKey)]);
    for (const AlpasimActorState &a : actors) {
        const bool moving = new_ids.contains(a.actor_id) || py::hypot(a.vx, a.vy) >= threshold;
        const double seconds = moving ? 0.0 : stopped_before(a.actor_id) + kAlpasimControlDt;
        stopped[a.actor_id] = seconds;
        seconds_stopped[static_cast<size_t>(slots_.find(a.actor_id)->second)] = static_cast<float>(seconds);
    }
    stopped_s_ = std::move(stopped);

    std::vector<float> steering;
    if (ego.steering) {
        steering.assign(slots, 0.0f);
        steering[0] = static_cast<float>(*ego.steering);
    }
    std::vector<int> all(slots);
    for (size_t i = 0; i < slots; ++i) all[i] = static_cast<int>(i);
    if (sim_cosim_set_agent_states(vec, n, all.data(), x.data(), y.data(), z.data(), heading.data(), vx.data(),
                                   vy.data(), yaw_rate.data(), accel_long.data(), seconds_stopped.data(),
                                   steering.empty() ? nullptr : steering.data(), error, sizeof error) != 0) {
        return std::unexpected(error);
    }
    if (env_setup_.env.obs_measured_motion) {  // ours: what AlpaSim's car does beside the commands above
        const int ego_index = 0;
        const auto measured_yaw_rate = static_cast<float>(ego.measured_yaw_rate);
        const auto measured_accel = static_cast<float>(ego.measured_accel_long);
        if (sim_cosim_set_agent_measured_motion(vec, 1, &ego_index, &measured_yaw_rate, &measured_accel, error,
                                                sizeof error) != 0) {
            return std::unexpected(error);
        }
    }
    if (log_writes_) {
        uLong crc = crc_chain(crc32(0L, Z_NULL, 0), all);
        for (const std::vector<float> *array : {&x, &y, &z, &heading, &vx, &vy, &yaw_rate, &accel_long, &seconds_stopped}) {
            crc = crc_chain(crc, *array);
        }
        crc = steering.empty() ? crc32(crc, reinterpret_cast<const Bytef *>("none"), 4) : crc_chain(crc, steering);
        last_writes_.states = crc_text(crc);
    }

    if (goals_bin != nullptr) {  // alpasim_route: this tick's three goals, at the ego's height
        const AlpasimGoalWrite write = alpasim_goal_write(*goals_bin, ego.x, ego.y, ego.z);
        if (sim_cosim_set_agent_goals(vec, 0, static_cast<int>(write.x.size()), write.x.data(), write.y.data(),
                                      write.z.data(), write.dir_x.data(), write.dir_y.data(), error, sizeof error) != 0) {
            return std::unexpected(error);
        }
        if (log_writes_) {
            uLong crc = crc32(0L, Z_NULL, 0);
            for (const std::array<float, 3> *column : {&write.x, &write.y, &write.z, &write.dir_x, &write.dir_y}) {
                crc = crc_chain(crc, std::span<const float>(*column));
            }
            last_writes_.goals = std::format("0:{}:{}", write.x.size(), crc_text(crc));
        }
    }
    if (gt_goals_) {
        if (!goal_window_) {  // gt: once the bin's gt_map goals are consumed, route goals ahead
            int current_goal_idx = 0, goal_count = 0;
            if (sim_cosim_agent_goal_progress(vec, 0, &current_goal_idx, &goal_count, error, sizeof error) != 0) {
                return std::unexpected(error);
            }
            if (current_goal_idx >= goal_count) {
                const std::vector<std::array<double, 3>> ahead =
                    alpasim_route_goals_ahead(route_, ego.x, ego.y, goal_radius_);
                if (!ahead.empty()) {
                    std::vector<std::array<double, 2>> xy;
                    std::vector<double> goal_z;
                    for (const auto &point : ahead) {
                        xy.push_back({point[0], point[1]});
                        goal_z.push_back(point[2]);
                    }
                    goal_window_ = std::make_unique<RouteGoalWindow>(route_goals_from_xy(xy, std::nullopt, goal_z),
                                                                     num_goals(), goal_radius_, /*sliding=*/false);
                }
            }
        }
        if (goal_window_) {
            auto pushed = goal_window_->sync(vec, ego.x, ego.y);
            if (!pushed) return std::unexpected(pushed.error());
            if (*pushed && log_writes_) {
                const std::span<const RouteGoal> window = goal_window_->window(goal_window_->window_start());
                std::array<std::vector<float>, 5> columns;
                for (const RouteGoal &goal : window) {
                    for (size_t c = 0; c < 5; ++c) columns[c].push_back(goal[c]);
                }
                uLong crc = crc32(0L, Z_NULL, 0);
                for (const std::vector<float> &column : columns) crc = crc_chain(crc, column);
                last_writes_.goals = std::format("0:{}:{}", window.size(), crc_text(crc));
            }
        }
    }
    sim_cosim_recompute_observations(vec);
    return {};
}

std::expected<void, std::string> AlpasimDriver::advance(const std::array<float, 2> &action) {
    actions_[0] = action[0];
    actions_[1] = action[1];
    try {
        SimLogValues log{};
        drive_worker_step(*worker_, &log);
    } catch (const std::exception &failure) {
        return std::unexpected(std::format("shadow env: {}", failure.what()));
    }
    if (truncations_[0] != 0 || terminals_[0] != 0) {
        return std::unexpected("shadow env episode ended; scenario_length exceeded by advance calls");
    }
    return {};
}

namespace {
constexpr double kAlpasimLagSeconds = 0.1, kAlpasimSubstep = 0.01;  // its two lags, ten substeps a control step
// The share of its way to the command that a lag goes in a control step: ten midpoint steps.
constexpr double kAlpasimLagGain = [] {
    const double step = kAlpasimSubstep / kAlpasimLagSeconds;
    double left = 1.0;
    for (int substep = 0; substep < 10; ++substep) left *= 1.0 - step + 0.5 * step * step;
    return 1.0 - left;
}();
}  // namespace

AlpasimAppliedCommand alpasim_applied_at_handover(double forward_speed, double yaw_rate) {
    if (forward_speed <= 0.25) return {};
    return {.steering_rad = std::atan(yaw_rate / forward_speed * kAlpasimWheelbaseM), .accel_mps2 = 0.0};
}

AlpasimCommand alpasim_correct_command(const AlpasimCommand &wanted, double forward_speed, AlpasimAppliedCommand &applied) {
    const double curvature = std::tan(wanted.steering_rad) / kAlpasimWheelbaseM;
    const double slip =
        forward_speed >= kAlpasimSlipFromSpeed ? kAlpasimUndersteerRadPerMps2 * forward_speed * forward_speed : 0.0;
    const double steering = curvature * (kAlpasimWheelbaseM + slip);
    const AlpasimCommand command{
        .steering_rad = std::clamp(applied.steering_rad + (steering - applied.steering_rad) / kAlpasimLagGain, -0.78, 0.78),
        .accel_mps2 = std::clamp(applied.accel_mps2 + (wanted.accel_mps2 - applied.accel_mps2) / kAlpasimLagGain, -8.0, 6.0)};
    applied.steering_rad += (command.steering_rad - applied.steering_rad) * kAlpasimLagGain;
    applied.accel_mps2 += (command.accel_mps2 - applied.accel_mps2) * kAlpasimLagGain;
    return command;
}

std::expected<AlpasimCommand, std::string> AlpasimDriver::step(const AlpasimTick &tick) {
    if (closed_ || worker_ == nullptr) return std::unexpected("the driver is closed");
    // TeacherDriver.step: sync the world, the policy's action, integrate, DirectControl
    const bool alpasim_route = settings_.goal_mode.alpasim_route;
    if (alpasim_route && !previous_time_now_us_) {
        // The takeover continues the ego's acceleration and turn, read from its past poses.
        auto motion = alpasim_motion_from_poses(tick.poses);
        if (!motion) return std::unexpected(motion.error());
        const AlpasimIntegratorState state =
            alpasim_takeover_state(motion->forward_speed, motion->yaw_rate, motion->accel_long, ego_wheelbase_);
        accel_long_state_ = state.accel_long;
        accel_lat_state_ = state.accel_lat;
        steering_state_ = state.steering;
        takeover_ = AlpasimTakeover{.poses = tick.poses.size(), .motion = *motion, .state = state};
    }
    AlpasimEgoState ego = converter_->ego(tick.ego, accel_long_state_);
    if (env_setup_.env.rear_axle_random_max_ratio.has_value) {
        // ours: the run's own cars turn about their rear axle, with a velocity along their heading
        const double cos_heading = std::cos(ego.heading), sin_heading = std::sin(ego.heading);
        const double along = ego.vx * cos_heading + ego.vy * sin_heading;
        ego.vx = along * cos_heading;
        ego.vy = along * sin_heading;
    }
    const bool stands = tick.ego.velocity_xy_rig[0] <= 0.0;
    if (stands) {
        // AlpaSim clamps forward speed at 0: a stopped ego neither brakes nor reverses, and its leftover velocity is
        // yaw-rate decay that would trip the env's stop reset each tick and zero the steering.
        ego.vx = 0.0;
        ego.vy = 0.0;
        ego.accel_long = std::max(ego.accel_long, 0.0);
    }
    const double speed = py::hypot(ego.vx, ego.vy);
    ego.yaw_rate = accel_lat_state_ / std::max(speed, 1.0);
    ego.steering = steering_state_;
    // dt for the actors' finite differences, from consecutive drive ticks
    std::optional<double> dt;
    if (previous_time_now_us_) dt = static_cast<double>(tick.time_now_us - *previous_time_now_us_) / 1e6;
    previous_time_now_us_ = tick.time_now_us;
    // ours (env.obs_measured_motion): AlpaSim's yaw rate and the change of its speed since the last tick, at the takeover
    // the motion of the past poses; a car that stands has neither, as in training
    if (!stands) {
        ego.measured_yaw_rate = tick.ego.yaw_rate;
        if (dt && *dt > 0.0) {
            ego.measured_accel_long = (tick.ego.velocity_xy_rig[0] - previous_forward_speed_) / *dt;
        } else if (takeover_) {
            ego.measured_accel_long = takeover_->motion.accel_long;
        }
    }
    previous_forward_speed_ = std::max(0.0, tick.ego.velocity_xy_rig[0]);
    std::vector<AlpasimActorState> actors = converter_->actors(tick.actors, dt);
    std::optional<AlpasimGoalPoints> goals_bin;
    if (alpasim_route) {
        if (tick.route_timestamp_us != tick.time_now_us) {
            return std::unexpected(std::format("route timestamp does not match the drive timestep: {} != {}",
                                               tick.route_timestamp_us, tick.time_now_us));
        }
        const auto &q = tick.ego.quaternion_wxyz;
        route_goal_points_ = route_goals_.update(tick.route_xy, tick.ego.position[0], tick.ego.position[1],
                                                 alpasim_quaternion_yaw(q[0], q[1], q[2], q[3]));
        goals_bin = *route_goal_points_;  // goals - centroid[:2]
        for (std::array<double, 2> &goal : *goals_bin) {
            goal[0] -= row_.centroid[0];
            goal[1] -= row_.centroid[1];
        }
    }
    if (auto synced = sync(ego, std::move(actors), goals_bin ? &*goals_bin : nullptr); !synced) {
        return std::unexpected(synced.error());
    }

    const std::vector<float> observation(observations_.begin(), observations_.begin() + row_float_count_);
    const CosimPolicyStep policy_step = policy_(observation, obs_replay_.has_value());
    if (obs_replay_) {
        cosim_obs_replay_capture(*obs_replay_, vec_env(), observation, policy_step.action, policy_step);
        capture_times_us_.push_back(tick.time_now_us);
    }
    if (auto advanced = advance(policy_step.action); !advanced) return std::unexpected(advanced.error());

    // ShadowScene.direct_control: the ego's integrated action read back from its observation
    sim_cosim_recompute_observations(vec_env());
    const double accel_lat = static_cast<double>(observations_[5]) * constants_.accel_lat_norm;
    const double accel_long = static_cast<double>(observations_[4]) * constants_.accel_long_norm;
    const double steering_state = static_cast<double>(observations_[3]) * constants_.steering_limit;
    accel_lat_state_ = accel_lat;
    accel_long_state_ = accel_long;
    steering_state_ = steering_state;
    const AlpasimCommand wanted{.steering_rad = alpasim_steering(steering_state, ego_wheelbase_), .accel_mps2 = accel_long};
    if (!settings_.correct_commands) return wanted;
    const double forward_speed = std::max(0.0, tick.ego.velocity_xy_rig[0]);
    if (!applied_command_) applied_command_ = alpasim_applied_at_handover(forward_speed, tick.ego.yaw_rate);
    return alpasim_correct_command(wanted, forward_speed, *applied_command_);
}

std::expected<std::string, std::string> AlpasimDriver::close() {
    if (closed_) return std::string();
    std::string written_path;
    if (obs_replay_ && obs_replay_->env.frame_count > 0) {  // none: the session ended before its first drive
        const std::vector<std::array<float, 5>> ghost = alpasim_logged_ego_boxes(
            bin_.agents[0], *row_.rig_t0_us, row_.dt, ego_length_, ego_width_, capture_times_us_);
        const std::string stem = (fs::path(settings_.obs_replay_dir) / row_.scene_id).string();
        auto written = cosim_obs_replay_write(*obs_replay_, env_setup_.env, row_float_count_, stem, true, &ghost);
        if (!written) return std::unexpected(written.error());
        written_path = *written;
        std::fprintf(stderr, "obs replay -> %s\n", written_path.c_str());
    }
    drive_worker_destroy(worker_);
    worker_ = nullptr;
    closed_ = true;
    return written_path;
}

}  // namespace spc
