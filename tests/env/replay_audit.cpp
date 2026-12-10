// The scenes of log-replay training measured, not a test (AGENTS.md section 12): what the scenes of a scenario store
// give an ego under the env config of a training's replay workers, and where the goals lie in log replay and in
// self-play.
//
//   replay_audit tape <store dir> <episodes> [expert] [retire] [spacing=<min>,<max>]
//       One tape worker of 64 single-ego sub-environments on the calling thread, with the config a training gives its
//       replay workers (the default env config through tape_env_config), every scenario of the store as likely as
//       any other. The ego drives with random actions (an untrained policy) or, with `expert`, replays its own log
//       (ReplaySettings::ego_follows_log); `retire` sets ReplaySettings::retire_at_route_end, `spacing` the goals'
//       spacing in m (ReplaySettings::min_goal_spacing and max_goal_spacing; extensions.log_replay_min_goal_spacing
//       and log_replay_max_goal_spacing of a training). Plays until <episodes> episodes have ended and prints
//         - the episodes' log, as a training reports it under log_replay/* (infractions, goals, speed, return; the
//           window sums as means over the episodes too), and the goals reached per km driven (num_goals_reached over
//           total_distance_travelled_sum, a window's total);
//         - the goal rewards: steps with the goal's reward, and runs of them in consecutive steps. Two goals lie at
//           least 20 m apart (env.min_goal_spacing), more than an ego covers in a step, so a run is one goal reached
//           again: the goal at a route's end, which the reference gives again (sim/README.md, "retire_at_route_end");
//         - the goals' geometry when a sub-environment gets goals (at its reset, and when its regeneration places new
//           ones): the distance from the ego to the first goal, between two goals in a row, how many at once.
//   replay_audit selfplay <resets>
//       The goals' geometry of self-play: one DriveWorker with the default env config (its agents on the training
//       maps), reset <resets> times with a new seed: the distance from each agent to its first goal, between two
//       goals in a row, how many at once.
//   replay_audit redlights <store dir> <episodes> [list=<n>]
//       The red-light violations of the logged drivers: as `tape ... expert retire`, and for every violation (the step
//       whose check counts one, by either rule: sim_test_agent_lights) what it looks like: where the ego's footprint crosses the
//       stop line (on the line or on the 15 m beyond either end that drive.h adds, RED_LIGHT_LATERAL_EXTENSION_M),
//       whether another light whose own line the footprint crosses shows green or yellow, whether the ego's lanes
//       around the step are among the fired light's controlled lanes or a green light's, the light's state a step
//       before, whether the ego stood or had stopped, how it turns in the next 4.5 s, and the city. Prints the counts
//       and the first <n> violations (default 30).
//   replay_audit selfplay_redlights <steps> [run=<run dir>] [list=<n>]
//       The two red-light rules on the same self-play drives: two DriveWorkers of a run's self-play env config (the
//       default one without run=), one by line (the reference's), one by lane (sim/fast_step.h), with the same seed
//       and the same actions. Their steps check no red light (disable_red_light_infractions), so the drives stay the
//       same (checked at every step); after each step each worker's rule checks every agent as the step would
//       (sim_test_check_red_light), and a violation stops no one. The agents drive with the run's policy on the CPU (cosim_policy.hpp;
//       actions sampled from its probabilities, as a training does) or, without run=, with uniformly random discrete
//       actions (a training's first epoch). Plays <steps> steps and prints each rule's share of agent-episodes with
//       a violation (a training's environment/red_light_violation_rate), the violations that one rule counts and
//       the other does not (same agent and light within 3 s) and, for those, how the agent stood to the light: its
//       heading against the light's, whether and on which state its centre crossed the light's stop line in the
//       6.4 s before, whether the line or the movement past it decided (by lane), where it stood. Then the first <n> of
//       each.
//
// The maps of `selfplay` are this repository's maps/ unless SPC_RESOURCE_ROOT names another root. Memory: the store's
// maps (about 5 GB for the nuPlan cities) or the training maps' cache (about 5 GB).
#include "config/trainer_config.hpp"
#include "cosim/cosim_policy.hpp"
#include "env/drive_worker.hpp"
#include "env/env_config.hpp"
#include "env/tape_worker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <print>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

// Distances of one kind.
struct Distances {
    std::vector<double> values;
    void add(double value) { values.push_back(value); }
    std::string summary() {
        if (values.empty()) return "none";
        std::sort(values.begin(), values.end());
        const auto quantile = [&](double q) {
            return values[static_cast<size_t>(q * static_cast<double>(values.size() - 1))];
        };
        double sum = 0.0;
        for (double value : values) sum += value;
        return std::format("{} values: mean {:.1f} m, p10 {:.1f}, median {:.1f}, p90 {:.1f}, max {:.1f}",
                           values.size(), sum / static_cast<double>(values.size()), quantile(0.1), quantile(0.5),
                           quantile(0.9), values.back());
    }
};

// Where the goals of agents lie when they get them.
struct Geometry {
    Distances first, between;
    std::vector<int> counts = std::vector<int>(SIM_TEST_GOAL_CAPACITY + 1, 0);
    int fewer_than_all = 0;  // goal sets with fewer goals than env.num_goals

    // The goals ahead of an agent at (x, y): slots current_goal_idx .. goal_count - 1.
    void add(const SimTestAgentGoals &goals, float x, float y, int num_goals) {
        const int count = goals.goal_count - goals.current_goal_idx;
        if (count <= 0) return;
        for (int slot = goals.current_goal_idx; slot < goals.goal_count; ++slot) {
            const bool is_first = slot == goals.current_goal_idx;
            const float from_x = is_first ? x : goals.x[slot - 1];
            const float from_y = is_first ? y : goals.y[slot - 1];
            const double distance = std::hypot(static_cast<double>(goals.x[slot] - from_x),
                                               static_cast<double>(goals.y[slot] - from_y));
            (is_first ? first : between).add(distance);
        }
        counts[static_cast<size_t>(count)] += 1;
        fewer_than_all += count < num_goals;
    }

    void print(std::string_view what) {
        int total = 0;
        std::string shares;
        for (size_t count = 1; count < counts.size(); ++count) {
            total += counts[count];
        }
        for (size_t count = 1; count < counts.size(); ++count) {
            if (counts[count] > 0) {
                shares += std::format(" {}: {:.1f} %", count, 100.0 * counts[count] / std::max(total, 1));
            }
        }
        std::println("{}: {} goal sets; goals at once:{}", what, total, shares);
        std::println("{}: from the agent to its first goal: {}", what, first.summary());
        std::println("{}: between two goals in a row: {}", what, between.summary());
        std::println("{}: sets with fewer goals than env.num_goals: {:.1f} %", what,
                     100.0 * fewer_than_all / std::max(total, 1));
    }
};

bool same_places(const SimTestAgentGoals &left, const SimTestAgentGoals &right) {
    return left.goal_count == right.goal_count && std::memcmp(left.x, right.x, sizeof left.x) == 0
           && std::memcmp(left.y, right.y, sizeof left.y) == 0;
}

// One sub-environment's episode as it goes.
struct Episode {
    int steps = 0;
    int goal_steps = 0;     // steps with the goal's reward
    int run = 0;            // goal steps in a row up to the last step
    int longest_run = 0;
    int same_goal_again = 0;  // regenerations that gave the goal just reached once more
    SimTestAgentGoals goals{};  // as after the last step
};

// The episodes that ended.
struct Totals {
    int episodes = 0;
    int64_t steps = 0, goal_steps = 0, steps_in_runs = 0, same_goal_again = 0;
    int with_goal = 0, with_run = 0;
    std::vector<int> longest_runs;
    std::vector<double> log_sums = std::vector<double>(SIM_LOG_KEY_CAPACITY, 0.0);
    double logged_episodes = 0.0;
    double distance_m = 0.0;  // total_distance_travelled_sum: a window's total, not a mean over its episodes

    void add(const Episode &episode) {
        ++episodes;
        steps += episode.steps;
        goal_steps += episode.goal_steps;
        same_goal_again += episode.same_goal_again;
        with_goal += episode.goal_steps > 0;
        with_run += episode.longest_run >= 2;
        longest_runs.push_back(episode.longest_run);
    }
};

int log_key(std::string_view name) {
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        const char *key_name = sim_log_key_name(key);
        if (key_name != nullptr && name == key_name) return key;
    }
    return -1;
}

int run_tape(const char *store_dir, int episodes, bool expert, bool retire, std::optional<double> min_spacing,
             std::optional<double> max_spacing, int red_light_rule) {
    constexpr int kRows = 64;
    SimEnvConfig self_play{};
    self_play.num_agents = kRows;
    spc::ReplaySettings settings;
    settings.store_dir = store_dir;
    settings.retire_at_route_end = retire;
    settings.ego_follows_log = expert;
    settings.min_goal_spacing = min_spacing;
    settings.max_goal_spacing = max_spacing;
    settings.red_light_rule = red_light_rule;
    spc::ReplaySource *source = spc::replay_source_open(self_play, settings);
    std::println("{}", spc::describe_replay_source(*source));
    std::println("the ego: {}; the goal at a route's end: {}", expert ? "replays its log" : "random actions",
                 retire ? "ends the episode" : "given again (the reference)");
    const SimEnvConfig &config = source->env_config;
    const size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows);
    spc::TapeWorker *worker = spc::tape_worker_create(
        *source, 2026, SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                                       truncations.data(), masks.data()});
    spc::tape_worker_reset(*worker, std::nullopt);
    const float goal_reward = 0.5f * static_cast<float>(config.reward_goal);
    std::vector<Episode> running(rows);
    std::vector<bool> resetting(rows, false);  // the episode ended in the last step: this step resets
    Geometry at_reset, regenerated;
    for (size_t row = 0; row < rows; ++row) {
        SimTestAgentState ego{};
        sim_test_agent_state(worker->vec_env, static_cast<int>(row), 0, &ego);
        sim_test_agent_goals(worker->vec_env, static_cast<int>(row), 0, &running[row].goals);
        at_reset.add(running[row].goals, ego.x, ego.y, config.num_goals);
    }
    std::mt19937 stream(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    Totals totals;
    const int n_key = log_key("n"), distance_key = log_key("total_distance_travelled_sum");
    while (totals.episodes < episodes) {
        for (float &action : actions) action = uniform(stream);
        SimLogValues log{};
        SimTapeStats stats{};
        if (spc::tape_worker_step(*worker, &log, &stats) && n_key >= 0) {
            const double n = log.values[n_key];
            for (int key = 0; key < log.count; ++key) totals.log_sums[static_cast<size_t>(key)] += n * log.values[key];
            totals.logged_episodes += n;
            if (distance_key >= 0) totals.distance_m += log.values[distance_key];
        }
        for (size_t row = 0; row < rows; ++row) {
            Episode &episode = running[row];
            SimTestAgentState ego{};
            SimTestAgentGoals goals{};
            sim_test_agent_state(worker->vec_env, static_cast<int>(row), 0, &ego);
            sim_test_agent_goals(worker->vec_env, static_cast<int>(row), 0, &goals);
            if (resetting[row]) {
                // a new scenario: the step was its reset
                resetting[row] = false;
                episode = Episode{};
                episode.goals = goals;
                at_reset.add(goals, ego.x, ego.y, config.num_goals);
                continue;
            }
            ++episode.steps;
            if (rewards[row] > goal_reward) {
                ++episode.goal_steps;
                ++episode.run;
                episode.longest_run = std::max(episode.longest_run, episode.run);
                if (episode.run >= 2) ++totals.steps_in_runs;
            } else {
                episode.run = 0;
            }
            if (!same_places(goals, episode.goals)) {
                regenerated.add(goals, ego.x, ego.y, config.num_goals);
            } else if (goals.current_goal_idx < episode.goals.current_goal_idx) {
                ++episode.same_goal_again;  // the regeneration gave the same goals
            }
            episode.goals = goals;
            if (truncations[row] != 0) {
                totals.add(episode);
                resetting[row] = true;
            }
        }
    }
    std::println("{} episodes, {:.1f} steps each", totals.episodes,
                 static_cast<double>(totals.steps) / totals.episodes);
    std::string logged;
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        const char *name = sim_log_key_name(key);
        if (name == nullptr || key == n_key || totals.logged_episodes <= 0.0) continue;
        logged += std::format(" {} {:.4g};", name, totals.log_sums[static_cast<size_t>(key)] / totals.logged_episodes);
    }
    std::println("the episodes' log ({:.0f} episodes, as log_replay/*):{}", totals.logged_episodes, logged);
    const int goals_key = log_key("num_goals_reached");
    if (goals_key >= 0 && totals.distance_m > 0.0) {
        std::println("goals reached per km driven: {:.3f} ({:.1f} m driven per episode)",
                     1000.0 * totals.log_sums[static_cast<size_t>(goals_key)] / totals.distance_m,
                     totals.distance_m / totals.logged_episodes);
    }
    std::sort(totals.longest_runs.begin(), totals.longest_runs.end());
    const auto run_quantile = [&](double q) {
        return totals.longest_runs[static_cast<size_t>(q * static_cast<double>(totals.longest_runs.size() - 1))];
    };
    std::println("goal rewards: {:.3f} steps per episode; episodes with one: {:.2f} %; with a run of two or more in a "
                 "row (the same goal again): {:.2f} %, whose steps after the first of a run are {:.1f} % of all goal "
                 "steps; the longest run of an episode: p99 {}, max {}; regenerations that gave the same goal: "
                 "{:.3f} per episode",
                 static_cast<double>(totals.goal_steps) / totals.episodes, 100.0 * totals.with_goal / totals.episodes,
                 100.0 * totals.with_run / totals.episodes,
                 100.0 * static_cast<double>(totals.steps_in_runs) / std::max<int64_t>(totals.goal_steps, 1),
                 run_quantile(0.99), totals.longest_runs.back(),
                 static_cast<double>(totals.same_goal_again) / totals.episodes);
    at_reset.print("log replay, at the reset");
    regenerated.print("log replay, regenerated");
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
    return 0;
}

// ---- red lights

constexpr int kStateRed = 1, kStateYellow = 2, kStateGreen = 3;  // sim/drive/constants.h TRAFFIC_CONTROL_STATE_*
constexpr int kTypeLight = 1;                                     // TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT
constexpr float kTailClearanceM = 1.0f;                           // RED_LIGHT_TAIL_CLEARANCE_M
constexpr float kTriggerDistanceM = 30.0f;                        // sqrt(RED_LIGHT_TRIGGER_DIST_SQ)

double wrapped(double angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

// The traffic lights of the sub-environments of a SimVecEnv: how many, with controlled lanes, their stop lines'
// lengths, and lights that share a stop line (midpoints within 1 m, headings within 30 degrees).
struct LightStats {
    int lights = 0, with_lanes = 0, sharing = 0, lanes = 0;
    int lanes_starting = 0, lanes_ending = 0, lanes_neither = 0;  // a controlled lane's end within 3 m of the line
    int lights_without_movement = 0;  // lights none of whose controlled lanes starts or ends at the line
    Distances line_lengths, neither_nearest_end;
    void add(const SimVecEnv *vec) {
        std::vector<SimTestTrafficControl> controls(4096);
        for (int env_idx = 0; env_idx < sim_vec_env_count(vec); ++env_idx) {
            const int count = std::min(sim_test_traffic_controls(vec, env_idx, controls.data(),
                                                                 static_cast<int>(controls.size())),
                                       static_cast<int>(controls.size()));
            for (int i = 0; i < count; ++i) {
                const SimTestTrafficControl &light = controls[static_cast<size_t>(i)];
                if (light.type != kTypeLight) continue;
                ++lights;
                with_lanes += light.controlled_lane_count > 0;
                lanes += light.controlled_lane_count;
                bool movement = false;
                for (int k = 0; k < std::min(light.controlled_lane_count, SIM_TEST_CONTROLLED_LANE_CAPACITY); ++k) {
                    const float start = light.controlled_lane_start_m[k], end = light.controlled_lane_end_m[k];
                    if (start >= 0.0f && start <= 3.0f) {
                        ++lanes_starting;
                        movement = true;
                    } else if (end >= 0.0f && end <= 3.0f) {
                        ++lanes_ending;
                        movement = true;
                    } else {
                        ++lanes_neither;
                        neither_nearest_end.add(std::min(start < 0.0f ? 1e9f : start, end < 0.0f ? 1e9f : end));
                    }
                }
                lights_without_movement += light.controlled_lane_count > 0 && !movement;
                line_lengths.add(std::hypot(light.stop_line[3] - light.stop_line[0], light.stop_line[4] - light.stop_line[1]));
                for (int j = 0; j < count; ++j) {
                    const SimTestTrafficControl &other = controls[static_cast<size_t>(j)];
                    if (j == i || other.type != kTypeLight) continue;
                    const double dx = 0.5 * (light.stop_line[0] + light.stop_line[3] - other.stop_line[0] - other.stop_line[3]);
                    const double dy = 0.5 * (light.stop_line[1] + light.stop_line[4] - other.stop_line[1] - other.stop_line[4]);
                    if (std::hypot(dx, dy) < 1.0 && std::fabs(wrapped(light.heading - other.heading)) < M_PI / 6.0) {
                        ++sharing;
                        break;
                    }
                }
            }
        }
    }
    void print(std::string_view what) {
        std::println("{}: {} traffic lights, {:.1f} % with controlled lanes ({:.2f} lanes each), {:.1f} % sharing their "
                     "stop line with another light; stop line lengths: {}",
                     what, lights, 100.0 * with_lanes / std::max(lights, 1), static_cast<double>(lanes) / std::max(lights, 1),
                     100.0 * sharing / std::max(lights, 1), line_lengths.summary());
        std::println("{}: controlled lanes that start at their light's line (within 3 m) {}, that end at it {}, neither {}"
                     " (the nearer end: {}); lights none of whose lanes starts or ends there: {}",
                     what, lanes_starting, lanes_ending, lanes_neither, neither_nearest_end.summary(),
                     lights_without_movement);
    }
};

int run_self_play(int resets) {
    SimEnvConfig config{};
    std::vector<std::string> map_files = spc::list_map_files(config);
    spc::preload_map_cache(config, map_files);
    const size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows, 1);
    spc::DriveWorker *worker = spc::drive_worker_create(
        config, map_files, 42, std::nullopt,
        SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(), truncations.data(),
                        masks.data()});
    Geometry geometry;
    LightStats light_stats;
    for (int reset = 0; reset < resets; ++reset) {
        spc::drive_worker_reset(*worker, 100 + static_cast<uint64_t>(reset));
        if (reset == 0) light_stats.add(worker->vec_env);
        for (int env_idx = 0; env_idx < sim_vec_env_count(worker->vec_env); ++env_idx) {
            for (int agent = 0; agent < sim_vec_env_agent_count(worker->vec_env, env_idx); ++agent) {
                SimTestAgentState state{};
                SimTestAgentGoals goals{};
                sim_test_agent_state(worker->vec_env, env_idx, agent, &state);
                sim_test_agent_goals(worker->vec_env, env_idx, agent, &goals);
                geometry.add(goals, state.x, state.y, config.num_goals);
            }
        }
    }
    std::println("self-play: {} agents per reset on {} maps, {} resets", config.num_agents, map_files.size(), resets);
    geometry.print("self-play, at the reset");
    light_stats.print("self-play, the maps of the first reset's sub-environments");
    spc::drive_worker_destroy(worker);
    spc::release_map_cache(config, map_files);
    return 0;
}

// Where the ego's footprint segment (rear clearance point to front edge, as drive.h check_red_light_footprint
// builds it) crosses a stop line: crosses (in the line's travel direction) and the distance along the line from its
// middle; half_length the line's.
struct Crossing {
    bool crosses = false;
    double lateral_m = 0.0, half_length_m = 0.0, distance_m = 0.0;
};

Crossing crossing_of(const SimTestTrafficControl &light, const SimTestAgentState &ego, double front_margin_m) {
    Crossing crossing;
    const double line_dx = light.stop_line[3] - light.stop_line[0], line_dy = light.stop_line[4] - light.stop_line[1];
    const double line_length = std::hypot(line_dx, line_dy);
    if (line_length <= 0.0) return crossing;
    double along_x = -line_dy / line_length, along_y = line_dx / line_length;
    if (along_x * std::cos(light.heading) + along_y * std::sin(light.heading) < 0.0) {
        along_x = -along_x;
        along_y = -along_y;
    }
    const double mid_x = 0.5 * (light.stop_line[0] + light.stop_line[3]);
    const double mid_y = 0.5 * (light.stop_line[1] + light.stop_line[4]);
    crossing.half_length_m = 0.5 * line_length;
    crossing.distance_m = std::hypot(ego.x - mid_x, ego.y - mid_y);
    const double front = 0.5 * ego.length + front_margin_m, rear = 0.5 * ego.length + kTailClearanceM;
    const double front_x = ego.x + front * ego.cos_heading, front_y = ego.y + front * ego.sin_heading;
    const double rear_x = ego.x - rear * ego.cos_heading, rear_y = ego.y - rear * ego.sin_heading;
    const double s_a = (rear_x - mid_x) * along_x + (rear_y - mid_y) * along_y;
    const double s_b = (front_x - mid_x) * along_x + (front_y - mid_y) * along_y;
    if (!(s_a < 0.0 && s_b >= 0.0)) return crossing;
    const double fraction = s_a / (s_a - s_b);
    const double cross_x = rear_x + fraction * (front_x - rear_x), cross_y = rear_y + fraction * (front_y - rear_y);
    crossing.crosses = true;
    crossing.lateral_m = std::fabs((cross_x - mid_x) * along_y - (cross_y - mid_y) * along_x);
    return crossing;
}

bool heading_within_90(double ego_heading, double light_heading) {
    return std::fabs(wrapped(ego_heading - light_heading)) < 0.5 * M_PI;
}

// One violation as it happened, completed when its episode ends.
struct RedLightEvent {
    std::string city, scenario;
    int step = 0;              // the episode's step of the violation
    int previous_state = -1;   // the fired light's state a step before
    double lateral_m = 0.0, half_length_m = 0.0, speed = 0.0;
    bool other_green = false;  // another light whose own line the footprint crosses (no extension) is green or yellow
    bool other_red_on_line = false;  // another red light whose own line it crosses
    int fired_lane_count = 0;
    std::vector<int> fired_lanes, green_lanes;  // controlled lanes of the fired light and of the green or yellow ones
    // completed at the episode's end
    bool lane_in_fired = false, lane_in_green = false, stopped_before = false;
    double min_speed_before = 0.0, turn_deg = 0.0;
    bool fired_on_route = false;  // a lane the fired light controls is on the ego's route (its logged path)
    bool green_on_route = false;  // a lane a green or yellow light controls is on it
};

// One sub-environment's episode: the ego's track and the events of the episode.
struct RedLightEpisode {
    std::vector<SimTestAgentState> track;
    std::vector<int> lanes;
    std::vector<RedLightEvent> events;
    bool violated = false;  // a step of the episode counted a violation (the ego stops there)
};

void complete(RedLightEvent &event, const RedLightEpisode &episode) {
    const int steps = static_cast<int>(episode.track.size());
    const int at = std::min(event.step, steps - 1);
    double min_speed = 1e9;
    for (int step = std::max(0, at - 20); step < at; ++step) min_speed = std::min(min_speed, static_cast<double>(episode.track[static_cast<size_t>(step)].speed));
    event.min_speed_before = at > 0 ? min_speed : event.speed;
    event.stopped_before = event.min_speed_before < 0.5;
    const int later = std::min(at + 15, steps - 1);
    const auto heading_of = [&](int step) {
        const SimTestAgentState &state = episode.track[static_cast<size_t>(step)];
        return std::atan2(static_cast<double>(state.sin_heading), static_cast<double>(state.cos_heading));
    };
    event.turn_deg = wrapped(heading_of(later) - heading_of(at)) * 180.0 / M_PI;
    for (int step = std::max(0, at - 5); step <= std::min(at + 15, steps - 1); ++step) {
        const int lane = episode.lanes[static_cast<size_t>(step)];
        if (lane < 0) continue;
        event.lane_in_fired |= std::find(event.fired_lanes.begin(), event.fired_lanes.end(), lane) != event.fired_lanes.end();
        event.lane_in_green |= std::find(event.green_lanes.begin(), event.green_lanes.end(), lane) != event.green_lanes.end();
    }
}

int run_red_lights(const char *store_dir, int episodes, int list_count, int red_light_rule) {
    constexpr int kRows = 64;
    SimEnvConfig self_play{};
    self_play.num_agents = kRows;
    spc::ReplaySettings settings;
    settings.store_dir = store_dir;
    settings.retire_at_route_end = true;
    settings.ego_follows_log = true;
    settings.red_light_rule = red_light_rule;
    spc::ReplaySource *source = spc::replay_source_open(self_play, settings);
    std::println("{}", spc::describe_replay_source(*source));
    std::println("the ego replays its log; the goal at a route's end ends the episode");
    const SimEnvConfig &config = source->env_config;
    const double front_margin_m = config.red_light_train_front_margin_m;
    const size_t rows = static_cast<size_t>(config.num_agents);
    std::vector<float> observations(rows * static_cast<size_t>(spc::observation_layout(config).row_float_count));
    std::vector<float> actions(rows * 2, 0.0f), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows);
    spc::TapeWorker *worker = spc::tape_worker_create(
        *source, 2026, SimAgentBuffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                                       truncations.data(), masks.data()});
    spc::tape_worker_reset(*worker, std::nullopt);
    {
        LightStats light_stats;
        light_stats.add(worker->vec_env);
        light_stats.print("log replay, the scenes of the first reset");
    }
    std::vector<RedLightEpisode> running(rows);
    std::vector<bool> resetting(rows, false);
    std::vector<SimTestTrafficControl> controls(4096);
    std::vector<RedLightEvent> done;
    int ended = 0, with_violation = 0;
    std::vector<std::pair<std::string, int>> city_episodes;  // episodes per city
    const auto count_city = [&](const std::string &city, int amount) {
        for (auto &[name, count] : city_episodes) {
            if (name == city) {
                count += amount;
                return;
            }
        }
        city_episodes.emplace_back(city, amount);
    };
    while (ended < episodes) {
        SimLogValues log{};
        SimTapeStats stats{};
        spc::tape_worker_step(*worker, &log, &stats);
        for (size_t row = 0; row < rows; ++row) {
            const int env_idx = static_cast<int>(row);
            RedLightEpisode &episode = running[row];
            if (resetting[row]) {  // the step was the reset of a new scenario
                resetting[row] = false;
                episode = RedLightEpisode{};
                continue;
            }
            SimTestAgentState ego{};
            SimTestAgentLights lights{};
            sim_test_agent_state(worker->vec_env, env_idx, 0, &ego);
            sim_test_agent_lights(worker->vec_env, env_idx, 0, &lights);
            episode.track.push_back(ego);
            episode.lanes.push_back(lights.current_lane_idx);
            // a violation: the step counted one, by the rule's own check (the ego stops there, and its latch holds the
            // light it counted)
            const bool violation = lights.red_light_violation != 0 && !episode.violated && lights.red_light_latched_idx >= 0;
            episode.violated |= lights.red_light_violation != 0;
            if (violation) {
                const int count = std::min(sim_test_traffic_controls(worker->vec_env, env_idx, controls.data(),
                                                                     static_cast<int>(controls.size())),
                                           static_cast<int>(controls.size()));
                SimReplayScenario scenario{};
                sim_vec_env_replay_scenario(worker->vec_env, env_idx, &scenario);
                RedLightEvent event;
                event.city = scenario.map_name != nullptr ? scenario.map_name : "?";
                event.scenario = scenario.scenario_id != nullptr ? scenario.scenario_id : "?";
                event.step = static_cast<int>(episode.track.size()) - 1;
                event.speed = ego.speed;
                const SimTestTrafficControl &fired = controls[static_cast<size_t>(lights.red_light_latched_idx)];
                event.previous_state = fired.previous_state;
                const Crossing at = crossing_of(fired, ego, front_margin_m);
                event.lateral_m = at.lateral_m;
                event.half_length_m = at.half_length_m;
                event.fired_lane_count = fired.controlled_lane_count;
                event.fired_lanes.assign(fired.controlled_lanes,
                                         fired.controlled_lanes + std::min(fired.controlled_lane_count,
                                                                           SIM_TEST_CONTROLLED_LANE_CAPACITY));
                const int *route_begin = lights.route;
                const int *route_end = route_begin + std::min(lights.route_length, SIM_TEST_ROUTE_CAPACITY);
                const auto on_route = [&](const int *lanes, int lane_count) {
                    for (int k = 0; k < std::min(lane_count, SIM_TEST_CONTROLLED_LANE_CAPACITY); ++k) {
                        if (std::find(route_begin, route_end, lanes[k]) != route_end) return true;
                    }
                    return false;
                };
                event.fired_on_route = on_route(fired.controlled_lanes, fired.controlled_lane_count);
                for (int other = 0; other < count; ++other) {
                    const SimTestTrafficControl &light = controls[static_cast<size_t>(other)];
                    if (other == lights.red_light_latched_idx || light.type != kTypeLight) continue;
                    if (light.state == kStateGreen || light.state == kStateYellow) {
                        event.green_lanes.insert(event.green_lanes.end(), light.controlled_lanes,
                                                 light.controlled_lanes + std::min(light.controlled_lane_count,
                                                                                   SIM_TEST_CONTROLLED_LANE_CAPACITY));
                        event.green_on_route |= on_route(light.controlled_lanes, light.controlled_lane_count);
                    }
                    const Crossing on = crossing_of(light, ego, front_margin_m);
                    if (!on.crosses || on.lateral_m > on.half_length_m || on.distance_m > kTriggerDistanceM
                        || !heading_within_90(ego.heading, light.heading)) {
                        continue;
                    }
                    event.other_green |= light.state == kStateGreen || light.state == kStateYellow;
                    event.other_red_on_line |= light.state == kStateRed;
                }
                episode.events.push_back(event);
            }
            if (truncations[row] != 0 || terminals[row] != 0) {
                SimReplayScenario scenario{};
                sim_vec_env_replay_scenario(worker->vec_env, env_idx, &scenario);
                count_city(scenario.map_name != nullptr ? scenario.map_name : "?", 1);
                ++ended;
                with_violation += !episode.events.empty();
                for (RedLightEvent &event : episode.events) {
                    complete(event, episode);
                    done.push_back(event);
                }
                resetting[row] = true;
            }
        }
    }
    {
        // the scenes repeat (the logged ego plays a scene the same way every time): each scene's violation once
        std::vector<RedLightEvent> distinct;
        for (const RedLightEvent &event : done) {
            bool seen = false;
            for (const RedLightEvent &kept : distinct) seen |= kept.scenario == event.scenario && kept.step == event.step;
            if (!seen) distinct.push_back(event);
        }
        int extension = 0, shared_line = 0, own_moving = 0, own_slow = 0, unexplained = 0;
        for (const RedLightEvent &e : distinct) {
            if (e.lateral_m > e.half_length_m) {
                ++extension;  // on the 15 m beyond the line's ends
            } else if (e.other_green || (!e.fired_on_route && e.green_on_route)) {
                ++shared_line;  // on the line, but a green light covers the spot or governs the ego's route
            } else if (e.fired_on_route) {
                (e.speed < 2.0 ? own_slow : own_moving) += 1;  // the light of the ego's route, nothing green
            } else {
                ++unexplained;  // on the line, neither it nor a green light governs the route
            }
        }
        const double count = std::max<double>(static_cast<double>(distinct.size()), 1.0);
        std::println("distinct violations: {}; on the 15 m beyond the line's ends: {} ({:.0f} %); on the line, but a "
                     "green or yellow light covers the spot or governs the route: {} ({:.0f} %); the red light of the "
                     "ego's route, below 2 m/s (standing at or creeping over the line): {} ({:.0f} %); the same, "
                     "moving: {} ({:.0f} %); on the line of a light that governs neither the route nor is green: {} "
                     "({:.0f} %)",
                     distinct.size(), extension, 100.0 * extension / count, shared_line, 100.0 * shared_line / count,
                     own_slow, 100.0 * own_slow / count, own_moving, 100.0 * own_moving / count, unexplained,
                     100.0 * unexplained / count);
        int at_start = 0;
        for (const RedLightEvent &e : distinct) at_start += e.step <= 1;
        std::println("distinct violations in the first two steps of an episode (the scene starts with the ego on the "
                     "line): {}", at_start);
    }
    const double violations = static_cast<double>(done.size());
    const auto share = [&](auto &&predicate) {
        int hits = 0;
        for (const RedLightEvent &event : done) hits += predicate(event) ? 1 : 0;
        return std::format("{} ({:.1f} %)", hits, 100.0 * hits / std::max(violations, 1.0));
    };
    std::println("rule: {}", red_light_rule == SIM_RED_LIGHT_RULE_LANES ? "by lane" : "by line (the reference)");
    std::println("{} episodes, {} with a red-light violation ({:.2f} %), {} violations", ended, with_violation,
                 100.0 * with_violation / std::max(ended, 1), done.size());
    std::string cities;
    for (const auto &[name, count] : city_episodes) {
        int city_violations = 0;
        for (const RedLightEvent &event : done) city_violations += event.city == name;
        cities += std::format(" {}: {} violations in {} episodes;", name, city_violations, count);
    }
    std::println("by city:{}", cities);
    std::println("where the footprint crosses the fired light's line: on the line {}, on the 15 m beyond its ends {}",
                 share([](const RedLightEvent &e) { return e.lateral_m <= e.half_length_m; }),
                 share([](const RedLightEvent &e) { return e.lateral_m > e.half_length_m; }));
    std::println("another light whose own line the footprint crosses is green or yellow: {}; another red one: {}",
                 share([](const RedLightEvent &e) { return e.other_green; }),
                 share([](const RedLightEvent &e) { return e.other_red_on_line; }));
    std::println("the fired light controls no lane: {}; the ego's lanes (5 steps before to 15 after) are among its "
                 "controlled lanes: {}; among a green or yellow light's: {}; among neither: {}",
                 share([](const RedLightEvent &e) { return e.fired_lane_count == 0; }),
                 share([](const RedLightEvent &e) { return e.lane_in_fired; }),
                 share([](const RedLightEvent &e) { return e.lane_in_green; }),
                 share([](const RedLightEvent &e) { return !e.lane_in_fired && !e.lane_in_green; }));
    std::println("the fired light controls a lane of the ego's route (its logged path): {}; a green or yellow light "
                 "does: {}; on the route and on its own line (no extension), no green light for the spot: {}",
                 share([](const RedLightEvent &e) { return e.fired_on_route; }),
                 share([](const RedLightEvent &e) { return e.green_on_route; }),
                 share([](const RedLightEvent &e) {
                     return e.fired_on_route && e.lateral_m <= e.half_length_m && !e.other_green;
                 }));
    {
        std::vector<std::string> keys;  // the scenes repeat: each scene's events once
        for (const RedLightEvent &e : done) keys.push_back(std::format("{}/{}", e.scenario, e.step));
        std::sort(keys.begin(), keys.end());
        std::println("distinct violations (scenario and step): {} in {} scenes",
                     std::unique(keys.begin(), keys.end()) - keys.begin(), [&] {
                         std::vector<std::string> scenes;
                         for (const RedLightEvent &e : done) scenes.push_back(e.scenario);
                         std::sort(scenes.begin(), scenes.end());
                         return std::unique(scenes.begin(), scenes.end()) - scenes.begin();
                     }());
    }
    std::println("the fired light a step before: yellow {}, red {}, green {}, other {}",
                 share([](const RedLightEvent &e) { return e.previous_state == kStateYellow; }),
                 share([](const RedLightEvent &e) { return e.previous_state == kStateRed; }),
                 share([](const RedLightEvent &e) { return e.previous_state == kStateGreen; }),
                 share([](const RedLightEvent &e) {
                     return e.previous_state != kStateYellow && e.previous_state != kStateRed && e.previous_state != kStateGreen;
                 }));
    std::println("the ego stands (below 0.5 m/s) at the step: {}; it had stopped in the 6 s before: {}",
                 share([](const RedLightEvent &e) { return e.speed < 0.5; }),
                 share([](const RedLightEvent &e) { return e.stopped_before; }));
    std::println("its heading in the next 4.5 s: left turn (> 30 deg) {}, straight {}, right turn (< -30 deg) {}; right "
                 "after a stop {}",
                 share([](const RedLightEvent &e) { return e.turn_deg > 30.0; }),
                 share([](const RedLightEvent &e) { return std::fabs(e.turn_deg) <= 30.0; }),
                 share([](const RedLightEvent &e) { return e.turn_deg < -30.0; }),
                 share([](const RedLightEvent &e) { return e.turn_deg < -30.0 && e.stopped_before; }));
    std::println("the first {} violations: city, scenario, step, lateral / half-length m, a step before, other green, "
                 "speed, min speed before, turn deg, lanes: fired (count) in-fired in-green",
                 std::min<size_t>(static_cast<size_t>(list_count), done.size()));
    for (size_t index = 0; index < done.size() && index < static_cast<size_t>(list_count); ++index) {
        const RedLightEvent &e = done[index];
        const size_t slash = e.city.rfind('/');
        std::println("  {} {} step {:2}: {:5.1f} / {:4.1f}  before {}  other green {}  {:4.1f} m/s  min {:4.1f}  "
                     "turn {:6.1f}  lanes ({}) {} {}  route: fired {} green {}",
                     slash == std::string::npos ? e.city : e.city.substr(slash + 1), e.scenario.substr(0, 8), e.step,
                     e.lateral_m, e.half_length_m, e.previous_state, e.other_green ? 1 : 0, e.speed,
                     e.min_speed_before, e.turn_deg, e.fired_lane_count, e.lane_in_fired ? 1 : 0,
                     e.lane_in_green ? 1 : 0, e.fired_on_route ? 1 : 0, e.green_on_route ? 1 : 0);
    }
    spc::tape_worker_destroy(worker);
    spc::replay_source_close(source);
    return 0;
}

// ---- selfplay_redlights: both rules on the same self-play drives ----------------------------------------------------
constexpr int kAuditHistory = 64;  // steps of a track and of the lights' states kept (6.4 s of 0.1 s steps)
constexpr int64_t kMatchSteps = 30;  // the other rule's violation of the same agent and light within 3 s is the same one

const char *state_name(int state) {
    return state == kStateRed ? "red" : state == kStateYellow ? "yellow" : state == kStateGreen ? "green" : "none";
}

// A violation as one rule counted it.
struct AuditViolation {
    bool by_lane = false;
    int env_idx = 0, agent = 0, light = -1;
    int64_t step = 0;
    bool first_in_episode = false;      // the agent's first by this rule in its episode (a training stops it there)
    SimTestRedLightRelation at{};       // the agent to the fired light at the step
    bool undecided_before = false;      // by lane: the rule held the light undecided: the movement past the line counted
    int held_before = 0;                // by lane: the lights it held before the step, judged or undecided
    int lane = -1, lane_before = -1;    // by lane: the agent's lane at the step and before it
    double speed = 0.0;
    int crossed_ago = -1;               // steps since the centre crossed the fired light's line (-1: not in the track)
    int state_at_crossing = -1;         // the fired light's state then
    bool matched = false;               // the other rule counted the same agent and light within kMatchSteps
    int lane_at = -1;                   // the agent's lane at the step
    int passed_state = -1;              // the light's state when the agent's centre next passed its line, within 10 s
    int passed_after = -1;              // and after how many steps (-1: it did not)
    bool other_way = false;             // by line: the other rule counted the agent in this episode, another light or later
};

// An agent: its last positions, and by lane the lights the rule held (SimTestAgentLights) and its lane after the last step.
struct AuditAgent {
    std::array<float, kAuditHistory> x{}, y{};
    int filled = 0;
    std::vector<int> lines_by_lane;
    int lane_by_lane = -1;
    bool counted_by_line = false, counted_by_lane = false;  // in this episode
    int watched = -1;  // its first violation by line in this episode (violations[watched]), followed to see what it does next
};

// A sub-environment: its agents, its traffic controls and their states over the last kAuditHistory steps.
constexpr int kAuditControlCapacity = 4096;
struct AuditEnv {
    std::vector<AuditAgent> agents;
    std::vector<SimTestTrafficControl> controls = std::vector<SimTestTrafficControl>(kAuditControlCapacity);
    int control_count = 0;
    std::vector<int8_t> states;  // [kAuditHistory][control_count], slot step % kAuditHistory
    int last_timestep = -1;
};

uint64_t splitmix64(uint64_t value) {
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

// Steps since the agent's centre last crossed the light's stop line in the light's direction, within the line's
// length plus the reference's 15 m beyond either end, in the kept track; -1 if it did not.
int crossed_ago(const AuditAgent &agent, int64_t step, const SimTestTrafficControl &light) {
    const double line_dx = light.stop_line[3] - light.stop_line[0], line_dy = light.stop_line[4] - light.stop_line[1];
    const double length = std::hypot(line_dx, line_dy);
    if (length <= 0.0) return -1;
    double along_x = -line_dy / length, along_y = line_dx / length;
    if (along_x * std::cos(light.heading) + along_y * std::sin(light.heading) < 0.0) {
        along_x = -along_x;
        along_y = -along_y;
    }
    const double mid_x = 0.5 * (light.stop_line[0] + light.stop_line[3]);
    const double mid_y = 0.5 * (light.stop_line[1] + light.stop_line[4]);
    const auto along = [&](size_t slot) { return (agent.x[slot] - mid_x) * along_x + (agent.y[slot] - mid_y) * along_y; };
    for (int ago = 0; ago + 1 < agent.filled; ++ago) {
        const size_t now = static_cast<size_t>((step - ago) % kAuditHistory);
        const size_t before = static_cast<size_t>((step - ago - 1) % kAuditHistory);
        const double s_now = along(now), s_before = along(before);
        if (!(s_before <= 0.0 && s_now > 0.0)) continue;
        const double fraction = s_before / (s_before - s_now);
        const double cross_x = agent.x[before] + fraction * (agent.x[now] - agent.x[before]);
        const double cross_y = agent.y[before] + fraction * (agent.y[now] - agent.y[before]);
        const double lateral = std::fabs((cross_x - mid_x) * along_y - (cross_y - mid_y) * along_x);
        if (lateral <= 0.5 * length + 15.0) return ago;
    }
    return -1;
}

int run_self_play_red_lights(int64_t steps, const std::string &run_dir, int list_count) {
    SimEnvConfig config{};
    std::optional<spc::CosimPolicy> policy;
    if (!run_dir.empty()) {
        auto settings = spc::config_load_run_settings(run_dir);
        if (!settings) {
            std::println(stderr, "replay_audit: {}", settings.error());
            return 1;
        }
        config = settings->config.env;
        auto loaded = spc::cosim_policy_load(settings->config, spc::observation_layout(config),
                                             run_dir + "/final_model.safetensors");
        if (!loaded) {
            std::println(stderr, "replay_audit: {}", loaded.error());
            return 1;
        }
        policy = std::move(*loaded);
        std::println("the agents: the policy of {} on the CPU, actions sampled from its probabilities; env config {}",
                     run_dir, settings->path);
    } else {
        std::println("the agents: uniformly random discrete actions; the default env config");
    }
    // the step checks no red light, so that the two workers drive alike; each rule's check runs after the step
    // (sim_test_check_red_light), and a violation stops no one
    config.disable_red_light_infractions = true;
    std::vector<std::string> map_files = spc::list_map_files(config);
    spc::preload_map_cache(config, map_files);
    const size_t rows = static_cast<size_t>(config.num_agents);
    const size_t row_floats = static_cast<size_t>(spc::observation_layout(config).row_float_count);
    const int action_count = sim_discrete_action_count();
    std::vector<float> action_table(static_cast<size_t>(action_count) * 2);
    sim_discrete_action_table(action_table.data());

    // worker 0 by line (the reference's rule), worker 1 by lane; the same seed, the same actions
    struct Buffers {
        std::vector<float> observations, actions, rewards;
        std::vector<unsigned char> terminals, truncations, masks;
    };
    std::array<Buffers, 2> buffers;
    std::array<spc::DriveWorker *, 2> workers{};
    for (int w = 0; w < 2; ++w) {
        Buffers &b = buffers[static_cast<size_t>(w)];
        b.observations.assign(rows * row_floats, 0.0f);
        b.actions.assign(rows * 2, 0.0f);
        b.rewards.assign(rows, 0.0f);
        b.terminals.assign(rows, 0);
        b.truncations.assign(rows, 0);
        b.masks.assign(rows, 1);
        workers[static_cast<size_t>(w)] = spc::drive_worker_create(
            config, map_files, 42, std::nullopt,
            SimAgentBuffers{b.observations.data(), b.actions.data(), b.rewards.data(), b.terminals.data(),
                            b.truncations.data(), b.masks.data()},
            nullptr, false, std::nullopt, w == 0 ? SIM_RED_LIGHT_RULE_LINES : SIM_RED_LIGHT_RULE_LANES);
        spc::drive_worker_reset(*workers[static_cast<size_t>(w)], 4242);
    }
    SimVecEnv *by_line = workers[0]->vec_env;
    SimVecEnv *by_lane = workers[1]->vec_env;

    const unsigned thread_count = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    std::vector<spc::CosimPolicyOutput> outputs(thread_count);
    std::vector<AuditEnv> envs;
    std::vector<AuditViolation> violations;
    int64_t agent_episodes = 0, with_line = 0, with_lane = 0, divergent = 0;
    int most_held = 0;  // the most lights the rule by lane held for an agent at once (RED_LIGHT_LINE_CAPACITY 16)
    const auto finish_episodes = [&](std::vector<AuditEnv> &finished) {
        for (const AuditEnv &env : finished) {
            for (const AuditAgent &agent : env.agents) {
                ++agent_episodes;
                with_line += agent.counted_by_line;
                with_lane += agent.counted_by_lane;
            }
        }
    };
    for (int64_t step = 0; step < steps; ++step) {
        // the actions, from the by-line worker's observations (the two workers' drives are the same)
        std::vector<float> &actions = buffers[0].actions;
        if (policy) {
            std::vector<std::thread> threads;
            for (unsigned t = 0; t < thread_count; ++t) {
                threads.emplace_back([&, t] {
                    for (size_t row = t; row < rows; row += thread_count) {
                        spc::cosim_policy_forward(*policy,
                                                  std::span<const float>(buffers[0].observations.data() + row * row_floats,
                                                                         row_floats),
                                                  false, outputs[t]);
                        const double u = static_cast<double>(splitmix64((static_cast<uint64_t>(step) << 20) ^ row) >> 11)
                                         * 0x1.0p-53;
                        double cumulative = 0.0;
                        int choice = action_count - 1;
                        for (int k = 0; k < action_count; ++k) {
                            cumulative += outputs[t].probs[static_cast<size_t>(k)];
                            if (u < cumulative) {
                                choice = k;
                                break;
                            }
                        }
                        actions[row * 2] = action_table[static_cast<size_t>(choice) * 2];
                        actions[row * 2 + 1] = action_table[static_cast<size_t>(choice) * 2 + 1];
                    }
                });
            }
            for (std::thread &thread : threads) thread.join();
        } else {
            for (size_t row = 0; row < rows; ++row) {
                const int choice = static_cast<int>(splitmix64((static_cast<uint64_t>(step) << 20) ^ row)
                                                    % static_cast<uint64_t>(action_count));
                actions[row * 2] = action_table[static_cast<size_t>(choice) * 2];
                actions[row * 2 + 1] = action_table[static_cast<size_t>(choice) * 2 + 1];
            }
        }
        buffers[1].actions = actions;
        SimLogValues log{};
        spc::drive_worker_step(*workers[0], &log);
        spc::drive_worker_step(*workers[1], &log);

        // a new layout of sub-environments (the resample, or the first step): every episode so far ends
        const int env_count = sim_vec_env_count(by_line);
        bool new_layout = static_cast<int>(envs.size()) != env_count;
        for (int e = 0; !new_layout && e < env_count; ++e) {
            new_layout = static_cast<int>(envs[static_cast<size_t>(e)].agents.size()) != sim_vec_env_agent_count(by_line, e);
        }
        if (new_layout) {
            finish_episodes(envs);
            envs.assign(static_cast<size_t>(env_count), AuditEnv{});
            for (int e = 0; e < env_count; ++e) {
                envs[static_cast<size_t>(e)].agents.assign(static_cast<size_t>(sim_vec_env_agent_count(by_line, e)), AuditAgent{});
            }
        }
        for (int e = 0; e < env_count; ++e) {
            AuditEnv &env = envs[static_cast<size_t>(e)];
            SimTestAgentLights first{};
            sim_test_agent_lights(by_line, e, 0, &first);
            if (first.timestep < env.last_timestep) {  // the sub-environment's episode ended: its reset
                std::vector<AuditEnv> ended(1, env);
                finish_episodes(ended);
                for (AuditAgent &agent : env.agents) agent = AuditAgent{};
            }
            env.last_timestep = first.timestep;
            const int count = std::min(sim_test_traffic_controls(by_line, e, env.controls.data(), kAuditControlCapacity),
                                       kAuditControlCapacity);
            if (count != env.control_count) {  // a sub-environment's map is fixed: this is its first step
                env.control_count = count;
                env.states.assign(static_cast<size_t>(kAuditHistory) * static_cast<size_t>(count), -1);
            }
            const size_t slot = static_cast<size_t>(step % kAuditHistory);
            for (int i = 0; i < count; ++i) {
                env.states[slot * static_cast<size_t>(count) + static_cast<size_t>(i)] =
                    static_cast<int8_t>(env.controls[static_cast<size_t>(i)].state);
            }
            const auto state_at = [&](int light, int ago) {
                const size_t past = static_cast<size_t>((step - ago) % kAuditHistory);
                return static_cast<int>(env.states[past * static_cast<size_t>(count) + static_cast<size_t>(light)]);
            };
            for (int a = 0; a < static_cast<int>(env.agents.size()); ++a) {
                AuditAgent &agent = env.agents[static_cast<size_t>(a)];
                SimTestAgentState line_state{}, lane_state{};
                sim_test_agent_state(by_line, e, a, &line_state);
                sim_test_agent_state(by_lane, e, a, &lane_state);
                divergent += line_state.x != lane_state.x || line_state.y != lane_state.y;
                agent.x[slot] = line_state.x;
                agent.y[slot] = line_state.y;
                agent.filled = std::min(agent.filled + 1, kAuditHistory);
                const std::array<int, 2> counted_now = {sim_test_check_red_light(by_line, e, a),
                                                        sim_test_check_red_light(by_lane, e, a)};
                SimTestAgentLights line_lights{}, lane_lights{};
                sim_test_agent_lights(by_line, e, a, &line_lights);
                sim_test_agent_lights(by_lane, e, a, &lane_lights);
                for (int rule = 0; rule < 2; ++rule) {
                    const SimTestAgentLights &lights = rule == 0 ? line_lights : lane_lights;
                    if (counted_now[static_cast<size_t>(rule)] == 0) continue;
                    AuditViolation v;
                    v.by_lane = rule == 1;
                    v.env_idx = e;
                    v.agent = a;
                    v.light = lights.red_light_latched_idx;
                    v.step = step;
                    bool &counted = v.by_lane ? agent.counted_by_lane : agent.counted_by_line;
                    v.first_in_episode = !counted;
                    counted = true;
                    v.speed = line_state.speed;
                    v.lane_at = line_lights.current_lane_idx;
                    if (!v.by_lane && v.first_in_episode) agent.watched = static_cast<int>(violations.size());
                    sim_test_red_light_relation(rule == 0 ? by_line : by_lane, e, a, v.light, &v.at);
                    if (v.light >= 0 && v.light < count) {
                        v.crossed_ago = crossed_ago(agent, step, env.controls[static_cast<size_t>(v.light)]);
                        if (v.crossed_ago >= 0) v.state_at_crossing = state_at(v.light, v.crossed_ago);
                    }
                    if (v.by_lane) {
                        v.undecided_before = std::ranges::find(agent.lines_by_lane, -(v.light + 1)) != agent.lines_by_lane.end();
                        v.held_before = static_cast<int>(agent.lines_by_lane.size());
                        v.lane = lane_lights.current_lane_idx;
                        v.lane_before = agent.lane_by_lane;
                    }
                    violations.push_back(v);
                }
                agent.lines_by_lane.assign(lane_lights.red_light_lines,
                                           lane_lights.red_light_lines + lane_lights.red_light_line_count);
                most_held = std::max(most_held, lane_lights.red_light_line_count);
                agent.lane_by_lane = lane_lights.current_lane_idx;
                if (agent.watched >= 0) {
                    AuditViolation &watched = violations[static_cast<size_t>(agent.watched)];
                    watched.other_way |= agent.counted_by_lane;
                    if (watched.passed_after < 0 && step - watched.step <= 100 && watched.light < count
                        && crossed_ago(agent, step, env.controls[static_cast<size_t>(watched.light)]) == 0) {
                        watched.passed_state = state_at(watched.light, 0);
                        watched.passed_after = static_cast<int>(step - watched.step);
                    }
                }
            }
        }
    }
    finish_episodes(envs);  // the episodes still running count as they stand
    spc::drive_worker_destroy(workers[0]);
    spc::drive_worker_destroy(workers[1]);
    spc::release_map_cache(config, map_files);

    // the same violation by both rules: same sub-environment layout slot, agent and light, within kMatchSteps
    for (AuditViolation &v : violations) {
        for (const AuditViolation &other : violations) {
            if (other.by_lane != v.by_lane && other.env_idx == v.env_idx && other.agent == v.agent
                && other.light == v.light && std::llabs(other.step - v.step) <= kMatchSteps) {
                v.matched = true;
                break;
            }
        }
    }
    const auto count_if = [&](auto &&predicate) {
        int64_t hits = 0;
        for (const AuditViolation &v : violations) hits += predicate(v) ? 1 : 0;
        return hits;
    };
    std::println("{} steps, {} agent-episodes (the last ones partly played); drives that differ between the two "
                 "workers: {} agent-steps", steps, agent_episodes, divergent);
    std::println("agent-episodes with a violation: by line {} ({:.4f}), by lane {} ({:.4f}); by lane an agent holds up to {} "
                 "lights at once",
                 with_line, static_cast<double>(with_line) / std::max<int64_t>(agent_episodes, 1), with_lane,
                 static_cast<double>(with_lane) / std::max<int64_t>(agent_episodes, 1), most_held);
    for (int rule = 0; rule < 2; ++rule) {
        const bool lane = rule == 1;
        const int64_t all = count_if([&](const AuditViolation &v) { return v.by_lane == lane && v.first_in_episode; });
        const int64_t alone = count_if([&](const AuditViolation &v) { return v.by_lane == lane && v.first_in_episode && !v.matched; });
        std::println("{}: {} first violations of an agent-episode, {} of them not counted by the other rule",
                     lane ? "by lane" : "by line", all, alone);
    }
    // what the violations that only one rule counts look like (an agent-episode's first; a training stops it there)
    for (int rule = 0; rule < 2; ++rule) {
        const bool lane = rule == 1;
        std::vector<const AuditViolation *> alone;
        for (const AuditViolation &v : violations) {
            if (v.by_lane == lane && v.first_in_episode && !v.matched) alone.push_back(&v);
        }
        const double n = std::max<double>(static_cast<double>(alone.size()), 1.0);
        const auto share = [&](auto &&predicate) {
            int64_t hits = 0;
            for (const AuditViolation *v : alone) hits += predicate(*v) ? 1 : 0;
            return std::format("{} ({:.0f} %)", hits, 100.0 * static_cast<double>(hits) / n);
        };
        std::println("\nonly {}: {} violations", lane ? "by lane" : "by line", alone.size());
        std::println("  heading against the light's: within 90 deg {}, 90 deg or more (driving against its direction) {}",
                     share([](const AuditViolation &v) { return std::fabs(v.at.heading_diff) < 0.5 * M_PI; }),
                     share([](const AuditViolation &v) { return std::fabs(v.at.heading_diff) >= 0.5 * M_PI; }));
        std::println("  the centre crossed the light's line in the 6.4 s before: on red {}, on yellow {}, on green {}, "
                     "not at all {}",
                     share([](const AuditViolation &v) { return v.crossed_ago >= 0 && v.state_at_crossing == kStateRed; }),
                     share([](const AuditViolation &v) { return v.crossed_ago >= 0 && v.state_at_crossing == kStateYellow; }),
                     share([](const AuditViolation &v) { return v.crossed_ago >= 0 && v.state_at_crossing == kStateGreen; }),
                     share([](const AuditViolation &v) { return v.crossed_ago < 0; }));
        std::println("  the agent to the light: on one of its movement lanes {}, fits one {}, its centre past the line "
                     "{}, beyond the line's ends {}, standing (below 0.5 m/s) {}",
                     share([](const AuditViolation &v) { return v.at.on != 0; }),
                     share([](const AuditViolation &v) { return v.at.fits != 0; }),
                     share([](const AuditViolation &v) { return v.at.past != 0; }),
                     share([](const AuditViolation &v) { return v.at.lateral_m > v.at.half_length_m; }),
                     share([](const AuditViolation &v) { return v.speed < 0.5; }));
        if (!lane) {
            std::println("  within 10 s its centre passes the line on red {}, on yellow {}, on green {}, not at all {}; by lane the "
                         "agent counts later in its episode or for another light {}; it passes on red and never counts by lane {}",
                         share([](const AuditViolation &v) { return v.passed_after >= 0 && v.passed_state == kStateRed; }),
                         share([](const AuditViolation &v) { return v.passed_after >= 0 && v.passed_state == kStateYellow; }),
                         share([](const AuditViolation &v) { return v.passed_after >= 0 && v.passed_state == kStateGreen; }),
                         share([](const AuditViolation &v) { return v.passed_after < 0; }),
                         share([](const AuditViolation &v) { return v.other_way; }),
                         share([](const AuditViolation &v) {
                             return v.passed_after >= 0 && v.passed_state == kStateRed && !v.other_way;
                         }));
        }
        if (lane) {
            std::println("  counted at the line {}, by the movement past it {}; other lights held before {}; lane changed "
                         "in the step {}",
                         share([](const AuditViolation &v) { return !v.undecided_before; }),
                         share([](const AuditViolation &v) { return v.undecided_before; }),
                         share([](const AuditViolation &v) { return v.held_before > (v.undecided_before ? 1 : 0); }),
                         share([](const AuditViolation &v) { return v.lane != v.lane_before; }));
        }
        std::println("  the first {}: env agent step light | heading diff deg, along m, lateral / half m, on fits | "
                     "crossed ago (state) | speed | lights held before, this one undecided | lane before -> lane | lane, the line "
                     "passed after (state), counted by lane elsewhere",
                     std::min<size_t>(alone.size(), static_cast<size_t>(list_count)));
        for (size_t i = 0; i < alone.size() && i < static_cast<size_t>(list_count); ++i) {
            const AuditViolation &v = *alone[i];
            std::println("    {:3} {:4} {:6} {:4} | {:6.1f} {:6.1f} {:5.1f} / {:4.1f} {} {} | {:3} ({:6}) | {:4.1f} | "
                         "{:2} {} | {} -> {} | {} {:3} ({:6}) {}",
                         v.env_idx, v.agent, v.step, v.light, v.at.heading_diff * 180.0 / M_PI, v.at.along_m,
                         v.at.lateral_m, v.at.half_length_m, v.at.on, v.at.fits, v.crossed_ago,
                         state_name(v.state_at_crossing), v.speed, v.held_before, v.undecided_before ? 1 : 0, v.lane_before,
                         v.lane, v.lane_at, v.passed_after, state_name(v.passed_state), v.other_way ? 1 : 0);
        }
    }
    return 0;
}

int usage() {
    std::println(stderr, "usage: replay_audit tape <store dir> <episodes> [expert] [retire] [spacing=<min>,<max>] "
                         "[rule=lanes]\n"
                         "       replay_audit selfplay <resets>\n"
                         "       replay_audit redlights <store dir> <episodes> [list=<n>] [rule=lanes]\n"
                         "       replay_audit selfplay_redlights <steps> [run=<run dir>] [list=<n>]");
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) return usage();
    const std::string_view mode = argv[1];
    try {
        if (mode == "tape" && argc >= 4) {
            bool expert = false, retire = false;
            std::optional<double> min_spacing, max_spacing;
            int red_light_rule = SIM_RED_LIGHT_RULE_LINES;
            for (int arg = 4; arg < argc; ++arg) {
                const std::string_view word = argv[arg];
                if (word == "expert") {
                    expert = true;
                } else if (word == "retire") {
                    retire = true;
                } else if (word == "rule=lanes") {
                    red_light_rule = SIM_RED_LIGHT_RULE_LANES;
                } else if (word.starts_with("spacing=") && word.find(',') != std::string_view::npos) {
                    const std::string range(word.substr(std::strlen("spacing=")));
                    min_spacing = std::atof(range.substr(0, range.find(',')).c_str());
                    max_spacing = std::atof(range.substr(range.find(',') + 1).c_str());
                } else {
                    return usage();
                }
            }
            return run_tape(argv[2], std::atoi(argv[3]), expert, retire, min_spacing, max_spacing, red_light_rule);
        }
        if (mode == "selfplay") return run_self_play(std::atoi(argv[2]));
        if (mode == "selfplay_redlights") {
            std::string run_dir;
            int list_count = 30;
            for (int arg = 3; arg < argc; ++arg) {
                const std::string_view word = argv[arg];
                if (word.starts_with("run=")) {
                    run_dir = std::string(word.substr(std::strlen("run=")));
                } else if (word.starts_with("list=")) {
                    list_count = std::atoi(std::string(word.substr(std::strlen("list="))).c_str());
                } else {
                    return usage();
                }
            }
            return run_self_play_red_lights(std::atoll(argv[2]), run_dir, list_count);
        }
        if (mode == "redlights" && argc >= 4) {
            int list_count = 30;
            int red_light_rule = SIM_RED_LIGHT_RULE_LINES;
            for (int arg = 4; arg < argc; ++arg) {
                const std::string_view word = argv[arg];
                if (word == "rule=lanes") {
                    red_light_rule = SIM_RED_LIGHT_RULE_LANES;
                } else if (word.starts_with("list=")) {
                    list_count = std::atoi(std::string(word.substr(std::strlen("list="))).c_str());
                } else {
                    return usage();
                }
            }
            return run_red_lights(argv[2], std::atoi(argv[3]), list_count, red_light_rule);
        }
    } catch (const spc::EnvError &error) {
        std::println(stderr, "replay_audit: {}", error.what());
        return 1;
    }
    return usage();
}
