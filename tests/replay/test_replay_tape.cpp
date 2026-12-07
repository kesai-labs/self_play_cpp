// The tape environments of log-replay training (sim/replay_tape.h, sim_api.h sim_vec_env_create_tape) against the
// reference's replay mode. A tape sub-environment plays a scenario from the scenario store; the reference plays the
// same scenario from the file the packer composes for it (replay_compose_oracle), in a sub-environment created for
// that episode alone. Both get the same actions, and after the reset and after every step they must agree bit for
// bit in what the policy sees (observation row, reward, terminal, truncation, mask), in the state of the ego and of
// every replayed agent, and at the episode's end in the episode's log (the one exception: the partner slots in the
// row of a removed ego, compare_row):
//   - on every kind of fixture (nuPlan-like scenarios on a city map, the recorded NuRec scenes, synthetic scenarios
//     with gaps, standing agents, agents of type unknown, a partner the logged ego runs into and an ego that starts
//     at the end of its route), with the ego driving on whatever it hits and with the training defaults (infractions
//     stop the ego, random reward coefficients, pose noise, the staggered first episode), with the evaluation
//     metrics and in CaRL reward mode;
//   - episode after episode: a reset takes another scenario and gives the first episode of a new environment on it,
//     also with several sub-environments stepped in turn, which share the entries of the replayed agents;
//   - with the fast paths and with the reference's functions, and as float16 rows;
//   - the maps' road lists: every tape worker here runs as in a training, without the reference's neighbour cache, next
//     to reference environments that have it; the list of every grid cell, built on demand by several threads at once,
//     is the cache's, and a worker on maps with the cache gives the same episodes;
//   - the lean step (the replayed agents read from the tape, no Agent structs: what every case above runs wherever
//     the fast paths run without the evaluation metrics) against the same worker with every replayed agent copied
//     into its Agent struct;
//   - at_fault_collisions_only: a collision the ego is not at fault for ends the episode without a penalty, one it is
//     at fault for counts, and the option changes nothing else;
//   - retire_at_route_end: the goal at the route's end, which the reference gives again at every step to an ego that
//     stays inside its radius, ends the ego's episode, and the option changes nothing else;
//   - truncate_at_route_end: reaching that goal ends the episode as its time limit does, with the goal still in the
//     last observation and without its reward, and the option changes nothing else;
//   - next_scenario_at_route_end: an ego that reaches that goal is paid for it and goes on in another scenario in the same
//     step, and the option changes nothing else;
//   - valid_starts_only: a reset draws again while the ego's logged start is off the road, next to a road edge or ends
//     the episode, and the option changes nothing else;
//   - ego_follows_log (measurements of a store): the ego replays its log, which is the reference's replay with
//     sdc_controller replay;
//   - the draw of scenarios (dataset weights, the seed decides everything) and what is refused;
//   - with SPC_REPLAY_NUPLAN_DATA set to a folder of real converted nuPlan scenarios (replay_store_test_util.hpp),
//     every one of them: packed, and played next to the reference on the scenario laid over its city.
#include "tests/replay/replay_store_test_util.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <memory>
#include <random>
#include <set>
#include <thread>

namespace {

using replay_test::Buffers;
using replay_test::contains;
using replay_test::follower_of;
using replay_test::Item;
using replay_test::Packed;
using replay_test::rear_end_scenario;
using replay_test::Store;
using replay_test::subsampled;
using spc::ScenarioBin;

constexpr double kStep = 0.3;          // seconds between two tape frames
constexpr int kEpisodeSteps = 66;      // the tapes' frames - 1
constexpr int kCollisionStep = replay_test::kRearEndStep;  // the rear-end scenarios' follower reaches the ego

// ---- The fixture: one store with every kind of scenario, and the files the reference loads for them ----

struct Mixed {
    Packed packed;
    std::string map_dir;
    int scenario_count = 0;
    int first_nurec = 0, first_synthetic = 0;
    // synthetic scenarios (indices in the store)
    int gaps = 0;                 // agents that come and go, stand and drive, and agents of type unknown
    int obstacle = 0;             // a standing vehicle on the ego's path: the logged ego runs into it
    int rear_end = 0;             // a vehicle that drives into the ego's rear at kCollisionStep
    int rear_end_pedestrian = 0;  // the same, and a standing pedestrian the ego reaches at that step
    int rear_end_at_reset = 0;    // two followers inside the ego's rear from the start, the second of type unknown
    int overlap_at_reset_only = 0;  // a standing ego with the same two inside its rear in the first frame only
    int two_collisions = 0;       // a pedestrian in the ego's way that leaves, then a standing vehicle
    int two_lights = 0;           // a second traffic light with its own states, red when the ego crosses its line
    int goal_at_reset = 0;        // an ego that starts 2.5 m before the end of its route, its only goal
    int stands_before_route_end = 0;  // an ego that stands 5 m before the end of its route, its only goal
};

// The store test's scenario of agents that come and go (tests/replay/test_replay_store.cpp).
ScenarioBin gaps_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    spc::BinAgent &stander = scenario.agents[1];
    stander.x.assign(stander.x.size(), 40.0f);  // 30 m ahead of the ego, which can reach it
    for (size_t frame = 60; frame < 100; ++frame) {
        stander.vx[frame] = 1.0f;
        stander.x[frame] = 40.0f + 0.1f * static_cast<float>(frame - 60);
    }
    for (size_t frame = 100; frame < stander.x.size(); ++frame) stander.x[frame] = 44.0f;
    for (int index = 3; index < 7; ++index) {
        spc::BinAgent unknown = scenario.agents[1];
        unknown.id = index;
        unknown.type = 0;
        for (size_t frame = 0; frame < unknown.x.size(); ++frame) {
            const bool valid = index == 3 || index == 6 || (index == 4 && frame < 100)
                               || (index == 5 && (frame < 60 || frame >= 120));
            const float moved = index == 6 ? 0.0f : 0.01f * static_cast<float>(frame);
            unknown.x[frame] = valid ? 15.0f + 6.0f * static_cast<float>(index) : 0.0f;
            unknown.y[frame] = valid ? (index % 2 == 0 ? -3.0f - moved : 3.0f + moved) : 0.0f;
            unknown.heading[frame] = valid && index >= 5 ? -2.5f : 0.0f;
            unknown.vx[frame] = valid && index == 5 ? -0.2f : 0.0f;
            unknown.vy[frame] = !valid || index == 6 ? 0.0f : index % 2 == 0 ? -0.1f : 0.1f;
            if (index == 3) unknown.vy[frame] = 0.05f + 0.0005f * static_cast<float>(frame);
            unknown.length[frame] = valid ? 1.0f : 0.0f;
            unknown.width[frame] = valid ? 1.0f : 0.0f;
            unknown.height[frame] = valid ? 1.7f : 0.0f;
            unknown.valid[frame] = valid ? 1 : 0;
        }
        scenario.agents.push_back(unknown);
    }
    return scenario;
}

// The small scenario with a vehicle standing on the ego's path at x = 32 (the logged ego is at x = 30 after 10 s).
ScenarioBin obstacle_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    spc::BinAgent &obstacle = scenario.agents[1];
    obstacle.x.assign(obstacle.x.size(), 32.0f);
    return scenario;
}

// The small scenario with two agents inside the ego's rear in every frame. The reference takes the first out of
// frame 0 (the logged ego runs into it); the second is of type unknown, which keeps its motion at a reset, so the
// ego is not at fault for it.
ScenarioBin rear_end_at_reset_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    const spc::BinAgent ego = scenario.agents[0];
    scenario.agents.resize(1);
    scenario.agents.push_back(follower_of(ego, 1, 1, -1.0f, -1.0f, 0));
    scenario.agents.push_back(follower_of(ego, 2, 0, -0.5f, -0.5f, 0));
    return scenario;
}

// The small scenario with the same two agents inside the ego's rear, in the tape's first frame only, and an ego that
// stands in that frame. The first agent follows at a distance afterwards, the second is not in the log any more, so
// the overlap the ego starts with is all there is. What it takes:
//   - an agent that only moves away still hits in the first step, because the reference's collision test sweeps both
//     boxes from their previous pose (check_moving_obb_collision);
//   - an agent that leaves the log stands at the reset (init's replay of the logs invalidated it, which clears its
//     motion), and a moving ego is at fault for an agent that stands: so the ego stands, which is never at fault.
ScenarioBin overlap_at_reset_only_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    spc::BinAgent &logged_ego = scenario.agents[0];
    std::fill(logged_ego.vx.begin(), logged_ego.vx.begin() + 3, 0.0f);
    const spc::BinAgent ego = logged_ego;
    scenario.agents.resize(1);
    scenario.agents.push_back(follower_of(ego, 1, 1, -1.0f, 5.0f, 3));
    spc::BinAgent leaving = follower_of(ego, 2, 0, -0.5f, -0.5f, 0);
    std::fill(leaving.valid.begin() + 3, leaving.valid.end(), 0);
    scenario.agents.push_back(leaving);
    return scenario;
}

// The small scenario with an ego that stands, in the tape's first frame, 2.5 m before the end of the only lane of
// its route, and drives on afterwards. The route's end is its only goal (no goal fits the 20 m of the smallest
// spacing), and with drawn reward coefficients the ego is inside the goal's radius at the reset (U(2, 12) m; a
// standing ego is not too fast for a final goal). A reset scores no goal: it takes the reached goal back for the
// first step to consume (restore_goal_reached_at_reset). The light is green all the time: the ego stands behind its
// stop line, and with a red light the reset would count that as a violation, which comes before the goal and, in
// the training configuration, stops the ego.
ScenarioBin goal_at_reset_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    spc::BinAgent &ego = scenario.agents[0];
    ego.route = {0};
    for (size_t frame = 0; frame < ego.x.size(); ++frame) {
        ego.x[frame] = frame < 3 ? 192.5f : 192.5f + 0.2f * static_cast<float>(frame - 3);
        ego.vx[frame] = frame < 3 ? 0.0f : 2.0f;
    }
    std::vector<int> &light = scenario.traffic[0].states;
    std::fill(light.begin(), light.end(), 3);
    return scenario;
}

// The small scenario with a second traffic light across the ego's lane, 20 m ahead of it: red while the ego, keeping
// its logged speed, crosses the stop line (step 30), when the scenario's first light, far ahead, is green. Every
// control has its own states.
ScenarioBin two_lights_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    spc::BinTraffic &far_light = scenario.traffic[0];
    for (size_t frame = 0; frame < far_light.states.size(); ++frame) far_light.states[frame] = frame < 50 ? 1 : 3;
    spc::BinTraffic near_light = far_light;
    near_light.id = 1;
    near_light.stop_line = {30.0f, -2.0f, 0.0f, 30.0f, 2.0f, 0.0f};
    for (size_t frame = 0; frame < near_light.states.size(); ++frame) {
        near_light.states[frame] = frame >= 60 && frame < 140 ? 1 : 3;
    }
    near_light.controlled_lanes = {0};
    scenario.traffic.push_back(near_light);
    return scenario;
}

// The small scenario with a pedestrian standing in the way of the ego, which drives through it in steps 6 to 14,
// and a standing vehicle it reaches at step 30. The pedestrian leaves the scene after step 19, and a far vehicle with
// a lower agent index after step 9, while the ego is inside the pedestrian: the entry of the ego's first collision
// partner among the agents in the scene changes, and at the second collision the partner is not in the scene.
ScenarioBin two_collisions_scenario() {
    ScenarioBin scenario = replay_test::small_scenario();
    const spc::BinAgent ego = scenario.agents[0];
    scenario.agents.resize(1);
    const auto standing = [&](int id, int type, float x, float size, size_t valid_frames) {
        spc::BinAgent agent = ego;
        agent.id = id;
        agent.type = type;
        agent.route.clear();
        for (size_t frame = 0; frame < agent.x.size(); ++frame) {
            const bool valid = frame < valid_frames;
            agent.x[frame] = valid ? x : 0.0f;
            agent.vx[frame] = 0.0f;
            agent.length[frame] = valid ? size : 0.0f;
            agent.width[frame] = valid ? (type == 2 ? size : 2.0f) : 0.0f;
            agent.height[frame] = valid ? 1.7f : 0.0f;
            agent.valid[frame] = valid ? 1 : 0;
        }
        return agent;
    };
    scenario.agents.push_back(standing(1, 1, 150.0f, 4.5f, 30));
    scenario.agents.push_back(standing(2, 2, 16.0f, 0.8f, 60));
    scenario.agents.push_back(standing(3, 1, 32.0f, 4.5f, ego.x.size()));
    return scenario;
}

Mixed make_mixed() {
    Mixed mixed;
    std::vector<ScenarioBin> maps;
    std::vector<std::string> map_names;
    std::vector<Item> items;
    // nuPlan: two scenarios on one city map
    const ScenarioBin city = replay_test::read_bin(replay_test::pittsburgh_map_path());
    const spc::ReplayCityMap loaded
        = replay_test::load_pittsburgh_city(replay_test::fresh_directory("mixed_city"), city);
    maps.push_back(city);
    map_names.push_back("nuplan__us-pa-pittsburgh-hazelwood.bin");
    for (int variant = 0; variant < 2; ++variant) {
        const replay_test::NuplanLike made = replay_test::make_nuplan_like(
            city, replay_test::kPittsburghCentroid, variant, std::format("nuplan-like-{}", variant));
        ScenarioBin joined = replay_test::joined_to_city(made, loaded);
        // the ego's logged velocity grows: its first acceleration then depends on the tape's time between two frames
        // (0.299988 s here, not the step's 0.3 s)
        spc::BinAgent &ego = joined.agents[0];
        for (size_t frame = 0; frame < ego.vx.size(); ++frame) {
            ego.vx[frame] *= 1.0f + 0.004f * static_cast<float>(frame);
            ego.vy[frame] *= 1.0f + 0.004f * static_cast<float>(frame);
        }
        items.push_back(Item{subsampled(joined), 0, "nuplan"});
    }
    // NuRec: every scene on its own map
    mixed.first_nurec = static_cast<int>(items.size());
    for (const std::string &path : replay_test::nurec_scene_paths()) {
        const ScenarioBin scene = replay_test::read_bin(path);
        maps.push_back(spc::replay_map_only(scene));
        map_names.push_back(std::filesystem::path(path).filename().string());
        items.push_back(Item{subsampled(scene), maps.size() - 1, "nurec"});
    }
    // synthetic: one map for all
    mixed.first_synthetic = static_cast<int>(items.size());
    maps.push_back(spc::replay_map_only(replay_test::small_scenario()));
    map_names.push_back("small.bin");
    const size_t small_map = maps.size() - 1;
    const auto add_synthetic = [&](ScenarioBin scenario, const std::string &id) {
        scenario.scenario_id.fill('\0');
        std::copy(id.begin(), id.end(), scenario.scenario_id.begin());
        items.push_back(Item{subsampled(scenario), small_map, "synthetic"});
        return static_cast<int>(items.size()) - 1;
    };
    mixed.gaps = add_synthetic(gaps_scenario(), "gaps");
    mixed.obstacle = add_synthetic(obstacle_scenario(), "obstacle");
    mixed.rear_end = add_synthetic(rear_end_scenario(false), "rear-end");
    mixed.rear_end_pedestrian = add_synthetic(rear_end_scenario(true), "rear-end-pedestrian");
    mixed.rear_end_at_reset = add_synthetic(rear_end_at_reset_scenario(), "rear-end-at-reset");
    mixed.overlap_at_reset_only = add_synthetic(overlap_at_reset_only_scenario(), "overlap-at-reset-only");
    mixed.two_collisions = add_synthetic(two_collisions_scenario(), "two-collisions");
    mixed.two_lights = add_synthetic(two_lights_scenario(), "two-lights");
    mixed.goal_at_reset = add_synthetic(goal_at_reset_scenario(), "goal-at-reset");
    mixed.stands_before_route_end
        = add_synthetic(replay_test::stands_before_route_end_scenario(5.0f), "stands-before-route-end");
    mixed.scenario_count = static_cast<int>(items.size());
    mixed.packed = replay_test::pack("mixed", maps, map_names, items);
    mixed.map_dir = mixed.packed.directory + "/maps";
    return mixed;
}

// A single-ego replay config for the tapes: rows sub-environments of one row each.
SimEnvConfig tape_config(int rows) {
    return replay_test::single_ego_replay_config(rows, kStep, kEpisodeSteps);
}

// The training defaults that single_ego_replay_config switches off, on again: an infraction stops the ego and ends
// the episode, reward coefficients are drawn, the pose is noisy and the first episode is staggered.
SimEnvConfig training_config(int rows) {
    SimEnvConfig config = tape_config(rows);
    config.reward_randomization = true;
    config.stagger_first_episode = true;
    config.pose_noise_xy_m = 0.025;
    config.pose_noise_yaw_deg = 0.25;
    return config;
}

// The config as a training gives it to its tape workers (src/env/tape_worker.cpp tape_env_config): the maps are loaded
// without the reference's neighbour cache, and an ego's road list is built on demand. The configs of the reference's
// environments keep the cache.
SimEnvConfig lists_on_demand(SimEnvConfig config) {
    config.use_neighbor_cache = false;
    return config;
}

// Where a tape worker's scenarios come from: a store, its resident maps, and for each scenario the file the reference
// loads for it.
struct Source {
    const SimReplayStore *store = nullptr;
    SimTapeMaps *maps = nullptr;
    std::vector<std::string> oracle_paths;
    bool neighbor_cache = false;  // what the maps were loaded with
};

// The fixture store, its maps and the reference's geometry of the scenario files, held in the map cache for the
// process: a city's neighbour cache takes seconds to build.
struct Shared {
    Mixed mixed;
    std::unique_ptr<Store> store;
    SimTapeMaps *maps = nullptr;
    Source source;
};

Shared &shared() {
    static Shared made = [] {
        Shared built;
        built.mixed = make_mixed();
        built.store = std::make_unique<Store>(built.mixed.packed.store_path);
        const SimEnvConfig config = tape_config(1), tape = lists_on_demand(config);
        char error[SIM_ERROR_CAPACITY] = {};
        built.maps = sim_tape_maps_load(&tape, built.store->handle, built.mixed.map_dir.c_str(), error, sizeof error);
        if (built.maps == nullptr) test::note(error);
        REQUIRE(built.maps != nullptr);
        std::vector<const char *> oracles;
        for (const std::string &path : built.mixed.packed.oracle_paths) oracles.push_back(path.c_str());
        const int cached
            = sim_map_cache_preload(&config, oracles.data(), static_cast<int>(oracles.size()), error, sizeof error);
        if (cached < 0) test::note(error);
        REQUIRE(cached >= 0);
        built.source = Source{built.store->handle, built.maps, built.mixed.packed.oracle_paths};
        return built;
    }();
    return made;
}

// A tape SimVecEnv with its buffers, on the fixture store unless another source is given.
struct TapeWorker {
    SimEnvConfig config;
    Buffers buffers;
    const Source *source = nullptr;
    SimVecEnv *vec = nullptr;

    TapeWorker(const SimEnvConfig &worker_config, const std::vector<uint64_t> &seeds,
               const SimTapeOptions *options = nullptr, const Source *worker_source = nullptr)
        : config(worker_config), buffers(worker_config),
          source(worker_source != nullptr ? worker_source : &shared().source) {
        config.use_neighbor_cache = source->neighbor_cache;
        REQUIRE(static_cast<int>(seeds.size()) == config.num_agents);
        char error[SIM_ERROR_CAPACITY] = {};
        vec = sim_vec_env_create_tape(&config, source->store, source->maps, options, config.num_agents, seeds.data(),
                                      buffers.view, error, sizeof error);
        if (vec == nullptr) test::note(error);
        REQUIRE(vec != nullptr);
    }
    TapeWorker(const TapeWorker &) = delete;
    TapeWorker &operator=(const TapeWorker &) = delete;
    ~TapeWorker() { sim_vec_env_destroy(vec); }

    void force(int env_idx, int scenario, uint64_t seed) {
        char error[SIM_ERROR_CAPACITY] = {};
        const int status = sim_vec_env_tape_next(vec, env_idx, scenario, seed, error, sizeof error);
        if (status != 0) test::note(error);
        REQUIRE(status == 0);
    }
    SimTapeEpisode episode(int env_idx) const {
        SimTapeEpisode episode{};
        REQUIRE(sim_vec_env_tape_episode(vec, env_idx, &episode) == 0);
        return episode;
    }
    SimTapeStats stats() const {
        SimTapeStats stats{};
        sim_vec_env_tape_stats(vec, &stats);
        return stats;
    }
};

// ---- The comparison ----

// What differed: counted, and the first few as notes (kept, not printed, when `silent`).
struct Mismatches {
    int count = 0;
    bool silent = false;
    int parked_rows = 0;           // rows compared while the ego was parked (compare_row)
    int parked_rows_listing = 0;   // those in which the reference listed parked agents as partners
    std::vector<std::string> kept;
    void add(const std::string &what) {
        if (count++ >= 6) return;
        if (silent) {
            kept.push_back(what);
        } else {
            test::note(what);
        }
    }
};

bool same_bytes(const void *left, const void *right, size_t bytes) { return std::memcmp(left, right, bytes) == 0; }

SimTestAgentState state_of(const SimVecEnv *vec, int env_idx, int agent_idx) {
    SimTestAgentState state{};
    sim_test_agent_state(vec, env_idx, agent_idx, &state);
    return state;
}

// What the simulator wrote for one row: the reference's row 0 against the tape's `row`.
//
// parked: the ego was removed (it came to the end of its route) and is parked at the invalid position. There the
// reference's partner scan finds the replayed agents that are not in the frame, which are parked at the same
// position, and lists them as partners at distance zero (drive.h write_partner_obs). A tape environment has only the
// agents of the frame, so its row lists no partner: the one difference to the reference, in a row that nothing
// trains on (sim/replay_tape.h). For a parked ego the partner slots and their count are therefore the tape's zeros
// against whatever the reference lists, and the row must be one that training skips: mask 0, and after a step a
// terminal. Every other column is compared as always.
void compare_row(const Buffers &reference, const Buffers &tape, int row, bool after_step, bool parked,
                 const std::string &where, Mismatches &mismatches) {
    const size_t floats = static_cast<size_t>(tape.row_floats);
    const size_t at = static_cast<size_t>(row);
    std::vector<float> expected(reference.observations.begin(),
                                reference.observations.begin() + static_cast<std::ptrdiff_t>(floats));
    const float *actual = tape.observations.data() + at * floats;
    if (parked) {
        const SimObservationLayout &layout = tape.layout;
        const size_t partners = static_cast<size_t>(layout.ego_feature_count + layout.context_feature_count);
        const size_t partner_floats = static_cast<size_t>(layout.partner_slot_count * layout.partner_feature_count);
        // the valid counts behind the slots: lanes, boundaries, partners, traffic controls
        const size_t partner_count = partners + partner_floats
                                     + static_cast<size_t>(layout.lane_slot_count * layout.lane_feature_count)
                                     + static_cast<size_t>(layout.boundary_slot_count * layout.boundary_feature_count)
                                     + static_cast<size_t>(layout.traffic_control_slot_count
                                                           * layout.traffic_control_feature_count)
                                     + 2;
        REQUIRE(partner_count < floats);
        ++mismatches.parked_rows;
        mismatches.parked_rows_listing += expected[partner_count] > 0.0f;
        std::fill_n(expected.begin() + static_cast<std::ptrdiff_t>(partners), partner_floats, 0.0f);
        expected[partner_count] = 0.0f;
        if (tape.masks[at] != 0) mismatches.add(where + ": the row of a parked ego has mask 1");
        if (after_step && tape.terminals[at] != 1) mismatches.add(where + ": a parked ego's step has no terminal");
    }
    if (!same_bytes(expected.data(), actual, floats * sizeof(float))) {
        size_t column = 0;
        while (same_bytes(expected.data() + column, actual + column, sizeof(float))) ++column;
        mismatches.add(std::format("{}: observation column {} is {} in the reference and {} on the tape", where, column,
                                   expected[column], actual[column]));
    }
    if (reference.masks[0] != tape.masks[at]) mismatches.add(where + ": mask");
    if (!after_step) return;  // a reset writes no reward, terminal or truncation
    if (!same_bytes(&reference.rewards[0], &tape.rewards[at], sizeof(float))) {
        mismatches.add(std::format("{}: reward {} in the reference, {} on the tape", where, reference.rewards[0],
                                   tape.rewards[at]));
    }
    if (reference.terminals[0] != tape.terminals[at]) mismatches.add(where + ": terminal");
    if (reference.truncations[0] != tape.truncations[at]) mismatches.add(where + ": truncation");
}

// The ego, and every replayed agent the reference has in the scene against the tape's partners, in agent order.
// Only right after the tape sub-environment's own reset or step: the sub-environments of a SimVecEnv share the
// partners' entries, which hold the frame of the one that was reset or stepped last.
void compare_agents(const SimVecEnv *reference, int agent_count, const SimVecEnv *tape, int env_idx,
                    const std::string &where, Mismatches &mismatches) {
    const SimTestAgentState ego = state_of(reference, 0, 0);
    const SimTestAgentState tape_ego = state_of(tape, env_idx, 0);
    if (!same_bytes(&ego, &tape_ego, sizeof ego)) {
        mismatches.add(std::format("{}: the ego is at ({}, {}) with speed {} in the reference and at ({}, {}) with "
                                   "speed {} on the tape, or differs elsewhere",
                                   where, ego.x, ego.y, ego.speed, tape_ego.x, tape_ego.y, tape_ego.speed));
    }
    SimTestAgentGoals goals{}, tape_goals{};
    sim_test_agent_goals(reference, 0, 0, &goals);
    sim_test_agent_goals(tape, env_idx, 0, &tape_goals);
    if (!same_bytes(&goals, &tape_goals, sizeof goals)) {
        mismatches.add(std::format("{}: the ego's goals differ: goal {} of {} in the reference, {} of {} on the tape",
                                   where, goals.current_goal_idx, goals.goal_count, tape_goals.current_goal_idx,
                                   tape_goals.goal_count));
    }
    const int partners = sim_test_tape_partner_count(tape, env_idx);
    int entry = 0;
    for (int agent = 1; agent < agent_count; ++agent) {
        const SimTestAgentState state = state_of(reference, 0, agent);
        if (state.valid != 1 || state.x == replay_test::kInvalidPosition) continue;
        if (entry >= partners) {
            mismatches.add(std::format("{}: agent {} is in the reference's scene, the tape has {} partners", where,
                                       agent, partners));
            return;
        }
        const SimTestAgentState partner = state_of(tape, env_idx, ++entry);
        if (!same_bytes(&state, &partner, sizeof state)) {
            mismatches.add(std::format("{}: agent {} differs from the tape's partner {} (agent {}): seconds_stopped {} "
                                       "and {}, x {} and {}",
                                       where, agent, entry, partner.id, state.seconds_stopped, partner.seconds_stopped,
                                       state.x, partner.x));
        }
    }
    if (entry != partners) {
        mismatches.add(std::format("{}: the tape has {} partners, the reference's scene {}", where, partners, entry));
    }
}

// One episode of a tape sub-environment next to the reference's sub-environment for the same scenario and seed.
struct Comparison {
    int env_idx = 0;
    SimTapeEpisode episode{};
    std::string name;
    SimVecEnv *reference = nullptr;
    std::unique_ptr<Buffers> buffers;
    int agent_count = 0;
    int steps = 0;
    int parked_steps = 0;  // steps after which the ego was parked (see compare_row)
    bool ended = false;
    float first_reward = 0.0f;  // the first step's
    // the last step's outputs
    float reward = 0.0f;
    unsigned char terminal = 0, truncation = 0;
    SimEpisodeLog log{};  // the reference's log of the episode, when it has one
    bool has_log = false;

    Comparison() = default;
    Comparison(const Comparison &) = delete;
    Comparison &operator=(const Comparison &) = delete;
    ~Comparison() { sim_vec_env_destroy(reference); }

    // The reference's ego was removed and is parked at the invalid position (compare_agents holds the tape's ego to
    // the same state).
    bool parked() const { return state_of(reference, 0, 0).x == replay_test::kInvalidPosition; }
};

// After tape sub-environment env_idx was reset (by a reset or by the step after its episode's end): creates the
// reference's sub-environment for its episode, resets it and compares. reference_functions: the reference runs the
// reference's own functions instead of the fast paths.
void begin_comparison(Comparison &comparison, TapeWorker &tape, int env_idx, SimEnvConfig reference_config,
                      bool reference_functions, Mismatches &mismatches) {
    const Source &source = *tape.source;
    sim_vec_env_destroy(comparison.reference);
    comparison.reference = nullptr;
    comparison.env_idx = env_idx;
    comparison.episode = tape.episode(env_idx);
    REQUIRE(comparison.episode.scenario >= 0
            && static_cast<size_t>(comparison.episode.scenario) < source.oracle_paths.size());
    comparison.name = std::format("{} (scenario {}, seed {})",
                                  sim_replay_store_scenario_id(source.store, comparison.episode.scenario),
                                  comparison.episode.scenario, comparison.episode.seed);
    comparison.steps = 0;
    comparison.parked_steps = 0;
    comparison.ended = false;
    comparison.has_log = false;
    reference_config.num_agents = 1;
    comparison.buffers = std::make_unique<Buffers>(reference_config);
    comparison.reference = replay_test::create_reference_replay(
        reference_config, {source.oracle_paths[static_cast<size_t>(comparison.episode.scenario)]},
        {comparison.episode.seed}, *comparison.buffers);
    sim_vec_env_use_reference_observations(comparison.reference, reference_functions ? 1 : 0);
    SimReplayScenario scenario;
    sim_vec_env_replay_scenario(comparison.reference, 0, &scenario);
    comparison.agent_count = scenario.num_total_agents;
    sim_vec_env_reset(comparison.reference, nullptr);
    const std::string where = comparison.name + " after the reset";
    compare_row(*comparison.buffers, tape.buffers, env_idx, false, comparison.parked(), where, mismatches);
    compare_agents(comparison.reference, comparison.agent_count, tape.vec, env_idx, where, mismatches);
}

// The episode's log of the reference against the tape sub-environment's, whose logs are cleared afterwards.
void compare_logs(Comparison &comparison, TapeWorker &tape, Mismatches &mismatches) {
    const int reference_logs = sim_vec_env_episode_logs(comparison.reference, &comparison.log, 1);
    comparison.has_log = reference_logs == 1;
    std::vector<SimEpisodeLog> logs(static_cast<size_t>(tape.config.num_agents));
    const int tape_logs = sim_vec_env_episode_logs(tape.vec, logs.data(), tape.config.num_agents);
    const SimEpisodeLog *found = nullptr;
    for (int index = 0; index < tape_logs; ++index) {
        if (logs[static_cast<size_t>(index)].env_slot == comparison.env_idx) found = &logs[static_cast<size_t>(index)];
    }
    const std::string where = comparison.name + " at the episode's end";
    if (comparison.has_log != (found != nullptr)) {
        mismatches.add(where + ": only one of the two has a log of the episode");
    } else if (found != nullptr) {
        const SimEpisodeLog &expected = comparison.log;
        if (expected.values.count != found->values.count
            || !same_bytes(expected.values.values, found->values.values,
                           static_cast<size_t>(expected.values.count) * sizeof(float))) {
            int key = 0;
            while (key < expected.values.count
                   && same_bytes(&expected.values.values[key], &found->values.values[key], sizeof(float))) {
                ++key;
            }
            mismatches.add(std::format("{}: log value {} ({}) is {} in the reference and {} on the tape", where, key,
                                       key < expected.values.count ? sim_log_key_name(key) : "count",
                                       expected.values.values[key], found->values.values[key]));
        }
        if (expected.seed != found->seed) mismatches.add(where + ": the logged episode seed");
        if (std::strncmp(expected.scenario_id, found->scenario_id, sizeof expected.scenario_id) != 0) {
            mismatches.add(where + ": the logged scenario id");
        }
        if (expected.episode_timestep != found->episode_timestep
            || expected.active_agent_count != found->active_agent_count) {
            mismatches.add(where + ": the logged timestep or agent count");
        }
    }
    SimLogValues cleared;
    sim_vec_env_log(tape.vec, 0.0f, &cleared);
}

// One step of both with the same action; at the episode's end also the logs.
void advance(Comparison &comparison, TapeWorker &tape, float longitudinal, float lateral, Mismatches &mismatches) {
    REQUIRE(comparison.reference != nullptr && !comparison.ended);
    const size_t row = static_cast<size_t>(comparison.env_idx);
    comparison.buffers->actions[0] = tape.buffers.actions[2 * row] = longitudinal;
    comparison.buffers->actions[1] = tape.buffers.actions[2 * row + 1] = lateral;
    sim_vec_env_step(comparison.reference);
    sim_vec_env_step_one(tape.vec, comparison.env_idx);
    comparison.steps++;
    const std::string where = std::format("{} after step {}", comparison.name, comparison.steps);
    compare_row(*comparison.buffers, tape.buffers, comparison.env_idx, true, comparison.parked(), where, mismatches);
    compare_agents(comparison.reference, comparison.agent_count, tape.vec, comparison.env_idx, where, mismatches);
    comparison.parked_steps += comparison.parked();
    comparison.reward = tape.buffers.rewards[row];
    if (comparison.steps == 1) comparison.first_reward = comparison.reward;
    comparison.terminal = tape.buffers.terminals[row];
    comparison.truncation = tape.buffers.truncations[row];
    if (comparison.truncation != 0 || comparison.buffers->truncations[0] != 0) {
        compare_logs(comparison, tape, mismatches);
        comparison.ended = true;
    }
    REQUIRE(comparison.steps <= kEpisodeSteps);
}

enum class Actions { zero, random };

// Plays the episode tape sub-environment 0 was just reset to, next to the reference, to its end.
void play_episode(Comparison &comparison, TapeWorker &tape, const SimEnvConfig &reference_config, Actions actions,
                  std::mt19937 &stream, Mismatches &mismatches, bool reference_functions = false) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    begin_comparison(comparison, tape, 0, reference_config, reference_functions, mismatches);
    while (!comparison.ended) {
        const float longitudinal = actions == Actions::random ? uniform(stream) : 0.0f;
        const float lateral = actions == Actions::random ? uniform(stream) : 0.0f;
        advance(comparison, tape, longitudinal, lateral, mismatches);
    }
}

int log_key(const char *name) {
    for (int key = 0; key < SIM_LOG_KEY_CAPACITY; ++key) {
        const char *key_name = sim_log_key_name(key);
        if (key_name != nullptr && std::strcmp(key_name, name) == 0) return key;
    }
    REQUIRE(false);
    return -1;
}

uint16_t half_of(float value) {
    return static_cast<uint16_t>(
        _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(value), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), 0));
}

}  // namespace

// Every scenario of the store, with the ego driving on whatever it hits: the whole log is played, with a standing
// ego (zero actions keep its logged speed) and with random actions. The reference runs the reference's functions,
// the tape environment the fast paths where the CPU has them.
TEST_CASE(a_tape_episode_is_the_first_episode_of_a_reference_environment) {
    const Mixed &mixed = shared().mixed;
    const SimEnvConfig config = replay_test::undisturbed_config(1, kStep, kEpisodeSteps);
    TapeWorker tape(config, {11});
    CHECK_EQ(sim_vec_env_count(tape.vec), 1);
    CHECK_EQ(sim_vec_env_agent_count(tape.vec, 0), 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(tape.vec), sim_fast_observations_available());
    SimTapeEpisode none{};
    CHECK_EQ(sim_vec_env_tape_episode(tape.vec, 0, &none), -1);  // before its first reset
    Mismatches mismatches;
    std::mt19937 stream(2026);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    int episodes = 0;
    uint64_t partner_steps = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        for (const Actions actions : {Actions::zero, Actions::random}) {
            const uint64_t seed = 5000 + 17 * static_cast<uint64_t>(scenario) + (actions == Actions::random ? 1 : 0);
            tape.force(0, scenario, seed);
            sim_vec_env_reset_one(tape.vec, 0);
            const SimTapeEpisode episode = tape.episode(0);
            CHECK_EQ(episode.scenario, scenario);
            CHECK_EQ(episode.seed, seed);
            CHECK_EQ(episode.timestep, 0);
            CHECK_EQ(episode.episode_end_timestep, kEpisodeSteps);
            Comparison comparison;
            std::vector<float> rewards = {0.0f};  // by step
            begin_comparison(comparison, tape, 0, config, true, mismatches);
            while (!comparison.ended) {
                const bool random = actions == Actions::random;
                advance(comparison, tape, random ? uniform(stream) : 0.0f, random ? uniform(stream) : 0.0f,
                        mismatches);
                rewards.push_back(comparison.reward);
            }
            CHECK_EQ(comparison.steps, kEpisodeSteps);
            REQUIRE(comparison.has_log);
            if (scenario == mixed.goal_at_reset && actions == Actions::zero) {
                // the ego comes to the end of its route within a few steps and is removed; the episode still runs
                // to its time limit (this config ends none early)
                CHECK(comparison.parked_steps > kEpisodeSteps - 10);
                CHECK_EQ(comparison.log.values.values[log_key("num_goals_reached")], 1.0f);
                test::note(std::format("goal-at-reset: the ego is removed after step {}",
                                       kEpisodeSteps - comparison.parked_steps + 1));
            }
            // driving at random from 5 m before the route's end, the ego may come within 2 m of it and be removed
            if (scenario != mixed.goal_at_reset && scenario != mixed.stands_before_route_end) {
                CHECK_EQ(comparison.parked_steps, 0);
            }
            // every step of a removed ego has a terminal, and in this config no other step has one
            CHECK_EQ(comparison.terminal, comparison.parked_steps > 0 ? 1 : 0);
            ++episodes;
            if (scenario == mixed.two_collisions && actions == Actions::zero) {
                // the collision with the vehicle is logged with the first partner, the pedestrian, who has left
                CHECK_EQ(comparison.log.values.values[log_key("collision_rate")], 1.0f);
                CHECK_EQ(comparison.log.values.values[log_key("pedestrian_collision_rate")], 1.0f);
                // a step inside an agent has the collision penalty: inside the pedestrian at step 10, free at step
                // 20, inside the vehicle at step 40
                CHECK(rewards[10] < rewards[20] - 0.15f);
                CHECK(rewards[40] < rewards[20] - 0.15f);
            }
            if (scenario == mixed.two_lights && actions == Actions::zero) {
                // the ego runs the second light, which is red while the first is green
                CHECK_EQ(comparison.log.values.values[log_key("red_light_violation_rate")], 1.0f);
            }
            // the partners of the frames 1 .. 66
            const SimReplayTapeHeader *header = sim_replay_store_tape(shared().store->handle, scenario);
            for (uint32_t frame = 1; frame < header->frame_count; ++frame) {
                partner_steps += replay_test::block_of(header, frame).count;
            }
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // the one difference (compare_row) was there to be seen: the reference listed the pedestrian, who is not in the
    // scene yet, as a partner of the parked ego
    CHECK(mismatches.parked_rows > kEpisodeSteps - 10);
    CHECK(mismatches.parked_rows_listing > 0);
    test::note(std::format("{} rows of a parked ego, in {} of them the reference lists parked agents as partners",
                           mismatches.parked_rows, mismatches.parked_rows_listing));
    const SimTapeStats stats = tape.stats();
    CHECK_EQ(stats.episodes, static_cast<uint64_t>(episodes));
    CHECK_EQ(stats.steps, static_cast<uint64_t>(episodes) * kEpisodeSteps);
    CHECK_EQ(stats.partner_steps, partner_steps);
    CHECK_EQ(stats.blameless_collisions, 0u);
}

// The training defaults: an infraction stops the ego and ends the episode, the reward coefficients are drawn (for
// the ego and, in the reference, for every replayed agent, which moves the random stream), the pose is noisy, and a
// new sub-environment's first episode ends at a random step. Each scenario is the first episode of a new tape
// SimVecEnv, and the two episodes after it, on scenarios it draws, are first episodes of new reference
// environments without the stagger.
TEST_CASE(the_training_defaults_give_the_reference_s_episodes) {
    const Mixed &mixed = shared().mixed;
    const SimEnvConfig config = training_config(1);
    SimEnvConfig later = config;
    later.stagger_first_episode = false;
    Mismatches mismatches;
    std::mt19937 stream(77);
    int staggered = 0, ended_early = 0, terminals = 0, goals_at_first_step = 0;
    std::set<int> drawn;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        for (int repeat = 0; repeat < 2; ++repeat) {
            const uint64_t seed = 900 + 31 * static_cast<uint64_t>(scenario) + static_cast<uint64_t>(repeat);
            TapeWorker tape(config, {seed + 1});
            tape.force(0, scenario, seed);
            sim_vec_env_reset_one(tape.vec, 0);
            const int end = tape.episode(0).episode_end_timestep;
            CHECK(end >= config.init_step_min_horizon && end <= kEpisodeSteps);
            staggered += end < kEpisodeSteps;
            Comparison comparison;
            play_episode(comparison, tape, config, repeat == 0 ? Actions::zero : Actions::random, stream, mismatches);
            CHECK(comparison.steps <= end);
            ended_early += comparison.steps < end;
            terminals += comparison.terminal;
            if (scenario == mixed.goal_at_reset) {
                // the goal the reset took back: the first step consumes it, and no other term of a step's reward
                // comes near the goal's
                goals_at_first_step += comparison.first_reward > 0.5f * static_cast<float>(config.reward_goal);
            }
            for (int episode = 0; episode < 2; ++episode) {
                // the step after an episode's end resets: another scenario, which the sub-environment draws
                tape.buffers.actions[0] = tape.buffers.actions[1] = 0.5f;
                sim_vec_env_step_one(tape.vec, 0);
                CHECK_EQ(tape.buffers.rewards[0], 0.0f);
                CHECK_EQ(tape.buffers.terminals[0], 0);
                CHECK_EQ(tape.buffers.truncations[0], 0);
                CHECK_EQ(tape.episode(0).episode_end_timestep, kEpisodeSteps);
                drawn.insert(tape.episode(0).scenario);
                play_episode(comparison, tape, later, Actions::random, stream, mismatches);
                terminals += comparison.terminal;
            }
            CHECK_EQ(tape.stats().episodes, 3u);
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // the checks above saw what they are for
    CHECK(staggered > mixed.scenario_count);
    CHECK(ended_early > 0);
    CHECK(terminals > 0);
    CHECK(drawn.size() > 5u);
    CHECK_EQ(goals_at_first_step, 2);  // both of its forced episodes draw a radius above the 2.5 m
    test::note(std::format("{} of {} first episodes staggered, {} ended before their time limit, {} episodes ended "
                           "with a terminal, {} scenarios drawn",
                           staggered, 2 * mixed.scenario_count, ended_early, terminals, drawn.size()));
}

// The evaluation metrics (time to collision over all agents, the at-fault metric) and the CaRL reward mode, whose
// coefficients are set after the draws.
TEST_CASE(evaluation_metrics_and_the_carl_reward_mode_match_the_reference) {
    const Mixed &mixed = shared().mixed;
    std::vector<SimEnvConfig> configs;
    SimEnvConfig with_metrics = training_config(1);
    with_metrics.stagger_first_episode = false;
    with_metrics.compute_eval_metrics = true;
    configs.push_back(with_metrics);
    SimEnvConfig undisturbed_metrics = replay_test::undisturbed_config(1, kStep, kEpisodeSteps);
    undisturbed_metrics.compute_eval_metrics = true;
    configs.push_back(undisturbed_metrics);
    SimEnvConfig carl = training_config(1);
    carl.stagger_first_episode = false;
    carl.reward_mode = SIM_REWARD_MODE_CARL;
    configs.push_back(carl);
    SimEnvConfig carl_fixed = carl;
    carl_fixed.reward_randomization = false;
    carl_fixed.compute_eval_metrics = true;
    configs.push_back(carl_fixed);
    Mismatches mismatches;
    std::mt19937 stream(4);
    for (size_t index = 0; index < configs.size(); ++index) {
        TapeWorker tape(configs[index], {300 + index});
        for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
            tape.force(0, scenario, 40 + 3 * static_cast<uint64_t>(scenario) + index);
            sim_vec_env_reset_one(tape.vec, 0);
            Comparison comparison;
            play_episode(comparison, tape, configs[index], scenario % 2 == 0 ? Actions::random : Actions::zero,
                         stream, mismatches);
        }
        if (mismatches.count != 0) test::note(std::format("config {} is the first with a difference", index));
        REQUIRE(mismatches.count == 0);
    }
}

// Three sub-environments of one SimVecEnv, stepped in turn, each through six episodes on scenarios it draws. They
// share the entries of the replayed agents and the step's scratch, and each episode still is the reference's.
TEST_CASE(sub_environments_stepped_in_turn_stay_the_reference_s) {
    const int rows = 3, episodes_each = 6;
    const SimEnvConfig config = training_config(rows);
    SimEnvConfig later = config;
    later.stagger_first_episode = false;
    TapeWorker tape(config, {21, 22, 23});
    Mismatches mismatches;
    std::vector<Comparison> comparisons(static_cast<size_t>(rows));
    std::vector<std::mt19937> streams;
    std::vector<int> episodes(static_cast<size_t>(rows), 0);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    // sim_vec_env_reset, row by row: a row's replayed agents can be compared until the next row is reset
    // (compare_agents)
    const std::vector<uint64_t> seeds = {21, 22, 23};
    sim_vec_env_reseed(tape.vec, seeds.data());
    for (int row = 0; row < rows; ++row) {
        streams.emplace_back(static_cast<unsigned>(100 + row));
        sim_vec_env_reset_one(tape.vec, row);
        begin_comparison(comparisons[static_cast<size_t>(row)], tape, row, config, false, mismatches);
    }
    std::set<int> scenarios;
    int running = rows;
    while (running > 0) {
        for (int row = 0; row < rows; ++row) {
            const size_t at = static_cast<size_t>(row);
            if (episodes[at] == episodes_each) continue;
            Comparison &comparison = comparisons[at];
            if (comparison.ended) {
                // the step after the end: the next scenario
                tape.buffers.actions[2 * at] = tape.buffers.actions[2 * at + 1] = 0.0f;
                sim_vec_env_step_one(tape.vec, row);
                begin_comparison(comparison, tape, row, later, false, mismatches);
                continue;
            }
            scenarios.insert(comparison.episode.scenario);
            advance(comparison, tape, uniform(streams[at]), uniform(streams[at]), mismatches);
            if (comparison.ended && ++episodes[at] == episodes_each) --running;
        }
    }
    CHECK_EQ(mismatches.count, 0);
    CHECK_EQ(tape.stats().episodes, static_cast<uint64_t>(rows * episodes_each));
    CHECK(scenarios.size() > 6u);
}

// The same episodes with the reference's functions and with the fast paths, and as float16 rows. Without options and with
// next_scenario_at_route_end, whose step at a route's end writes its row twice: the ended episode's and the next one's.
void check_fast_paths_and_float16_rows(int next_scenario_at_route_end) {
    if (!sim_fast_observations_available()) {
        test::note("no AVX-512 on this CPU: the fast paths and the float16 rows cannot run here");
        return;
    }
    const int rows = 4, steps = 400;
    const SimEnvConfig config = lists_on_demand(training_config(rows));
    const std::vector<uint64_t> seeds = {7, 8, 9, 10};
    SimTapeOptions options{};
    options.next_scenario_at_route_end = next_scenario_at_route_end;
    TapeWorker fast(config, seeds, &options);
    TapeWorker reference(config, seeds, &options);
    sim_vec_env_use_reference_observations(reference.vec, 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(fast.vec), 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(reference.vec), 0);
    // float16: the rows go through one shared scratch row
    Buffers half_buffers(config);
    SimAgentBuffers half_view = half_buffers.view;
    half_view.observations = nullptr;
    char error[SIM_ERROR_CAPACITY] = {};
    SimVecEnv *half = sim_vec_env_create_tape(&config, shared().store->handle, shared().maps, &options, rows,
                                              seeds.data(), half_view, error, sizeof error);
    if (half == nullptr) test::note(error);
    REQUIRE(half != nullptr);
    const size_t row_floats = static_cast<size_t>(half_buffers.row_floats);
    std::vector<float> scratch(row_floats + 64, 0.0f);
    std::vector<uint16_t> half_rows(static_cast<size_t>(rows) * row_floats + 64, 0);
    REQUIRE(sim_vec_env_share_observations(half, scratch.data(), 1, error, sizeof error) == 0);
    REQUIRE(sim_vec_env_publish_float16(half, half_rows.data(), error, sizeof error) == 0);

    std::mt19937 stream(31);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    int different_steps = 0, different_halves = 0;
    const auto compare = [&] {
        const bool same = fast.buffers.observations == reference.buffers.observations
                          && same_bytes(fast.buffers.observations.data(), reference.buffers.observations.data(),
                                        fast.buffers.observations.size() * sizeof(float))
                          && same_bytes(fast.buffers.rewards.data(), reference.buffers.rewards.data(),
                                        fast.buffers.rewards.size() * sizeof(float))
                          && fast.buffers.terminals == reference.buffers.terminals
                          && fast.buffers.truncations == reference.buffers.truncations
                          && fast.buffers.masks == reference.buffers.masks;
        different_steps += !same;
        for (size_t index = 0; index < static_cast<size_t>(rows) * row_floats; ++index) {
            different_halves += half_rows[index] != half_of(fast.buffers.observations[index]);
        }
        different_halves += half_buffers.rewards != fast.buffers.rewards || half_buffers.masks != fast.buffers.masks;
    };
    sim_vec_env_reset(fast.vec, nullptr);
    sim_vec_env_reset(reference.vec, nullptr);
    sim_vec_env_reset(half, nullptr);
    compare();
    for (int step = 0; step < steps; ++step) {
        for (size_t index = 0; index < fast.buffers.actions.size(); ++index) {
            fast.buffers.actions[index] = reference.buffers.actions[index] = half_buffers.actions[index]
                = uniform(stream);
        }
        sim_vec_env_step(fast.vec);
        sim_vec_env_step(reference.vec);
        sim_vec_env_step(half);
        compare();
    }
    CHECK_EQ(different_steps, 0);
    CHECK_EQ(different_halves, 0);
    CHECK(fast.stats().episodes > static_cast<uint64_t>(2 * rows));
    CHECK(fast.stats().route_ends > 0u);
    sim_vec_env_destroy(half);
}

TEST_CASE(fast_paths_and_float16_rows_change_no_bit) {
    check_fast_paths_and_float16_rows(0);
    check_fast_paths_and_float16_rows(1);
}

// The lean step against the same worker with every replayed agent copied into its Agent struct before each step
// (SimTapeOptions.place_all_partners: how a tape environment steps where it cannot be lean): the same rows, rewards
// and flags, the same state of the ego and of every replayed agent, the same logs and counts, with every collision
// counting and with at_fault_collisions_only, whose two forms (the lean check's own and sim_at_fault_collision)
// must excuse the same collisions.
TEST_CASE(the_lean_step_changes_no_bit) {
    if (!sim_fast_observations_available()) {
        test::note("no AVX-512 on this CPU: no step is lean here");
        return;
    }
    const int rows = 4, steps = 500;
    const SimEnvConfig config = training_config(rows);
    const std::vector<uint64_t> seeds = {41, 42, 43, 44};
    for (int at_fault_only = 0; at_fault_only < 2; ++at_fault_only) {
        SimTapeOptions lean_options{};
        lean_options.at_fault_collisions_only = at_fault_only;
        SimTapeOptions placed_options = lean_options;
        placed_options.place_all_partners = 1;
        TapeWorker lean(config, seeds, &lean_options);
        TapeWorker placed(config, seeds, &placed_options);
        std::mt19937 stream(static_cast<unsigned>(77 + at_fault_only));
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        const size_t floats = static_cast<size_t>(lean.buffers.row_floats);
        int different_rows = 0, different_agents = 0, partners_compared = 0, different_logs = 0, logs = 0;
        // right after both stepped or reset the row: its replayed agents are then the row's in both workers
        const auto compare = [&](int row) {
            const size_t at = static_cast<size_t>(row);
            different_rows += !same_bytes(lean.buffers.observations.data() + at * floats,
                                          placed.buffers.observations.data() + at * floats, floats * sizeof(float))
                              || !same_bytes(&lean.buffers.rewards[at], &placed.buffers.rewards[at], sizeof(float))
                              || lean.buffers.terminals[at] != placed.buffers.terminals[at]
                              || lean.buffers.truncations[at] != placed.buffers.truncations[at]
                              || lean.buffers.masks[at] != placed.buffers.masks[at];
            const int partners = sim_test_tape_partner_count(lean.vec, row);
            if (partners != sim_test_tape_partner_count(placed.vec, row)) {
                ++different_agents;
                return;
            }
            for (int agent = 0; agent <= partners; ++agent) {
                const SimTestAgentState left = state_of(lean.vec, row, agent);
                const SimTestAgentState right = state_of(placed.vec, row, agent);
                different_agents += !same_bytes(&left, &right, sizeof left);
            }
            partners_compared += partners;
        };
        for (int row = 0; row < rows; ++row) {
            sim_vec_env_reset_one(lean.vec, row);
            sim_vec_env_reset_one(placed.vec, row);
            compare(row);
        }
        for (int step = 0; step < steps; ++step) {
            for (int row = 0; row < rows; ++row) {
                const size_t at = static_cast<size_t>(row);
                for (size_t action = 2 * at; action < 2 * at + 2; ++action) {
                    lean.buffers.actions[action] = placed.buffers.actions[action] = uniform(stream);
                }
                sim_vec_env_step_one(lean.vec, row);
                sim_vec_env_step_one(placed.vec, row);
                compare(row);
            }
            SimLogValues lean_log{}, placed_log{};
            const int lean_logged = sim_vec_env_log(lean.vec, 1.0f, &lean_log);
            const int placed_logged = sim_vec_env_log(placed.vec, 1.0f, &placed_log);
            logs += lean_logged;
            different_logs += lean_logged != placed_logged
                              || (lean_logged == 1
                                  && (lean_log.count != placed_log.count
                                      || !same_bytes(lean_log.values, placed_log.values,
                                                     static_cast<size_t>(lean_log.count) * sizeof(float))));
        }
        CHECK_EQ(different_rows, 0);
        CHECK_EQ(different_agents, 0);
        CHECK_EQ(different_logs, 0);
        CHECK(partners_compared > 1000);
        CHECK(logs > 2 * rows);
        const SimTapeStats lean_stats = lean.stats(), placed_stats = placed.stats();
        CHECK_EQ(lean_stats.episodes, placed_stats.episodes);
        CHECK_EQ(lean_stats.steps, placed_stats.steps);
        CHECK_EQ(lean_stats.partner_steps, placed_stats.partner_steps);
        CHECK_EQ(lean_stats.blameless_collisions, placed_stats.blameless_collisions);
        CHECK(lean_stats.steps > 0u);
        CHECK_EQ(lean_stats.lean_steps, lean_stats.steps);  // every step of the one, none of the other
        CHECK_EQ(placed_stats.lean_steps, 0u);
        CHECK_EQ(lean_stats.blameless_collisions > 0u, at_fault_only == 1);
    }
}

// at_fault_collisions_only. In the rear-end scenario a vehicle drives into the rear of the ego, which keeps its
// logged speed: without the option that is a collision, which stops the ego with a penalty; with it the step has no
// collision and ends the episode as a truncation. Up to that step the option changes nothing. In both forms of the
// step: lean (the collision check on the tape's frame judges the fault itself) and with the replayed agents placed
// (sim_at_fault_collision).
void check_collisions_the_ego_is_not_at_fault_for(int place_all_partners) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = tape_config(1);  // an infraction stops the ego, which ends the episode
    SimTapeOptions every_collision{};
    every_collision.place_all_partners = place_all_partners;
    SimTapeOptions only_at_fault = every_collision;
    only_at_fault.at_fault_collisions_only = 1;
    const int collision_key = log_key("collision_rate");
    const int pedestrian_key = log_key("pedestrian_collision_rate");
    const int length_key = log_key("episode_length");

    struct Outcome {
        int steps = 0;
        float reward = 0.0f;
        unsigned char terminal = 0, truncation = 0, mask_after_reset = 0;
        std::vector<float> rewards;
        SimLogValues log{};
        SimTapeStats stats{};
    };
    const auto run = [&](int scenario, const SimTapeOptions *options) {
        TapeWorker tape(config, {1}, options);
        tape.force(0, scenario, 123);
        sim_vec_env_reset_one(tape.vec, 0);
        Outcome outcome;
        outcome.mask_after_reset = tape.buffers.masks[0];
        while (outcome.truncation == 0) {
            tape.buffers.actions[0] = tape.buffers.actions[1] = 0.0f;
            sim_vec_env_step_one(tape.vec, 0);
            outcome.steps++;
            outcome.reward = tape.buffers.rewards[0];
            outcome.rewards.push_back(outcome.reward);
            outcome.terminal = tape.buffers.terminals[0];
            outcome.truncation = tape.buffers.truncations[0];
            REQUIRE(outcome.steps <= kEpisodeSteps);
        }
        REQUIRE(sim_vec_env_log(tape.vec, 1.0f, &outcome.log) == 1);
        outcome.stats = tape.stats();
        if (sim_fast_observations_available()) {
            CHECK_EQ(outcome.stats.lean_steps, place_all_partners != 0 ? 0u : outcome.stats.steps);
        }
        // an agent that was passed over while the collision was judged is in the scene again
        for (int partner = 1; partner <= sim_test_tape_partner_count(tape.vec, 0); ++partner) {
            CHECK_EQ(state_of(tape.vec, 0, partner).valid, 1);
        }
        return outcome;
    };

    // the follower alone
    const Outcome counted = run(mixed.rear_end, &every_collision);
    CHECK_EQ(counted.steps, kCollisionStep);
    CHECK_EQ(counted.terminal, 1);
    CHECK_EQ(counted.log.values[collision_key], 1.0f);
    CHECK(counted.reward < -1.0f);  // the collision penalty
    CHECK_EQ(counted.stats.blameless_collisions, 0u);
    const Outcome excused = run(mixed.rear_end, &only_at_fault);
    CHECK_EQ(excused.steps, kCollisionStep);
    CHECK_EQ(excused.terminal, 0);
    CHECK_EQ(excused.truncation, 1);
    CHECK_EQ(excused.log.values[collision_key], 0.0f);
    CHECK_EQ(excused.log.values[length_key], static_cast<float>(kCollisionStep));
    CHECK(excused.reward > -0.5f);
    CHECK_EQ(excused.stats.blameless_collisions, 1u);
    CHECK_EQ(excused.stats.episodes, 1u);
    // the same rewards up to the step of the collision
    REQUIRE(counted.rewards.size() == excused.rewards.size());
    for (size_t step = 0; step + 1 < counted.rewards.size(); ++step) {
        CHECK(replay_test::same_bits(counted.rewards[step], excused.rewards[step]));
    }

    // the follower and a standing pedestrian in the ego's way at the same step: the follower comes first in the
    // agents' order, so without the option it is the collision's partner; with it the pedestrian is, for whom the
    // ego is at fault
    const Outcome first_hit = run(mixed.rear_end_pedestrian, &every_collision);
    CHECK_EQ(first_hit.steps, kCollisionStep);
    CHECK_EQ(first_hit.log.values[collision_key], 1.0f);
    CHECK_EQ(first_hit.log.values[pedestrian_key], 0.0f);
    const Outcome at_fault = run(mixed.rear_end_pedestrian, &only_at_fault);
    CHECK_EQ(at_fault.steps, kCollisionStep);
    CHECK_EQ(at_fault.terminal, 1);
    CHECK_EQ(at_fault.log.values[collision_key], 1.0f);
    CHECK_EQ(at_fault.log.values[pedestrian_key], 1.0f);
    CHECK_EQ(at_fault.stats.blameless_collisions, 0u);

    // an agent inside the ego's rear at the reset: without the option the ego starts stopped, with it the episode
    // ends with its first step
    const Outcome stopped = run(mixed.rear_end_at_reset, &every_collision);
    CHECK_EQ(stopped.mask_after_reset, 0);
    CHECK_EQ(stopped.steps, 1);
    CHECK_EQ(stopped.terminal, 1);
    const Outcome let_go = run(mixed.rear_end_at_reset, &only_at_fault);
    CHECK_EQ(let_go.mask_after_reset, 1);
    CHECK_EQ(let_go.steps, 1);
    CHECK_EQ(let_go.terminal, 0);
    CHECK_EQ(let_go.log.values[collision_key], 0.0f);
    CHECK_EQ(let_go.stats.blameless_collisions, 1u);
    // the same overlap in the first frame only: the episode still ends with its first step, in which nothing touches
    // the ego (the reset sets the end, not a second collision)
    const Outcome only_at_reset = run(mixed.overlap_at_reset_only, &only_at_fault);
    CHECK_EQ(only_at_reset.mask_after_reset, 1);
    CHECK_EQ(only_at_reset.steps, 1);
    CHECK_EQ(only_at_reset.terminal, 0);
    CHECK_EQ(only_at_reset.log.values[collision_key], 0.0f);
    CHECK_EQ(only_at_reset.log.values[length_key], 1.0f);
    CHECK_EQ(only_at_reset.stats.blameless_collisions, 1u);
    CHECK_EQ(run(mixed.overlap_at_reset_only, &every_collision).mask_after_reset, 0);
}

TEST_CASE(a_collision_the_ego_is_not_at_fault_for_ends_the_episode_without_a_penalty) {
    check_collisions_the_ego_is_not_at_fault_for(0);
    check_collisions_the_ego_is_not_at_fault_for(1);
}

// With the option every episode is the reference's up to a step in which the ego overlaps only agents it is not at
// fault for: there the reference has its collision (a terminal and the penalty) and the tape environment the end of
// the episode. A collision the ego is at fault for is the reference's collision. Every scenario, with the training
// defaults, the ego keeping its logged speed and driving at random; without the scenario in which the option gives
// the collision another partner than the reference's (the test case above has it). In both forms of the step.
void check_at_fault_only_against_the_reference(int place_all_partners) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = training_config(1);
    config.stagger_first_episode = false;
    SimTapeOptions only_at_fault{};
    only_at_fault.at_fault_collisions_only = 1;
    only_at_fault.place_all_partners = place_all_partners;
    TapeWorker tape(config, {5}, &only_at_fault);
    Mismatches mismatches;
    std::mt19937 stream(12);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const int collision_key = log_key("collision_rate");
    int collisions = 0, excused = 0, excused_at_reset = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        if (scenario == mixed.rear_end_pedestrian) continue;
        for (int repeat = 0; repeat < 4; ++repeat) {
            tape.force(0, scenario, 600 + 7 * static_cast<uint64_t>(scenario) + static_cast<uint64_t>(repeat));
            uint64_t blameless = tape.stats().blameless_collisions;
            sim_vec_env_reset_one(tape.vec, 0);
            if (tape.stats().blameless_collisions != blameless) {
                // excused at the reset, where the reference's ego starts stopped (the two scenarios made for it)
                CHECK(scenario == mixed.rear_end_at_reset || scenario == mixed.overlap_at_reset_only);
                ++excused_at_reset;
                continue;
            }
            Comparison comparison;
            begin_comparison(comparison, tape, 0, config, false, mismatches);
            while (!comparison.ended) {
                Mismatches step;
                step.silent = true;
                const bool random = repeat > 0;
                advance(comparison, tape, random ? uniform(stream) : 0.0f, random ? uniform(stream) : 0.0f, step);
                if (tape.stats().blameless_collisions != blameless) {
                    ++blameless;
                    ++excused;
                    CHECK(comparison.ended);
                    CHECK_EQ(comparison.terminal, 0);
                    CHECK_EQ(comparison.truncation, 1);
                    CHECK_EQ(comparison.buffers->terminals[0], 1);  // the reference's ego collided and stopped
                    CHECK(comparison.buffers->rewards[0] < comparison.reward);  // the penalty, with a drawn size
                    CHECK(comparison.has_log && comparison.log.values.values[collision_key] == 1.0f);
                    break;
                }
                for (const std::string &what : step.kept) mismatches.add(what);
                if (comparison.ended) {
                    collisions += comparison.has_log && comparison.log.values.values[collision_key] > 0.0f;
                }
            }
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // both kinds came up: the ego that keeps its logged speed drives into the obstacle scenario's standing vehicle
    // (at fault), and the rear-end scenarios' follower drives into the ego
    CHECK(collisions > 0);
    CHECK(excused > 0);
    CHECK_EQ(excused_at_reset, 8);
    CHECK_EQ(tape.stats().blameless_collisions, static_cast<uint64_t>(excused + excused_at_reset));
    test::note(std::format("{}: {} episodes with a collision the ego was at fault for, {} ended by one it was not",
                           place_all_partners != 0 ? "replayed agents placed" : "lean", collisions,
                           excused + excused_at_reset));
}

TEST_CASE(at_fault_collisions_only_changes_nothing_but_the_collisions_it_excuses) {
    check_at_fault_only_against_the_reference(0);
    check_at_fault_only_against_the_reference(1);
}

// retire_at_route_end against the reference. In the scenario made for it the ego stands 5 m before its route's end
// and keeps its logged speed, 0. In an episode whose drawn goal radius reaches it, the reference gives the goal at
// every step: the first step consumes the one the reset took back, and every regeneration gives the same goal again,
// since more than goal_radius of the route is left. With the option that first step ends the ego's episode, with the
// goal's reward. Every scenario, with the training defaults, the ego keeping its logged speed and driving at random,
// is the reference's up to a step in which the option removes the ego: there the reference has the same reward and
// its ego goes on. In both forms of the step.
void check_retire_at_route_end_against_the_reference(int place_all_partners) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = training_config(1);
    config.stagger_first_episode = false;
    config.pose_noise_xy_m = 0.0;  // the standing ego stays exactly 5 m from its goal
    config.pose_noise_yaw_deg = 0.0;
    SimTapeOptions retire{};
    retire.retire_at_route_end = 1;
    retire.place_all_partners = place_all_partners;
    TapeWorker tape(config, {9}, &retire);
    Mismatches mismatches;
    std::mt19937 stream(31);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const int goals_key = log_key("num_goals_reached");
    const float half_goal = 0.5f * static_cast<float>(config.reward_goal);
    constexpr int kStandingEpisodes = 12;
    int retired = 0, standing_retired = 0, standing_kept = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        const bool standing = scenario == mixed.stands_before_route_end;
        for (int repeat = 0; repeat < (standing ? kStandingEpisodes : 4); ++repeat) {
            const bool random = !standing && repeat > 0;
            tape.force(0, scenario, 400 + 13 * static_cast<uint64_t>(scenario) + static_cast<uint64_t>(repeat));
            sim_vec_env_reset_one(tape.vec, 0);
            Comparison comparison;
            begin_comparison(comparison, tape, 0, config, false, mismatches);
            bool removed = false;
            while (!comparison.ended) {
                Mismatches step;
                step.silent = true;
                advance(comparison, tape, random ? uniform(stream) : 0.0f, random ? uniform(stream) : 0.0f, step);
                removed = state_of(tape.vec, 0, 0).x == replay_test::kInvalidPosition && !comparison.parked();
                if (!removed) {
                    for (const std::string &what : step.kept) mismatches.add(what);
                    continue;
                }
                // the option's step: the reference's reward, the goal's among it; the ego removed
                ++retired;
                CHECK(same_bytes(&comparison.buffers->rewards[0], &tape.buffers.rewards[0], sizeof(float)));
                CHECK(comparison.reward > half_goal);  // no other term of a step's reward comes near the goal's
                CHECK_EQ(comparison.terminal, 1);
                CHECK_EQ(tape.buffers.masks[0], 0);
                CHECK_EQ(comparison.buffers->terminals[0], 0);
                CHECK_EQ(comparison.buffers->masks[0], 1);
                if (standing) {
                    ++standing_retired;
                    CHECK_EQ(comparison.steps, 1);
                    // the reference's ego reaches the same goal again in the next step
                    comparison.buffers->actions[0] = comparison.buffers->actions[1] = 0.0f;
                    sim_vec_env_step(comparison.reference);
                    CHECK(comparison.buffers->rewards[0] > half_goal);
                    CHECK_EQ(comparison.buffers->terminals[0], 0);
                }
                break;
            }
            if (!removed) {
                standing_kept += standing;  // a radius that does not reach the goal: the reference's whole episode
                continue;
            }
            // the tape's episode to its end: the removed ego's steps train nothing, its log has the one goal
            int steps = comparison.steps;
            bool ended = false;
            while (!ended) {
                tape.buffers.actions[0] = tape.buffers.actions[1] = 0.0f;
                sim_vec_env_step_one(tape.vec, 0);
                REQUIRE(++steps <= kEpisodeSteps);
                CHECK_EQ(tape.buffers.rewards[0], 0.0f);
                CHECK_EQ(tape.buffers.terminals[0], 1);
                CHECK_EQ(tape.buffers.masks[0], 0);
                ended = tape.buffers.truncations[0] != 0;
            }
            SimEpisodeLog log{};
            REQUIRE(sim_vec_env_episode_logs(tape.vec, &log, 1) == 1);
            if (standing) CHECK_EQ(log.values.values[goals_key], 1.0f);
            SimLogValues cleared;
            sim_vec_env_log(tape.vec, 0.0f, &cleared);
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // both came up: radii that reach the standing ego's goal and radii that do not
    CHECK(standing_retired > 0);
    CHECK(standing_kept > 0);
    CHECK_EQ(standing_retired + standing_kept, kStandingEpisodes);
    test::note(std::format("{}: {} episodes ended by the option at the route's end, {} of them the standing ego's "
                           "(the other {} of its episodes draw a radius below its 5 m)",
                           place_all_partners != 0 ? "replayed agents placed" : "lean", retired, standing_retired,
                           standing_kept));
}

TEST_CASE(retire_at_route_end_ends_the_episode_at_the_route_s_end_and_changes_nothing_else) {
    check_retire_at_route_end_against_the_reference(0);
    check_retire_at_route_end_against_the_reference(1);
}

// truncate_at_route_end against the reference, on the scenarios and drives of the test above: every episode is the
// reference's up to the step in which the ego reaches the goal at its route's end. That step is the episode's last: a
// truncation and no terminal, the reference's reward without the goal's, and the row the reference shows after it has
// given its ego the same goal again. retire_at_route_end, on as in a training, says nothing beside it. In the three
// forms of the step: lean, the replayed agents copied, the reference's functions.
enum class StepForm { lean, placed, reference_functions };

void check_truncate_at_route_end_against_the_reference(StepForm form) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = training_config(1);
    config.stagger_first_episode = false;
    config.pose_noise_xy_m = 0.0;  // the standing ego stays exactly 5 m from its goal
    config.pose_noise_yaw_deg = 0.0;
    // the reference's new goals cost draws before its row is written: without them the road rows are the tape's
    config.obs_dropout_lane = config.obs_dropout_boundary = 0.0;
    SimTapeOptions truncate{};
    truncate.truncate_at_route_end = 1;
    truncate.retire_at_route_end = 1;
    truncate.place_all_partners = form == StepForm::placed;
    TapeWorker tape(config, {9}, &truncate);
    sim_vec_env_use_reference_observations(tape.vec, form == StepForm::reference_functions ? 1 : 0);
    Mismatches mismatches;
    std::mt19937 stream(31);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    constexpr int kStandingEpisodes = 12;
    int truncated = 0, same_goal_again = 0, standing_truncated = 0, standing_kept = 0;
    uint64_t standing_seed = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        const bool standing = scenario == mixed.stands_before_route_end;
        for (int repeat = 0; repeat < (standing ? kStandingEpisodes : 4); ++repeat) {
            const bool random = !standing && repeat > 0;
            const uint64_t seed = 400 + 13 * static_cast<uint64_t>(scenario) + static_cast<uint64_t>(repeat);
            tape.force(0, scenario, seed);
            sim_vec_env_reset_one(tape.vec, 0);
            Comparison comparison;
            begin_comparison(comparison, tape, 0, config, false, mismatches);
            const uint64_t ends_before = tape.stats().route_ends;
            while (!comparison.ended) {
                Mismatches step;
                step.silent = true;
                advance(comparison, tape, random ? uniform(stream) : 0.0f, random ? uniform(stream) : 0.0f, step);
                if (tape.stats().route_ends == ends_before) {
                    for (const std::string &what : step.kept) mismatches.add(what);
                    continue;
                }
                ++truncated;
                CHECK_EQ(tape.stats().route_ends, ends_before + 1);
                CHECK(comparison.ended);
                CHECK_EQ(comparison.terminal, 0);
                CHECK_EQ(comparison.truncation, 1);
                CHECK_EQ(tape.buffers.masks[0], 0);
                CHECK_NEAR(static_cast<double>(comparison.buffers->rewards[0] - comparison.reward), config.reward_goal,
                           1e-5);
                SimTestAgentGoals goals{}, reference_goals{};
                sim_test_agent_goals(tape.vec, 0, 0, &goals);
                CHECK_EQ(goals.current_goal_idx, goals.goal_count - 1);
                if (standing) {
                    ++standing_truncated;
                    standing_seed = seed;
                    CHECK_EQ(comparison.steps, 1);
                }
                // the reference removes its ego with less than goal_radius of the route left, and makes no new goals at
                // the time limit
                if (comparison.parked() || comparison.buffers->truncations[0] != 0) continue;
                ++same_goal_again;
                sim_test_agent_goals(comparison.reference, 0, 0, &reference_goals);
                const int slot = goals.current_goal_idx, reference_slot = reference_goals.current_goal_idx;
                CHECK_EQ(goals.x[slot], reference_goals.x[reference_slot]);
                CHECK_EQ(goals.y[slot], reference_goals.y[reference_slot]);
                CHECK(same_bytes(comparison.buffers->observations.data(), tape.buffers.observations.data(),
                                 static_cast<size_t>(tape.buffers.row_floats) * sizeof(float)));
                CHECK_EQ(comparison.buffers->terminals[0], 0);
                CHECK_EQ(comparison.buffers->masks[0], 1);
            }
            standing_kept += standing && tape.stats().route_ends == ends_before;
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // both came up: radii that reach the standing ego's goal and radii that do not
    CHECK(standing_truncated > 0);
    CHECK(standing_kept > 0);
    CHECK_EQ(standing_truncated + standing_kept, kStandingEpisodes);
    CHECK(same_goal_again >= standing_truncated);

    // the episode's log has no goal, and the step after it begins another episode
    tape.force(0, mixed.stands_before_route_end, standing_seed);
    sim_vec_env_reset_one(tape.vec, 0);
    tape.buffers.actions[0] = tape.buffers.actions[1] = 0.0f;
    sim_vec_env_step_one(tape.vec, 0);
    CHECK_EQ(tape.buffers.truncations[0], 1);
    SimEpisodeLog log{};
    REQUIRE(sim_vec_env_episode_logs(tape.vec, &log, 1) == 1);
    CHECK_EQ(log.values.values[log_key("num_goals_reached")], 0.0f);
    CHECK_EQ(log.values.values[log_key("reward_components/goal")], 0.0f);
    CHECK_EQ(log.values.values[log_key("episode_length")], 1.0f);
    const uint64_t episodes = tape.stats().episodes;
    sim_vec_env_step_one(tape.vec, 0);
    CHECK_EQ(tape.stats().episodes, episodes + 1);
    CHECK_EQ(tape.episode(0).timestep, 0);
    test::note(std::format("{}: {} episodes ended by the option at the route's end, {} of them the standing ego's",
                           form == StepForm::lean     ? "lean"
                           : form == StepForm::placed ? "replayed agents placed"
                                                      : "the reference's functions",
                           truncated, standing_truncated));
}

TEST_CASE(truncate_at_route_end_ends_the_episode_as_its_time_limit_does_and_changes_nothing_else) {
    check_truncate_at_route_end_against_the_reference(StepForm::lean);
    check_truncate_at_route_end_against_the_reference(StepForm::placed);
    check_truncate_at_route_end_against_the_reference(StepForm::reference_functions);
}

// next_scenario_at_route_end against the reference, on the same scenarios and drives: every episode is the reference's up
// to the step in which the ego reaches the goal at its route's end. That step has the reference's reward, the goal's among
// it, and is a truncation and no terminal. Its row, its mask and its agents are already those of the next scenario's
// reset, and the steps after it are that episode's: the reference's bits again. The two other options, on beside it, say
// nothing.
void check_next_scenario_at_route_end_against_the_reference(StepForm form) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = training_config(1);
    config.stagger_first_episode = false;
    config.pose_noise_xy_m = 0.0;  // the standing ego stays exactly 5 m from its goal
    config.pose_noise_yaw_deg = 0.0;
    SimTapeOptions goes_on{};
    goes_on.next_scenario_at_route_end = 1;
    goes_on.truncate_at_route_end = 1;
    goes_on.retire_at_route_end = 1;
    goes_on.place_all_partners = form == StepForm::placed;
    TapeWorker tape(config, {9}, &goes_on);
    sim_vec_env_use_reference_observations(tape.vec, form == StepForm::reference_functions ? 1 : 0);
    Mismatches mismatches;
    std::mt19937 stream(31);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const float half_goal = 0.5f * static_cast<float>(config.reward_goal);
    constexpr int kStandingEpisodes = 12;
    int paid = 0, standing_paid = 0, standing_kept = 0, next_steps = 0;
    uint64_t standing_seed = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        const bool standing = scenario == mixed.stands_before_route_end;
        for (int repeat = 0; repeat < (standing ? kStandingEpisodes : 4); ++repeat) {
            const bool random = !standing && repeat > 0;
            const uint64_t seed = 400 + 13 * static_cast<uint64_t>(scenario) + static_cast<uint64_t>(repeat);
            tape.force(0, scenario, seed);
            sim_vec_env_reset_one(tape.vec, 0);
            Comparison comparison;
            begin_comparison(comparison, tape, 0, config, false, mismatches);
            // where the ego goes on: a nuPlan or a NuRec scenario, none of which is at its route's end in the few steps
            // played there
            const int next_scenario = repeat % mixed.first_synthetic;
            tape.force(0, next_scenario, seed + 5000);
            const SimTapeStats before = tape.stats();
            while (!comparison.ended) {
                Mismatches step;
                step.silent = true;
                advance(comparison, tape, random ? uniform(stream) : 0.0f, random ? uniform(stream) : 0.0f, step);
                if (tape.stats().route_ends == before.route_ends) {
                    for (const std::string &what : step.kept) mismatches.add(what);
                }
            }
            if (tape.stats().route_ends == before.route_ends) {
                standing_kept += standing;
                continue;
            }
            ++paid;
            if (standing) {
                ++standing_paid;
                standing_seed = seed;
                CHECK_EQ(comparison.steps, 1);
            }
            CHECK(same_bytes(&comparison.buffers->rewards[0], &tape.buffers.rewards[0], sizeof(float)));
            CHECK(comparison.reward > half_goal);  // no other term of a step's reward comes near the goal's
            CHECK_EQ(comparison.terminal, 0);
            CHECK_EQ(comparison.truncation, 1);
            CHECK_EQ(tape.buffers.masks[0], 1);
            CHECK_EQ(tape.stats().route_ends, before.route_ends + 1);
            CHECK_EQ(tape.stats().episodes, before.episodes + 1);
            CHECK_EQ(tape.episode(0).scenario, next_scenario);
            CHECK_EQ(tape.episode(0).seed, seed + 5000);
            CHECK_EQ(tape.episode(0).timestep, 0);
            Comparison next;
            begin_comparison(next, tape, 0, config, false, mismatches);
            for (int step = 0; step < 3 && !next.ended; ++step) {
                advance(next, tape, 0.0f, 0.0f, mismatches);
                ++next_steps;
            }
            CHECK_EQ(tape.stats().route_ends, before.route_ends + 1);
        }
    }
    CHECK_EQ(mismatches.count, 0);
    // both came up: radii that reach the standing ego's goal and radii that do not
    CHECK(standing_paid > 0);
    CHECK(standing_kept > 0);
    CHECK_EQ(standing_paid + standing_kept, kStandingEpisodes);
    CHECK(next_steps >= 2 * paid);

    // the ended episode's log has the goal, and the step after it is the new episode's first
    SimLogValues cleared;
    sim_vec_env_log(tape.vec, 0.0f, &cleared);
    tape.force(0, mixed.stands_before_route_end, standing_seed);
    sim_vec_env_reset_one(tape.vec, 0);
    tape.force(0, 0, 1);
    tape.buffers.actions[0] = tape.buffers.actions[1] = 0.0f;
    sim_vec_env_step_one(tape.vec, 0);
    CHECK_EQ(tape.buffers.truncations[0], 1);
    SimEpisodeLog log{};
    REQUIRE(sim_vec_env_episode_logs(tape.vec, &log, 1) == 1);
    CHECK_EQ(log.values.values[log_key("num_goals_reached")], 1.0f);
    CHECK_EQ(log.values.values[log_key("reward_components/goal")], static_cast<float>(config.reward_goal));
    CHECK_EQ(log.values.values[log_key("episode_length")], 1.0f);
    sim_vec_env_step_one(tape.vec, 0);
    CHECK_EQ(tape.episode(0).scenario, 0);
    CHECK_EQ(tape.episode(0).timestep, 1);
    CHECK_EQ(tape.buffers.truncations[0], 0);
    test::note(std::format("{}: {} egos paid at their route's end went on in another scenario, {} of them the standing one",
                           form == StepForm::lean     ? "lean"
                           : form == StepForm::placed ? "replayed agents placed"
                                                      : "the reference's functions",
                           paid, standing_paid));
}

TEST_CASE(next_scenario_at_route_end_pays_the_goal_goes_on_at_once_and_changes_nothing_else) {
    check_next_scenario_at_route_end_against_the_reference(StepForm::lean);
    check_next_scenario_at_route_end_against_the_reference(StepForm::placed);
    check_next_scenario_at_route_end_against_the_reference(StepForm::reference_functions);
}

// What else removes an ego at its route's end. The logged ego, which the worker's replays, drives at 2.9 m/s to three
// goals 19 m apart, the third 5 cm before its route's end at x = 195, and reaches it at step 64 with 1.4 m of the route
// left: less than goal_radius (2 m), where the reference removes it, a terminal. With truncate_at_route_end or
// next_scenario_at_route_end it is paid like any goal, the route's end is the next one, and step 65 reaches that and ends
// the episode. Several in a row: the options leave the environment as it was. With next_scenario_at_route_end the ego is
// paid for that end too and goes on in a drawn scenario: half of the store's starts are dead (no route left), and it goes
// on in none of them, although valid_starts_only is off. And an ego that has no route left at a reset of its own is
// removed there with the options too (valid_starts_only draws again for it).
TEST_CASE(the_route_end_options_remove_no_ego_in_a_step_and_leave_a_reset_alone) {
    ScenarioBin drives = replay_test::stands_before_route_end_scenario(0.0f);  // the light is green
    spc::BinAgent &ego = drives.agents[0];
    for (size_t frame = 0; frame < ego.x.size(); ++frame) {
        ego.x[frame] = 137.95f + 0.29f * static_cast<float>(frame);
        ego.vx[frame] = 2.9f;
    }
    const std::vector<Item> items = {
        Item{subsampled(drives), 0, "ends"},
        Item{subsampled(replay_test::stands_before_route_end_scenario(1.0f)), 0, "ends"}};
    const Packed packed
        = replay_test::pack("route_ends", {spc::replay_map_only(replay_test::small_scenario())}, {"small_ends.bin"}, items);
    const Store store(packed.store_path);
    SimEnvConfig config = tape_config(1);
    config.min_goal_spacing = config.max_goal_spacing = 19.0;
    const SimEnvConfig on_demand = lists_on_demand(config);
    char error[SIM_ERROR_CAPACITY] = {};
    Source source;
    source.store = store.handle;
    source.maps = sim_tape_maps_load(&on_demand, store.handle, (packed.directory + "/maps").c_str(), error, sizeof error);
    if (source.maps == nullptr) test::note(error);
    REQUIRE(source.maps != nullptr);
    const float half_goal = 0.5f * static_cast<float>(config.reward_goal);
    enum class End { removed, truncated, next_scenario };
    for (const End end : {End::removed, End::truncated, End::next_scenario}) {
        const bool removed = end == End::removed, goes_on = end == End::next_scenario;
        SimTapeOptions options{};
        options.ego_follows_log = 1;
        options.truncate_at_route_end = end == End::truncated;
        options.next_scenario_at_route_end = goes_on;
        TapeWorker tape(config, {3}, &options, &source);
        const uint64_t episodes = goes_on ? 8 : 2;
        for (uint64_t episode = 1; episode <= episodes; ++episode) {
            if (!goes_on || episode == 1) {  // later the paid ego is in its next episode already
                tape.force(0, 0, 10 + episode);
                sim_vec_env_reset_one(tape.vec, 0);
            }
            int steps = 0;
            std::vector<int> goal_steps;
            SimTestAgentGoals goals{};  // before the last step
            do {
                sim_test_agent_goals(tape.vec, 0, 0, &goals);
                sim_vec_env_step_one(tape.vec, 0);
                REQUIRE(++steps <= kEpisodeSteps);
                if (tape.buffers.rewards[0] > half_goal) goal_steps.push_back(steps);
            } while (tape.buffers.terminals[0] == 0 && tape.buffers.truncations[0] == 0);
            CHECK(goal_steps == (goes_on ? std::vector<int>{20, 42, 64, 65} : std::vector<int>{20, 42, 64}));
            CHECK_EQ(steps, removed ? 64 : 65);
            CHECK_EQ(tape.buffers.terminals[0], removed ? 1 : 0);
            CHECK_EQ(tape.buffers.truncations[0], removed ? 0 : 1);
            CHECK_EQ(tape.buffers.masks[0], goes_on ? 1 : 0);
            CHECK_EQ(tape.episode(0).scenario, 0);
            CHECK_EQ(tape.episode(0).timestep, goes_on ? 0 : steps);
            CHECK_EQ(tape.stats().route_ends, episode);
            CHECK_EQ(goals.goal_count, 3);
            CHECK_EQ(goals.current_goal_idx, 2);
            if (!removed) CHECK_EQ(goals.x[2], 195.0f);
        }
        CHECK_EQ(tape.stats().rejected_starts > 0, goes_on);
        tape.force(0, 1, 21);
        sim_vec_env_reset_one(tape.vec, 0);
        CHECK_EQ(tape.buffers.masks[0], 0);
        CHECK_EQ(state_of(tape.vec, 0, 0).x, replay_test::kInvalidPosition);
        CHECK_EQ(tape.stats().route_ends, episodes);
    }
    if (sim_tape_maps_release(source.maps, error, sizeof error) != 0) test::note(error);
}

// ego_follows_log (measurements of a store): the ego replays its log and is scored as the policy's ego is, which is
// the reference's replay with sdc_controller replay, bit for bit; the actions are not read (random ones are given).
// Every scenario, with the training defaults: after every step the ego is where its log has it. The logged ego of the
// two-lights scenario crosses the second light's stop line on red: a red light run in its episode's log. In both
// forms of the step.
void check_ego_following_its_log(int place_all_partners) {
    const Mixed &mixed = shared().mixed;
    SimEnvConfig config = training_config(1);
    config.stagger_first_episode = false;
    SimEnvConfig reference_config = config;
    reference_config.sdc_controller = SIM_CONTROLLER_REPLAY;
    SimTapeOptions follow{};
    follow.ego_follows_log = 1;
    follow.place_all_partners = place_all_partners;
    TapeWorker tape(config, {21}, &follow);
    Mismatches mismatches;
    std::mt19937 stream(5);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    int steps = 0, off_log = 0, parked = 0;
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        tape.force(0, scenario, 700 + static_cast<uint64_t>(scenario));
        sim_vec_env_reset_one(tape.vec, 0);
        Comparison comparison;
        begin_comparison(comparison, tape, 0, reference_config, false, mismatches);
        SimReplayAgent logged{};
        sim_vec_env_replay_agent(comparison.reference, 0, 0, &logged);
        REQUIRE(logged.trajectory_size == kEpisodeSteps + 1);
        while (!comparison.ended) {
            advance(comparison, tape, uniform(stream), uniform(stream), mismatches);
            const SimTestAgentState ego = state_of(tape.vec, 0, 0);
            const size_t frame = static_cast<size_t>(comparison.steps);
            ++steps;
            // the step that removes the ego at its route's end leaves it parked (the next one's move_expert puts it
            // back on its log, removed: in the reference too)
            parked += ego.x == replay_test::kInvalidPosition;
            off_log += ego.x != replay_test::kInvalidPosition
                       && (!replay_test::same_bits(ego.x, logged.log_x[frame])
                           || !replay_test::same_bits(ego.y, logged.log_y[frame]));
        }
        if (scenario == mixed.two_lights) {
            REQUIRE(comparison.has_log);
            CHECK_EQ(comparison.log.values.values[log_key("red_light_violation_rate")], 1.0f);
        }
    }
    CHECK_EQ(mismatches.count, 0);
    CHECK_EQ(off_log, 0);
    CHECK(parked <= 2);  // the logged egos that reach their route's end: goal-at-reset's, perhaps another
    CHECK(steps > 10 * mixed.scenario_count);
}

TEST_CASE(an_ego_that_follows_its_log_is_the_reference_s_replayed_ego) {
    check_ego_following_its_log(0);
    check_ego_following_its_log(1);
}

// The scenario of an episode: a dataset by weight, then one of its scenarios; the SimVecEnv's seeds decide the
// whole sequence.
TEST_CASE(scenarios_are_drawn_by_dataset_weight_and_by_the_seed) {
    const Mixed &mixed = shared().mixed;
    const SimEnvConfig config = tape_config(2);
    const int draws = 3000;
    const auto sequence = [&](const SimTapeOptions *options, const std::vector<uint64_t> &seeds, bool reseed) {
        TapeWorker tape(config, reseed ? std::vector<uint64_t>{1, 2} : seeds, options);
        if (reseed) sim_vec_env_reseed(tape.vec, seeds.data());
        std::vector<std::pair<int, uint64_t>> drawn;
        for (int draw = 0; draw < draws; ++draw) {
            sim_vec_env_reset_one(tape.vec, draw % 2);
            const SimTapeEpisode episode = tape.episode(draw % 2);
            CHECK(episode.seed < (uint64_t{1} << 63));
            drawn.emplace_back(episode.scenario, episode.seed);
        }
        return drawn;
    };
    const auto dataset_of = [&](int scenario) {
        return scenario < mixed.first_nurec ? 0 : scenario < mixed.first_synthetic ? 1 : 2;
    };
    const auto shares = [&](const std::vector<std::pair<int, uint64_t>> &drawn) {
        std::array<int, 3> count{};
        for (const auto &[scenario, seed] : drawn) count[static_cast<size_t>(dataset_of(scenario))]++;
        return std::array<double, 3>{static_cast<double>(count[0]) / draws, static_cast<double>(count[1]) / draws,
                                     static_cast<double>(count[2]) / draws};
    };

    // no weights: every scenario as likely as any other
    const std::vector<std::pair<int, uint64_t>> uniform = sequence(nullptr, {41, 42}, false);
    std::vector<int> counts(static_cast<size_t>(mixed.scenario_count), 0);
    std::set<uint64_t> seeds;
    for (const auto &[scenario, seed] : uniform) {
        counts[static_cast<size_t>(scenario)]++;
        seeds.insert(seed);
    }
    for (int scenario = 0; scenario < mixed.scenario_count; ++scenario) {
        const double expected = static_cast<double>(draws) / mixed.scenario_count;
        CHECK(std::fabs(counts[static_cast<size_t>(scenario)] - expected) < 5.0 * std::sqrt(expected));
    }
    CHECK_EQ(seeds.size(), static_cast<size_t>(draws));  // every episode has a seed of its own
    CHECK(*seeds.rbegin() >= (uint64_t{1} << 62));       // of 63 bits, all of them drawn
    // the seeds decide the sequence, at creation and at a reseed
    CHECK(sequence(nullptr, {41, 42}, false) == uniform);
    CHECK(sequence(nullptr, {41, 42}, true) == uniform);
    CHECK(sequence(nullptr, {41, 43}, false) != uniform);

    // weights: 90 % nuPlan and 10 % NuRec, whatever the datasets' sizes; a dataset without weight is never drawn
    const double weights[3] = {9.0, 1.0, 0.0};
    SimTapeOptions weighted{};
    weighted.dataset_weights = weights;
    const std::vector<std::pair<int, uint64_t>> by_weight = sequence(&weighted, {41, 42}, false);
    const std::array<double, 3> share = shares(by_weight);
    CHECK_NEAR(share[0], 0.9, 0.03);
    CHECK_NEAR(share[1], 0.1, 0.03);
    CHECK_EQ(share[2], 0.0);
    std::set<int> nurec;
    for (const auto &[scenario, seed] : by_weight) {
        if (dataset_of(scenario) == 1) nurec.insert(scenario);
    }
    CHECK_EQ(nurec.size(), 4u);  // every scenario of a drawn dataset comes up
    const double last_only[3] = {0.0, 0.0, 2.5};
    weighted.dataset_weights = last_only;
    CHECK_EQ(shares(sequence(&weighted, {41, 42}, false))[2], 1.0);
    const double first_only[3] = {1.0, 0.0, 0.0};
    weighted.dataset_weights = first_only;
    CHECK_EQ(shares(sequence(&weighted, {41, 42}, false))[0], 1.0);
}

// valid_starts_only on a store of starts on one map, whose road edges lie at y = -4 and y = 4 (the ego is 2 m wide, and
// spawn_agent's test makes its box 10 % larger: 10 cm on either side). Without the option every start is played, and
// three of them are dead: their first row has mask 0 and their first step is their last. With it a reset draws until
// the start is valid: the episodes are those without the option, in their order, less the ones that start badly. A
// scenario that is named is played as it is, with the option too.
TEST_CASE(valid_starts_only_draws_again_until_the_ego_starts_on_the_road_and_alive) {
    const auto off_the_lane = [](float clearance_m) {
        ScenarioBin scenario = replay_test::small_scenario();
        spc::BinAgent &ego = scenario.agents[0];
        std::fill(ego.y.begin(), ego.y.end(), 4.0f - 0.5f * ego.width[0] - clearance_m);
        return scenario;
    };
    struct Start {
        const char *what;
        ScenarioBin scenario;
        bool alive, valid;
    };
    const std::vector<Start> starts = {
        {"on its lane", replay_test::small_scenario(), true, true},
        {"15 cm from the road's edge", off_the_lane(0.15f), true, true},
        {"5 cm from the road's edge", off_the_lane(0.05f), true, false},
        {"5 cm over the road's edge", off_the_lane(-0.05f), false, false},
        {"1 m before its route's end", replay_test::stands_before_route_end_scenario(1.0f), false, false},
        {"inside another agent", rear_end_at_reset_scenario(), false, false},
    };
    std::vector<Item> items;
    for (const Start &start : starts) items.push_back(Item{subsampled(start.scenario), 0, "starts"});
    const Packed packed
        = replay_test::pack("starts", {spc::replay_map_only(replay_test::small_scenario())}, {"small_starts.bin"}, items);
    const Store store(packed.store_path);
    SimEnvConfig config = training_config(1);
    const SimEnvConfig on_demand = lists_on_demand(config);
    char error[SIM_ERROR_CAPACITY] = {};
    Source source;
    source.store = store.handle;
    source.maps = sim_tape_maps_load(&on_demand, store.handle, (packed.directory + "/maps").c_str(), error, sizeof error);
    if (source.maps == nullptr) test::note(error);
    REQUIRE(source.maps != nullptr);
    SimTapeOptions valid_only{};
    valid_only.valid_starts_only = 1;
    using Draw = std::pair<int, uint64_t>;
    const auto draws_of = [&](TapeWorker &tape, int count) {
        std::vector<Draw> draws;
        for (int draw = 0; draw < count; ++draw) {
            sim_vec_env_reset_one(tape.vec, 0);
            const SimTapeEpisode episode = tape.episode(0);
            draws.emplace_back(episode.scenario, episode.seed);
            CHECK_EQ(tape.buffers.masks[0] != 0, starts[static_cast<size_t>(episode.scenario)].alive);
        }
        return draws;
    };
    {
        // a named scenario: played as it is
        TapeWorker plain(config, {1}, nullptr, &source), option(config, {1}, &valid_only, &source);
        for (size_t start = 0; start < starts.size(); ++start) {
            for (TapeWorker *tape : {&plain, &option}) {
                tape->force(0, static_cast<int>(start), 900 + start);
                sim_vec_env_reset_one(tape->vec, 0);
                CHECK_EQ(tape->episode(0).scenario, static_cast<int>(start));
                if ((tape->buffers.masks[0] != 0) != starts[start].alive) test::note(starts[start].what);
                CHECK_EQ(tape->buffers.masks[0] != 0, starts[start].alive);
                sim_vec_env_step_one(tape->vec, 0);
                if (!starts[start].alive) CHECK_EQ(tape->buffers.truncations[0], 1);
            }
        }
        CHECK_EQ(option.stats().rejected_starts, 0u);
        CHECK_EQ(option.stats().episodes, starts.size());
    }
    for (const int at_fault_only : {0, 1}) {
        // drawn ones: the plain worker's, less those that start badly. With at_fault_collisions_only the overlap at the
        // reset is excused, so that start has mask 1; its episode still ends with its first step.
        SimTapeOptions plain_options{}, options = valid_only;
        plain_options.at_fault_collisions_only = options.at_fault_collisions_only = at_fault_only;
        TapeWorker plain(config, {77}, &plain_options, &source), option(config, {77}, &options, &source);
        std::vector<Draw> every, expected, drawn;
        for (int draw = 0; draw < 900; ++draw) {
            sim_vec_env_reset_one(plain.vec, 0);
            every.emplace_back(plain.episode(0).scenario, plain.episode(0).seed);
        }
        std::set<int> scenarios;
        size_t rejected = 0;
        for (const Draw &draw : every) {
            scenarios.insert(draw.first);
            if (starts[static_cast<size_t>(draw.first)].valid && expected.size() < 200u) expected.push_back(draw);
            if (!starts[static_cast<size_t>(draw.first)].valid && expected.size() < 200u) ++rejected;
        }
        CHECK_EQ(scenarios.size(), starts.size());
        REQUIRE(expected.size() == 200u);
        drawn = draws_of(option, 200);
        CHECK(drawn == expected);
        CHECK_EQ(option.stats().episodes, 200u);
        CHECK_EQ(option.stats().rejected_starts, rejected);
        CHECK_EQ(option.stats().blameless_collisions, 0u);
        CHECK_EQ(plain.stats().episodes, every.size());
        CHECK_EQ(plain.stats().rejected_starts, 0u);
        CHECK_EQ(plain.stats().blameless_collisions > 0u, at_fault_only != 0);
    }
    {
        // the first episode of a sub-environment is the staggered one whatever was drawn before it: a new worker whose
        // first scenario is the named one gives the same row and the same end
        config = training_config(1);
        int after_a_rejection = 0, ends_early = 0;
        for (uint64_t seed = 1; seed <= 24; ++seed) {
            TapeWorker option(config, {seed}, &valid_only, &source), named(config, {seed}, nullptr, &source);
            sim_vec_env_reset_one(option.vec, 0);
            const SimTapeEpisode episode = option.episode(0);
            named.force(0, episode.scenario, episode.seed);
            sim_vec_env_reset_one(named.vec, 0);
            CHECK_EQ(named.episode(0).episode_end_timestep, episode.episode_end_timestep);
            CHECK(same_bytes(named.buffers.observations.data(), option.buffers.observations.data(),
                             named.buffers.observations.size() * sizeof(float)));
            after_a_rejection += option.stats().rejected_starts > 0u;
            ends_early += option.stats().rejected_starts > 0u && episode.episode_end_timestep < kEpisodeSteps;
        }
        CHECK(after_a_rejection > 8);
        CHECK(ends_early > 8);
    }
    CHECK_EQ(sim_tape_maps_release(source.maps, error, sizeof error), 0);
}

// What a tape SimVecEnv is not made for is refused with a message that says why.
// The road lists on demand (sim/fast_map.h SimNeighborCell) against the reference's neighbour cache: the list of every
// grid cell of every map, asked for by several threads at once, and the episodes of a worker on maps with the cache.
TEST_CASE(road_lists_on_demand_are_the_reference_s_neighbor_cache) {
    // the maps once more, with the cache, from copies: the map cache's key is the path, and a map it holds already
    // would be shared with the fixture's maps
    const std::string copied = replay_test::fresh_directory("maps_with_neighbor_cache");
    std::filesystem::copy(shared().mixed.map_dir, copied + "/maps");
    const int rows = 4, steps = 500;
    const SimEnvConfig config = training_config(rows), on_demand = lists_on_demand(config);
    char error[SIM_ERROR_CAPACITY] = {};
    const auto load = [&](const SimEnvConfig &with) {
        SimTapeMaps *maps
            = sim_tape_maps_load(&with, shared().store->handle, (copied + "/maps").c_str(), error, sizeof error);
        if (maps == nullptr) test::note(error);
        REQUIRE(maps != nullptr);
        return maps;
    };

    // maps of which no list is built yet: the threads start at the same cells at the same time
    SimTapeMaps *fresh = load(on_demand);
    const int thread_count = 8, map_count = sim_tape_maps_count(fresh);
    REQUIRE(map_count > 2);
    std::vector<std::vector<const uint16_t *>> seen(static_cast<size_t>(thread_count));
    std::vector<std::thread> threads;
    for (int thread = 0; thread < thread_count; ++thread) {
        threads.emplace_back([&, thread] {
            for (int map = 0; map < map_count; ++map) {
                const int cells = std::min(sim_test_tape_grid_cells(fresh, map), 20000);
                for (int cell = 0; cell < cells; ++cell) {
                    const uint16_t *list = nullptr;
                    int lane_count = 0;
                    sim_test_tape_road_list(fresh, map, cell, &list, &lane_count);
                    seen[static_cast<size_t>(thread)].push_back(list);
                }
            }
        });
    }
    for (std::thread &thread : threads) thread.join();
    for (const std::vector<const uint16_t *> &lists : seen) CHECK(lists == seen[0]);  // one list per cell, kept
    CHECK(std::ranges::find(seen[0], nullptr) == seen[0].end());

    // the cells' lists against the cache's, which the same maps get when a config with the cache loads them too
    SimTapeMaps *cached = load(config);
    int64_t cells = 0, empty_cells = 0, entries = 0, different_cells = 0;
    for (int map = 0; map < map_count; ++map) {
        const int map_cells = sim_test_tape_grid_cells(cached, map);
        CHECK_EQ(map_cells, sim_test_tape_grid_cells(fresh, map));
        for (int cell = 0; cell < map_cells; ++cell) {
            const uint16_t *expected = nullptr, *list = nullptr;
            int expected_lanes = 0, lanes = 0;
            const int expected_count = sim_test_tape_road_list(cached, map, cell, &expected, &expected_lanes);
            const int count = sim_test_tape_road_list(fresh, map, cell, &list, &lanes);
            different_cells += count != expected_count || lanes != expected_lanes
                               || (count > 0 && (list == expected || !std::equal(list, list + count, expected)));
            ++cells;
            empty_cells += count == 0;
            entries += count;
        }
    }
    CHECK_EQ(different_cells, 0);
    CHECK(empty_cells > 0);
    CHECK(entries > cells);
    test::note(std::format("{} cells of {} maps, {} of them without a road in their window, {:.1f} road segments per "
                           "list",
                           cells, map_count, empty_cells, static_cast<double>(entries) / static_cast<double>(cells)));

    // a worker on the maps with the cache gives the episodes of one on the fixture's maps
    const std::vector<uint64_t> seeds = {51, 52, 53, 54};
    Source with_cache = shared().source;
    with_cache.maps = cached;
    with_cache.neighbor_cache = true;
    {
        TapeWorker demand(config, seeds), cache(config, seeds, nullptr, &with_cache);
        CHECK_EQ(demand.config.use_neighbor_cache, false);
        CHECK_EQ(cache.config.use_neighbor_cache, true);
        std::mt19937 stream(91);
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        int different_steps = 0;
        sim_vec_env_reset(demand.vec, nullptr);
        sim_vec_env_reset(cache.vec, nullptr);
        for (int step = 0; step <= steps; ++step) {
            different_steps += !same_bytes(demand.buffers.observations.data(), cache.buffers.observations.data(),
                                           demand.buffers.observations.size() * sizeof(float))
                               || demand.buffers.rewards != cache.buffers.rewards
                               || demand.buffers.terminals != cache.buffers.terminals
                               || demand.buffers.truncations != cache.buffers.truncations
                               || demand.buffers.masks != cache.buffers.masks;
            for (size_t index = 0; index < demand.buffers.actions.size(); ++index) {
                demand.buffers.actions[index] = cache.buffers.actions[index] = uniform(stream);
            }
            sim_vec_env_step(demand.vec);
            sim_vec_env_step(cache.vec);
        }
        CHECK_EQ(different_steps, 0);
        CHECK(demand.stats().episodes > static_cast<uint64_t>(2 * rows));
    }
    CHECK_EQ(sim_tape_maps_release(cached, error, sizeof error), 0);
    CHECK_EQ(sim_tape_maps_release(fresh, error, sizeof error), 0);
}

TEST_CASE(configs_stores_and_maps_that_do_not_fit_are_refused) {
    const Mixed &mixed = shared().mixed;
    const SimReplayStore *store = shared().store->handle;
    const SimEnvConfig good = lists_on_demand(tape_config(1));
    Buffers buffers(good);
    const uint64_t seed = 1;
    const auto create_error = [&](const SimEnvConfig &config, const SimTapeOptions *options, int env_count) {
        char error[SIM_ERROR_CAPACITY] = {};
        SimVecEnv *vec = sim_vec_env_create_tape(&config, store, shared().maps, options, env_count, &seed,
                                                 buffers.view, error, sizeof error);
        CHECK(vec == nullptr);
        sim_vec_env_destroy(vec);
        return std::string(error);
    };
    const auto load_error = [&](const SimEnvConfig &config, const SimReplayStore *from, const std::string &map_dir) {
        char error[SIM_ERROR_CAPACITY] = {};
        SimTapeMaps *maps = sim_tape_maps_load(&config, from, map_dir.c_str(), error, sizeof error);
        CHECK(maps == nullptr);
        sim_tape_maps_release(maps, nullptr, 0);
        return std::string(error);
    };
    const int live_maps = sim_map_cache_live_count();

    SimEnvConfig bad = good;
    bad.simulation_mode = SIM_SIMULATION_MODE_GIGAFLOW;
    CHECK(contains(create_error(bad, nullptr, 1), "simulation_mode replay"));
    CHECK(contains(load_error(bad, store, mixed.map_dir), "simulation_mode replay"));
    bad = good;
    bad.control_mode = SIM_CONTROL_MODE_CONTROL_VEHICLES;
    CHECK(contains(create_error(bad, nullptr, 1), "control_sdc_only"));
    bad = good;
    bad.sdc_controller = SIM_CONTROLLER_REPLAY;  // the reference's logged ego: no row for the policy
    CHECK(contains(create_error(bad, nullptr, 1), "sdc_controller policy"));
    bad = good;
    bad.goal_source = SIM_GOAL_SOURCE_GT;
    CHECK(contains(create_error(bad, nullptr, 1), "goal_source route"));
    bad = good;
    bad.init_step = 3;
    CHECK(contains(create_error(bad, nullptr, 1), "init_step"));
    bad = good;
    bad.use_neighbor_cache = true;
    CHECK(contains(create_error(bad, nullptr, 1), "the maps were loaded with use_neighbor_cache 0, this config has 1"));
    bad = good;
    bad.speed_limit_random_prob = 0.5;
    CHECK(contains(create_error(bad, nullptr, 1), "speed_limit_random_prob"));
    bad = good;
    bad.partner_blindness_prob = 0.1;
    CHECK(contains(create_error(bad, nullptr, 1), "partner_blindness_prob"));
    bad = good;
    bad.phantom_braking_prob = 0.1;
    CHECK(contains(create_error(bad, nullptr, 1), "phantom_braking_prob"));
    bad = good;
    bad.scripted_pedestrian_ratio = 0.3;  // refused by the reference's own check: its pedestrians need gigaflow mode
    CHECK(contains(create_error(bad, nullptr, 1), "scripted_pedestrian_ratio"));
    bad = good;
    bad.scenario_length = 60;
    CHECK(contains(create_error(bad, nullptr, 1), "scenario_length is 60"));
    CHECK(contains(load_error(bad, store, mixed.map_dir), "scenario_length is 60"));
    bad = good;
    bad.dt = 0.1;  // a step of the config is not a frame of the tapes
    CHECK(contains(load_error(bad, store, mixed.map_dir), "between two frames"));
    // the maps were loaded for other road observation ranges or strides: each key of the cached geometry
    const std::array<void (*)(SimEnvConfig &), 6> other_road_cache = {
        [](SimEnvConfig &config) { config.obs_range_road_front_m += 10.0; },
        [](SimEnvConfig &config) { config.obs_range_road_behind_m += 10.0; },
        [](SimEnvConfig &config) { config.obs_range_road_side_m += 10.0; },
        [](SimEnvConfig &config) { config.obs_lane_stride += 1; },
        [](SimEnvConfig &config) { config.obs_boundary_stride += 1; },
        [](SimEnvConfig &config) { config.obs_stride_merge_segments = !config.obs_stride_merge_segments; },
    };
    for (void (*change)(SimEnvConfig &) : other_road_cache) {
        bad = good;
        change(bad);
        CHECK(contains(create_error(bad, nullptr, 1), "observation ranges or strides"));
    }
    // one row per sub-environment
    CHECK(contains(create_error(lists_on_demand(tape_config(2)), nullptr, 1), "one sub-environment per row"));
    CHECK(contains(create_error(good, nullptr, 0), "one sub-environment per row"));
    // weights
    SimTapeOptions options{};
    const double negative[3] = {1.0, -0.5, 1.0};
    options.dataset_weights = negative;
    CHECK(contains(create_error(good, &options, 1), "weight of dataset 1 (nurec)"));
    const double none[3] = {0.0, 0.0, 0.0};
    options.dataset_weights = none;
    CHECK(contains(create_error(good, &options, 1), "sum to 0"));
    const double not_a_number[3] = {1.0, 1.0, std::numeric_limits<double>::quiet_NaN()};
    options.dataset_weights = not_a_number;
    CHECK(contains(create_error(good, &options, 1), "weight of dataset 2 (synthetic)"));

    // maps: another folder, a changed file, another store's maps
    CHECK(contains(load_error(good, store, mixed.packed.directory + "/nowhere"), "cannot be read"));
    const std::string copied = replay_test::fresh_directory("changed_maps");
    std::filesystem::copy(mixed.map_dir, copied + "/maps");
    std::string bytes = replay_test::file_bytes(copied + "/maps/small.bin");
    bytes[bytes.size() / 2] = static_cast<char>(bytes[bytes.size() / 2] ^ 0x10);
    replay_test::write_bytes(copied + "/maps/small.bin", bytes);
    CHECK(contains(load_error(good, store, copied + "/maps"), "is not the map file the store was packed with"));
    CHECK_EQ(sim_map_cache_live_count(), live_maps);  // what was loaded before the refusal is unloaded again

    // a map with more road segments than a road list's 16-bit indices can name
    ScenarioBin long_roads = replay_test::small_scenario();
    for (int road = 0; road < 7; ++road) {
        spc::BinRoad edge = long_roads.roads.back();
        edge.id = static_cast<int>(long_roads.roads.size());
        edge.x.clear();
        for (int point = 0; point < 10000; ++point) edge.x.push_back(static_cast<float>(point));
        edge.y.assign(edge.x.size(), 8.0f + static_cast<float>(road));
        edge.z.assign(edge.x.size(), 0.0f);
        edge.heading.assign(edge.x.size(), 0.0f);
        long_roads.roads.push_back(edge);
    }
    const Packed large = replay_test::pack("large_map", {spc::replay_map_only(long_roads)}, {"large.bin"},
                                           {Item{subsampled(obstacle_scenario()), 0, "synthetic"}});
    {
        const Store large_store(large.store_path);
        CHECK(contains(load_error(good, large_store.handle, large.directory + "/maps"), "16-bit"));
    }
    CHECK_EQ(sim_map_cache_live_count(), live_maps);

    // a store packed where cosf and sinf give other bits: the header's fingerprint, changed in a copy
    std::string store_bytes = replay_test::file_bytes(mixed.packed.store_path);
    store_bytes[offsetof(SimReplayStoreHeader, trig_fingerprint)] ^= 0x01;
    const std::string other_path = copied + "/store.bin";
    replay_test::write_bytes(other_path, store_bytes);
    {
        const Store other(other_path);
        CHECK(contains(load_error(good, other.handle, mixed.map_dir), "cosf and sinf"));
        char error[SIM_ERROR_CAPACITY] = {};
        SimVecEnv *vec = sim_vec_env_create_tape(&good, other.handle, shared().maps, nullptr, 1, &seed, buffers.view,
                                                 error, sizeof error);
        CHECK(vec == nullptr);
        CHECK(contains(error, "another store"));
    }

    // a SimVecEnv keeps its maps: they cannot be released under it
    const Packed small = replay_test::pack(
        "small_store", {spc::replay_map_only(replay_test::small_scenario())}, {"small.bin"},
        {Item{subsampled(obstacle_scenario()), 0, "synthetic"}});
    {
        const Store small_store(small.store_path);
        char error[SIM_ERROR_CAPACITY] = {};
        SimTapeMaps *maps
            = sim_tape_maps_load(&good, small_store.handle, (small.directory + "/maps").c_str(), error, sizeof error);
        if (maps == nullptr) test::note(error);
        REQUIRE(maps != nullptr);
        CHECK_EQ(sim_tape_maps_count(maps), 1);
        CHECK_EQ(sim_map_cache_live_count(), live_maps + 1);
        SimVecEnv *vec = sim_vec_env_create_tape(&good, small_store.handle, maps, nullptr, 1, &seed, buffers.view,
                                                 error, sizeof error);
        REQUIRE(vec != nullptr);
        CHECK_EQ(sim_tape_maps_release(maps, error, sizeof error), -1);
        CHECK(contains(error, "still use the maps"));
        // the forced scenario and seed are checked
        CHECK_EQ(sim_vec_env_tape_next(vec, 0, 1, 5, error, sizeof error), -1);
        CHECK_EQ(sim_vec_env_tape_next(vec, 1, 0, 5, error, sizeof error), -1);
        CHECK_EQ(sim_vec_env_tape_next(vec, 0, 0, uint64_t{1} << 63, error, sizeof error), -1);
        CHECK_EQ(sim_vec_env_tape_next(vec, 0, 0, 5, error, sizeof error), 0);
        sim_vec_env_reset(vec, nullptr);
        sim_vec_env_step(vec);
        sim_vec_env_destroy(vec);
        CHECK_EQ(sim_tape_maps_release(maps, error, sizeof error), 0);
        CHECK_EQ(sim_map_cache_live_count(), live_maps);
    }
    // an ordinary SimVecEnv has no tapes
    SimEnvConfig reference_config = tape_config(1);
    Buffers reference_buffers(reference_config);
    SimVecEnv *reference = replay_test::create_reference_replay(reference_config, {mixed.packed.oracle_paths[0]},
                                                                {seed}, reference_buffers);
    char error[SIM_ERROR_CAPACITY] = {};
    CHECK_EQ(sim_vec_env_tape_next(reference, 0, 0, 5, error, sizeof error), -1);
    SimTapeEpisode episode{};
    CHECK_EQ(sim_vec_env_tape_episode(reference, 0, &episode), -1);
    SimTapeStats stats{};
    stats.steps = 5;
    sim_vec_env_tape_stats(reference, &stats);
    CHECK_EQ(stats.steps, 0u);
    CHECK_EQ(sim_test_tape_partner_count(reference, 0), 0);
    sim_vec_env_destroy(reference);
}

// Real converted nuPlan scenarios, when the machine has them (SPC_REPLAY_NUPLAN_DATA, replay_store_test_util.hpp; the
// cluster's experiments/log_replay_data/nuplan). They are packed into a store of their own, and tape
// sub-environments play every one of them next to the reference on the scenario laid over its city: the whole log
// with the ego driving on whatever it hits, once keeping its course with the reference running the reference's
// functions and once driving at random with drawn reward coefficients and a noisy pose; then, in a new tape SimVecEnv
// with the training defaults, its staggered first episode and one more, driving at random until an infraction ends
// them.
//
// The reference builds a city's geometry once: every scenario of a city is written, in turn, to one path that the map
// cache holds (the cache's key is the path; on a hit init takes the cached roads and grid and the file's own agents
// and traffic controls, and a city's roads are the same in each of these files).
TEST_CASE(real_nuplan_scenarios_play_as_the_reference_s_episodes) {
    const std::string data = replay_test::real_nuplan_data();
    if (data.empty()) {
        test::note("SPC_REPLAY_NUPLAN_DATA is not set: no real nuPlan scenarios on this machine, nothing checked");
        return;
    }
    const std::string root = replay_test::fresh_directory("tape_real");
    const spc::ReplayPackOptions options = replay_test::real_nuplan_options(data, root + "/store");
    const std::expected<spc::ReplayPackReport, std::string> report = spc::replay_pack(options);
    if (!report) test::note(report.error());
    REQUIRE(report.has_value());
    const Store store(options.output_dir + "/" + spc::kReplayStoreFile);
    const SimReplayStoreHeader *header = sim_replay_store_header(store.handle);

    const SimEnvConfig plain = replay_test::undisturbed_config(1, kStep, kEpisodeSteps);
    SimEnvConfig noisy = plain;
    noisy.reward_randomization = true;
    noisy.pose_noise_xy_m = 0.025;
    noisy.pose_noise_yaw_deg = 0.25;
    const SimEnvConfig training = training_config(1);
    SimEnvConfig later = training;
    later.stagger_first_episode = false;
    const SimEnvConfig tape = lists_on_demand(plain);
    char error[SIM_ERROR_CAPACITY] = {};
    Source source;
    source.store = store.handle;
    source.maps = sim_tape_maps_load(&tape, store.handle, (options.output_dir + "/maps").c_str(), error, sizeof error);
    if (source.maps == nullptr) test::note(error);
    REQUIRE(source.maps != nullptr);
    source.oracle_paths.resize(header->scenario_count);

    Mismatches mismatches;
    std::mt19937 stream(606);
    std::vector<std::string> city_paths;  // by city: the file of the city's scenario that is being played
    int staggered = 0, terminals = 0, full_logs = 0;
    uint64_t partner_steps = 0;
    int scenarios = 0;
    {
        TapeWorker whole_log(plain, {11}, nullptr, &source);
        TapeWorker noisy_log(noisy, {12}, nullptr, &source);
        scenarios = replay_test::for_each_real_nuplan_scenario(
            options, [&](int scenario, int city, const ScenarioBin &city_map, const ScenarioBin &frames) {
                REQUIRE(static_cast<uint32_t>(scenario) < header->scenario_count);
                if (static_cast<size_t>(city) >= city_paths.size()) city_paths.resize(static_cast<size_t>(city) + 1);
                std::string &path = city_paths[static_cast<size_t>(city)];
                const bool first_of_city = path.empty();
                if (first_of_city) path = std::format("{}/oracle_city_{}.bin", root, city);
                replay_test::write_bin(path, spc::replay_compose_oracle(city_map, frames));
                if (first_of_city) {
                    const char *paths[1] = {path.c_str()};
                    const int cached = sim_map_cache_preload(&plain, paths, 1, error, sizeof error);
                    if (cached < 0) test::note(error);
                    REQUIRE(cached >= 0);
                }
                source.oracle_paths[static_cast<size_t>(scenario)] = path;
                const uint64_t seed = 7000 + 13 * static_cast<uint64_t>(scenario);

                // the whole log, twice
                whole_log.force(0, scenario, seed);
                sim_vec_env_reset_one(whole_log.vec, 0);
                Comparison comparison;
                begin_comparison(comparison, whole_log, 0, plain, true, mismatches);
                while (!comparison.ended) advance(comparison, whole_log, 0.0f, 0.0f, mismatches);
                full_logs += comparison.steps == kEpisodeSteps;
                noisy_log.force(0, scenario, seed + 4);
                sim_vec_env_reset_one(noisy_log.vec, 0);
                play_episode(comparison, noisy_log, noisy, Actions::random, stream, mismatches);
                full_logs += comparison.steps == kEpisodeSteps;

                // a new SimVecEnv with the training defaults: its staggered first episode, then one more
                TapeWorker tape(training, {seed + 1}, nullptr, &source);
                tape.force(0, scenario, seed + 2);
                sim_vec_env_reset_one(tape.vec, 0);
                staggered += tape.episode(0).episode_end_timestep < kEpisodeSteps;
                play_episode(comparison, tape, training, Actions::random, stream, mismatches);
                terminals += comparison.terminal;
                tape.force(0, scenario, seed + 3);
                tape.buffers.actions[0] = tape.buffers.actions[1] = 0.0f;
                sim_vec_env_step_one(tape.vec, 0);  // the step after the end: the reset
                play_episode(comparison, tape, later, Actions::random, stream, mismatches);
                terminals += comparison.terminal;
            });
        partner_steps = whole_log.stats().partner_steps + noisy_log.stats().partner_steps;
    }
    CHECK_EQ(mismatches.count, 0);
    CHECK_EQ(scenarios, static_cast<int>(header->scenario_count));
    CHECK_EQ(full_logs, 2 * scenarios);
    for (const std::string &path : city_paths) {
        if (path.empty()) continue;
        const char *paths[1] = {path.c_str()};
        CHECK_EQ(sim_map_cache_release(&plain, paths, 1, error, sizeof error), 0);
    }
    CHECK_EQ(sim_tape_maps_release(source.maps, error, sizeof error), 0);
    test::note(std::format("{} real scenarios on {} maps, at most {} replayed agents in a frame: 4 episodes each "
                           "against the reference, 2 of them over the whole log ({} replayed agent steps); {} first "
                           "episodes staggered, {} of the {} episodes with the training defaults ended with a "
                           "terminal",
                           scenarios, header->map_count, header->max_partner_count, partner_steps, staggered,
                           terminals, 2 * scenarios));
}
