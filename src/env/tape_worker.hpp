// Log-replay training (extensions.log_replay; not in the reference): the tape workers of the env pool. A tape worker
// stands where a DriveWorker stands, with the same rows and the same three calls, but each of its rows is a
// sub-environment of its own that holds one logged scenario: the ego is the policy's, every other agent replays its
// log, and each reset takes another scenario of the scenario store (sim/sim_api.h, "Tape environments";
// sim/replay_tape.h). The store and the packer that writes it are src/replay.
//
//   tape_env_config       the sub-environments' config, derived from the self-play env config
//   replay_source_open    the store (every page mapped) and its maps, once per pool, shared by the pool's tape workers
//   tape_worker_create    one worker: env_config.num_agents sub-environments, one row each
//   tape_worker_reset     as drive_worker_reset
//   tape_worker_step      as drive_worker_step, plus what the step did (SimTapeStats)
//
// Not thread-safe: one thread at a time per worker (different workers may run concurrently, also on one
// ReplaySource: after replay_source_open they only add road lists to its maps, which the simulator makes safe).
#pragma once

#include "env/env_config.hpp"
#include "env/numpy_rng.hpp"
#include "sim/sim_api.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

// The extensions.log_replay_* settings that the env module reads.
struct ReplaySettings {
    // The directory spc_replay_pack wrote: store.bin and the folder maps (resolve_resource_path for a relative one).
    std::string store_dir;
    // The share of each of the store's datasets among the episodes, as "name=weight,name=weight" ("nuplan=0.9,
    // nurec=0.1"): an episode's scenario is drawn from a dataset by weight, then among that dataset's scenarios, each
    // as likely as any other. Every dataset of the store must be named, with a finite weight >= 0, one above 0. Empty:
    // every scenario of the store is as likely as any other.
    std::string dataset_weights;
    // false: every collision of the ego is the reference's infraction. true: a collision counts only when the ego is
    // at fault by the simulator's rule; a step in which it overlaps only agents it is not at fault for has no
    // collision and ends the episode as a truncation (SimTapeOptions).
    bool at_fault_collisions_only = false;
    // false: the reference's replay mode, which gives an ego that has reached the goal at its route's end that goal
    // again until less than goal_radius of the route is left. true: reaching that goal ends the ego's episode
    // (SimTapeOptions).
    bool retire_at_route_end = false;
    // true: reaching that goal ends the episode as its time limit does, a truncation with the goal still in the last
    // observation and without its reward, whatever retire_at_route_end says (SimTapeOptions).
    bool truncate_at_route_end = false;
    // true: an ego that reaches that goal is paid for it and goes on in another scenario, whatever the two settings above
    // say: a truncation whose row is the next episode's first, with that episode's mask (SimTapeOptions).
    bool next_scenario_at_route_end = false;
    // false: an episode starts wherever its scenario's log does, the reference's replay. true: a reset draws another
    // scenario while the ego's logged start fails self-play's road-edge test of a spawn (its box, 10 % larger, crosses
    // a road edge) or the reset itself ends the episode (SimTapeOptions).
    bool valid_starts_only = false;
    // The spacing of the ego's goals along its route, in m: the sub-environments' min_goal_spacing and
    // max_goal_spacing (the reference's generate_new_goals_from_route draws each goal's distance beyond the one before
    // from [min, max]). Unset: the self-play config's, the reference's replay. Self-play's config keeps its own.
    std::optional<double> min_goal_spacing = std::nullopt;
    std::optional<double> max_goal_spacing = std::nullopt;
    // Which red lights count (sim_vec_env_set_red_light_rule): SIM_RED_LIGHT_RULE_LINES, the reference's, or
    // SIM_RED_LIGHT_RULE_LANES, a light only for the agent that enters a lane it governs (sim/fast_step.h, "Red lights
    // by lane").
    int red_light_rule = SIM_RED_LIGHT_RULE_LINES;
    // Measurements and tests: every replayed agent of a frame is copied into an Agent struct before a step, instead
    // of the lean step that reads them from the tape (SimTapeOptions.place_all_partners). Same results, slower.
    bool place_all_partners = false;
    // Measurements of a store (tests/env/replay_audit.cpp), never a training: the ego replays its own log and is
    // scored as the policy's ego is; the actions are not read (SimTapeOptions.ego_follows_log).
    bool ego_follows_log = false;
};

// The config of tape sub-environments that train beside self-play workers with env_config: everything the two share
// stays (rewards, observations, noise, what an infraction does, the goals' radius and spacing, dt), and what a tape
// environment needs replaces the self-play values: replay mode with only the ego under the policy, goals along the
// ego's route, episodes of the tapes' length from frame 0, no resampling, and none of the randomizations that need
// self-play's maps or agents (speed-limit shifts, blind and phantom-braking partners, scripted pedestrians). The
// replay-mode settings that self-play never reads take the values the tapes were packed and tested with, and
// use_neighbor_cache, which changes no result, is off (sim/README.md, "The maps' road lists"). The tapes' step must be
// env_config.dt: sim_tape_maps_load refuses a store of another one.
SimEnvConfig tape_env_config(const SimEnvConfig &env_config, const SimReplayStoreHeader &header);

// The weights of the store's datasets from ReplaySettings::dataset_weights, in the store's dataset order; empty for
// an empty text. Throws EnvError with the store's dataset names when the text does not fit them.
std::vector<double> replay_dataset_weights(const SimReplayStore *store, std::string_view text);

// What the tape workers of one pool share. After replay_source_open only the maps' road lists grow.
struct ReplaySource {
    std::string store_path;               // <store_dir>/store.bin, resolved
    SimReplayStore *store = nullptr;      // owned; mapped read-only
    SimTapeMaps *maps = nullptr;          // owned; the store's maps, resident
    SimEnvConfig env_config{};            // tape_env_config
    std::vector<double> dataset_weights;  // replay_dataset_weights
    bool at_fault_collisions_only = false;
    bool retire_at_route_end = false;
    bool truncate_at_route_end = false;
    bool next_scenario_at_route_end = false;
    bool valid_starts_only = false;
    bool place_all_partners = false;
    bool ego_follows_log = false;
    int red_light_rule = SIM_RED_LIGHT_RULE_LINES;
    double store_seconds = 0.0;           // replay_source_open: opening the store and mapping its pages
    double maps_seconds = 0.0;            // replay_source_open: loading the maps
};

// Opens the store, maps every page of it in this process (sim_replay_store_populate: no step of a tape worker then
// takes a page fault; the pages are the file's page cache, which a machine must have the memory for), derives the
// tape config from env_config (the pool's self-play config) with the settings' goal spacing and loads the store's
// maps into the map cache (5 GB and 7 s for 1,739 NuRec scenes and the four nuPlan cities, whose road lists the workers
// add as they drive: sim/README.md, "The maps' road lists"). Throws EnvError, also for a goal spacing that is no range.
ReplaySource *replay_source_open(const SimEnvConfig &env_config, const ReplaySettings &settings);
// Releases the maps and closes the store; every tape worker of the source must be destroyed before. nullptr is
// ignored.
void replay_source_close(ReplaySource *source);
// For the log: "store <path>: 170,000 scenarios on 1,205 maps; episodes: nuplan 90.0 % (150,000 scenarios), nurec
// 10.0 % (20,000); 66 steps of 0.3 s; collisions: every one counts; the goal at a route's end: ends the episode;
// starts: on the road only; goals 20 to 200 m apart; red lights: by line (the reference)".
std::string describe_replay_source(const ReplaySource &source);
// For the log, what replay_source_open took: "the store's 67.50 GB mapped in 1.9 s, its 1743 maps loaded in 4.8 s".
std::string describe_replay_source_load(const ReplaySource &source);

struct TapeWorker {
    const ReplaySource *source;      // not owned
    Pcg64 rng;                       // seeds the sub-environments' scenario generators, as DriveWorker::rng
    SimAgentBuffers buffers;         // caller-owned rows [env_count]
    uint16_t *observations_float16;  // caller-owned [env_count][row_float_count] IEEE half, or null (float32 rows)
    float *observation_scratch;      // owned: one row, which every sub-environment writes in turn (float16 transport)
    SimVecEnv *vec_env;              // owned
    int env_count;                   // sub-environments = rows = source->env_config.num_agents
    std::vector<uint64_t> env_seeds; // [env_count] scratch
    SimTapeStats reported;           // the vec_env's counts at the end of the last step
};

// seed: nullopt = numpy's OS entropy. One random_seed draw per sub-environment, in row order, seeds the generator
// that draws the sub-environment's scenarios and episode seeds. The buffers, observations_float16 and
// reference_observations are drive_worker_create's. Throws EnvError.
TapeWorker *tape_worker_create(const ReplaySource &source, std::optional<uint64_t> seed, SimAgentBuffers buffers,
                               uint16_t *observations_float16 = nullptr, bool reference_observations = false);

// With a seed: rng = default_rng(seed) and every sub-environment's generator is reseeded with a fresh draw; without:
// the generators go on. Every sub-environment then starts an episode on a newly drawn scenario. Clears the
// truncations; rewards and terminals keep their last values, as in drive_worker_reset.
void tape_worker_reset(TapeWorker &worker, std::optional<uint64_t> seed);

// One step of every sub-environment (a sub-environment whose episode ended switches to its next scenario inside the
// step, as a self-play one resets). Returns true and fills *log when at least one episode ended since the last log
// (drive_worker_step). *step_stats receives what happened since the last step: the episodes begun (those of a reset
// are in the step after it), the steps simulated, the replayed agents in their frames, how many of the steps were
// lean (sim/replay_tape.h: all of them where the fast paths run), the episodes that at_fault_collisions_only ended,
// and the scenarios that valid_starts_only drew and did not play.
bool tape_worker_step(TapeWorker &worker, SimLogValues *log, SimTapeStats *step_stats);

// Closes the sub-environments and frees the worker. nullptr is ignored.
void tape_worker_destroy(TapeWorker *worker);

}  // namespace spc
