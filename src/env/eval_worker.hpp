// One worker of the self-play evaluation: the port of the Python Drive object in eval mode (PufferDrive
// opengigaflow/ocean/drive/drive.py, class Drive with eval_mode=1, as rl.py _run_eval_rollout builds it for a
// benchmark). The training-mode worker is drive_worker.hpp; the two share the simulator API and the numpy RNG, not
// their step semantics.
//
//   eval_worker_create   Drive(**env, eval_mode=1, starting_map=s, num_eval_scenarios=n,      drive.py:28-504
//                              max_scenarios_per_batch=m, buf=buffers, seed=seed)
//   eval_worker_reset    Drive.reset(seed)                                                    drive.py:657-668
//   eval_worker_step     Drive.step(actions), actions already in buffers.actions              drive.py:670-719
//   eval_worker_destroy  Drive.close()                                                        drive.py:917-924
//
// A worker owns the scenario window [starting_map, starting_map + num_eval_scenarios) of the benchmark
// (evaluation_utils._plan_benchmark_eval_workers). It plays the window in batches: a batch is as many scenarios as fit
// into env.num_agents rows (max_agents_per_env agents each) and max_scenarios_per_batch allow; scenario k plays map
// k % num_maps. Every batch runs exactly env.resample_frequency (= scenario_length) steps; at the step that ends it
// the worker reads one episode per scenario (vec_per_episode_log), then builds and resets the next batch, or, when
// the window is used up, becomes exhausted: further steps change nothing but zero the rewards, terminals and
// truncations, as in the reference.
//
// RNG draws (each one numpy random_seed, as drive.py takes them): per batch one for the partition (my_shared draws
// nothing from it in eval mode, but drive.py takes it) and one per scenario for its sub-environment; per
// reset(seed) one per scenario of the live batch. So the scenarios (map and episode seed) equal the reference's for
// the same seeds and windows.
//
// Observations: float32 rows straight from the simulator into buffers.observations (the reference's eval does not
// use the float16 transport). In eval mode a finished sub-environment keeps its last observation; the rows of a
// batch's unused agent slots (num_agents beyond the scenarios' agents) keep whatever was there before.
//
// Not thread-safe: one thread at a time per worker. Creation, the switch to the next batch and destruction touch
// the simulator's map cache, which sim.c serialises internally.
#pragma once

#include "env/env_config.hpp"
#include "env/numpy_rng.hpp"
#include "sim/sim_api.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace spc {

// The Drive constructor's eval arguments that the planners set per worker.
struct EvalWindow {
    int starting_map = 0;        // drive.py starting_map: global index of the worker's first scenario
    int num_eval_scenarios = 0;  // drive.py num_eval_scenarios: scenarios of this worker, >= 1
    // A failure re-run (evaluation_utils._plan_failure_replay_workers): the worker plays exactly these scenarios, map
    // map_indices[k] with episode seed episode_seeds[k] (drive.py eval_map_indices, eval_scenario_seeds; the
    // simulator's use_exact_episode_seed), num_eval_scenarios of them, starting_map 0. Empty: the benchmark's window.
    std::vector<int> map_indices;
    std::vector<uint64_t> episode_seeds;
};

// A benchmark window [starting_map, starting_map + num_eval_scenarios).
inline EvalWindow eval_window(int starting_map, int num_eval_scenarios) {
    EvalWindow window;
    window.starting_map = starting_map;
    window.num_eval_scenarios = num_eval_scenarios;
    return window;
}

// What the replay page of one scenario shows of the simulator (drive.py _create_replay_capture and
// _capture_replay_step): its static scenario as binding.c my_get exports it, and one frame per step (the state before
// the step) of the seven arrays of sim_vec_env_replay_frame, [frame][capacity][fields] each.
struct EvalReplayScenario {
    std::optional<std::string> map_name;     // my_get "map_name" (None: nullopt)
    std::optional<std::string> scenario_id;  // my_get "scenario_id" (None: nullopt)
    int num_total_agents = 0;
    std::vector<int> active_agent_indices;
    struct Agent {
        int mark_as_expert = 0;
        float sim_length = 0.0f, sim_width = 0.0f;
        std::vector<float> log_x, log_y, log_heading;
        std::vector<int> log_valid;
    };
    std::vector<Agent> agents;  // num_total_agents
    struct Road {
        int type = 0;
        int id = 0;                  // the element's id: its index in the scenario (my_get)
        std::vector<float> x, y, z;
    };
    std::vector<Road> roads;
    struct Traffic {
        int type = 0;
        float stop_line[6] = {};
    };
    std::vector<Traffic> traffic;
};
struct EvalReplayCapture {
    EvalReplayScenario scenario;
    int agent_capacity = 0;       // num_total_agents
    int traffic_capacity = 0;     // max(traffic controls, 1)
    int goal_slots = 0;           // env.num_goals
    int active_agent_offset = 0;  // the scenario's first row in its worker's rows
    int frame_count = 0;
    std::vector<float> agent_f32, metrics_f32, goals_f32, rewards_f32, coefs_f32;
    std::vector<int32_t> agent_i32;
    std::vector<int16_t> traffic_i16;
};

// The replay's static scenario of sub-environment env_idx (binding.c my_get as drive.py reads it) and one frame of
// it (vec_get_obs_html_frame) appended to a capture; the self-play worker and the co-sim (src/cosim) use them.
EvalReplayScenario eval_replay_scenario_of(const SimVecEnv *vec_env, int env_idx);
void eval_replay_append_frame(const SimVecEnv *vec_env, int env_idx, EvalReplayCapture &capture);

// One finished episode: the reference's per-episode dict (sim_api.h SimEpisodeLog) with the map as an index.
struct EvalEpisode {
    SimLogValues values;          // my_log keys in order (sim_log_key_name); "n" is the episode's agent count
    float active_agent_count = 0.0f;
    float episode_timestep = 0.0f;
    uint64_t seed = 0;            // the episode seed: with the map, what replays the scenario
    int map_index = 0;            // index into the worker's map_files ("map_name" is that file's path)
    int scenario_index = 0;       // global index of the scenario in the benchmark (not in the reference's dict)
    int env_slot = 0;             // sub-environment index within its batch
    int worker_index = 0;         // the pool's worker that played it (set by eval_pool_recv)
    char scenario_id[SIM_SCENARIO_ID_CAPACITY] = {};
    // with replay capture: the episode's capture, its frames cut to the episode's length (drive.py
    // _build_replay_environment_bundle); null otherwise
    std::shared_ptr<const EvalReplayCapture> replay;
};

struct EvalWorker {
    SimEnvConfig env_config;                       // eval-mode config: num_agents rows, resample_frequency
    std::vector<std::string> map_files;            // drive.py self.map_files (all .bin files of map_dir, sorted)
    std::vector<const char *> map_file_pointers;   // C view of map_files for sim_api.h
    int num_maps = 0;                              // scenarios use map_files[0, num_maps)
    std::optional<int> max_scenarios_per_batch;    // drive.py max_scenarios_per_batch (nullopt: no cap)
    std::vector<int> map_indices;                  // drive.py eval_map_indices (failure re-runs), else empty
    std::vector<uint64_t> episode_seeds;           // drive.py eval_scenario_seeds, with map_indices
    bool capture_replay = false;                   // drive.py capture_replay
    std::vector<std::shared_ptr<EvalReplayCapture>> captures;  // per live scenario, with capture_replay
    Pcg64 rng;                                     // drive.py self.rng = np.random.default_rng(seed)
    SimAgentBuffers buffers;                       // caller-owned rows [num_agents]; observations float32
    int row_float_count = 0;                       // observation values per agent row
    SimVecEnv *vec_env = nullptr;                  // drive.py self.c_envs; owned (kept after exhaustion, as there)
    int env_count = 0;                             // drive.py self.num_envs: scenarios of the live batch
    int tick = 0;                                  // drive.py self.tick: steps since the batch started
    int starting_map_init = 0;                     // drive.py self.starting_map_counter_init
    int starting_map_counter = 0;                  // drive.py self.starting_map_counter: next scenario to take
    int batch_first_scenario = 0;                  // global index of the live batch's first scenario
    int num_eval_scenarios = 0;                    // drive.py self.num_eval_scenarios
    int current_num_eval_scenarios = 0;            // drive.py self.current_num_eval_scenarios
    bool exhausted = false;                        // drive.py self._eval_exhausted
    // scratch sized once at creation: [num_agents + 1], [num_agents], [num_agents], [num_agents]
    std::vector<int> agent_offsets;
    std::vector<int> map_ids;
    std::vector<uint64_t> env_seeds;
    std::vector<SimEpisodeLog> episode_logs;
};

// map_files: list_map_files(env_config). env_config must be an eval config (sim_partition_plan_eval and
// sim_vec_env_create_eval accept it) with resample_frequency > 0. max_scenarios_per_batch: drive.py's argument (the
// benchmark's env.max_scenarios_per_batch). Creates the first batch. Throws EnvError.
// capture_replay: every episode carries its replay capture (EvalEpisode::replay); a failure re-run's window
// (map_indices) is what drive.py replays with it, but either works with either.
EvalWorker *eval_worker_create(const SimEnvConfig &env_config, std::span<const std::string> map_files,
                               const EvalWindow &window, std::optional<int> max_scenarios_per_batch, uint64_t seed,
                               SimAgentBuffers buffers, bool capture_replay = false);

// With a seed (and no exact episode seeds): rng = default_rng(seed) and every live scenario is reseeded with a
// random_seed draw; otherwise the scenarios reset on their own seed streams. tick = 0, truncations cleared.
void eval_worker_reset(EvalWorker &worker, std::optional<uint64_t> seed);

// One Drive.step. At the step that ends a batch, appends that batch's episodes to *episodes (sub-environment order)
// and switches to the next batch or becomes exhausted. Returns the number of episodes appended. Throws EnvError
// when the next batch cannot be created, or when a live scenario's observations hold a NaN or an infinity (as the
// reference's eval loop refuses them; also checked after a reset). The last step of a batch writes no observations
// (the scenarios are frozen), so it is not checked.
int eval_worker_step(EvalWorker &worker, std::vector<EvalEpisode> &episodes);

// Closes the sub-environments and frees the worker. nullptr is ignored.
void eval_worker_destroy(EvalWorker *worker);

}  // namespace spc
