// The reference's replay mode with one policy-controlled vehicle per scenario (simulation_mode replay, control_mode
// control_sdc_only), on the four recorded NuRec scenes. It is the behaviour the tape environments of log-replay
// training have to reproduce (tests/replay/test_replay_tape.cpp), and it had no test before 2026-12-04:
//   - one policy row per sub-environment, every other agent moved to its logged pose of the step's frame;
//   - an episode is the whole log (scenario_length steps), then a truncation and a restart from frame 0;
//   - an infraction of the ego ends the episode at once, with a terminal;
//   - the fast paths (sim/fast_step.h, sim/fast_observations.h) give the reference functions' bits in this mode too;
//   - the seed decides everything random.
#include "tests/replay/replay_test_util.hpp"

#include <cstring>
#include <random>

namespace {

using replay_test::Buffers;
using replay_test::capture;
using replay_test::Frame;
using replay_test::undisturbed_config;

constexpr float kInvalidPosition = -10000.0f;  // constants.h INVALID_POSITION

// The simulator's logs of one agent after its bad-trajectory pass (frame 0 of an agent the logged ego runs into is
// taken out), and the file's z and sizes, which the capture does not expose.
struct AgentLog {
    std::vector<float> x, y, heading;
    std::vector<int> valid;
};

AgentLog simulator_log(const SimVecEnv *vec, int env_idx, int agent_idx) {
    SimReplayAgent agent;
    sim_vec_env_replay_agent(vec, env_idx, agent_idx, &agent);
    const size_t count = static_cast<size_t>(agent.trajectory_size);
    return AgentLog{.x = {agent.log_x, agent.log_x + count},
                    .y = {agent.log_y, agent.log_y + count},
                    .heading = {agent.log_heading, agent.log_heading + count},
                    .valid = {agent.log_valid, agent.log_valid + count}};
}

// Every replayed agent of sub-environment env_idx is where its log has it at `frame_idx`: at the logged pose with
// the logged size when the frame is valid, taken out of the scene otherwise.
void check_replayed_agents_at(const SimVecEnv *vec, int env_idx, const spc::ScenarioBin &bin, int frame_idx) {
    const Frame frame = capture(vec, env_idx);
    REQUIRE(frame.agent_count == static_cast<int>(bin.agents.size()));
    const size_t t = static_cast<size_t>(frame_idx);
    int mismatches = 0;
    for (int agent = 1; agent < frame.agent_count; ++agent) {
        const AgentLog log = simulator_log(vec, env_idx, agent);
        const spc::BinAgent &file = bin.agents[static_cast<size_t>(agent)];
        REQUIRE(t < log.valid.size());
        bool equal;
        if (log.valid[t] != 0) {
            equal = frame.valid(agent) == log.valid[t] && frame.x(agent) == log.x[t] && frame.y(agent) == log.y[t]
                    && frame.z(agent) == file.z[t] && frame.heading(agent) == log.heading[t]
                    && frame.length(agent) == file.length[t] && frame.width(agent) == file.width[t];
        } else {
            equal = frame.valid(agent) == 0 && frame.x(agent) == kInvalidPosition
                    && frame.y(agent) == kInvalidPosition;
        }
        if (!equal && mismatches++ < 3) {
            test::note(std::format("sub-environment {} agent {} frame {}: simulated ({}, {}, valid {}), logged "
                                   "({}, {}, valid {})",
                                   env_idx, agent, frame_idx, frame.x(agent), frame.y(agent), frame.valid(agent),
                                   log.x[t], log.y[t], log.valid[t]));
        }
    }
    CHECK_EQ(mismatches, 0);
}

struct Scenes {
    std::vector<std::string> paths;
    std::vector<spc::ScenarioBin> bins;
    std::vector<uint64_t> seeds;
};

Scenes nurec_scenes() {
    Scenes scenes;
    scenes.paths = replay_test::nurec_scene_paths();
    REQUIRE(scenes.paths.size() == 4u);
    for (size_t index = 0; index < scenes.paths.size(); ++index) {
        scenes.bins.push_back(replay_test::read_bin(scenes.paths[index]));
        scenes.seeds.push_back(1000 + index);
    }
    return scenes;
}

// Everything the simulator wrote for the policy in one step.
struct StepOutput {
    std::vector<float> observations, rewards;
    std::vector<unsigned char> terminals, truncations, masks;
    bool operator==(const StepOutput &other) const {
        return observations.size() == other.observations.size()
               && std::memcmp(observations.data(), other.observations.data(), observations.size() * sizeof(float)) == 0
               && std::memcmp(rewards.data(), other.rewards.data(), rewards.size() * sizeof(float)) == 0
               && terminals == other.terminals && truncations == other.truncations && masks == other.masks;
    }
};

StepOutput output_of(const Buffers &buffers) {
    return StepOutput{buffers.observations, buffers.rewards, buffers.terminals, buffers.truncations, buffers.masks};
}

// Actions for every row from a fixed stream: the same sequence for every environment that is compared.
void draw_actions(std::mt19937 &stream, Buffers &buffers) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float &action : buffers.actions) action = uniform(stream);
}

// `steps` steps after a reset with random actions; the outputs of the reset and of every step.
std::vector<StepOutput> run_random(SimVecEnv *vec, Buffers &buffers, int steps, unsigned action_seed) {
    std::vector<StepOutput> outputs;
    std::mt19937 stream(action_seed);
    sim_vec_env_reset(vec, nullptr);
    outputs.push_back(output_of(buffers));
    for (int step = 0; step < steps; ++step) {
        draw_actions(stream, buffers);
        sim_vec_env_step(vec);
        outputs.push_back(output_of(buffers));
    }
    return outputs;
}

int first_difference(const std::vector<StepOutput> &left, const std::vector<StepOutput> &right) {
    for (size_t step = 0; step < left.size() && step < right.size(); ++step) {
        if (!(left[step] == right[step])) return static_cast<int>(step);
    }
    return left.size() == right.size() ? -1 : static_cast<int>(std::min(left.size(), right.size()));
}

}  // namespace

TEST_CASE(one_policy_row_per_scenario) {
    const Scenes scenes = nurec_scenes();
    SimEnvConfig config = undisturbed_config(4, 0.1, 200);
    Buffers buffers(config);
    SimVecEnv *vec = replay_test::create_reference_replay(config, scenes.paths, scenes.seeds, buffers);
    CHECK_EQ(sim_vec_env_count(vec), 4);
    for (int env_idx = 0; env_idx < 4; ++env_idx) {
        CHECK_EQ(sim_vec_env_agent_count(vec, env_idx), 1);
        SimReplayScenario scenario;
        sim_vec_env_replay_scenario(vec, env_idx, &scenario);
        CHECK_EQ(scenario.active_agent_count, 1);
        CHECK_EQ(scenario.active_agent_indices[0], 0);
        CHECK(scenario.num_total_agents > 1);
    }
    std::fill(buffers.masks.begin(), buffers.masks.end(), static_cast<unsigned char>(0));
    sim_vec_env_reset(vec, nullptr);
    for (int row = 0; row < 4; ++row) {
        CHECK_EQ(buffers.masks[static_cast<size_t>(row)], 1);
        // the ego starts at its logged pose
        const Frame frame = capture(vec, row);
        CHECK_EQ(frame.x(0), scenes.bins[static_cast<size_t>(row)].agents[0].x[0]);
        CHECK_EQ(frame.y(0), scenes.bins[static_cast<size_t>(row)].agents[0].y[0]);
        CHECK_EQ(frame.heading(0), scenes.bins[static_cast<size_t>(row)].agents[0].heading[0]);
        CHECK_EQ(frame.valid(0), 1);
    }
    sim_vec_env_destroy(vec);
}

// The log's frame t is the scene at step t: one log frame per step, whatever dt is.
TEST_CASE(replayed_agents_follow_their_logs_and_the_episode_is_the_whole_log) {
    const Scenes scenes = nurec_scenes();
    const int scenario_length = 200;
    SimEnvConfig config = undisturbed_config(4, 0.1, scenario_length);
    Buffers buffers(config);
    SimVecEnv *vec = replay_test::create_reference_replay(config, scenes.paths, scenes.seeds, buffers);
    for (int episode = 0; episode < 2; ++episode) {
        if (episode == 0) {
            sim_vec_env_reset(vec, nullptr);
        } else {
            // the step after the last one restarts the episode: no reward, no flag, the scene at frame 0 again
            std::fill(buffers.rewards.begin(), buffers.rewards.end(), 1.0f);
            sim_vec_env_step(vec);
            for (size_t row = 0; row < 4; ++row) {
                CHECK_EQ(buffers.rewards[row], 0.0f);
                CHECK_EQ(buffers.terminals[row], 0);
                CHECK_EQ(buffers.truncations[row], 0);
                CHECK_EQ(buffers.masks[row], 1);
            }
        }
        for (int env_idx = 0; env_idx < 4; ++env_idx) {
            check_replayed_agents_at(vec, env_idx, scenes.bins[static_cast<size_t>(env_idx)], 0);
        }
        for (int step = 1; step <= scenario_length; ++step) {
            std::fill(buffers.actions.begin(), buffers.actions.end(), 0.0f);
            sim_vec_env_step(vec);
            for (int env_idx = 0; env_idx < 4; ++env_idx) {
                check_replayed_agents_at(vec, env_idx, scenes.bins[static_cast<size_t>(env_idx)], step);
            }
            for (size_t row = 0; row < 4; ++row) {
                const bool last = step == scenario_length;
                CHECK_EQ(buffers.terminals[row], 0);
                CHECK_EQ(buffers.truncations[row], last ? 1 : 0);
                CHECK_EQ(buffers.masks[row], last ? 0 : 1);
            }
        }
    }
    sim_vec_env_destroy(vec);
}

// With the training behaviour (an infraction stops the ego, and an episode ends when more than 40 % of its policy
// agents are out) the first infraction of the single ego ends the episode: terminal and truncation in the same step.
TEST_CASE(an_infraction_of_the_ego_ends_the_episode) {
    const Scenes scenes = nurec_scenes();
    const int scenario_length = 200;
    SimEnvConfig config = replay_test::single_ego_replay_config(4, 0.1, scenario_length);
    Buffers buffers(config);
    SimVecEnv *vec = replay_test::create_reference_replay(config, scenes.paths, scenes.seeds, buffers);
    sim_vec_env_reset(vec, nullptr);
    std::vector<int> ended_at(4, 0);
    int early_ends = 0;
    for (int step = 1; step <= scenario_length; ++step) {
        // full throttle and full steering: off the road within seconds
        for (size_t row = 0; row < 4; ++row) {
            buffers.actions[2 * row] = 1.0f;
            buffers.actions[2 * row + 1] = 1.0f;
        }
        sim_vec_env_step(vec);
        for (size_t row = 0; row < 4; ++row) {
            if (ended_at[row] != 0) continue;  // later episodes of this row are not looked at
            CHECK_EQ(buffers.terminals[row], buffers.truncations[row] != 0 && step < scenario_length ? 1 : 0);
            if (buffers.truncations[row] == 0) continue;
            ended_at[row] = step;
            CHECK_EQ(buffers.masks[row], 0);
            const Frame frame = capture(vec, static_cast<int>(row));
            if (step < scenario_length) {
                ++early_ends;
                CHECK(buffers.rewards[row] < 0.0f);  // the infraction's penalty
                CHECK_EQ(frame.stopped(0), 1);
            }
        }
    }
    for (size_t row = 0; row < 4; ++row) {
        CHECK(ended_at[row] != 0);
        test::note(std::format("scene {}: the episode ended at step {}", row, ended_at[row]));
    }
    CHECK(early_ends >= 1);
    sim_vec_env_destroy(vec);
}

// The fast paths are exact in replay mode too, with everything random switched on: reward draws, pose noise,
// observation dropout, a staggered first episode. 500 steps are at least two episodes per scene.
TEST_CASE(fast_paths_give_the_reference_functions_bits) {
    const Scenes scenes = nurec_scenes();
    SimEnvConfig config = replay_test::single_ego_replay_config(4, 0.1, 200);
    config.stagger_first_episode = true;
    config.reward_randomization = true;
    config.pose_noise_xy_m = 0.025;
    config.pose_noise_yaw_deg = 0.25;
    Buffers fast_buffers(config), reference_buffers(config);
    SimVecEnv *fast = replay_test::create_reference_replay(config, scenes.paths, scenes.seeds, fast_buffers);
    SimVecEnv *reference = replay_test::create_reference_replay(config, scenes.paths, scenes.seeds, reference_buffers);
    sim_vec_env_use_reference_observations(reference, 1);
    CHECK_EQ(sim_vec_env_fast_paths_active(reference), 0);
    if (sim_fast_observations_available() == 0) {
        test::note("this CPU has no AVX-512: both environments run the reference's functions");
    } else {
        CHECK_EQ(sim_vec_env_fast_paths_active(fast), 1);
    }
    const std::vector<StepOutput> fast_outputs = run_random(fast, fast_buffers, 500, 17);
    const std::vector<StepOutput> reference_outputs = run_random(reference, reference_buffers, 500, 17);
    CHECK_EQ(first_difference(fast_outputs, reference_outputs), -1);
    int episode_ends = 0;
    for (const StepOutput &output : reference_outputs) episode_ends += output.truncations[0];
    CHECK(episode_ends >= 2);
    sim_vec_env_destroy(fast);
    sim_vec_env_destroy(reference);
}

TEST_CASE(the_seed_decides_everything_random) {
    const Scenes scenes = nurec_scenes();
    SimEnvConfig config = replay_test::single_ego_replay_config(4, 0.1, 200);
    config.stagger_first_episode = true;
    config.reward_randomization = true;
    config.pose_noise_xy_m = 0.025;
    config.pose_noise_yaw_deg = 0.25;
    auto run = [&](const std::vector<uint64_t> &seeds) {
        Buffers buffers(config);
        SimVecEnv *vec = replay_test::create_reference_replay(config, scenes.paths, seeds, buffers);
        std::vector<StepOutput> outputs = run_random(vec, buffers, 300, 5);
        sim_vec_env_destroy(vec);
        return outputs;
    };
    const std::vector<StepOutput> first = run(scenes.seeds);
    const std::vector<StepOutput> again = run(scenes.seeds);
    CHECK_EQ(first_difference(first, again), -1);
    std::vector<uint64_t> other_seeds = scenes.seeds;
    for (uint64_t &seed : other_seeds) seed += 100;
    const std::vector<StepOutput> other = run(other_seeds);
    CHECK_EQ(first_difference(first, other), 0);  // the reward coefficients in the first observation differ
}
