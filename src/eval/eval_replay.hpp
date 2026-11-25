// The replay pages of failed episodes: the port of the reference's page writing (PufferDrive opengigaflow/viz.py
// encode_interactive_replay, _pack_replay_binary, render_interactive_replay_zlib, build_gallery_index, and the
// assembly of eval_replay.py EvalReplayCapture.queue_replay).
//
// A page is the reference's viewer (HTML and JavaScript, the reference's viz.py templates byte for byte:
// src/eval/viz_*.html, embedded at build time by embed_viz_templates.cmake) with the replay embedded as base64 chunks of its zlib stream. The replay is a JSON
// header (the scenario's metadata and where each chunk lies) followed by the chunks: the scenario's roads and traffic
// controls, the simulator's frames (src/env/eval_worker.hpp EvalReplayCapture), the policy's per-step outputs
// (EvalReplayPolicy), the observations quantised to int16, the logged trajectories ("ghosts"). The viewer decodes all
// of it in the browser.
//
// Bytes: for the same inputs the header is the reference's text and every chunk the reference's bytes
// (tests/eval/test_eval_replay.cpp against tests/golden/eval/replay_rerun.txt); the zlib stream is made the
// reference's way (level 1, the same pieces in the same order), so with the same zlib the page is the same file.
#pragma once

#include "env/eval_worker.hpp"
#include "sim/sim_env_config.h"

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace spc {

// The policy's outputs for one episode's active agents, one frame per step (the observation the policy saw before
// the step and what it gave for it): eval_replay.py capture_frame, cut to the episode's agents.
struct EvalReplayPolicy {
    int frame_count = 0;
    int agent_count = 0;              // the scenario's active agents
    int class_count = 0;              // discrete action classes
    std::vector<float> raw_action;    // [frames][agents]: the most probable class (the reference's nominal action);
                                      // with raw_action_width 2 (the co-sims): [frames][agents][2], the action
    int raw_action_width = 0;         // 0: the chunk is [frames][agents]; else [frames][agents][raw_action_width]
    std::vector<float> clipped_action;  // [frames][agents][2]: the action the simulator executed
    std::vector<float> value;         // [frames][agents]
    std::vector<float> entropy;       // [frames][agents]
    std::vector<float> policy_probs;  // [frames][agents][classes]
    // With eval.capture_observations: the observation rows as float16 bits, [frames][agents][obs_dim]; empty without
    int obs_dim = 0;
    std::vector<uint16_t> observations;
    // The co-sims keep float32 rows instead (cosim/obs_replay.py, clipped to +-100): [frames][agents][obs_dim]; only
    // one of the two is filled
    std::vector<float> observations_f32;
    // The co-sims: the discrete class behind each continuous action (the optional chunk "action_index"), [frames]
    // [agents]; empty: no such chunk
    std::vector<int32_t> action_index;
    // The header's action_type (env_cfg.get("action_type", "continuous")): the co-sims' obs_replay.py says "discrete"
    std::string action_type = "continuous";
    // With eval.capture_observations: per slot encoder ("pool_lane", "pool_boundary", "pool_partner", "pool_traffic")
    // the number of the encoder's features each slot won in the max-pool, [frames][agents][slots]
    struct Pool {
        std::string name;
        int slot_count = 0;
        std::vector<int16_t> counts;
    };
    std::vector<Pool> pools;
    // eval.capture_observations_agents infracting: the agents whose observations were kept (the header's
    // "obs_agents"); nullopt: all were (the default)
    std::optional<std::vector<int>> obs_agents;
    // The co-sims' explicit ghost (viz.py replay["ghost_f32"]: the logged trajectory lives outside the bin scenario,
    // nuPlan's logged ego), [frames][max(1, agents)][5] = x, y, heading, length, width; nullopt: the ghost comes from
    // the scenario's logged trajectories
    std::optional<std::vector<float>> ghost_f32;
};

// eval_replay.py keep_observations_of_infracting_agents: zeroes the observations and pool counts of the agents
// without an infraction in any frame (collision, offroad, red_light, stop_sign metrics) and records the others.
void eval_replay_keep_infracting_observations(const EvalReplayCapture &env, EvalReplayPolicy &policy);

// The page's replay, uncompressed (the JSON header and the chunks, as _pack_replay_binary lays them out): for tests.
std::vector<uint8_t> eval_replay_raw(const EvalReplayCapture &env, const EvalReplayPolicy &policy,
                                     const SimEnvConfig &env_config);
// The same, compressed as viz.py compresses it (zlib level 1): what a page embeds and a .replay.zlib file holds.
std::vector<uint8_t> eval_replay_compressed(const EvalReplayCapture &env, const EvalReplayPolicy &policy,
                                            const SimEnvConfig &env_config);

// render_interactive_replay_zlib: writes the page for a compressed replay (atomically). body_prefix: HTML put right
// after the page's first "<body>" (the CARLA pages' score panel: render_carla_obs_html.py render_page).
std::expected<void, std::string> eval_write_replay_page(const std::string &path, std::span<const uint8_t> payload,
                                                        std::string_view body_prefix = {});

// build_gallery_index: writes <folder>/index.html over the pages (file names, sorted here) with the failure filters
// of the metrics given per page (its finite numeric summary values; pages without metrics get none).
struct EvalGalleryPage {
    std::string file_name;
    std::vector<std::pair<std::string, double>> metrics;
};
// links: (label, href) pairs shown next to the gallery's title (build_gallery_index's links).
std::expected<void, std::string> eval_write_gallery_index(
    const std::string &folder, std::vector<EvalGalleryPage> pages,
    const std::vector<std::pair<std::string, std::string>> &links = {});

// The reference's page name of an episode: "<map file stem>__seed_<seed>__episode_<episode id, 6 digits>".
std::string eval_replay_stem(std::string_view map_path, uint64_t seed, int episode_id);

}  // namespace spc
