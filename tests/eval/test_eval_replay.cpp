// The replay pages of failed episodes (src/eval/eval_replay.hpp, the re-run mode and capture of
// src/env/eval_worker.hpp) against the goldens of tests/golden/eval/ (the committed ones are the reference's, from
// tools/export_eval_goldens.py replay, removed 2026-11-25, git history):
//   - a failure re-run of two episodes of the selfplay_small trace, by map and episode seed with one scenario of
//     max_agents_per_env agents per worker, with replay capture and the golden's scripted policy outputs: the episode
//     summaries equal the golden's, and every replay is the golden's (its JSON header, every chunk's bytes);
//   - the page around a payload is the golden page byte for byte (the viewer's template from viz.py);
//   - the gallery index over three pages with failure metrics is the golden's byte for byte.
// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): replay_rerun.txt gets the re-run's
// outputs (the summaries, the replay files' names, sizes, headers and chunk checksums) under its inputs (trace,
// workers, total_steps, the seeds, the pairs); replay_page_tiny.html and replay_gallery/index.html are written whole.
#include "base/float_formats.hpp"
#include "env/eval_pool.hpp"
#include "eval/eval_replay.hpp"
#include "io/json.hpp"
#include "tests/env/crc32.hpp"
#include "tests/env/eval_trace_golden.hpp"
#include "tests/harness/test_harness.hpp"

#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <print>
#include <sstream>
#include <zlib.h>

namespace {

using namespace spc;

std::string read_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    SPC_CHECK(file.good(), "cannot open {}", path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

struct ReplayGolden {
    int worker_count = 0, total_steps = 0;
    uint64_t train_seed = 0, vec_seed = 0;
    std::vector<std::pair<int, uint64_t>> pairs;
    struct Episode {
        std::vector<golden::EvalTraceField> fields;
        std::string replay_file;
        size_t data_bytes = 0;  // after the header and its padding
        std::string header;
        std::vector<std::tuple<std::string, size_t, uint32_t>> chunks;  // name, bytes, CRC32
    };
    std::vector<Episode> episodes;
};

ReplayGolden load_replay_golden() {
    ReplayGolden golden_case;
    std::ifstream file(golden::eval_golden_path("replay_rerun.txt"));
    SPC_CHECK(file.good(), "cannot open tests/golden/eval/replay_rerun.txt (tests/golden/README.md)");
    std::string line;
    ReplayGolden::Episode *episode = nullptr;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream tokens(line);
        std::string tag;
        tokens >> tag;
        if (line.starts_with("  ")) {
            golden::EvalTraceField field;
            tokens.clear();
            tokens.str(line);
            tokens >> field.key >> field.type >> field.value;
            field.value = golden::eval_portable_text(field.value);
            episode->fields.push_back(field);
        } else if (tag == "workers") {
            tokens >> golden_case.worker_count;
        } else if (tag == "total_steps") {
            tokens >> golden_case.total_steps;
        } else if (tag == "train_seed") {
            tokens >> golden_case.train_seed;
        } else if (tag == "vec_seed") {
            tokens >> golden_case.vec_seed;
        } else if (tag == "pair") {
            std::pair<int, uint64_t> pair;
            tokens >> pair.first >> pair.second;
            golden_case.pairs.push_back(pair);
        } else if (tag == "episode") {
            golden_case.episodes.emplace_back();
            episode = &golden_case.episodes.back();
        } else if (tag == "replay_file") {
            tokens >> episode->replay_file;
        } else if (tag == "replay_data") {
            tokens >> episode->data_bytes;
        } else if (tag == "replay_header") {
            episode->header = line.substr(std::string("replay_header ").size());
        } else if (tag == "replay_chunk") {
            std::string name, crc;
            size_t bytes = 0;
            tokens >> name >> bytes >> crc;
            episode->chunks.emplace_back(name, bytes, golden::parse_integer<uint32_t>(crc, 16));
        }
    }
    return golden_case;
}

// The scripted policy outputs of the re-run (replay_policy_values of the removed exporter): class, value, entropy of
// (step, batch row).
std::tuple<float, float, float> replay_policy_values(uint64_t step, uint64_t row) {
    const uint64_t bits = golden::splitmix64((step << 20) ^ row ^ 0x5EEDu);
    return {static_cast<float>((bits >> 32) % 12), static_cast<float>(static_cast<double>((bits >> 11) & 0xFFFF) / 65536.0 - 0.5),
            static_cast<float>(static_cast<double>((bits >> 40) & 0xFFF) / 1024.0)};
}

// The header with the map's path cut to its file name: the reference wrote its checkout's absolute path.
std::string normalized_header(std::string header) {
    const size_t start = header.find("\"map_name\":\"") + 12;
    const size_t end = header.find('"', start);
    const size_t slash = header.rfind('/', end);
    if (slash != std::string::npos && slash > start) header.erase(start, slash + 1 - start);
    return header;
}

std::vector<uint8_t> inflate(std::span<const uint8_t> compressed, size_t expected_bytes) {
    std::vector<uint8_t> raw(expected_bytes + 16);
    uLongf length = raw.size();
    SPC_CHECK(uncompress(raw.data(), &length, compressed.data(), compressed.size()) == Z_OK, "inflate failed");
    raw.resize(length);
    return raw;
}

// One episode of the re-run as this code makes it.
struct RerunEpisode {
    std::vector<golden::EvalTraceField> fields;  // the summary, as the golden lists it
    std::string replay_file;
    std::vector<uint8_t> raw;                    // the replay before compression: header length, header, chunks
    std::string header;                          // its JSON header
    size_t data_start = 0;                       // after the header and its padding
    EvalReplayPolicy policy;                     // the scripted policy outputs it holds
};

// The replay's chunks as its header lists them, in order: name, bytes, CRC32 of the bytes.
std::vector<std::tuple<std::string, size_t, uint32_t>> replay_chunks(const RerunEpisode &episode) {
    auto header = json_parse(episode.header);
    SPC_CHECK(header.has_value(), "the replay header is no JSON: {}", json_format_parse_error(header.error()));
    const JsonValue *chunks = json_find(*header, "chunks");
    SPC_CHECK(chunks != nullptr && chunks->kind == JsonKind::object, "the replay header has no chunks object");
    std::vector<std::tuple<std::string, size_t, uint32_t>> listed;
    for (const JsonMember &chunk : chunks->object_members) {
        const JsonValue *offset = json_find(chunk.value, "offset");
        const JsonValue *bytes = json_find(chunk.value, "nbytes");
        SPC_CHECK(offset != nullptr && bytes != nullptr && offset->kind == JsonKind::integer
                      && bytes->kind == JsonKind::integer,
                  "chunk {} lacks offset or nbytes", chunk.key);
        const size_t start = episode.data_start + static_cast<size_t>(offset->integer_value);
        const size_t count = static_cast<size_t>(bytes->integer_value);
        SPC_CHECK(start + count <= episode.raw.size(), "chunk {} lies outside the replay", chunk.key);
        listed.emplace_back(chunk.key, count, golden::crc32_zlib(episode.raw.data() + start, count));
    }
    return listed;
}

// replay_rerun.txt with the outputs of a re-run: its lines up to the first episode stay (the comment replaced),
// then per episode the summary, the replay file's name, the size of its data, its header (the map's path under this
// checkout as ${REPO_ROOT}) and its chunks.
std::string replay_text_with_outputs(const std::string &golden_text, const std::vector<RerunEpisode> &episodes) {
    std::string text = "# failure re-run with replay capture (selfplay_small): the episode lines are written by "
                       "test_eval_replay in its golden update mode (tools/regenerate_goldens.sh), the lines above them "
                       "are the inputs\n";
    for (const std::string &line : golden::text_lines(golden_text)) {
        if (line.starts_with("episode ")) break;
        if (!line.starts_with("#")) text += line + "\n";
    }
    const std::string repository_map = std::string("\"map_name\":\"") + SPC_REPO_ROOT + "/";
    for (size_t episode_idx = 0; episode_idx < episodes.size(); ++episode_idx) {
        const RerunEpisode &episode = episodes[episode_idx];
        text += golden::eval_episode_lines(-1, static_cast<int>(episode_idx), episode.fields);
        text += std::format("replay_file {}\n", episode.replay_file);
        text += std::format("replay_data {}\n", episode.raw.size() - episode.data_start);
        std::string header = episode.header;
        const size_t map_at = header.find(repository_map);
        if (map_at != std::string::npos) header.replace(map_at, repository_map.size(), "\"map_name\":\"${REPO_ROOT}/");
        text += std::format("replay_header {}\n", header);
        for (const auto &[name, bytes, crc] : replay_chunks(episode)) {
            text += std::format("replay_chunk {} {} {:08x}\n", name, bytes, crc);
        }
    }
    return text + "end\n";
}

}  // namespace

TEST_CASE(failure_rerun_replays_are_the_references) {
    ReplayGolden golden_case = load_replay_golden();
    const golden::EvalTraceCase trace = golden::load_eval_trace_case("selfplay_small");
    golden::use_eval_resources();
    SimEnvConfig env_config = trace.env_config;
    env_config.num_agents = env_config.max_agents_per_env;  // rl.py _render_eval_failures with capture_observations
    // evaluation_utils._plan_failure_replay_workers: the pairs split over the workers, contiguous
    REQUIRE(golden_case.pairs.size() == 2 && golden_case.worker_count == 2);
    std::vector<EvalWindow> windows;
    for (const auto &[map_index, seed] : golden_case.pairs) {
        EvalWindow window = eval_window(0, 1);
        window.map_indices = {map_index};
        window.episode_seeds = {seed};
        windows.push_back(window);
    }
    EvalPool *pool = eval_pool_create(env_config, {.windows = windows,
                                                   .max_scenarios_per_batch = std::nullopt,
                                                   .seed = golden_case.vec_seed,
                                                   .workers_per_batch = 2,
                                                   .pin_workers = false,
                                                   .capture_replay = true});
    const int rows = eval_pool_batch_agent_count(pool);
    const size_t row_floats = static_cast<size_t>(eval_pool_observation_layout(pool).row_float_count);
    const std::vector<std::string> map_files = eval_pool_map_files(pool);
    eval_pool_reset(pool, golden_case.train_seed);
    std::vector<uint16_t> observations;     // [step][row][row_floats] float16, as capture_frame keeps them
    std::vector<float> actions(static_cast<size_t>(rows) * 2), all_actions;
    std::vector<EvalEpisode> episodes;
    EvalBatch batch = eval_pool_recv(pool, 0);
    int step = 0;
    for (; step < golden_case.total_steps && episodes.size() < golden_case.pairs.size(); ++step) {
        for (size_t value = 0; value < static_cast<size_t>(rows) * row_floats; ++value) {
            observations.push_back(f32_to_f16_bits(batch.observations[value]));
        }
        // the scripted actions of the eval traces with the action seed zlib.crc32(b"replay")
        const uint64_t action_seed = golden::crc32_zlib("replay", 6);
        for (int row = 0; row < rows; ++row) {
            for (int component = 0; component < 2; ++component) {
                actions[static_cast<size_t>(row) * 2 + component] =
                    golden::trace_action(action_seed, static_cast<uint64_t>(step), static_cast<uint64_t>(row), component);
            }
        }
        all_actions.insert(all_actions.end(), actions.begin(), actions.end());
        eval_pool_send(pool, 0, actions.data());
        batch = eval_pool_recv(pool, 0);
        episodes.insert(episodes.end(), batch.episodes.begin(), batch.episodes.end());
    }
    REQUIRE(episodes.size() == golden_case.pairs.size());
    std::vector<RerunEpisode> rerun;
    for (size_t episode_idx = 0; episode_idx < episodes.size(); ++episode_idx) {
        const EvalEpisode &episode = episodes[episode_idx];
        REQUIRE(episode.replay != nullptr);
        const EvalReplayCapture &capture = *episode.replay;
        RerunEpisode &made = rerun.emplace_back();
        made.fields = golden::eval_episode_fields(episode, map_files, rows, true);
        // the policy's frames for the scenario's agents (its worker's rows from the scenario's offset on)
        const int worker = static_cast<int>(episode_idx);  // one scenario per worker, in worker order
        const int first_row = worker * env_config.num_agents + capture.active_agent_offset;
        EvalReplayPolicy &policy = made.policy;
        policy.frame_count = capture.frame_count;
        policy.agent_count = static_cast<int>(capture.scenario.active_agent_indices.size());
        policy.class_count = 12;
        policy.obs_dim = static_cast<int>(row_floats);
        for (int frame = 0; frame < policy.frame_count; ++frame) {
            for (int agent = 0; agent < policy.agent_count; ++agent) {
                const size_t row = static_cast<size_t>(first_row + agent);
                const auto [action_class, value, entropy] = replay_policy_values(frame, row);
                policy.raw_action.push_back(action_class);
                policy.value.push_back(value);
                policy.entropy.push_back(entropy);
                for (int component = 0; component < 2; ++component) {
                    policy.clipped_action.push_back(all_actions[(static_cast<size_t>(frame) * rows + row) * 2 + component]);
                }
                for (int k = 0; k < 12; ++k) policy.policy_probs.push_back(1.0f / 12.0f);  // softmax of zero logits
                const uint16_t *obs = observations.data() + (static_cast<size_t>(frame) * rows + row) * row_floats;
                policy.observations.insert(policy.observations.end(), obs, obs + row_floats);
            }
        }
        made.raw = eval_replay_raw(capture, policy, env_config);
        const std::vector<uint8_t> compressed = eval_replay_compressed(capture, policy, env_config);
        CHECK(inflate(compressed, made.raw.size()) == made.raw);
        uint32_t header_length = 0;
        std::memcpy(&header_length, made.raw.data(), 4);
        made.header = std::string(reinterpret_cast<const char *>(made.raw.data() + 4), header_length);
        made.data_start = 4 + header_length;
        made.data_start += (4 - made.data_start % 4) % 4;
        made.replay_file =
            eval_replay_stem(*capture.scenario.map_name, episode.seed, static_cast<int>(episode_idx)) + ".replay.zlib";
    }
    if (test::updating_goldens()) {
        const std::string path = golden::eval_golden_path("replay_rerun.txt");
        test::write_golden_file(path, replay_text_with_outputs(golden::read_golden_file(path), rerun));
        golden_case = load_replay_golden();
    }
    REQUIRE(rerun.size() == golden_case.episodes.size());
    for (size_t episode_idx = 0; episode_idx < rerun.size(); ++episode_idx) {
        const RerunEpisode &made = rerun[episode_idx];
        const ReplayGolden::Episode &expected = golden_case.episodes[episode_idx];
        // the summary: every field in the golden's order, a value by its bits, the map by its file name
        const std::string difference = golden::compare_episode_fields(expected.fields, made.fields);
        if (!CHECK(difference.empty())) std::print(stderr, "  episode {}: {}\n", episode_idx, difference);
        CHECK_EQ(normalized_header(made.header), normalized_header(expected.header));
        CHECK_EQ(made.raw.size() - made.data_start, expected.data_bytes);
        size_t offset = 0;
        for (const auto &[name, bytes, crc] : expected.chunks) {
            const uint32_t actual = golden::crc32_zlib(made.raw.data() + made.data_start + offset, bytes);
            CHECK_EQ(actual, crc);
            if (actual != crc) std::print(stderr, "  episode {}: chunk {} differs\n", episode_idx, name);
            offset += bytes + (4 - bytes % 4) % 4;
        }
        CHECK_EQ(made.replay_file, expected.replay_file);

        // an explicit ghost (the co-sims' replay["ghost_f32"]) replaces exactly the ghost chunk
        const EvalReplayCapture &capture = *episodes[episode_idx].replay;
        const EvalReplayPolicy &policy = made.policy;
        const std::vector<uint8_t> &raw = made.raw;
        const size_t data_start = made.data_start;
        EvalReplayPolicy with_ghost = policy;
        std::vector<float> ghost(static_cast<size_t>(policy.frame_count) * std::max(1, policy.agent_count) * 5);
        for (size_t value = 0; value < ghost.size(); ++value) ghost[value] = 0.25f * static_cast<float>(value % 97);
        with_ghost.ghost_f32 = ghost;
        const std::vector<uint8_t> ghosted = eval_replay_raw(capture, with_ghost, env_config);
        REQUIRE(ghosted.size() == raw.size());
        size_t chunk_offset = 0;
        for (const auto &[name, bytes, crc] : expected.chunks) {
            const uint8_t *chunk = ghosted.data() + data_start + chunk_offset;
            if (name == "ghost_f32") {
                REQUIRE(bytes == ghost.size() * sizeof(float));
                CHECK(std::memcmp(chunk, ghost.data(), bytes) == 0);
            } else {
                CHECK_EQ(golden::crc32_zlib(chunk, bytes), crc);
            }
            chunk_offset += bytes + (4 - bytes % 4) % 4;
        }
    }
    eval_pool_destroy(pool);
}

TEST_CASE(the_page_is_the_references) {
    const std::string path = std::string(SPC_TEST_OUTPUT_DIR) + "/replay_page_tiny.html";
    std::filesystem::create_directories(SPC_TEST_OUTPUT_DIR);
    const uint8_t payload[] = {1, 2, 3, 4};
    REQUIRE(eval_write_replay_page(path, payload).has_value());
    if (test::updating_goldens()) test::write_golden_file(golden::eval_golden_path("replay_page_tiny.html"), read_file(path));
    CHECK(read_file(path) == read_file(golden::eval_golden_path("replay_page_tiny.html")));
}

TEST_CASE(the_gallery_index_is_the_references) {
    const std::string folder = std::string(SPC_TEST_OUTPUT_DIR) + "/replay_gallery";
    std::filesystem::create_directories(folder);
    std::vector<EvalGalleryPage> pages = {
        {"opendrive__Town03__seed_9__episode_000002.html",
         {{"red_light_violation_rate", 0.1}, {"collision_rate", 0.02}, {"at_fault_collision_rate", 0.02}}},
        {"opendrive__Town01__seed_7__episode_000000.html",
         {{"collision_rate", 0.02}, {"offroad_rate", 0.0}, {"score", 0.5}}},
        {"opendrive__Town02__seed_8__episode_000001.html", {{"offroad_rate", 0.04}, {"at_fault_collision_rate", 0.0}}},
    };
    REQUIRE(eval_write_gallery_index(folder, pages).has_value());
    if (test::updating_goldens()) {
        test::write_golden_file(golden::eval_golden_path("replay_gallery/index.html"), read_file(folder + "/index.html"));
    }
    CHECK(read_file(folder + "/index.html") == read_file(golden::eval_golden_path("replay_gallery/index.html")));
}

TEST_CASE(page_names_are_the_references) {
    CHECK_EQ(eval_replay_stem("/a/b/opendrive__Town01.bin", 17, 3), std::string("opendrive__Town01__seed_17__episode_000003"));
    CHECK_EQ(eval_replay_stem("x.y.bin", 1, 123456), std::string("x.y__seed_1__episode_123456"));
}
