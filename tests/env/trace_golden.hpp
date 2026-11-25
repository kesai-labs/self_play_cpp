// The reference traces of tests/golden/sim/trace_<case>.txt (tools/export_sim_goldens.py trace): reading a case,
// regenerating its scripted actions, and checksumming one received batch the way the exporter does.
#pragma once

#include "env/env_config.hpp"
#include "env/env_metrics.hpp"
#include "sim/sim_api.h"
#include "tests/env/crc32.hpp"
#include "tests/env/golden_text.hpp"
#include "tests/env/sim_env_config_text.hpp"

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace golden {

// One recv of the reference: which rows it returned and the CRC32 of every stream over those rows.
struct TraceRecv {
    int index = 0;
    int first_row = 0;
    int row_count = 0;
    uint32_t observations_crc = 0;  // the transport dtype's bytes (float16 or float32)
    uint32_t rewards_crc = 0;       // float32
    uint32_t terminals_crc = 0;     // bool bytes (0 or 1)
    uint32_t truncations_crc = 0;
    uint32_t masks_crc = 0;
    int info_count = 0;             // env log dicts returned with this recv
    uint32_t infos_crc = 0;         // over (key bytes, NUL, little-endian double) of every dict, in order
};

struct TraceEvent {
    bool is_reset = false;
    std::optional<uint64_t> reset_seed;  // async_reset(seed); nullopt = async_reset(None)
    TraceRecv recv;                      // when !is_reset: recv, then send(actions for those rows)
};

struct TraceCase {
    std::string name;
    std::string labels;
    SimEnvConfig env_config{};
    int worker_count = 0;
    int workers_per_batch = 0;
    std::optional<uint64_t> seed;
    bool observations_float16 = false;
    bool pin_workers = false;
    uint64_t action_seed = 0;
    std::vector<spc::CacheDomainShare> worker_shares;  // the reference's shares when pin_workers
    std::vector<int> worker_cpus;
    std::vector<int> driver_cpus;
    std::vector<int> affinity;  // the exporting process's CPU affinity (topology check)
    std::vector<TraceEvent> events;
    std::vector<std::pair<std::string, double>> metrics;  // finalize_environment_metrics after the trace
};

inline TraceCase load_trace_case(const std::string &name) {
    TraceCase trace;
    for (const std::vector<std::string> &tokens : read_token_lines(sim_golden_path("trace_" + name + ".txt"))) {
        const std::string &kind = tokens[0];
        if (kind == "case") {
            trace.name = tokens.at(1);
        } else if (kind == "labels") {
            trace.labels = tokens.at(1);
        } else if (kind == "env") {
            set_env_field(trace.env_config, tokens.at(1), tokens.at(2), tokens.at(3));
        } else if (kind == "vec") {
            trace.worker_count = parse_integer<int>(tokens.at(2));
            trace.workers_per_batch = parse_integer<int>(tokens.at(4));
            if (tokens.at(6) != "None") trace.seed = parse_integer<uint64_t>(tokens.at(6));
            trace.observations_float16 = tokens.at(8) == "float16";
            trace.pin_workers = tokens.at(10) == "1";
        } else if (kind == "action_seed") {
            trace.action_seed = parse_integer<uint64_t>(tokens.at(1));
        } else if (kind == "worker") {
            trace.worker_cpus.push_back(parse_integer<int>(tokens.at(3)));
            trace.worker_shares.push_back({parse_hex_double(tokens.at(5)), parse_hex_double(tokens.at(6))});
        } else if (kind == "driver_cpus" || kind == "affinity") {
            std::vector<int> &cpus = kind == "driver_cpus" ? trace.driver_cpus : trace.affinity;
            for (size_t token_idx = 1; token_idx < tokens.size(); ++token_idx) cpus.push_back(parse_integer<int>(tokens[token_idx]));
        } else if (kind == "reset") {
            TraceEvent event;
            event.is_reset = true;
            if (tokens.at(1) != "none") event.reset_seed = parse_integer<uint64_t>(tokens.at(1));
            trace.events.push_back(event);
        } else if (kind == "recv") {
            TraceEvent event;
            event.recv.index = parse_integer<int>(tokens.at(1));
            event.recv.first_row = parse_integer<int>(tokens.at(3));
            event.recv.row_count = parse_integer<int>(tokens.at(4));
            event.recv.observations_crc = parse_integer<uint32_t>(tokens.at(6), 16);
            event.recv.rewards_crc = parse_integer<uint32_t>(tokens.at(8), 16);
            event.recv.terminals_crc = parse_integer<uint32_t>(tokens.at(10), 16);
            event.recv.truncations_crc = parse_integer<uint32_t>(tokens.at(12), 16);
            event.recv.masks_crc = parse_integer<uint32_t>(tokens.at(14), 16);
            event.recv.info_count = parse_integer<int>(tokens.at(16));
            event.recv.infos_crc = parse_integer<uint32_t>(tokens.at(17), 16);
            trace.events.push_back(event);
        } else if (kind == "metric") {
            trace.metrics.emplace_back(tokens.at(1), parse_hex_double(tokens.at(2)));
        } else if (kind == "end") {
            break;
        } else {
            SPC_CHECK(false, "unknown trace line kind {}", kind);
        }
    }
    SPC_CHECK(trace.worker_count > 0 && !trace.events.empty(), "incomplete trace case {}", name);
    return trace;
}

inline uint64_t splitmix64(uint64_t value) {
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

// export_sim_goldens.py trace_action: every operation is exact, so this equals the Python value bit for bit.
inline float trace_action(uint64_t case_seed, uint64_t recv_index, uint64_t row, int component) {
    uint64_t key = (case_seed << 40) ^ (recv_index << 20) ^ (row << 1) ^ static_cast<uint64_t>(component);
    uint64_t bits = splitmix64(key);
    if (component == 0) return static_cast<float>(static_cast<double>(3 * (bits >> 42)) / 8388608.0 - 0.5);
    return static_cast<float>(static_cast<double>(bits >> 40) / 8388608.0 - 1.0);
}

// actions: [row_count][2] for rows [first_row, first_row + row_count) of recv recv_index.
inline void fill_trace_actions(const TraceCase &trace, int recv_index, int first_row, int row_count, float *actions) {
    for (int row = 0; row < row_count; ++row) {
        for (int component = 0; component < 2; ++component) {
            actions[2 * row + component] = trace_action(trace.action_seed, static_cast<uint64_t>(recv_index),
                                                        static_cast<uint64_t>(first_row + row), component);
        }
    }
}

// The exporter's info_crc over the log dicts of one recv.
inline uint32_t infos_crc(const std::vector<SimLogValues> &logs) {
    std::vector<unsigned char> payload;
    for (const SimLogValues &log : logs) {
        for (int key_idx = 0; key_idx < log.count; ++key_idx) {
            const char *name = sim_log_key_name(key_idx);
            payload.insert(payload.end(), name, name + std::strlen(name) + 1);
            uint64_t bits = std::bit_cast<uint64_t>(static_cast<double>(log.values[key_idx]));
            for (int byte_idx = 0; byte_idx < 8; ++byte_idx) payload.push_back(static_cast<unsigned char>(bits >> (8 * byte_idx)));
        }
    }
    return crc32_zlib(payload.data(), payload.size());
}

// Views of one received batch, as the trace compares them.
struct BatchView {
    int first_row;
    int row_count;
    const void *observations;  // row_count * row_float_count values of the transport dtype
    size_t observation_bytes;
    const float *rewards;
    const uint8_t *terminals;
    const uint8_t *truncations;
    const uint8_t *masks;
};

// Every mismatch of one recv as text; empty when the batch equals the reference bit for bit.
inline std::string compare_batch(const TraceRecv &expected, const BatchView &batch, const std::vector<SimLogValues> &logs) {
    std::string mismatches;
    auto expect = [&](const char *stream, uint32_t actual, uint32_t wanted) {
        if (actual != wanted) mismatches += std::format(" {} crc {:08x} != {:08x};", stream, actual, wanted);
    };
    if (batch.first_row != expected.first_row || batch.row_count != expected.row_count) {
        mismatches += std::format(" rows [{}, +{}) != [{}, +{});", batch.first_row, batch.row_count,
                                  expected.first_row, expected.row_count);
    }
    size_t rows = static_cast<size_t>(batch.row_count);
    expect("obs", crc32_zlib(batch.observations, batch.observation_bytes), expected.observations_crc);
    expect("rew", crc32_zlib(batch.rewards, rows * sizeof(float)), expected.rewards_crc);
    expect("term", crc32_zlib(batch.terminals, rows), expected.terminals_crc);
    expect("trunc", crc32_zlib(batch.truncations, rows), expected.truncations_crc);
    expect("mask", crc32_zlib(batch.masks, rows), expected.masks_crc);
    if (static_cast<int>(logs.size()) != expected.info_count) {
        mismatches += std::format(" {} infos != {};", logs.size(), expected.info_count);
    }
    expect("infos", infos_crc(logs), expected.infos_crc);
    return mismatches;
}

// Relative map_dir values of the goldens (maps/carla, or the default maps/carla_128_affine_aug) resolve against this
// repository's root, also when the test's environment names another resource root.
inline void use_repository_maps() { setenv("SPC_RESOURCE_ROOT", SPC_REPO_ROOT, 1); }

}  // namespace golden
