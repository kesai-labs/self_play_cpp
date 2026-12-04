// The packer of the log-replay store (the program spc_replay_pack): from the converters' output folders to a store
// directory, and the check of a store directory.
//
// A store directory:
//   store.bin     the store (sim/replay_store_format.h)
//   maps/<file>   the map files its tapes' road indices refer to: the nuPlan city maps that scenarios were laid over
//                 (the reindexed files, byte for byte), and one map per NuRec scene (the scene's file without agents,
//                 traffic controls and objects, under the scene file's name)
//   report.json   what was packed, what was dropped and why (replay_pack_report_json)
//
// The inputs:
//   nuPlan   a folder of scenario files with the converter's metadata.jsonl (123Drive / py123d_flow `convert --preset
//            nuplan --no_reindex --emit_metadata`: source lane ids, coordinates relative to the centre the metadata
//            names), and the city maps converted twice with `--map_only --emit_metadata`, once as the simulator loads
//            them and once with `--no_reindex`. The scenarios packed are the metadata's lines; a file of the folder
//            without a line is counted and left out.
//   NuRec    a folder of scene files (.bin), each with its own map. No metadata is read.
// Either may be missing. Inside a dataset the scenarios are in the order of their file names, so the same folders
// give the same store, whatever the number of threads.
//
// Every scenario goes the way replay_store.hpp describes; one that cannot become a tape is dropped and counted by
// its reason. The work per scenario runs on `threads` threads, the store is written by one, in order.
#pragma once

#include "replay/replay_store.hpp"

#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace spc {

inline constexpr const char *kReplayStoreFile = "store.bin";
inline constexpr const char *kReplayMapFolder = "maps";
inline constexpr const char *kReplayReportFile = "report.json";
inline constexpr const char *kReplayNuplanDataset = "nuplan";
inline constexpr const char *kReplayNurecDataset = "nurec";
inline constexpr size_t kReplayDropCount = static_cast<size_t>(ReplayDrop::count);
inline constexpr size_t kReplayPackExamples = 5;  // dropped files named per reason and dataset in the report

struct ReplayPackOptions {
    std::string output_dir;                  // the store directory; must not hold a store yet
    std::string nuplan_dir;                  // scenario files and metadata.jsonl; empty: no nuPlan
    std::string nuplan_city_dir;             // the city maps as the simulator loads them, and metadata.jsonl
    std::string nuplan_city_source_ids_dir;  // the same maps with the source's lane ids
    std::string nurec_dir;                   // scene files; empty: no NuRec
    ReplayTapeOptions tape;
    int threads = 1;
    int64_t limit = 0;      // at most this many scenario files per dataset, the first by name; 0: all
    bool progress = false;  // a line on stdout every ten seconds
};

struct ReplayPackExample {
    std::string file;
    std::string detail;
};

// One dataset's part of the report. Sums run over the packed scenarios.
struct ReplayPackDataset {
    std::string name;
    int64_t listed = 0;    // scenario files taken from the folder (after the limit)
    int64_t unlisted = 0;  // nuPlan: .bin files of the folder that metadata.jsonl does not name
    int64_t packed = 0;
    std::array<int64_t, kReplayDropCount> dropped{};
    std::array<std::vector<ReplayPackExample>, kReplayDropCount> examples;  // the first kReplayPackExamples each
    uint64_t tape_bytes = 0;
    uint64_t max_tape_bytes = 0;
    uint64_t frames = 0;
    uint64_t partner_frames = 0;  // entries of all frame blocks
    uint32_t max_partners = 0;    // most partners in one frame
    uint64_t tracks = 0;
    uint32_t max_tracks = 0;
    uint64_t traffic_controls = 0;
    uint64_t route_lanes = 0;
    int64_t removed_tracks = 0;  // scenarios in which remove_bad_trajectories took an agent out of frame 0
    int64_t map_count = 0;       // maps of the store that this dataset's scenarios use
    uint64_t map_bytes = 0;
};

struct ReplayPackMap {
    std::string file;
    uint32_t road_count = 0;
    uint32_t scenario_count = 0;
};

struct ReplayPackReport {
    ReplayTapeOptions tape;
    int threads = 0;
    double seconds = 0.0;
    uint64_t store_bytes = 0;
    uint64_t trig_fingerprint = 0;
    std::vector<ReplayPackDataset> datasets;  // in the store's order: nuPlan, NuRec
    std::vector<ReplayPackMap> maps;          // nuPlan's cities only (a NuRec scene's map has one scenario)
};

// Packs the folders into options.output_dir and writes the report there. An error (a folder or its metadata cannot
// be read, a city map is unusable, nothing could be packed, a write fails) leaves no store.bin; map files written
// until then stay.
[[nodiscard]] std::expected<ReplayPackReport, std::string> replay_pack(const ReplayPackOptions &options);

// The report as JSON text (one object, written to report.json).
std::string replay_pack_report_json(const ReplayPackReport &report);

// What a check of a store directory found.
struct ReplayStoreCheck {
    uint32_t scenario_count = 0;
    uint32_t map_count = 0;
    uint64_t store_bytes = 0;
    uint64_t partner_frame_count = 0;
    double seconds = 0.0;
};

// Checks a store directory completely: the store opens (header and tables), its cosf and sinf are this machine's
// (the trig fingerprint), every map file is there with the recorded size, hash and number of roads, and every tape
// passes sim_replay_store_check_tape. Reads the whole store, on `threads` threads. What a job runs after it has
// copied a store.
[[nodiscard]] std::expected<ReplayStoreCheck, std::string> replay_store_check(const std::string &store_dir,
                                                                              int threads);

// A store directory's tables as text for a person: the header, the datasets, the maps (the first `map_limit`).
// Reads only the header and the tables.
[[nodiscard]] std::expected<std::string, std::string> replay_store_info(const std::string &store_dir,
                                                                        int map_limit);

}  // namespace spc
