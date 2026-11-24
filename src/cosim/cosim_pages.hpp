// The replay pages of a CARLA longest6 run: the port of the reference's scripts/eval/render_carla_obs_html.py (no
// longer in eval/; tools/reference_cosim.py puts it back) and of the parts of eval/scripts/eval/carla_run_layout.py it
// reads the run folder with. For every selected route run (failures: a flagged
// leaderboard infraction or a status other than Completed / Perfect; all) the page of its replay (.replay.zlib, or a
// page rendered before: its payload) with a score panel (scores, every infraction category, the messages with a link
// to the frame where each happened) and the ego's infraction marks, then obs_html/index.html over every page.
//
// The pages are the reference's files: the same bytes for the same run folder (tests/cosim/test_cosim_pages.cpp, against
// the reference's script on a synthetic run folder, tools/export_cosim_goldens.py).
#pragma once

#include "io/json.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

struct CosimPagesOptions {
    std::filesystem::path run_dir;     // the output folder of eval_longest6_v{1,2}.sh (holds routes/)
    std::filesystem::path routes_xml;  // empty: no town from the routes file (the world log's then)
    bool all = false;                  // --select all; default failures
    int workers = 16;
    std::FILE *log = stdout;  // the script's printed lines: a route run without a replay, the summary
};

struct CosimPagesSummary {
    int pages = 0;
    std::filesystem::path gallery;  // obs_html/index.html
};

// render_carla_obs_html.py main: refuses a run folder without a selected route run that has a replay or a page.
std::expected<CosimPagesSummary, std::string> cosim_render_pages(const CosimPagesOptions &options);

// ---- the pieces, exposed for tests

// carla_run_layout.route_failed
bool carla_route_failed(const JsonValue &record);
// render_carla_obs_html.page_name: "ds<score>_<flags>_<town>_route<id>[_rep<n>][_s<seed>].html"
std::expected<std::string, std::string> carla_page_name(const JsonValue &record, const std::string &town,
                                                        const std::optional<std::string> &seed);
// numpy's 0-d unicode array "meta" of a world log .npz (np.load(path)["meta"]), as text
std::expected<std::string, std::string> npz_read_string(const std::filesystem::path &path, const std::string &name);
// viz.read_replay_source: the compressed replay of a .replay.zlib, or the payload a rendered page embeds
std::expected<std::vector<uint8_t>, std::string> read_replay_source(const std::filesystem::path &path);

// ---- shared with the nuPlan runs' pages (nuplan_pages.hpp)

// viz.read_replay_zlib(path, chunk_names=(name,)): the float32 chunk `name` [frames, agents, fields] of a replay (a
// .replay.zlib or the page that embeds it), inflated only through the chunk's end (a long route inflates to GBs).
struct ReplayChunkF32 {
    size_t frames = 0, agents = 0, fields = 0;
    std::vector<uint8_t> raw;  // the replay inflated through the chunk
    size_t start = 0;          // the chunk's first byte in raw
    float at(size_t frame, size_t agent, size_t field) const;  // indices below the extents
};
std::expected<ReplayChunkF32, std::string> read_replay_chunk_f32(const std::filesystem::path &source, std::string_view name);
// the same of a replay's compressed bytes (read_replay_source's); `where` names them in the errors
std::expected<ReplayChunkF32, std::string> read_replay_chunk_f32(std::span<const uint8_t> compressed, std::string_view name,
                                                               const std::string &where);

// viz.replay_step_link: the link of a panel that moves the page's viewer to `step` ("step <n> (<seconds:.1f> s)")
std::string replay_step_link(int step, std::optional<double> seconds);

}  // namespace spc
