// The replay pages of an AlpaSim run: the port of the reference's scripts/eval/render_alpasim_obs_html.py (no longer in
// eval/; tools/reference_cosim.py puts it back) except its reading of AlpaSim's parquet metrics, which
// eval/scripts/eval/alpasim_page_data.py (pandas, in AlpaSim's environment) reads first, with the script's own
// functions, into <run>/obs_html/page_data.json; this renders from that file and the run's details/results-summary.json.
// For every selected scene (imperfect: a score below 1; failed: AlpaSim's failed status; all) that has a replay
// (obs_html/<scene id>.replay.zlib, or a page rendered before: its payload) the page "s<score>_<flags>_<scene id>.html"
// with a score panel (AlpaSim's score and status, the scored metrics with their criteria and the step each was first
// hit, the progress, where scoring stopped and why, the unscored series, the distances), then obs_html/index.html over
// every page; older pages of a scene and pages of unselected scenes are removed; --prune deletes every replay
// afterwards (the pages embed theirs).
//
// The pages are the reference's files: the same bytes for the same run folder (tests/cosim/test_alpasim_pages.cpp,
// against the reference's script on a synthetic run folder, tools/export_alpasim_page_goldens.py).
#pragma once
#include <cstdio>
#include <expected>
#include <filesystem>
#include <string>

namespace spc {

struct AlpasimPagesOptions {
    std::filesystem::path run_dir;  // the tidied output folder of eval_alpasim.sh (obs_html/, details/)
    std::string select = "imperfect";  // imperfect | failed | all
    bool prune = false;                // --prune: delete every .replay.zlib once the pages are written
    int workers = 16;
    std::FILE *log = stdout;  // the script's printed line
};
struct AlpasimPagesSummary {
    int sources = 0;  // the replays and pages found (one per scene)
    int pages = 0;    // the pages written
    int unscored = 0; // pages without a score (no panel)
    int dropped = 0;  // pages of unselected scenes removed
    int pruned = 0;
    std::filesystem::path gallery;  // obs_html/index.html, written when a page was
};
inline constexpr std::string_view kAlpasimPageDataFile = "page_data.json";  // in obs_html/, alpasim_page_data.py's
// render_alpasim_obs_html.py main: refuses a run folder without obs_html/, details/results-summary.json,
// page_data.json, or a replay or page in obs_html.
std::expected<AlpasimPagesSummary, std::string> alpasim_render_pages(const AlpasimPagesOptions &options);

}  // namespace spc
