// The replay pages of a nuPlan run: the port of the reference's scripts/eval/render_obs_html.py (no longer in eval/;
// tools/reference_cosim.py puts it back) except its reading of nuPlan's metric files. Those are parquet tables, which
// eval/scripts/eval/nuplan_page_data.py (pandas, in the nuPlan environment) reads first, as the script read them, into
// <group>/obs_html/page_data.json; this renders from that file:
//     {"rows": {token: {column: value}},          every column of the aggregator's per-scenario row (text or number)
//      "violation_steps": {token: {metric: step}}, the first step a scored metric's per-step series left its bound
//      "comfort": {token: [{"metric", "min", "max", "bound", "step"}]}}  nuPlan's out-of-bound comfort sub-metrics
// For every selected scenario (a score below max_score, a --metric column below 1, or one of --tokens) that has a
// replay (obs_html/<token>.replay.zlib, or a page rendered before: its payload) the page with a score panel (the
// score, every scored metric with the step it was first violated at, the comfort sub-metrics), then
// obs_html/index.html over every page; --prune deletes every replay afterwards (the pages embed theirs).
//
// The pages are the reference's files: the same bytes for the same group folder (tests/cosim/test_nuplan_pages.cpp,
// against the reference's script on a synthetic group folder, tools/export_nuplan_page_goldens.py).
#pragma once

#include <cstdio>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace spc {

struct NuplanPagesOptions {
    std::filesystem::path group_dir;   // run_nuplan_planner.sh's GROUP: holds obs_html/ with the replays
    double max_score = 1.01;           // --max-score: the scenarios scoring below it
    std::vector<std::string> metrics;  // --metric: and those with this aggregator column below 1
    std::vector<std::string> tokens;   // --tokens: and these
    bool prune = false;                // --prune: delete every .replay.zlib once the pages are written
    int workers = 16;
    std::FILE *log = stdout;  // the script's printed line
};

struct NuplanPagesSummary {
    int sources = 0;   // the replays and pages found (one per scenario token)
    int selected = 0;  // the selected scenarios, with a source or without
    int pages = 0;     // the pages written
    int pruned = 0;
    std::filesystem::path gallery;  // obs_html/index.html, written when a page was
};

// render_obs_html.py main: refuses a group folder without a replay or page in obs_html, or without page_data.json.
std::expected<NuplanPagesSummary, std::string> nuplan_render_pages(const NuplanPagesOptions &options);

// ---- the pieces, exposed for tests

inline constexpr std::string_view kNuplanPageDataFile = "page_data.json";  // in obs_html/, nuplan_page_data.py's

// render_obs_html.page_token: a page's scenario token, the last '_'-separated part of its file stem
std::string nuplan_page_token(const std::filesystem::path &page);

}  // namespace spc
