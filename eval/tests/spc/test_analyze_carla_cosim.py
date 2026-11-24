"""scripts/eval/analyze_carla_cosim.py (the HTML report of REPORT=1) links each route run to its replay page by the
page's name, which it computes itself since render_carla_obs_html.py is gone (2026-11-24): the names the reference's
renderer gave the pages, which spc_cosim_pages gives them too (tests/cosim/test_cosim_pages)."""

import analyze_carla_cosim as report

COLLISION = "Agent collided against object with type=vehicle.audi.tt and id=42 at (x=1.0, y=-2.5, z=0.0)"


def _record(route_id, score, infractions):
    return {"route_id": route_id, "scores": {"score_composed": score}, "infractions": infractions}


def test_page_names_are_the_renderers():
    # the reference renderer's pages of the run in tests/unit_tests/test_tidy_carla_run.py (a collision, a crash)
    collided = _record("RouteScenario_3", 50.0, {"collisions_vehicle": [COLLISION]})
    assert report.page_name(collided, "Town01", "0") == "ds050.0_COL_Town01_route03_s0.html"
    assert report.page_name(_record("RouteScenario_7", 0.0, {}), "Town01", "1") == "ds000.0_Town01_route07_s1.html"
    # a repetition, two flags in FLAG_INFRACTIONS' order (min-speed infractions carry none), no town, no seed
    repeated = _record(
        "RouteScenario_12_rep1", 7.5, {"route_dev": ["a"], "red_light": ["b"], "min_speed_infractions": ["c"]}
    )
    assert report.page_name(repeated, "", None) == "ds007.5_RED_DEV_route12_rep1.html"
    assert report.page_key(repeated, "2") == "route12_rep1_s2"


def test_infraction_positions_are_read_from_the_leaderboard_messages():
    match = report.POSITION_PATTERN.search(COLLISION)
    assert (float(match.group(1)), float(match.group(2))) == (1.0, -2.5)
