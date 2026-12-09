"""Writes a Leaderboard routes file without the scenarios of the given types.

    drop_route_scenarios.py <routes.xml> <out.xml> <type> [<type> ...]

For scripts/slurm/eval_longest6_v2.sh with DROP_SCENARIOS (not in the reference). A route keeps its id, town,
waypoints, weathers and every other scenario, in their order; only the <scenario type="..."> elements of the named
types go. Made for ParkingExit, with which 8 of Town13's 20 validation routes start in a parking lane that the
policy does not leave (eval/README.md, "CARLA Town13 validation"): without the scenario the ego starts on the route's
first waypoint, in its lane. A type that no route has is an error, so that a misspelt name does not pass for a run
without that scenario.
"""

import sys
import xml.etree.ElementTree as ET


def drop_route_scenarios(tree, types):
    """Removes the scenarios of `types` from the routes of `tree`. -> {type: [ids of the routes it was dropped from]}"""
    dropped = {kind: [] for kind in types}
    for route in tree.getroot().iter("route"):
        for scenarios in route.iter("scenarios"):
            for scenario in list(scenarios):
                kind = scenario.get("type")
                if kind in dropped:
                    scenarios.remove(scenario)
                    dropped[kind].append(route.get("id"))
    return dropped


def main(argv):
    if len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    source, target, types = argv[1], argv[2], list(dict.fromkeys(argv[3:]))
    tree = ET.parse(source)
    dropped = drop_route_scenarios(tree, types)
    missing = [kind for kind in types if not dropped[kind]]
    if missing:
        print("no scenario of type {} in {}".format(", ".join(missing), source), file=sys.stderr)
        return 1
    tree.write(target, encoding="utf-8", xml_declaration=True)
    for kind in types:
        print("dropped {} scenarios of type {} (routes {})".format(len(dropped[kind]), kind, " ".join(dropped[kind])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
