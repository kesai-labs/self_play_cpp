"""eval/cosim/drop_route_scenarios.py: a routes file without the scenarios of some types (DROP_SCENARIOS of
scripts/slurm/eval_longest6_v2.sh; not in the reference)."""

import xml.etree.ElementTree as ET

import drop_route_scenarios

ROUTES_XML = """<routes>
  <route id="0" town="Town13">
    <weathers><weather route_percentage="0" cloudiness="5.0"/></weathers>
    <waypoints><position x="1.5" y="-2.0" z="0.25"/><position x="100.0" y="0.0" z="0.0"/></waypoints>
    <scenarios>
      <scenario name="ParkingExit_1" type="ParkingExit">
        <trigger_point x="1.5" y="-2.0" z="0.25" yaw="270.6"/>
        <front_vehicle_distance value="9"/>
      </scenario>
      <scenario name="Accident_1" type="Accident"><trigger_point x="50.0" y="0.0" z="0.0" yaw="0.0"/></scenario>
      <scenario name="ParkingExit_2" type="ParkingExit"><trigger_point x="80.0" y="0.0" z="0.0" yaw="0.0"/></scenario>
      <scenario name="ControlLoss_1" type="ControlLoss"><trigger_point x="90.0" y="0.0" z="0.0" yaw="0.0"/></scenario>
    </scenarios>
  </route>
  <route id="7" town="Town13">
    <waypoints><position x="0.0" y="0.0" z="0.0"/><position x="300.0" y="0.0" z="0.0"/></waypoints>
    <scenarios>
      <scenario name="Accident_1" type="Accident"><trigger_point x="20.0" y="0.0" z="0.0" yaw="0.0"/></scenario>
    </scenarios>
  </route>
</routes>
"""


def route_summary(root):
    """Everything of the routes but their scenarios, and the scenarios as (name, type, trigger) in order."""
    rest, scenarios = [], []
    for route in root.iter("route"):
        rest.append((route.attrib, [w.attrib for w in route.iter("weather")], [p.attrib for p in route.iter("position")]))
        scenarios.append([(s.get("name"), s.get("type"), s.find("trigger_point").attrib) for s in route.iter("scenario")])
    return rest, scenarios


def test_only_the_named_types_go_and_the_rest_keeps_its_order(tmp_path):
    source, target = tmp_path / "routes.xml", tmp_path / "out" / "driven.xml"
    source.write_text(ROUTES_XML)
    target.parent.mkdir()
    assert drop_route_scenarios.main(["drop_route_scenarios.py", str(source), str(target), "ParkingExit"]) == 0

    before_rest, before = route_summary(ET.parse(source).getroot())
    after_rest, after = route_summary(ET.parse(target).getroot())
    assert after_rest == before_rest
    assert after == [[s for s in route if s[1] != "ParkingExit"] for route in before]
    assert [[s[0] for s in route] for route in after] == [["Accident_1", "ControlLoss_1"], ["Accident_1"]]
    assert source.read_text() == ROUTES_XML  # the source is only read


def test_several_types_and_the_routes_each_was_dropped_from(capsys, tmp_path):
    source, target = tmp_path / "routes.xml", tmp_path / "driven.xml"
    source.write_text(ROUTES_XML)
    tree = ET.parse(source)
    assert drop_route_scenarios.drop_route_scenarios(tree, ["Accident", "ControlLoss"]) == {
        "Accident": ["0", "7"], "ControlLoss": ["0"]}
    assert [s.get("type") for s in tree.getroot().iter("scenario")] == ["ParkingExit", "ParkingExit"]

    assert drop_route_scenarios.main(["x", str(source), str(target), "Accident", "ParkingExit", "Accident"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == ["dropped 2 scenarios of type Accident (routes 0 7)",
                       "dropped 2 scenarios of type ParkingExit (routes 0 0)"]
    assert [s.get("type") for s in ET.parse(target).getroot().iter("scenario")] == ["ControlLoss"]


def test_a_type_no_route_has_is_an_error_and_writes_nothing(capsys, tmp_path):
    source, target = tmp_path / "routes.xml", tmp_path / "driven.xml"
    source.write_text(ROUTES_XML)
    assert drop_route_scenarios.main(["x", str(source), str(target), "ParkingExit", "parkingexit", "Nothing"]) == 1
    assert "no scenario of type parkingexit, Nothing in" in capsys.readouterr().err
    assert not target.exists()


def test_without_a_type_it_prints_its_usage(capsys, tmp_path):
    assert drop_route_scenarios.main(["x", str(tmp_path / "routes.xml"), str(tmp_path / "driven.xml")]) == 2
    assert "drop_route_scenarios.py <routes.xml> <out.xml> <type>" in capsys.readouterr().err
