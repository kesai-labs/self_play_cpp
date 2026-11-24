"""nuPlan planner driven by a run of this repository's trainer through spc_nuplan_server (src/cosim/README.md).

Not the reference's planner any more (PufferDrive at eval/REFERENCE_COMMIT: this file ran the shadow env, the PyTorch
policy and the bicycle commands itself). nuPlan imports this class (Hydra: planner=opengigaflow_planner) and calls it
with its own Python objects, so the class stays Python: in its first planning call it starts one spc_nuplan_server per
scenario (NUPLAN_SERVER_BINARY, through the CARLA agents' link), reads nuPlan's map once (CaRL's route correction, the
route's lanes, the roadblock goals, the signalised connectors, the logged ego) and every call the ego, the tracked
objects (static clutter only on lanes) and the light statuses (messages.py), and turns the server's command into CaRL's
ActionTrajectory for nuPlan's kinematic bicycle model behind CaRL's one_stage_controller. The server holds everything
else: the shadow env on the city bin, the run's network on the CPU, the bicycle commands and their tracking guard,
the replay pages' capture. No torch, no opengigaflow simulator in this process.

The settings are the reference planner's (opengigaflow_planner.yaml); spc_nuplan_server checks them once per process
(--check-settings) when the first planner is built, with the reference's messages. checkpoint_path is the run's
model file (final_model.safetensors). NUPLAN_RECORD_DIR=<dir> records every message and reply of a scenario.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from carl_nuplan.planning.simulation.trajectory.action_trajectory import (
    ActionTrajectory,
)
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
    Observation,
)
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from opengigaflow.ocean.cosim.carla.lb1.policy_server_link import (
    SERVER_ENV_DROPPED,
    PolicyServerLink,
)
from opengigaflow.ocean.cosim.nuplan import messages

SERVER_BINARY_VARIABLE = "NUPLAN_SERVER_BINARY"
RECORD_DIR_VARIABLE = "NUPLAN_RECORD_DIR"
LOG_EXCLUDED_STATE = ("_link",)  # the scenario's server, never pickled into the simulation log
_checked_settings = set()  # settings already checked by the server in this process (one planner per scenario)


def check_settings(settings):
    """spc_nuplan_server --check-settings: the reference planner's constructor checks, before any scenario runs."""
    key = json.dumps(settings, sort_keys=True)
    if key in _checked_settings:
        return
    binary = os.environ.get(SERVER_BINARY_VARIABLE, "")
    if not binary or not Path(binary).is_file():
        raise FileNotFoundError(
            f"{SERVER_BINARY_VARIABLE}={binary!r} names no program (spc_nuplan_server; the job scripts set it)"
        )
    env = {k: v for k, v in os.environ.items() if k not in SERVER_ENV_DROPPED}
    checked = subprocess.run(
        [str(Path(binary).resolve()), "--check-settings", key], env=env, capture_output=True, text=True, check=False
    )
    if checked.returncode != 0:
        raise ValueError((checked.stderr or checked.stdout).strip())
    _checked_settings.add(key)


class OpenGigaFlowPlanner(AbstractPlanner):
    """nuPlan planner driven by a run's policy in spc_nuplan_server; the ego plant is nuPlan's KinematicBicycleModel
    behind CaRL's one_stage_controller."""

    requires_scenario: bool = True

    def __init__(
        self,
        checkpoint_path: str,
        bin_cache_dir: str,
        city_bin_dir: str | None = None,
        scenario: AbstractScenario | None = None,
        device: str = "cpu",
        map_radius: float = 400.0,
        goal_spacing: float = 20.0,
        num_agents: int = 64,
        horizon_seconds: float = 8.0,
        sliding_goal_window: bool = True,
        startup_jerk_cap_seconds: float = 1.5,
        startup_accel_jerk_cap_mps3: float = 2.0,
        startup_brake_jerk_cap_mps3: float = 2.0,
        vru_size_pad_m: float = 0.8,
        bicycle_min_speed_mps: float = 0.0,
        bicycle_center_accel_cap: bool = True,
        bicycle_center_accel_cap_margin: float = 0.95,
        env_overrides: dict | None = None,
        obs_html_dir: str | None = None,
        obs_html_max_steps: int = 800,
        obs_html_render: bool = True,
    ):
        if device != "cpu":
            raise ValueError(f"device={device!r}: spc_nuplan_server runs the policy on the CPU")
        self._checkpoint_path = str(checkpoint_path)
        self._scenario = scenario
        self._map_radius = float(map_radius)
        self._goal_spacing = float(goal_spacing)
        self._horizon_seconds = float(horizon_seconds)
        self._settings = messages.server_settings(
            city_bin_dir,
            bin_cache_dir,
            num_agents,
            sliding_goal_window,
            startup_jerk_cap_seconds,
            startup_accel_jerk_cap_mps3,
            startup_brake_jerk_cap_mps3,
            vru_size_pad_m,
            bicycle_min_speed_mps,
            bicycle_center_accel_cap,
            bicycle_center_accel_cap_margin,
            env_overrides,
            obs_html_dir,
            obs_html_max_steps,
            obs_html_render,
        )
        check_settings(self._settings)
        self._initialization: PlannerInitialization | None = None
        self._link: PolicyServerLink | None = None
        self._static_on_lane = {}  # static object track_token -> its box overlaps a lane polygon
        self._sampling: TrajectorySampling | None = None

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._initialization = initialization

    def name(self) -> str:
        return self.__class__.__name__

    def observation_type(self) -> type[Observation]:
        return DetectionsTracks  # type: ignore

    def generate_planner_report(self, clear_stats: bool = True):
        # runners stay referenced until the whole process exits: end the scenario's server now
        report = super().generate_planner_report(clear_stats)
        self._close()
        return report

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in LOG_EXCLUDED_STATE:
            state[name] = None
        return state

    def _request(self, message, expected_type):
        reply = self._link.request(message)
        if reply.get("type") == "error":
            raise RuntimeError(f"{self._link.name}: {reply.get('message')}")
        if reply.get("type") != expected_type:
            raise RuntimeError(f"{self._link.name}: expected {expected_type!r}, got {reply!r}")
        return reply

    def _start(self, current_input: PlannerInput) -> None:
        """The reference's _build: the server takes the scenario, then what nuPlan's map says about it."""
        ego_state = current_input.history.current_state[0]
        map_api = self._initialization.map_api
        scenario = messages.scenario_setup(self._scenario, map_api, ego_state)
        self._link = PolicyServerLink(
            self._checkpoint_path,
            scenario["token"],
            "[opengigaflow_planner]",
            binary_variable=SERVER_BINARY_VARIABLE,
            tag_option="--scenario-tag",
            record_dir_variable=RECORD_DIR_VARIABLE,
        )
        setup = self._request({"type": "setup", "settings": self._settings, "scenario": scenario}, "setup_done")
        if setup["registration_needed"]:
            self._request(messages.registration_message(map_api), "registered")
        init = messages.init_message(
            self._initialization,
            self._scenario,
            current_input,
            self._map_radius,
            self._goal_spacing,
            float(setup["goal_min_ahead_m"]),
            with_logged_ego=bool(self._settings["obs_html_dir"]),
        )
        self._request(init, "ready")
        dt_s = scenario["database_interval"]
        self._sampling = TrajectorySampling(num_poses=round(self._horizon_seconds / dt_s), interval_length=dt_s)

    def _close(self) -> None:
        if self._link is None:
            return
        link, self._link = self._link, None
        try:
            link.request({"type": "finish"})
        finally:
            link.close()

    def _abort(self) -> None:
        """A failed call ends the scenario's server at once: nuPlan keeps a failed runner referenced for the rest of the
        worker's life, so its link would hold the server (and its city map) that long. Closing the socket ends it."""
        if self._link is not None:
            link, self._link = self._link, None
            link.close()

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        ego_state = current_input.history.current_state[0]
        try:
            if self._link is None:
                self._start(current_input)
            reply = self._request(
                messages.step_message(current_input, self._initialization.map_api, self._static_on_lane), "command"
            )
        except BaseException:
            self._abort()
            raise
        return ActionTrajectory(
            float(reply["accel"]),
            float(reply["steering_rate"]),
            ego_state,
            raw_action=[float(a) for a in reply["action"]],
            trajectory_sampling=self._sampling,
        )
