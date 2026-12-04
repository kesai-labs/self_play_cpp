"""eval/cosim/nuplan_worker.py, nuPlan's worker pool with forked workers: the tasks' order, the one pickle round trip of
a task's arguments (which decides nuPlan's scores, see the module), what the workers inherit, the maps loaded before
the fork, and that neither a task that raises nor a worker that dies is lost or waited for.

The tasks here are functions and objects of this file; the pool itself is nuPlan's WorkerPool, so the file needs
nuplan-devkit (the nuPlan environment). With Hydra at hand the worker is also built from its config file as
nuplan-devkit builds it.
"""

import multiprocessing
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nuplan")  # the pool's base class
import nuplan_worker
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerPool

COSIM_DIR = Path(nuplan_worker.__file__).resolve().parent
INHERITED = {}  # filled by a test before its map: what only a forked worker can see


class CountsItsPickling:
    """Rebuilt by pickle with one more round trip counted, as nuPlan's Simulation is with one more history step."""

    def __init__(self, round_trips=0):
        self.round_trips = round_trips

    def __reduce__(self):
        return self.__class__, (self.round_trips + 1,)


class StandInMap:
    def __init__(self, map_name):
        self.map_name, self.loads = map_name, 0

    def initialize_all_layers(self):
        self.loads += 1


def stand_in_runner(map_api, name="a_scenario"):
    return SimpleNamespace(scenario=SimpleNamespace(map_api=map_api, scenario_name=name, log_name="a_log"))


def no_workers_are_left():
    return multiprocessing.active_children() == []


def test_the_results_come_in_the_order_of_the_tasks():
    def slow_first(value):
        time.sleep(0.2 if value == 0 else 0.0)
        return value * value

    assert nuplan_worker.forked_map(slow_first, [(value,) for value in range(12)], 4) == [v * v for v in range(12)]
    assert no_workers_are_left()


def test_every_task_runs_once_in_no_more_workers_than_asked_for():
    results = nuplan_worker.forked_map(lambda value: (value, os.getpid()), [(value,) for value in range(60)], 3)
    assert [value for value, _ in results] == list(range(60))
    pids = {pid for _, pid in results}
    assert 1 <= len(pids) <= 3 and os.getpid() not in pids


def test_fewer_tasks_than_workers_and_no_tasks():
    assert nuplan_worker.forked_map(lambda a, b: a + b, [(1, 2), (3, 4)], 16) == [3, 7]
    assert nuplan_worker.forked_map(lambda a: a, [], 16) == []
    assert no_workers_are_left()


def test_the_arguments_of_a_task_go_through_pickle_exactly_once():
    """nuPlan's Simulation gains a step of history each time it is pickled: once is what a Ray worker simulates."""
    tasks = [(CountsItsPickling(), index) for index in range(5)]
    results = nuplan_worker.forked_map(lambda counted, index: (counted.round_trips, index), tasks, 2)
    assert results == [(1, index) for index in range(5)]
    assert all(counted.round_trips == 0 for counted, _ in tasks)  # the parent's own objects are untouched


def test_the_workers_start_with_what_this_process_holds():
    """Forked at the map, not before: a worker sees what was loaded up to then, and needs no importable function."""
    INHERITED.clear()
    INHERITED["loaded before the map"] = 41
    assert nuplan_worker.forked_map(lambda add: INHERITED["loaded before the map"] + add, [(1,), (2,)], 2) == [42, 43]


def test_a_task_that_raises_ends_the_map_with_the_workers_traceback():
    def fails_at_three(value):
        if value == 3:
            raise ValueError("the scenario's database is gone")
        time.sleep(0.05)
        return value

    with pytest.raises(RuntimeError) as failure:
        nuplan_worker.forked_map(fails_at_three, [(value,) for value in range(40)], 4)
    assert "task 3 of 40 failed in a worker" in str(failure.value)
    assert "ValueError: the scenario's database is gone" in str(failure.value)
    assert no_workers_are_left()


@pytest.mark.parametrize("death", ["exit", "kill"])
def test_a_worker_that_dies_ends_the_map_with_its_task(death):
    def dies_at_two(runner, value):
        if value == 2:
            if death == "exit":
                os._exit(7)
            os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(0.05)
        return value

    tasks = [(stand_in_runner(None, f"scenario_{value}"), value) for value in range(30)]
    started = time.monotonic()
    with pytest.raises(RuntimeError) as failure:
        nuplan_worker.forked_map(dies_at_two, tasks, 4)
    assert time.monotonic() - started < 20.0  # it is noticed, not waited for
    message = str(failure.value)
    assert "died while it ran task 2 of 30: scenario scenario_2 of log a_log" in message
    assert ("exit code 7" if death == "exit" else f"exit code {-signal.SIGKILL}") in message
    assert no_workers_are_left()


def test_a_result_that_cannot_be_pickled_is_an_error_not_a_hang():
    with pytest.raises(RuntimeError) as failure:
        nuplan_worker.forked_map(lambda value: (lambda: value), [(1,)], 1)  # a local function does not pickle
    assert "task 0 of 1 failed in a worker" in str(failure.value)
    assert no_workers_are_left()


def test_each_map_of_the_scenarios_is_loaded_once():
    vegas, boston = StandInMap("us-nv-las-vegas-strip"), StandInMap("us-ma-boston")
    runners = [stand_in_runner(vegas), stand_in_runner(boston), stand_in_runner(vegas)]
    # the simulation's arguments (runners, a flag each) and a scenario filter's (lists of parameters, no scenario)
    assert nuplan_worker.load_scenario_maps([runners, [False] * 3]) == ["us-nv-las-vegas-strip", "us-ma-boston"]
    assert (vegas.loads, boston.loads) == (1, 1)
    assert nuplan_worker.load_scenario_maps([[["parameters of a log"]], [None]]) == []


def test_the_pool_is_nuplans_worker_and_its_workers_inherit_the_loaded_maps():
    pool = nuplan_worker.ForkedWorkerPool(max_workers=3)
    assert isinstance(pool, WorkerPool) and pool.number_of_threads == 3
    city = StandInMap("sg-one-north")
    runners = [stand_in_runner(city, f"scenario_{index}") for index in range(7)]

    def run(runner, exit_on_failure):
        # the runner was pickled on its way here: this is the worker's rebuilt copy, loaded before the fork
        return runner.scenario.scenario_name, runner.scenario.map_api.loads, exit_on_failure

    # nuPlan's own call: a list of runners and one flag for all of them
    assert pool.map(Task(fn=run), runners, False) == [(f"scenario_{index}", 1, False) for index in range(7)]
    assert city.loads == 1
    with pytest.raises(NotImplementedError):
        pool.submit(Task(fn=run), runners[0], False)
    assert nuplan_worker.ForkedWorkerPool().number_of_threads >= 1  # one per CPU


def test_output_buffered_before_the_map_is_written_once():
    """A forked worker holds a copy of the parent's unwritten output and would write it again when it ends."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(COSIM_DIR)!r})\n"
        "import nuplan_worker\n"
        "print('written before the map')\n"
        "print(nuplan_worker.forked_map(lambda value: value + 1, [(1,), (2,), (3,)], 3))\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ["written before the map", "[2, 3, 4]"]


def test_nuplan_builds_the_pool_from_its_config_file():
    hydra_utils = pytest.importorskip("hydra.utils")
    omegaconf = pytest.importorskip("omegaconf")
    config = omegaconf.OmegaConf.load(COSIM_DIR / "nuplan_config" / "worker" / "forked_pool.yaml")
    assert config.max_workers is None
    pool = hydra_utils.instantiate(config, max_workers=5)  # nuplan-devkit's build_worker
    assert isinstance(pool, nuplan_worker.ForkedWorkerPool) and pool.number_of_threads == 5
