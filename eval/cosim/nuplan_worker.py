"""nuPlan's simulations in workers that are forked from the simulation's own process.

nuplan-devkit builds the worker pool from Hydra (nuplan_config/worker/forked_pool.yaml: worker=forked_pool, target
nuplan_worker.ForkedWorkerPool with this folder on PYTHONPATH) and gives it the scenario filter's tasks and then the
simulations, one call of map() each. Every map() forks its own workers from this process as it is at that moment, and
ends them when its tasks are done. A worker therefore starts with every module this process has imported and with the
maps of the scenarios, which map() loads once before it forks, and reads neither from the file system again.

Why not Ray, nuPlan's default (AGENTS.md section 8.1): each Ray worker is a new Python process that imports nuPlan and
loads the maps it meets by itself, hundreds at once from the shared file system. On the cluster that took two
minutes before the first scenario and a part of every first scenario of a worker.

Three things hold for every map():
  - The results come in the order of the tasks.
  - Each task's arguments go through pickle once, in its worker, as they do on their way into a Ray worker. That is
    not a formality: nuPlan's Simulation is rebuilt by its __reduce__ with one more step of history (22 samples in
    place of the 21 the sequential worker simulates with, at nuPlan's settings), and the planner is given that
    history. Only with the round trip are the scores those of an evaluation run with Ray.
  - No worker is lost silently: a task that raises ends the map with the worker's traceback, and a worker that dies
    (killed, or a crash in native code) ends it with the task it was running. Nothing waits for a worker that is gone.

The workers are forked before this module starts any thread and all pipes are made first, so no worker can inherit
a lock that another thread holds (Python 3.9's ProcessPoolExecutor forks on demand beside its manager thread).

Not in the reference, which ran nuPlan with Ray.
"""

from __future__ import annotations

import multiprocessing
import multiprocessing.connection
import pickle
import sys
import traceback
from typing import Any, Callable, Iterable, List, Optional, Sequence

from nuplan.planning.utils.multithreading.worker_pool import (
    Task,
    WorkerPool,
    WorkerResources,
)

STOP = None  # the message that ends a worker


class ForkedWorkerPool(WorkerPool):
    """max_workers: the workers of one map() (None: one per CPU of this machine)."""

    def __init__(self, max_workers: Optional[int] = None):
        count = int(max_workers) if max_workers else WorkerResources.current_node_cpu_count()
        super().__init__(
            WorkerResources(number_of_nodes=1, number_of_cpus_per_node=count, number_of_gpus_per_node=0)
        )

    def _map(self, task: Task, *item_lists: Iterable[List[Any]], verbose: bool = False) -> List[Any]:
        argument_lists = [list(items) for items in item_lists]
        load_scenario_maps(argument_lists)
        return forked_map(task.fn, list(zip(*argument_lists)), self.number_of_threads)

    def submit(self, task: Task, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "ForkedWorkerPool runs map() only (nuPlan's scenario filter and its simulations); nuPlan's submit() is "
            "used by its training and caching scripts, which need another worker"
        )


def load_scenario_maps(argument_lists: Sequence[Sequence[Any]]) -> List[str]:
    """Loads every layer of each map that a task's scenario lies on (tasks that are simulation runners: nuPlan's
    AbstractRunner.scenario), once per map, so that the workers forked next have them. Returns the maps' names."""
    loaded = {}
    for arguments in argument_lists:
        for argument in arguments:
            scenario = getattr(argument, "scenario", None)
            map_api = getattr(scenario, "map_api", None)
            if map_api is None or map_api.map_name in loaded:
                continue
            map_api.initialize_all_layers()
            loaded[map_api.map_name] = map_api
    return list(loaded)


def serve_tasks(connection, parent_ends, function: Callable[..., Any], tasks: Sequence[tuple]) -> None:
    """A worker: answers each task index that arrives with (index, True, result) or (index, False, traceback), until
    STOP arrives or the pipe closes. tasks is this process's copy of the parent's list (inherited by the fork)."""
    for parent_end in parent_ends:  # the parent's ends, this worker's own included: its pipe must close with the parent
        parent_end.close()
    while True:
        try:
            index = connection.recv()
        except EOFError:
            return
        if index is STOP:
            return
        try:
            arguments = pickle.loads(pickle.dumps(tasks[index]))  # once, as on the way into a Ray worker
            answer = (index, True, function(*arguments))
            payload = pickle.dumps(answer)
        except BaseException:  # noqa: BLE001  (the parent raises it; a worker never decides to go on alone)
            payload = pickle.dumps((index, False, traceback.format_exc()))
        connection.send_bytes(payload)


def forked_map(function: Callable[..., Any], tasks: Sequence[tuple], worker_count: int) -> List[Any]:
    """[function(*task) for task in tasks] in up to worker_count processes forked from this one."""
    if not tasks:
        return []
    context = multiprocessing.get_context("fork")
    processes, connections = [], []
    sys.stdout.flush()  # a worker would write what is still buffered here once more
    sys.stderr.flush()
    try:
        for _ in range(min(int(worker_count), len(tasks))):
            parent_end, worker_end = context.Pipe()
            connections.append(parent_end)
            process = context.Process(
                target=serve_tasks, args=(worker_end, list(connections), function, tasks), daemon=True
            )
            process.start()
            worker_end.close()
            processes.append(process)
        results = collect_results(processes, connections, tasks)
    except BaseException:
        end_workers(processes, connections, kill=True)
        raise
    end_workers(processes, connections, kill=False)
    return results


def collect_results(processes, connections, tasks: Sequence[tuple]) -> List[Any]:
    """Hands the task indices to the workers as they become free and gathers the results in the tasks' order."""
    results: List[Any] = [None] * len(tasks)
    running = {}  # a worker's connection -> the index of the task it runs
    sentinels = {process.sentinel: number for number, process in enumerate(processes)}
    next_index = 0
    for connection in connections:
        connection.send(next_index)
        running[connection] = next_index
        next_index += 1
    finished = 0
    while finished < len(tasks):
        ready = multiprocessing.connection.wait(list(running) + list(sentinels))
        # results first: a worker that answered and then ended has not lost its task
        for connection in [entry for entry in ready if entry in running]:
            try:
                index, succeeded, value = pickle.loads(connection.recv_bytes())
            except EOFError:
                continue  # the worker is gone: its sentinel says so below
            if not succeeded:
                raise RuntimeError(f"task {index} of {len(tasks)} failed in a worker:\n{value}")
            results[index] = value
            finished += 1
            del running[connection]
            if next_index < len(tasks):
                connection.send(next_index)
                running[connection] = next_index
                next_index += 1
        for sentinel in [entry for entry in ready if entry in sentinels]:
            number = sentinels.pop(sentinel)
            if connections[number] in running:
                index = running[connections[number]]
                raise RuntimeError(
                    f"a worker (pid {processes[number].pid}, exit code {processes[number].exitcode}) died while it "
                    f"ran task {index} of {len(tasks)}: {describe_task(tasks[index])}"
                )
    return results


def describe_task(task: tuple) -> str:
    """What a task is, for an error: its scenario when it is a simulation runner."""
    for argument in task:
        scenario = getattr(argument, "scenario", None)
        if scenario is not None:
            return f"scenario {getattr(scenario, 'scenario_name', '?')} of log {getattr(scenario, 'log_name', '?')}"
    return repr(task)[:200]


def end_workers(processes, connections, kill: bool) -> None:
    """Ends the workers: with STOP when every task is done (they are idle then), by killing them after an error (a
    busy worker would finish its task first; its scenario's server ends when the worker's socket closes)."""
    for process, connection in zip(processes, connections):
        if kill:
            process.kill()
            continue
        try:
            connection.send(STOP)
        except (OSError, ValueError):
            pass  # the worker is gone already
    for process in processes:
        process.join()
    for connection in connections:
        connection.close()
