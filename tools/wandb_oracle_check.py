#!/usr/bin/env python3
"""Checks this trainer's wandb uploader (spc_wandb) against wandb's own Python library, on a real server.

The same run folder is uploaded twice into a scratch project: once by spc_wandb, once by this script with the calls
the reference trainer makes (opengigaflow/rl.py, WandbLogger: wandb.init(config=...) and one wandb.log(values,
step=agent_steps) per epoch). Then both runs are read back through wandb's public API and compared value by value.

    python tools/wandb_oracle_check.py upload  <run folder> <entity>/<project>/<run id>   # the library's upload
    python tools/wandb_oracle_check.py compare <run folder> <entity>/<project>/<run id of spc_wandb> \
                                                            <entity>/<project>/<run id of the library>
    python tools/wandb_oracle_check.py attach  <entity>/<project>/<run id of spc_wandb>   # as an evaluation report does
    python tools/wandb_oracle_check.py show    <entity>/<project>/<run id> ...            # what the public API returns

(A report-compare mode checked `spc_wandb report` against the reference's Python report, eval_wandb_report.py, with
tools/wandb_report_oracle.sh; both went with eval/opengigaflow on 2026-11-25, see git history.)

compare exits with 1 and lists what differs. What must be equal: the number of history lines, every line's step
and every metric value in it (bit for bit), the summary's metric values, the settings (config) with their types,
and the run's state. What cannot be equal and is left out: _runtime and _timestamp (the library stamps the time
of its own upload, spc_wandb the times of the training; spc_wandb's _timestamp is checked against the file) and
_wandb (wandb's own bookkeeping). One difference is deliberate and only listed: a number the run folder holds in
the trainer's old format without a point (train.adam_eps: 1e-08) is text for PyYAML and a number for spc_wandb.

Needs wandb and PyYAML (the reference venv has both); run it with PYTHONDONTWRITEBYTECODE=1 and with HOME,
WANDB_DIR, WANDB_CACHE_DIR, WANDB_CONFIG_DIR and WANDB_DATA_DIR inside this project's folder, WANDB_BASE_URL set and
the key in WANDB_API_KEY (never on the command line). Not part of training; a tool for checking the uploader.
"""
import json
import math
import sys
import time

import wandb
import yaml

LEFT_OUT = ("_runtime", "_timestamp", "_wandb")


def usable_rows(run_dir):
    """The rows of metrics.jsonl that are history lines: JSON objects with increasing steps (as the uploader reads it)."""
    rows = []
    last_step = None
    with open(f"{run_dir}/metrics.jsonl") as metrics_file:
        for line in metrics_file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or "step" not in row or "wall_time" not in row:
                continue
            if last_step is not None and row["step"] <= last_step:
                continue
            last_step = row["step"]
            rows.append(row)
    return rows


def settings_of(run_dir):
    with open(f"{run_dir}/config_full.yaml") as config_file:
        return yaml.safe_load(config_file)


def upload_with_the_library(run_dir, address):
    entity, project, run_id = address.split("/")
    settings = settings_of(run_dir)
    rows = usable_rows(run_dir)
    wandb.init(
        entity=entity,
        project=project,
        id=run_id,
        name=run_id,
        group="oracle",
        tags=["oracle"],
        resume="allow",
        save_code=False,
        config=settings,
        settings=wandb.Settings(console="off", x_disable_stats=True, x_disable_meta=True),
    )
    for row in rows:
        values = {key: value for key, value in row.items() if key not in ("step", "wall_time") and value is not None}
        wandb.log(values, step=row["step"])
    wandb.finish()
    print(f"the library uploaded {len(rows)} lines as {address}")


def read_back(api, address, expected_lines):
    """The run as the server holds it; waits until the server shows all of its history.

    The history is read with run.history (the sampled history, asked for more samples than there are lines, which
    returns every line). run.scan_history cannot be used: it pages by step number with 32-bit bounds, and this
    trainer's steps are agent steps that pass 2^31 after a few epochs (the server answers "could not unmarshal
    ... into int32"; true for the reference's runs as well).
    """
    for _ in range(36):
        api.flush()  # the api object keeps the runs it has read; without this every round would see the first answer
        run = api.run(address)
        history = run.history(samples=4 * expected_lines + 100, pandas=False)
        history = sorted(history, key=lambda line: line["_step"])
        # the summary of a run that has just ended reads as empty for some seconds more
        summary_is_there = bool(history) and run.summary_metrics.get("_step") == history[-1]["_step"]
        if len(history) >= expected_lines and run.state != "running" and summary_is_there:
            break
        time.sleep(5)
    return run, history


def same(left, right):
    if isinstance(left, float) and isinstance(right, float) and math.isnan(left) and math.isnan(right):
        return True
    return type(left) is type(right) and left == right


def compare(run_dir, cpp_address, library_address):
    rows = usable_rows(run_dir)
    api = wandb.Api()
    cpp_run, cpp_history = read_back(api, cpp_address, len(rows))
    library_run, library_history = read_back(api, library_address, len(rows))
    differences = []
    compared_values = 0

    if len(cpp_history) != len(rows) or len(library_history) != len(rows):
        differences.append(f"history lines: file {len(rows)}, spc_wandb {len(cpp_history)}, library {len(library_history)}")
    for index, (cpp_line, library_line, row) in enumerate(zip(cpp_history, library_history, rows)):
        cpp_values = {key: value for key, value in cpp_line.items() if key not in LEFT_OUT and value is not None}
        library_values = {key: value for key, value in library_line.items() if key not in LEFT_OUT and value is not None}
        file_values = {key: value for key, value in row.items() if key not in ("step", "wall_time") and value is not None}
        file_values["_step"] = row["step"]
        if cpp_values.keys() != library_values.keys():
            differences.append(f"line {index}: names differ: {sorted(cpp_values.keys() ^ library_values.keys())}")
            continue
        for key in cpp_values:
            compared_values += 1
            if not same(cpp_values[key], library_values[key]):
                differences.append(f"line {index} {key}: spc_wandb {cpp_values[key]!r}, library {library_values[key]!r}")
            # and both against the file itself (an integer step, floats otherwise)
            if key in file_values and float(cpp_values[key]) != float(file_values[key]):
                differences.append(f"line {index} {key}: spc_wandb {cpp_values[key]!r}, the file {file_values[key]!r}")
        if cpp_line.get("_timestamp") != row["wall_time"]:
            differences.append(f"line {index}: _timestamp {cpp_line.get('_timestamp')!r} is not the file's wall_time {row['wall_time']!r}")

    # the public API shows nested summary values under dotted names ("_wandb.runtime")
    def is_left_out(key):
        return key in LEFT_OUT or key.startswith("_wandb.")

    cpp_summary = {key: value for key, value in cpp_run.summary_metrics.items() if not is_left_out(key)}
    library_summary = {key: value for key, value in library_run.summary_metrics.items() if not is_left_out(key)}
    if cpp_summary.keys() != library_summary.keys():
        differences.append(f"summary: names differ: {sorted(cpp_summary.keys() ^ library_summary.keys())}")
    for key in cpp_summary.keys() & library_summary.keys():
        compared_values += 1
        if not same(cpp_summary[key], library_summary[key]):
            differences.append(f"summary {key}: spc_wandb {cpp_summary[key]!r}, library {library_summary[key]!r}")

    cpp_config = {key: value for key, value in cpp_run.config.items() if not key.startswith("_")}
    library_config = {key: value for key, value in library_run.config.items() if not key.startswith("_")}

    def compare_settings(path, left, right):
        nonlocal compared_values
        if isinstance(left, dict) and isinstance(right, dict):
            if left.keys() != right.keys():
                differences.append(f"settings {path}: names differ: {sorted(left.keys() ^ right.keys())}")
            for key in left.keys() & right.keys():
                compare_settings(f"{path}.{key}" if path else key, left[key], right[key])
            return
        compared_values += 1
        if same(left, right):
            return
        # The one deliberate difference (src/wandb/run_data.hpp): a number that the trainer wrote without a point
        # until 2026-11-21 (train.adam_eps: 1e-08) is text for PyYAML and the number it is for spc_wandb.
        if isinstance(left, float) and isinstance(right, str) and "." not in right:
            try:
                if float(right) == left:
                    numbers_pyyaml_reads_as_text.append(f"{path}: {right}")
                    return
            except ValueError:
                pass
        differences.append(f"settings {path}: spc_wandb {left!r} ({type(left).__name__}), library {right!r} ({type(right).__name__})")

    numbers_pyyaml_reads_as_text = []
    compare_settings("", cpp_config, library_config)
    # the library's upload is told to be finished; so must spc_wandb's be for this comparison (--mark finished)
    for what, left, right in (("state", cpp_run.state, library_run.state),):
        if left != right:
            differences.append(f"{what}: spc_wandb {left!r}, library {right!r}")
    print(f"spc_wandb {cpp_address}: {len(cpp_history)} lines, {len(cpp_summary)} summary values, state {cpp_run.state}, "
          f"name {cpp_run.name!r}, group {cpp_run.group!r}, tags {cpp_run.tags}")
    print(f"library   {library_address}: {len(library_history)} lines, {len(library_summary)} summary values, "
          f"state {library_run.state}")
    print(f"compared {compared_values} values (history, summary, settings)")
    if numbers_pyyaml_reads_as_text:
        print(f"settings that are numbers for spc_wandb and text for PyYAML (old number format of the run folder): "
              f"{', '.join(numbers_pyyaml_reads_as_text)}")
    if differences:
        print(f"{len(differences)} DIFFERENCES, the first 40:")
        for difference in differences[:40]:
            print("  " + difference)
        raise SystemExit(1)
    print("no difference")


def attach_with_the_library(address):
    """Attaches to a run as the evaluations' report does (eval_wandb_report.py): resume="must", one more history line.

    wandb's library refuses a run that has no telemetry entry in its settings ("does not exist or has not been
    initialized"); spc_wandb writes that entry so that this works on the runs it creates.
    """
    entity, project, run_id = address.split("/")
    api = wandb.Api()
    before = api.run(address)
    lines_before = before.history_keys["lastStep"]
    session = wandb.init(
        entity=entity,
        project=project,
        id=run_id,
        resume="must",
        settings=wandb.Settings(console="off", x_disable_meta=True, x_disable_stats=True),
    )
    session.log({"oracle/attached": 1.0})
    session.finish()
    # the server shows a new line a moment after the session has ended (the reference's report waits the same way)
    for _ in range(12):
        api.flush()
        after = api.run(address)
        if after.history_keys["lastStep"] > lines_before:
            break
        time.sleep(5)
    print(f"the library attached to {address}: last step {lines_before} -> {after.history_keys['lastStep']}, state {after.state}")
    if not after.history_keys["lastStep"] > lines_before:
        raise SystemExit("the line the library logged did not reach the run")


def show(addresses):
    """What wandb's public API returns for runs: state, history lines, the summary's size and step, the settings."""
    api = wandb.Api()
    for address in addresses:
        run = api.run(address)
        history = run.history(samples=100000, pandas=False)
        summary = run.summary_metrics
        print(f"{address}: state {run.state}, {len(history)} history lines, last step {run.history_keys['lastStep']}, "
              f"summary {type(summary).__name__} with {len(summary)} names (_step {summary.get('_step')!r}), "
              f"{len(run.config)} settings, group {run.group!r}, tags {run.tags}")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "show":
        show(sys.argv[2:])
        return
    if len(sys.argv) == 4 and sys.argv[1] == "upload":
        upload_with_the_library(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "attach":
        attach_with_the_library(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
