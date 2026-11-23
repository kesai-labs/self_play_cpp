#!/usr/bin/env python3
"""Compares a run of this trainer with runs of the reference at the same agent steps (standard library only).

    python3 tools/compare_with_reference_run.py --ours <run dir> --reference <run dir> [<run dir> ...]
                                                [--window 20] [--tags TAG,TAG,...] [--minibatch 393216]

--ours:      a run directory of this trainer (metrics.jsonl).
--reference: run directories of the reference (TensorBoard event files), usually the seeds of one experiment. A
             directory with a metrics.jsonl is read as a run of this trainer instead, to compare two of its runs
             (for example two network designs).

Prints, per tag, the mean over windows of --window epochs for our run and for every reference run, and where our
value lies relative to the reference runs' range ("<" below all of them, ">" above all of them). With three
reference seeds a fourth run of the same code lies outside their range in half of the windows, so single marks
mean nothing; look for the same mark over many consecutive windows, and at how far the reference runs are apart.

Then it splits the epoch time of every run into a fixed part and a part per minibatch step:
    epoch seconds = fixed + per_step * (update_epochs * full minibatches of the kept transitions)
The fixed part is the data collection plus per-epoch overhead; per_step is the cost of one optimizer step. The
kept fraction differs between runs and over time, so this, not the raw SPS, compares the speed of the code.
Epochs with a checkpoint (every 50th and the one after) and epochs across a restart are left out of the fit.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_tensorboard_scalars import read_scalars  # noqa: E402

DEFAULT_TAGS = [
    "environment/episode_return", "environment/score", "environment/episode_length", "environment/collision_rate",
    "environment/offroad_rate", "environment/num_goals_reached", "losses/entropy", "losses/explained_variance",
    "losses/value_loss", "losses/approx_kl", "losses/clipfrac", "losses/kept_fraction", "losses/masked_fraction",
    "losses/ema_max", "losses/actor_grad_norm", "losses/critic_grad_norm", "learning_rate", "SPS",
]


def load_ours(run_dir):
    """({tag: {step: value}}, {step: wall_time}) from metrics.jsonl."""
    series, wall = {}, {}
    with open(os.path.join(run_dir, "metrics.jsonl")) as metrics_file:
        for line in metrics_file:
            row = json.loads(line)
            step = row["step"]
            wall[step] = row["wall_time"]
            for key, value in row.items():
                if key not in ("step", "wall_time") and isinstance(value, (int, float)):
                    series.setdefault(key, {})[step] = value
    return series, wall


def load_reference(run_dir):
    if os.path.exists(os.path.join(run_dir, "metrics.jsonl")):
        return load_ours(run_dir)
    series, wall = {}, {}
    for tag, points in read_scalars([run_dir]).items():
        series[tag] = {step: value for step, _, value in points}
        if tag == "SPS":
            wall = {step: wall_time for step, wall_time, _ in points}
    return series, wall


def window_mean(series, steps):
    values = [series[step] for step in steps if step in series and not math.isnan(series[step])]
    return sum(values) / len(values) if values else float("nan")


def fit_epoch_time(series, wall, steps_per_epoch, transitions_per_epoch, minibatch, update_epochs, first_epoch):
    """Least squares of epoch seconds on minibatch steps: (fixed, per step, rms residual, epochs used) or None."""
    kept, masked = series.get("losses/kept_fraction", {}), series.get("losses/masked_fraction", {})
    xs, ys = [], []
    for step in sorted(wall):
        epoch = step // steps_per_epoch
        previous = step - steps_per_epoch
        if epoch < first_epoch or previous not in wall or step not in kept or step not in masked:
            continue
        seconds = wall[step] - wall[previous]
        if not 0.0 < seconds < 60.0 or epoch % 50 in (0, 1):
            continue
        kept_count = kept[step] * (1.0 - masked[step]) * transitions_per_epoch
        xs.append(update_epochs * math.floor(kept_count / minibatch))
        ys.append(seconds)
    if len(xs) < 10 or len(set(xs)) < 3:
        return None
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum((x - mean_x) ** 2 for x in xs)
    fixed = mean_y - slope * mean_x
    residual = math.sqrt(sum((y - fixed - slope * x) ** 2 for x, y in zip(xs, ys)) / len(xs))
    return fixed, slope, residual, len(xs), mean_x


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ours", required=True)
    parser.add_argument("--reference", required=True, nargs="+")
    parser.add_argument("--window", type=int, default=20, help="epochs per row of the tables")
    parser.add_argument("--tags", default=",".join(DEFAULT_TAGS))
    parser.add_argument("--minibatch", type=int, default=393216, help="train.minibatch_size per rank")
    parser.add_argument("--update-epochs", type=int, default=3, help="train.update_epochs")
    parser.add_argument("--ranks", type=int, default=8, help="ranks of the runs (transitions per rank = step / ranks)")
    arguments = parser.parse_args()

    ours, ours_wall = load_ours(arguments.ours)
    our_steps = sorted(ours_wall)
    if len(our_steps) < 2:
        raise SystemExit("our run has logged fewer than two epochs")
    steps_per_epoch = our_steps[1] - our_steps[0]
    last_epoch = our_steps[-1] // steps_per_epoch
    references = [(os.path.basename(os.path.normpath(path)), *load_reference(path)) for path in arguments.reference]
    print(f"ours: {arguments.ours}: epoch {last_epoch}, {our_steps[-1] / 1e9:.1f} B steps, "
          f"{steps_per_epoch} steps per epoch, {ours_wall[our_steps[-1]] - ours_wall[our_steps[0]]:.0f} s since epoch 1")
    for name, series, wall in references:
        reference_steps = sorted(wall)
        print(f"reference {name}: {len(reference_steps)} epochs up to {reference_steps[-1] / 1e9:.1f} B steps")

    for tag in arguments.tags.split(","):
        if tag not in ours:
            continue
        print(f"\n{tag}: mean over windows of {arguments.window} epochs")
        print("   epochs         ours " + " ".join(f"{name[-10:]:>10s}" for name, _, _ in references) + "   ours / reference mean")
        for first in range(1, last_epoch + 1, arguments.window):
            last = min(first + arguments.window - 1, last_epoch)
            steps = [epoch * steps_per_epoch for epoch in range(first, last + 1)]
            our_value = window_mean(ours[tag], steps)
            reference_values = [window_mean(series.get(tag, {}), steps) for _, series, _ in references]
            known = [value for value in reference_values if not math.isnan(value)]
            mark, ratio = "", float("nan")
            if known:
                reference_mean = sum(known) / len(known)
                ratio = our_value / reference_mean if reference_mean else float("nan")
                mark = "<" if our_value < min(known) else (">" if our_value > max(known) else "")
            print(f"   {first:5d}-{last:<5d} {our_value:10.4g} " + " ".join(f"{value:10.4g}" for value in reference_values)
                  + f"   {ratio:6.3f} {mark}")

    print("\nepoch seconds = fixed + per step x minibatch steps (fit from epoch 60 on)")
    transitions_per_epoch = steps_per_epoch / arguments.ranks
    for name, series, wall in [("ours", ours, ours_wall)] + references:
        fit = fit_epoch_time(series, wall, steps_per_epoch, transitions_per_epoch, arguments.minibatch,
                             arguments.update_epochs, 60)
        if fit is None:
            print(f"   {name:>22s}: not enough epochs")
            continue
        fixed, slope, residual, count, mean_steps = fit
        at_mean = fixed + slope * mean_steps
        print(f"   {name:>22s}: {fixed:5.2f} s + {1000 * slope:6.1f} ms per step  (rms residual {residual:.2f} s, "
              f"{count} epochs, mean {mean_steps:.1f} steps: {at_mean:.2f} s = {steps_per_epoch / at_mean / 1e6:.2f} M SPS)")


if __name__ == "__main__":
    main()
