# AlpaSim: model 148 as a PyTorch teacher, and the released weights

A log, moved out of `AGENTS.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `AGENTS.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `AGENTS.md` is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **Protocol 441 for three runs, and protocol 405 removed** (2026-12-15, after the user had committed the item below
  as 26b346f and pulled it on the cluster): "ok queue Alpasim evals on the 441 setting for the policies 163, 170 and
  171." and "Afterward remove the old 405 setting we don't need it anymore". Every GPU of the cluster was taken: jobs
  15432 (`k_0163_1000`), 15433 (`k_0170_2000`) and 15434 (`k_0171_2000`), whole 8-GPU nodes in `dev`, reporting, kept
  off `rtx-07`, whose `low` job of another user had run for 7 h 45 min; 15432 started on `rtx-04` at 18:20 and
  requeued the `low` job there (2 h old), the other two wait for an 8-GPU node (`docs/cluster.md` section 9.2). Then
  in the working tree: the job refuses `PROTOCOL=405`, `SCENE_CHECKS` and `GOAL_MODE`, the 405 scene list is gone
  (all 405 of its scenes are among the 441), the tests and docs follow. Asked whether `spc_alpasim`'s goal modes of the
  3b8a0b0 teacher should go too: "yes". Gone the same day: `--goal-mode` and the modes `gt_time:<s>`, `gt` and
  `route` (the driver's time goals, lane snap, route polyline and route goals ahead, the env's route-goal setting), the
  teacher's goldens in `tests/golden/alpasim/` (the four scenes' inputs, recorded policy outputs and expected lines,
  `scenes.txt`) and the test cases that drove it. The tests that used it as a vehicle (the cornering at the told limit,
  the driver's and the service's refusals, the gRPC server, the stand-in runtime's evaluation) drive the route teacher's
  recorded rollouts now; two cases are new, because the route rollouts never have more actors than slots and send
  their poses in order: a tick with more actors than slots, and a rollout whose poses come newest first. The AlpaSim
  tests passed on the desktop `jaeger-home` (a release build of their targets, CPU only). Job 15432 ended after 35 min
  on the 8-GPU topology, all 441 scenes and none failed: `k_0163_1000` scores 0.9181 with 6.37 km per at-fault incident,
  the colleague's numbers from the shared benchmark (91.81 and 6.37 km) to the digit; reported to wandb.

- **Protocol 441 the default** (2026-12-15). The colleague who distills our teachers wrote that the shared
  benchmarking repository does not reach our AlpaSim numbers, and that our teacher gets the logged drive's poses every
  5 s as goals, more than the AlpaSim challenge allows. The colleague's numbers of `k_0163_1000`: 93.69 with our
  settings (our 0.9369, protocol 405 with the corrected steering), 91.81 with all 441 maps and the challenge's goals
  (13.57 against 6.37 km per at-fault incident), and 7.28 km on the 405 maps with the challenge's goals. The user
  asked "so our protocol 441 is not the default?" and, told it was not, "Make it the default now". Changed: `PROTOCOL`
  441 in `eval_alpasim.sh` and
  `7_eval_alpasim.sh`, the corrected steering on for both protocols in the site script, the wandb report taking
  `alpasim_p441_corrected_*` alone, their tests, the docs. A protocol-405 folder keeps its name without the protocol's
  tag. Read on the cluster the same day, the scores of the released weights' runs of 2026-12-04 (below), which nobody
  had recorded: seed 1000 0.8628 (9.71 km per at-fault incident, job 13103), seed 2000 0.8406 (10.65 km, job 13102),
  seed 3000 0.8232 (6.18 km, job 13104), all 441 scenes, none failed; those of seeds 2000 and 3000 are that
  evaluation's own numbers to the digit.

- **Model 148 as a PyTorch teacher** (user, 2026-12-08: a writeup for the agents of the colleague who distills it in alpasim-training;
  https://claude.ai/artifact/NaXna1QLapYtNaH7ftJjdC, private until the user shares it). It has the network, the filter for our extra
  `env` settings and the corrected steering, for their teacher and their student. *Checked* (`experiments/scratch/pytorch_teacher_148/`,
  with the patch for their `main` at 5538ae0): on the 727 drives of `tests/golden/alpasim_route` their teacher with `k_0148_1000` sends our
  driver's corrected commands within 8.1e-6 rad and 3.0e-5 m/s^2 (logits within 1.2e-4). *Their goals* (`alpasim_route`) in the stand-in,
  400 scenes, three starts, the route rebuilt from the recorded drive; v1.0.0 is seed 2000:
  | goals | v1.0.0 | corrected | `k_0148_1000` | corrected |
  |---|---|---|---|---|
  | `alpasim_route` | 0.828 | 0.833 | 0.925 | 0.949 |
  | `gt_time:5` | 0.828 | 0.839 | 0.933 | 0.954 |

  So their goals cost `k_0148_1000` nothing measurable (-0.005 +- 0.009), and the correction gains 0.024 +- 0.008 with them. Not run:
  AlpaSim itself with these goals (`PROTOCOL=441 CORRECT_COMMANDS=1`, one GPU, about 2 h 15 min), the user's call.

- **AlpaSim of the released weights (opengigaflow v1.0.0: the reference's run 0085, seeds 1000, 2000 and 3000), to
  compare with the numbers of their own evaluation** (user, 2026-12-04: "Is is possible for you to eval the
  opengigaflow_v_1_0_0_seed_1000 weights or also called _0085_1000 run. Want to make sure my numbers match his.";
  "his": the author of the AlpaSim branch and of that evaluation, this file's reading; the scenes and settings to
  use: section 11). Nothing of it is reported to wandb.
  *The code is committed, and in the cluster's clone since 2026-12-07*: the route teacher (`src/cosim`,
  `--goal-mode alpasim_route`), `PROTOCOL=441` in the AlpaSim job, their tests and goldens
  (`tests/golden/alpasim_route/`), the docs. On the cluster it ran from the scratch tree
  `experiments/scratch/trees/alpasim_route`: the clone's commit 8376477 plus the 48 changed and new files of
  `eval/`, `src/app`, `src/cosim`, `tests/cosim` and `tests/golden/alpasim_route`, each sent on its own and compared
  by hash. Job 13087 built it there (zero warnings) and passed the five AlpaSim tests, the two Python tests of the
  job scripts and the recorded rollouts with the seed 2000 weights (the dev PC's numbers). That tree can go
  with the others (section 9.4); the job logs of the runs below are in its `eval/experiments/logs/`.
  *The data* (section 9.4): `experiments/alpasim_eval441/` (the 441 scenes' bins and scene links) and
  `experiments/reference_runs/opengigaflow_v_1_0_0_seed_{1000,2000,3000}/` (the converted weights; a folder each
  because the release's `final_model.pt` needed converting and its `config.yaml` holds two keys this repository's
  settings refuse, `SOURCE.txt` there).
  *Protocol 405, seed 1000* (job 13072, started before the user named the scenes and settings; AlpaSim b04a6ad, the
  2-GPU topology on `rtx-01`, `k_0117_3000`'s programs, 1 h 53 min): official score 0.8898 on the 400 scenes, 8.80 km
  per rollout with an off-road or at-fault collision (8 of 400), relative progress 0.876. The one run of ours with
  this checkout's corridor verdict is `k_0117_3000`, 0.8138 (job 13030; sections 1.2 and 8.3).
  *Protocol 441, the smoke test* (job 13100, seed 2000, ten scenes on one GPU: the four whose logged rollouts are
  the route goldens, four of the 36 scenes protocol 405 never ran, two that fail a conversion check): every scored
  infraction flag is that evaluation's in every scene, the score on the ten is 82.21 against its 82.22; the rollouts
  themselves, compared drive by drive with its logs, stay within 0.05 mm, 0.6 mm, 4.6 cm and 13.8 cm of its egos
  over the 20 s (the same routes from AlpaSim, the same drive times).
  *Protocol 441, all 441 scenes:* jobs 13102 (seed 2000), 13103 (seed 1000) and 13104 (seed 3000), one GPU each on
  `rtx-01`, started 2026-12-04 19:42, about 2 h 15 min each; results in each run's `eval/alpasim_p441_<date>_<job>/`.
  To compare with (that evaluation's re-scored runs under `/cephfs/home/ddacol/repro65/rescore_views/`, its
  `eval_report.py`'s formulas, which `experiments/scratch/alpasim_p441/p441_report.py` in the project folder
  reproduces to the digit and applies scene by scene): seed 2000 score 84.06, 10.65 km per infraction (7 rollouts);
  seed 3000 82.32, 6.18 km (12 rollouts). It has no run of seed 1000 there.
