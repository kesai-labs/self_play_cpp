# AlpaSim: model 148 as a PyTorch teacher, and the released weights

A log, moved out of `AGENTS.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `AGENTS.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `AGENTS.md` is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **Are protocol 441's goals reasonable where the runs newly fail?** (2026-12-15, after the item below.) The user, to
  the off-road scenes 441 added: "Are the new offroad infractions due to the new routes or due to the conditioning
  change?", "but in the examples that newly failed are the new leaderboards goal logging reasonable?" and "I mean are
  the new goals reasonable. As in are they not in a strange setup that causes the car to go offroad". No job ran. Read:
  the replay pages (`obs_html/`) of every failed or imperfect scene of the three runs (48, 34 and 52 pages: the car,
  its three goals, the lane rows and the lights of every frame), the six `results-summary.json`, the scene manifest,
  the ego's logged drive from each of the 441 bins, AlpaSim's `route_generator.py`. Pictures, on the desktop
  `jaeger-home` and not in git: `experiments/scratch/alpasim441_goals/offroad_goals.png` and `corridor_goals.png`,
  with the scripts that drew them from the pages. What holds is in `docs/evaluation.md` section 8.3; the cases:
  *Off-road, 20 scene-runs* (163: 11, 170: 3, 171: 6; under 405 on the shared 400 scenes 4, 1 and 2). In each, goals 1
  and 2 are within 0.13 m of a lane centre and 1.13 m or more from a road edge through the 5 s before the flag, goal 1
  never jumps, and the goals are held in one (`4e4a2a51`, where the map ends 25 m past the turn).
  Six are in the 41 new scenes: `593ebf97` (all three runs) starts off the road, the logged car's own outline 0.26 m
  over the edge, flagged at the first scored step; `b661da67` (163) is on the logged line within 0.16 m and flagged at
  3.0 s, the logged car has 0.15 m; `524089d2` (163, 171) is a freeway at 19 to 21 m/s, the car 1.0 to 1.8 m right of
  the lane centre at a step in the edge where a side lane ends. Six were off-road for the same model under 405
  (163: `232d240e`, `3ce13eed`, `c5da4975`; 170: `1a69f757`; 171: `1a69f757`, `c5da4975`). Eight are new on shared
  scenes. Run 163 cuts the inner kerb of three right turns: `0b54c8d4` at 11.9 s and 3.0 m/s, 1.85 m inside the logged
  line, about 0.15 m over; `4e4a2a51` at 13.7 s and 3.2 m/s, 2.1 m inside, about 0.04 m over (in its first 5 s the
  route ran on the neighbouring lane, 1.8 to 3.8 m beside the logged path, and goal 2 jumped between 45 and 75 m);
  `de9db5dc` at 13.7 s and 3.8 m/s, 2.3 m inside and 0.27 m from the connector's lane centre, on which a car of this
  size has 0.27 m (the logged car took 0.89 m). `8f3902f9` (163, 171): a traffic island on a straight road, the car
  0.76 and 1.33 m left of the lane centre at 4.6 s and 8 to 11 m/s, 0.06 to 0.16 m over, where the logged car crawled
  at 3.5 m/s. `1a69f757` (163): a lane about 3 m wide between kerb and median, the car within 0.5 m of the logged line,
  which itself has 0.18 m. `c5da4975` (170): 1.2 m left of the lane centre onto the nose of a median at 14.5 m/s.
  `d90fe123` (171; a corridor exit under 405): a left turn one lane too wide, about 1 m over the far kerb.
  *Goal 1 without its lane.* A copy of `find_goal_lane` in Python agrees with the observation's goal-distance columns
  in every frame checked. With the teacher's direction (ego to goal) goal 1 has no lane, or one 3 to 6 m beside it,
  while it lies around a corner: `0b54c8d4` 1.8 to 3.7 s, `4e4a2a51` 8.6 to 10.2 s, `de9db5dc` 0 to 8.3 s, `d90fe123`
  7.7 to 9.2 s; the off-roads came 8.2, 3.5, 5.4 and 5.2 s after its end. Of the failures, 20 of 44 corridor exits
  (163: 7 of 19, 170: 5 of 12, 171: 8 of 13; 19 within 4 s), 4 of 20 off-roads and 4 of 11 collisions (14 to 16 s
  later) had such a phase, and 3 of the 59 imperfect passes. From the logged drives alone: 39 of the 441 scenes (36
  of the shared 400) have a goal 42 m ahead on the logged path more than 45 degrees off for 0.5 s or more, 40 have a
  logged path shorter than 42 m, 76 turn by more than 60 degrees. On the 36: 405 scores 0.768, 0.846 and 0.804 (8, 5
  and 7 failed: 18 corridor exits, 2 collisions), 441 scores 0.806, 0.858 and 0.750 (7, 5 and 9: 15 corridor exits, 4
  collisions, 2 off-road); the difference is -0.002 +- 0.048 with the scenes as the unit. On the other 364: 0.954, 0.967
  and 0.956 against 0.935, 0.963 and 0.955 (31 failed against 43: corridor 20 and 24, collisions 4 and 7, off-road 7
  and 12), -0.008 +- 0.007. So the turns are where the runs fail most under either protocol, and what 441 costs is not
  there. Not run: an evaluation with the route's own direction for the goals, which alone could measure it.
  *Corridor exits with the car at the recording's end* (progress 0.98 or more: 5 of the 44 under 441, 6 of 38 under
  405): `a64b1333` (163) reaches the end 3 s before the logged car, which slows from 13 to 5.4 m/s towards a side
  road, turns left with the route and is 4 m beside the recording's straight continuation at 15.0 s (405: passed, the
  end reached as the scene ended); `9b21431c` (163, 171; 405: all three) passes the end at 16 m/s on the through lane
  while the logged car slows to 3 m/s and swings 18 degrees right; `e6fc5ab4` (170, 171; 405: all three) is a left
  turn the logged car makes at 2.3 m/s and the car, at 6 to 7 m/s, has not begun.
  *The standing queue.* `5fcb2ba7` and `24535266` are the same car at the same place 24 s apart, two cars ahead of it
  and a light's stop line 22.6 m ahead. Driven under 405: 2.4, 0.0 and 1.8 m, and 0.7, 0.1 and 0.2 m in 18 s; under
  441 run 163 1.7 and 0.0 m, runs 170 and 171 pull out left at 1 to 2 m/s and are counted out at 3.1 to 4.1 s.
  *Corrected on the way:* protocol 405's goals were the logged car's places every 5 s, snapped to a lane centre, at
  least 20 m apart and with the logged heading, so they lay on lane centres too, only nearer; the first answer to the
  user had them on the logged car's own line. And 441's driven distances are not longer than 405's (0.98 to 0.99 of
  them on the scenes both pass in the same time; 0.90 to 0.93 of the logged distance either way).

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
  on the 8-GPU topology, all 441 scenes driven to their end: `k_0163_1000` scores 0.9181 with 6.37 km per at-fault incident,
  the colleague's numbers from the shared benchmark (91.81 and 6.37 km) to the digit; reported to wandb. Jobs 15433 and
  15434 followed on `rtx-04`, 35 min each, all scenes driven to their end: `k_0170_2000` 0.9488 with 12.96 km, `k_0171_2000` 0.9326 with
  8.83 km (protocol 405: 0.9561 and 40.47 km, 0.9422 and 15.80 km). Scene by scene (`details/results-summary.json`):
  on 441, 170 is 0.031 +- 0.013 above 163 (it passes 24 scenes that 163 fails and fails 10 that 163 passes) and 171
  0.016 +- 0.011 below 170 (8 against 12); on 405 the same order, +0.019 +- 0.011 and -0.014 +- 0.010. Each model on the
  400 scenes both protocols drive: 441 scores 0.014, 0.003 and 0.005 lower (each +- 0.011, together about -0.007 +-
  0.006), with more scenes of at-fault collisions and off-road (163: 3 and 8 against 2 and 4; 170: 4 and 2 against 1
  and 1; 171: 4 and 4 against 3 and 2) and about as many corridor exits (17, 10, 12 against 16, 10, 12, half of them
  other scenes); the 41 scenes 405 lacks score 0.87 to 0.91 where the 400 score 0.92 to 0.95.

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
  seed 3000 0.8232 (6.18 km, job 13104), all 441 scenes driven to their end; those of seeds 2000 and 3000 are that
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
