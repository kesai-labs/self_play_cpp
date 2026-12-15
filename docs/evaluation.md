# Evaluation

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 8. Evaluation

### 8.1 What runs

| Evaluation | Job (`eval/scripts/kesai/`) | What runs the policy | Duration on an 8-GPU node |
|---|---|---|---|
| Self-play | `2_eval_selfplay.sh` | `spc_eval`, one MPI rank per GPU | about 12 min with 20,000 scenarios (estimated from job 12712: its loop took 36 min for 10,000 scenarios per GPU, the start, replay pages and wandb report 3.5 min); 40 to 49 min with the 80,000 before 2026-12-04 (the reference's Python job: 1 h 40 min to 2 h 13 min) |
| nuPlan Val14, reactive and non-reactive | `3_`, `4_eval_nuplan_*.sh` | `spc_nuplan_server`, one per scenario, started by the planner class nuplan-devkit imports | about 2 min each (reactive 2 min 3 s, non-reactive 1 min 31 s through the site scripts beside another user's job, jobs 13007 and 13008; 1 min 54 s and 1 min 26 s on a whole node, jobs 12991 and 12993; 13 and 11 min until 2026-12-04, jobs 12709 and 12710); 320 GB of the node's memory at the peak, 89 GB of it the copies |
| CARLA longest6, Leaderboard 1.0 and 2.0 | `5_`, `6_eval_longest6_v*.sh` | `spc_cosim_server`, one per route, started by `eval/cosim/carla_agent.py` | v1 about 1 h 5 min, v2 10 to 25 min. v2 as a job of its own asks for 128 CPUs and 160 GB, no GPU and not the whole node (user, 2026-12-09, section 11): 10 min 43 s so, 10 min 10 s on a whole 8-GPU node (jobs 14742 and 14614, `k_0151_1000`), about 12 min on a node that is otherwise full (jobs 14750 and 14751) |
| AlpaSim | `7_eval_alpasim.sh` | `spc_alpasim` beside AlpaSim's own wizard and services | protocol 441, the only one since 2026-12-15 (section 8.3): 35 min (job 15432), on one GPU about 2 h 15 min (jobs 13102 to 13104); protocol 405, removed that day: 34 min (job 13030) |
| CARLA Town13 validation (Leaderboard 2.0's 20 validation routes; since 2026-12-09, the last of a run's evaluations) | `8_eval_town13_val.sh` | as longest6 v2, one worker and CARLA server per route run, on the Town13 map of `experiments/carla_large_maps/` | as a job of its own on 160 CPUs and 480 GB without a GPU (its request since 2026-12-11) all 60 route runs in 50 min (job 14998); not run on an 8-GPU node yet; one seed of the 20 routes on 64 CPUs of `rtx-01` took 1 h 8 min (job 14731): as long as its slowest route, 13.5 km in 66 minutes of game time |
| Town 13 1.0: the same 20 routes on CARLA 1.0 with Leaderboard 2.1 (since 2026-12-14, behind the one above, which it is to replace) | `9_eval_town13_1_0.sh` | as the one above, with the benchmarking repository's evaluator and the environment `carla1` (`eval/README.md`, "Town 13 1.0") | 60 route runs in 2.25 to 2.6 h on 40 workers of one node (jobs 15417, 15429) |

`submit_run_evals.sh` submits self-play, both nuPlan evaluations, longest6 v2, AlpaSim (since 2026-11-29: "when
you run eval suites include alpasim") and Town13 validation (since 2026-12-09: "Make town 13 eval one that is
automatically queued at the end of training (or executed in parallel)"; `eval/README.md`, "CARLA Town13
validation"), on CARLA 1.0 too since 2026-12-14; longest6 v1 only when asked for (since 2026-11-26, section 2.4). Each job writes into `<run directory>/eval/` and reports its headline number to the
run's wandb page as `final_eval/...`. `eval/README.md` has the jobs' settings, the environments they use outside the
project folder (conda environments, CARLA, nuplan-devkit, AlpaSim: only read) and the job home that keeps their writes
inside.

**Why the nuPlan jobs read nothing from the shared file system while they simulate** (since 2026-12-04; measured
with Val14 of `k_0117_3000` on `rtx-01`, a timing probe in every worker; the scripts and records are in
`experiments/scratch/nuplan_speed/` here and in the project folder). With Ray's 384 workers and everything on CephFS
the reactive evaluation took 13 min 17 s (job 12709), and the workers spent 74 % of their time in the kernel and 7 %
in user code (job 12981): a scenario took 159 s of a worker's time for 11 s of Python. Four things did that, each
harmless on one process and a local disk (the dev PC runs a scenario in 9 s):
- **nuPlan opens the scenario's database for every query,** 1,526 times a scenario. From CephFS with 384 workers one
  query took 81 ms (123 s a scenario), from the job's memory disk 3 ms.
- **Every Ray worker is a new Python process** that imports nuPlan from CephFS and loads each map it meets: 46 s for
  Ray's start, 71 to 88 s before the scenario filter's tasks ran (the tasks themselves: 3.5 s), a minute more at the
  first simulations, 8 to 17 s of map layers a scenario.
- **Every scenario starts a server** that loads cuBLAS and cuBLASLt (600 MB that the CPU policy never calls), the
  model and a city bin: 6 to 7 s a scenario once the rest was fast, 0.2 s from the memory disk.
- **The simulator's neighbour cache** was filled for the whole city in every server (`src/cosim/README.md`): 6 s of
  CPU for Las Vegas, the whole of the planner's first call.

So the job copies what the simulations read to the node first (`STAGE_DIR`: the split's databases, the maps, the city
bins, the model, the server and its libraries; 89 GB for Val14), simulates in workers forked from one process that
has imported everything and loaded the maps (`eval/cosim/nuplan_worker.py`), and the shadow env has no neighbour
cache. `eval/README.md`, "What was changed", has the details. On kesai the copies go into the job's memory
(`/dev/shm`; user, 2026-12-04, section 11): that takes 3 to 5 s, and the 89 GB beside the 207 GB of 384 workers are
a third of a node's memory. `STAGE_DIR=/tmp`, the node's 1 TB local SSD, takes 20 s to fill and no memory, and the
simulations take the same time (jobs 13009 and 13007): for a job with less memory. CephFS itself delivers 14 to
18 GB/s to a node that has not read the files (job 12990). The maps are copied without their modes (`cp -r
--no-preserve=mode`, 2026-12-05): kesai's are read-only, folders and files, and job 13361's copies kept that, so its
last `rm` printed "Permission denied" for every map file (harmless there: Slurm removes a job's `/dev/shm` with it).

| Val14 of `k_0117_3000` on `rtx-01` | Job | Simulations | Whole job | `scenarios.csv` against job 12709 |
|---|---|---|---|---|
| Ray, 384 workers, everything on CephFS (the state before) | 12709 | 9 min 7 s | 13 min 17 s | |
| the same without the neighbour cache | 12981 | 9 min 11 s | 12 min 11 s | byte-identical |
| + databases, maps, city bins and model on the memory disk | 12984 | 2 min 7 s | 4 min 42 s | the same rows (results folder on the memory disk too: another order) |
| the same with 480 Ray workers | 12986 | 2 min 24 s | 5 min 7 s | the same rows |
| forked workers in place of Ray, 384 | 12987 | 1 min 35 s | 2 min 13 s | byte-identical |
| the same with 480 | 12988 | 1 min 33 s | 2 min 8 s | byte-identical |
| + the server and its libraries on the memory disk, 384 | 12991 | 1 min 18 s | 1 min 54 s | byte-identical |
| the job scripts of commit 449320c through the site script, on 400 CPUs beside another user's job: **what the job scripts do** | 13007 | 1 min 22 s | 2 min 3 s after 61 s of building the programs | byte-identical |
| the same with the copies on the node's SSD (`STAGE_DIR=/tmp`) | 13009 | 1 min 22 s | 2 min 23 s | byte-identical |

The probe's numbers for the last row, per scenario: 17.5 s of a worker, 84 % of it Python (nuPlan's IDM agents 9.0 s,
1,526 database queries 5.2 s, nuPlan's metrics 1.1 s and simulation log 0.6 s), the planner 2.6 s (149 calls of 17 ms,
4.6 ms of each in the server; the first call 1.1 s). Running the network on a GPU could save part of those 0.7 s of
server time, so it would not shorten the job. What is left of the 114 s: 11 s until nuPlan has its workers, 4 s
scenario filter, 7 s to build the simulations, 78 s of simulations (51 s if every worker were busy to the end: the
last scenarios run alone), 11 s for nuPlan to merge its metric files, 4 s for pages and tidying.

The non-reactive evaluation went from 11 min 26 s (job 12710) to 1 min 26 s (job 12993: 51 s of simulations, 10.4 s a
scenario; `scenarios.csv` and `overview.csv` byte-identical to job 12710's), and to 1 min 31 s through the site script
of commit 449320c (job 13008, as job 13007 above; byte-identical too). More workers do not help: the node has
240 cores, and 480 workers simulated Val14 in 79 s against the 78 s of 384 (job 12992), nor had they with Ray (2 min
24 s against 2 min 7 s).

### 8.2 How the ports were validated

- **Self-play (`spc_eval`):** the simulator's evaluation loop is bit-identical with the reference's on scripted
  actions, the reports are byte-identical, the action selection is bit-identical with PyTorch. The reference's own
  evaluation runs under `torch.compile`, which is much further from eager PyTorch than this code is (2,874 of 15,360
  rows get other actions), so no implementation reproduces the Python evaluation bit for bit and the check is
  statistical: on two full runs every metric's paired z is within +-2.33 over 32 comparisons. To watch: the collision
  rate was lower in C++ in both (z about -2.0; not a test planned in advance).
- **CARLA server:** with the reference's policy outputs injected the C++ shadow ego is the reference's bit for bit;
  with its own network on the CPU it agrees within 1e-4. Four full longest6 runs paired by route run show no
  difference in driving score (-1.46 over 432 route runs, p 0.23). CARLA parts a run within seconds for any 1e-8
  difference in the controls: compare servers and models statistically, never route by route.
- **nuPlan planner:** bit for bit the reference's planner with the reference's policy outputs; Val14 on run 1's model
  gives reactive 0.912185 = 0.912185 and non-reactive 0.866985 against 0.867095 (one scenario's comfort bound).
- **AlpaSim driver:** bit for bit the reference's teacher on the CPU; the full evaluation of the reference's run 86
  model gives the same official score (0.7901), the same discrete metrics in every scene (that teacher, of protocol
  405, left the driver on 2026-12-15 with its goldens). The route teacher of
  protocol 441 (section 8.3) is bit for bit alpasim-training `2469b83`'s on four rollouts recorded in AlpaSim, and
  with the released seed 2000 weights its commands are within float32 rounding of the ones that evaluation's driver
  sent from a GPU (`src/cosim/README.md`, "What holds for `alpasim_route`").
- **Replay pages** (`spc_cosim_pages`, `spc_eval`): byte-identical to the reference's renderers on real runs.
- The pipeline as a whole reproduced the user's own evaluations of run 0085's checkpoint: nuPlan byte for byte,
  self-play in every column of every row, longest6 within 0.7 and 0.15 DS.

### 8.3 How to read the numbers

- **Self-play's primary metric is km per infraction**, not the infraction count (user, 2026-11-27: different
  policies drive different total distances). Section 1.2 gives it in parentheses: job 10770 128,529, the three seeds
  of that recipe 128,529 to 307,443.
- **Self-play infractions:** a count of N carries a sampling error of about the square root of N even for one fixed
  policy, so km per infraction carries a relative error of about 1 / sqrt(N). A change in the last bits of the logits leaves the rates alone and replaces nearly all failing episodes. Two
  implementations of one policy gave 45 and 33, and 71 and 58; three seeds of one recipe 57, 120 and 136. The
  reference's run 81 seeds had 44, 18 and 55.
- **longest6:** one evaluation resolves about 5.5 DS (paired per route); the spread over the three traffic seeds
  (the "+-" of section 1.2: the standard deviation of the three per-seed means) was 0.7 to 3.5, once 5.4. v1 does
  not repeat. v2 repeats exactly on two thirds of its route runs: five evaluations of `k_0151_1000`'s model
  (2026-12-08 and 09: jobs 14614, 14742, 14744, 14750 and 14751, on a whole node and on 128 or 256 CPUs without a
  GPU) gave DS 65.89, 63.87, 66.35, 66.16 and 65.59 (mean 65.57, standard deviation 1.00); 68 of the 108 route runs
  were equal to the last digit in all five, the others differ from one evaluation to the next (in the first three:
  13 of Town03's 18 route runs, 12 of Town05's, 8 of Town04's, none of Town01's). So one evaluation gives a model's v2
  score to about 1 DS, and two models' scores less than 3 DS apart are not told apart by one evaluation each.
- **nuPlan:** deterministic for a model; the reference's ten runs span 0.013 in the reactive score. The whole of Val14 also runs on
  `bernhard-jaeger-kesai` (6 to 13 minutes a mode with 14 to 16 workers, `experiments/scratch/understeer_limit/run_nuplan.sh`) and gives
  the cluster's rows to the last digit, so what a change of the harness does to the score can be read there, scenario by scenario
  (`nuplan_compare.py` beside it).
- **nuPlan's sequential worker scores differently from its parallel ones.** `Simulation.__reduce__` of nuplan-devkit
  hands on a history duration that already holds one step more, so a simulation that was pickled on its way into a
  worker gives the planner 22 samples of history where the sequential worker's gives 21 (at the 0.1 s interval). On
  eight Val14 scenarios six changed their continuous metrics in the third or fourth digit (dev PC, 2026-12-04).
  Every evaluation of section 1.2 ran in workers; `eval/cosim/nuplan_worker.py` pickles each task once for that
  reason and gives Ray's rows exactly. Set a sequential run (`WORKER=sequential`, for a debugger) only against
  sequential runs.
- **Two nuPlan result files compare byte for byte only when their results folders lay on the same file system:**
  the rows of `scenarios.csv` come in the order in which nuPlan lists its metric files, and the last digit of
  `overview.csv`'s averages follows that order (a run with its results folder on a memory disk, job 12984: the same
  1,118 rows in another order, CLS 0.9065511109402586 against 0.9065511109402588). Sort the rows to compare.
- **Training return:** run 0085's seeds span 5.867 to 5.931. A 1 % criterion equals that spread.
- **Seven trainings around one recipe** (`k_0162_1000` to `k_0168_1000`, 2026-12-12 and 13: 300 B samples, seed 1000, the same
  evaluations; they differ in the training's car or wrecks, so this spread is the most that luck can be) have these standard
  deviations: nuPlan 0.003 reactive and 0.007 non-reactive, AlpaSim 0.009 (0.9369 to 0.9629), longest6 v2 3.4 DS and 3.0 NDS,
  Town13 12.5 points of route completion (20.0 to 56.0 %) and 3.3 NDS, self-play 37 to 82 infractions. Two single runs differ by
  1.4 times that without a cause: on Town13 a change of 15 points needs more than one training each.
- **Town13 before and after its goal settings of 2026-12-14** (commit cb48f91: the goals' lanes corrected, turn gates of 2 m, parked
  vehicles sent only within the ego's reach of 3 s; `eval/README.md`, "Goal lanes and turn gates"). The same model goes 14.4 +- 4.0 points of
  route completion further with them and its NDS is 4.7 +- 1.4 higher, its DS unchanged (four models). A Town13 result without
  `route_goal_lanes 1` in its `run_info.txt` does not compare with one that has it; the seven trainings above are all without.
- **Lane-centre rate in self-play:** seeds of one recipe differ by about 0.010. It rose from 0.809 to 0.830 over a
  run's last quarter and moves by up to 0.05 within 500 epochs of continued training: never set an unfinished
  checkpoint against finished runs.
- **Two trainings of one recipe and seed** (`k_0114_3000` and `k_0120_3000`: 500 B samples with Muon, kernels that
  differ in the last bits, the same evaluation code) differ by 0.005 in nuPlan's reactive and 0.014 in its
  non-reactive score, by 3.3 DS in longest6 v2 (50 against 24 collisions with vehicles, 0 against 14 red lights),
  by a factor of 1.4 in km per infraction (121 and 84 infractions), by 0.011 in the lane-centre rate and by 0.017
  in AlpaSim's score (a collision in 41 and 60 of the 400 scenes, 4.59 and 7.75 km per at-fault incident). For
  AlpaSim this pair is the only measurement of the spread between runs; the evaluation itself repeats exactly for
  a model (`eval/README.md`).
- **AlpaSim's second number is the distance between at-fault incidents** (`results.txt`, `avg_dist_between_incidents_at_fault`, in
  km; user, 2026-12-13: "include km/infraction in alpasim which is what we expected to improve"): give it beside the score. It is
  the way driven over the scenes that touched the road edge or collided at fault. Leaving the corridor is no incident but costs
  the scene's score, so the two can part. Protocol 405's 400 scenes are about 82 km and held 2 to 10 such scenes in the runs
  since `k_0151_1000`, so one run's number is good to a factor of about 1.5: compare counts, over more than one run.
- **nuPlan, CARLA and AlpaSim hold a run with `env.understeer_random_max_s2pm2` to its told lateral limit since 2026-12-14.**
  Before, its commands could go 1 + 0.002 v² times as far, on CARLA up to the grip circle's 8 m/s². `k_0166_1000`, `k_0168_1000` and
  `k_0169_2000` were evaluated that way; in the recorded drives of their standard evaluations 0.01 to 0.6 % of the moving steps used it,
  by 1 m/s² at most. nuPlan's scores stay (`k_0169_2000`: reactive 0.9339 both ways, non-reactive 0.9278 in place of 0.9274); CARLA's and
  AlpaSim's are not measured. Other runs' evaluations are the same bits. (`docs/history/vehicle_dynamics.md`, "The lateral limit in
  the co-simulations".)
- **An AlpaSim evaluation with code from before 6f81515 (2026-12-14) can die of a segmentation fault** when AlpaSim's renderer
  fails on a scene's first frame (2 of 45 full evaluations, jobs 14696 and 15193). It says nothing about the model: submit it
  again, or evaluate with newer code (`docs/history/vehicle_dynamics.md`, "The crash of `spc_alpasim`").
- **AlpaSim's corridor verdict changed on 2026-12-04, with its checkout** (section 11: b04a6ad of the fork's branch
  `damiano/e2e-corridor-fix` in place of b52dbf2). A scene scores 0 when the ego leaves the corridor sideways
  (`left_corridor_laterally`, 4 m from the recorded path), and AlpaSim drops every step after the first one 4 m from
  the path, so that step decides. Its commit d6dfa9f measures the sideways distance of an ego ahead of the path's end
  from the ray that continues the path's last metre; b52dbf2 measured it from the path itself unless the ego's
  projection lay exactly at the end, so an ego that drove past the end of the recording while the last recorded points
  jittered counted as having left sideways. Measured on `k_0117_3000` with job 12713's programs: job 13026 re-ran the
  144 of its 400 scenes that came 4 m from the path (the only ones either rule can fail: the corridor's distance is
  never the larger), on the 1-GPU topology. Every per-step value of every other metric is job 12713's bit for bit
  (491,696 values), 32 of the 59 corridor failures clear and none is added. All 32 first came 4 m from the path at its
  end (progress 0.9986 to 1.0000) and now pass with a full progress score; the other 27 left mid-route (progress 0.20
  to 0.98) and fail as before. So the same drives score 0.8138 instead of 0.7338 (+32/400), which job 13030, the
  whole evaluation on the 8-GPU topology, gave too (its values on those 144 scenes are job 13026's, the corridor's
  included: the topology changes nothing). Every AlpaSim score of section 1.2 is b52dbf2's: set a new evaluation
  against an older run only after evaluating that run again. A re-evaluation can re-run only a run's scenes that came
  4 m from the path (`SCENE_LIST`; 144 scenes on 1 GPU took 44 min) and keep the other scenes' scores.
- **AlpaSim's protocol is 441 since 2026-12-15; section 1.2's column is protocol 405's, and the two do not compare**
  (`PROTOCOL` of the AlpaSim job; `eval/README.md`, "AlpaSim's protocol"; the teachers: `src/cosim/README.md`, "Two
  teachers"). Section 1.2's column and every evaluation until 2026-12-14 are protocol 405: 400 of the 405 held-out
  scenes, goals every 5 s of the logged drive. Since 2026-12-15 every evaluation suite, a training's own evaluations and
  wandb are protocol 441 with the corrected steering (section 11: "Make it the default now"), and the job runs no other:
  protocol 405 was removed the same day (section 11). On wandb, `final_eval/alpasim_score_source` names the folder a
  run's number came from, `alpasim_p441_corrected_*` or, before, `alpasim_corrected_*`.
  Protocol 441 is the evaluation the released opengigaflow v1.0.0 weights were evaluated with by
  alpasim-training `2469b83` (user, section 11): the 441 scenes of the AlpaSim challenge's validation split (the 405
  and 36 more, 12 of the 441 fail the conversion's logged-replay check and run all the same), bins built with stop
  marks (175 of the 405 scenes' bins differ), goals from AlpaSim's route, a handover that continues the ego's motion.
  That evaluation reports the official score times 100 and "km per infraction", the km of all rollouts over the
  number of rollouts with an off-road or at-fault collision (AlpaSim's `avg_dist_between_incidents_at_fault`).
  `spc_alpasim` reproduces it rollout by rollout, not only in the mean: on ten scenes with the seed 2000 weights
  (job 13100) every scored infraction flag was that evaluation's, the score 82.21 against 82.22, and the egos of four
  rollouts compared with its logs stayed within 0.05 mm to 13.8 cm of its egos over the 20 s, although its network
  ran in PyTorch on a GPU and this one runs on the CPU. The three released seeds on all 441 scenes (jobs 13103, 13102 and
  13104, one GPU each, all scenes driven to their end, without the correction, as that evaluation): seed 1000 0.8628 with 9.71 km per
  at-fault incident, seed 2000 0.8406 with 10.65 km, seed 3000 0.8232 with 6.18 km; seeds 2000 and 3000 are that
  evaluation's own numbers to the digit (84.06 and 10.65 km, 82.32 and 6.18 km), which has no run of seed 1000
  (`docs/history/alpasim.md`). On the 8-GPU topology, which a training's own evaluations use, it first ran in job 15432
  (2026-12-15, `k_0163_1000`: all 441 scenes driven to their end in 35 min). What the change of protocol did to three runs
  (163, 170, 171): on the 400 scenes both drive, 441 scores them 0.003 to 0.014 lower (together about -0.007 +- 0.006),
  with more at-fault collisions and off-road scenes (25 against 13 over the three), and the 41 new scenes are harder
  (0.87 to 0.91); the runs keep their order (`docs/history/alpasim.md`).
- **Protocol 441's goals lead no car off the road; what its failures are** (2026-12-15: the replay pages of every
  failed scene of `k_0163_1000`, `k_0170_2000` and `k_0171_2000`, jobs 15432 to 15434; `docs/history/alpasim.md`). In
  all 20 scenes lost to off-road, goals 1 and 2 lay within 0.13 m of a lane centre on the road the route takes, 1.1 m
  or more from any road edge, through the 5 s before the flag, without a jump. The off-roads are lateral errors of 0.04
  to about 1 m at tight places, with egos 5.2 to 5.4 m long and 2.11 to 2.16 m wide: the inner kerb of a right turn at
  3 to 4 m/s, about 2 m inside the logged car's line (three scenes, all `k_0163_1000`), a traffic island, the nose of a
  median, a lane 3 m wide between kerb and median, a left turn one lane too wide, a step in a freeway's edge. What
  decides a scene beside that:
  - *Sharp turns are lost under either protocol.* Of the 400 scenes both protocols drive, 36 have a goal 42 m ahead on
    the logged path that lies more than 45 degrees off the path's direction for 0.5 s or more. On them the three runs
    fail 21 of 108 scene-runs under 441 and 20 under 405 (scores 0.75 to 0.86 under either); on the other 364 they fail
    43 against 31 (0.93 to 0.96 against 0.95 to 0.97). What 441 costs is lost in ordinary scenes, not in the turns.
  - *Goal 1 has no lane, or a neighbouring one, while it lies around a corner.* The teacher passes the step from the ego
    to the goal as the goal's direction (the reference's `ShadowScene.sync`) and `find_goal_lane` takes lanes within 45
    degrees of it, so for 0.8 to 8.4 s before a sharp turn, until about 20 m before the corner, every lane row's two
    goal-distance columns are 0, which training never shows. 20 of the three runs' 44 corridor exits follow such a
    phase, but by the item above it costs nothing measurable (441 against 405 on those 36 scenes: -0.002 +- 0.05, at
    most a few thousandths of the score; 405's goals carried the logged heading).
  - *A recording that ends before its scene, with a route that goes on.* AlpaSim's corridor continues the recording's
    last metre straight, its route follows the lane graph. A car that is at the recording's end before the logged car
    and follows the route is counted out where the two part: `a64b1333` (the route turns left there) and `9b21431c`
    (the logged car swings right into a turn, the route goes straight; lost under 405 too).
  - *A logged car that stands for the whole scene* (3 of the 441; `5fcb2ba7` and `24535266` are one queue at a traffic
    light). The goals lie 41 and 79 m ahead, in and past the junction, and AlpaSim gives no light a state: the bins
    hold the lights' stop lines, their state is unknown in every frame (all 57 replay pages with lights among the 134
    read), and the driver sets none. `k_0170_2000` and `k_0171_2000` pull out past the queue at once and are counted
    out after 3 to 4 s, 4 m from the standing car; `k_0163_1000` waits, and under 405 all three did.
  - *The 12 scenes that fail the logged-replay check* (none among 405's): the runs score 0.82 to 0.84 on them against
    0.92 to 0.95 on the other 429. `593ebf97` starts off the road and is 0 for every run (0.0023 of a score); in
    `b661da67` the logged car has 0.15 m to the road edge.
- **The benchmark is not the training distribution:** time step 0.0667 s (training 0.3 s), the probability-weighted
  mean action, nominal reward coefficients at the upper end of their training range, all 70 lane, 50 boundary and 40
  partner slots filled, 9,000 steps. The comfort score falls from 0.99 at 0.3 s to 0.54 to 0.61 at the benchmark's
  step.
- **20,000 self-play scenarios** (since 2026-12-04, section 11; 80,000 before) give a quarter of the infractions, so
  km per infraction's relative counting error doubles: job 12712's 96 infractions in 80,000 (about +-10 %) would be
  about 24 (+-20 %). The rates compare with the 80,000-scenario rows of section 1.2; single scenarios do not (next
  point).
- Evaluations compare scenario by scenario only with the same shard layout. This repository runs 8 shards of 2,500
  (10,000 before 2026-12-04; a shard's seeds follow its first scenario, so the two layouts play different
  scenarios).
- `eval/` must stay without an `__init__.py`: AlpaSim's aggregation runs as `python -m eval.aggregation.main` with our
  `eval/` first on `sys.path`, and AlpaSim's own `eval` is a regular package.
- A preempted or requeued training leaves a `final_model.safetensors` of the interrupted epoch: evaluate only after
  the job has completed (the evaluation jobs depend on it with `afterok`).
