# Cluster

Part of the project's reference, split out of `AGENTS.md` on 2026-12-09 unchanged and under the section numbers it
had there. "Section N" here and anywhere in the repository, also written "AGENTS.md section N", is the section with
that number:
1 `docs/results.md`; 2, 3, 12 and 13 `AGENTS.md`; 4 `docs/training.md`; 5 and 6 `docs/speed.md`; 7 `docs/numerics.md`;
8 `docs/evaluation.md`; 9 `docs/cluster.md`; 10 `docs/toolchain.md`; 11 `docs/decisions.md`
(the table at the top of `AGENTS.md`). Keep this file current as `CLAUDE.md` says.

## 9. Cluster

### 9.1 Layout and limits

- Login node `kesai-00`; project folder `/cephfs/home/bjaeger/self_play_cpp`: a git clone of this repository since
  2026-12-01 (the user clones and updates it) with `toolchain/`, `tests/golden_large/`, `.wandb_key` and
  `experiments/`, which came from the folder before it (copied by jobs 12321 and 12322 and compared file by file, the
  key moved by the user; most of `experiments/` was deleted afterwards, section 9.4). Nodes `rtx-00` to
  `rtx-07`: `rtx-01` and `rtx-06` have 7 GPUs and are for development, the others have 8.
  `rtx-03` has a faulty PCIe connection and crashes about once a week (user, 2026-12-13). That day it took `k_0165_1000`'s first
  job, 15176, with it: CUDA error 999, one GPU of eight gone, the node out of service for hours. `--exclude=rtx-03` keeps a full
  run off it.
- Partitions: `dev` allows this account 32 GPUs and 1,920 CPUs, shared with the user's own jobs; four 8-GPU jobs of
  480 CPUs fill it, and one more job of any size then waits (`QOSMaxCpuPerUserLimit`). `low` has no such limit and is
  preempted and requeued by any `dev` job.
- A node gives jobs 480 of its 512 CPUs (`scontrol show node`: `CPUEfctv=480`). `sinfo` counts the other 32 as
  idle on a node that is full: a job that asks for them waits (2026-12-09, jobs 14753 and 14754 behind 480
  allocated CPUs on each of `rtx-01` and `rtx-06`).
- The queue is first come, first served for every user (2026-12-01: each job's priority is one below that of the job
  submitted before it), so a job's place is fixed when it is submitted, also while it waits for a dependency. When
  the 8-GPU nodes are taken, submit early.
- A tree that is not committed goes to the cluster as a copy under `experiments/scratch/trees/<name>` with a link to
  the project folder's `toolchain`, and is deleted after its jobs. Unpack with `tar xzmf`: plain `tar xzf` restores
  the dev PC's modification times, and a file that then looks older than its object file is silently not rebuilt.
- A script sent as `ssh kesai-00 'bash -s' <<'EOF'` reaches bash through stdin, so a command in it that reads stdin
  (`srun`, `ssh`) swallows the rest of the script: give each such command `< /dev/null` (2026-12-11: the `sbatch`
  lines after an `srun` check never ran). A command whose output is piped into a local `tar -x` must send everything
  else to stderr.
- Every job that builds does so under `build/.build_release.lock` (`tools/with_build_lock.sh`), because all jobs build
  in one `build/release`.
- `experiments/carla_large_maps/` of the project folder holds the town maps that are too large for git: Town13's
  `opendrive__Town13.bin` (857 MB, the third one, in place since 2026-12-10 00:51, with a `SOURCE.txt`, the two
  maps before it in `replaced_<date>_<reason>/` folders and what the conversion needs beyond the user's repositories
  in `stop_lines_source/`; `maps/README.md`, "Town13"). The Town13
  validation evaluation reads it there; a scratch tree needs a link to the folder at the same place.
- `experiments/scratch/carla_port_locks/` of the project folder holds the empty lock files by which the CARLA jobs of
  a node take their port ranges (`spc_carla_ports_<node>_<base>.lock`, since 2026-12-09; section 9.3). Never delete
  one while a CARLA job runs: the job's lock is on the file it opened, and the next job would make a new file and take
  the same ports.

### 9.2 What the user has approved

`CLAUDE.md` has the rules. A hook blocks every command that writes to a remote machine unless it begins with
`APPROVED_NETWORK_WRITE=1`, and the prefix must be the very first thing in the command. It stands for the user's
approval of exactly this:
- writing inside the project folder, submitting Slurm jobs on `rtx-01` and `rtx-06` (debugging jobs: at most 7 GPUs in
  total; an approved full run does not count towards them, user, 2026-12-07), and
  cancelling jobs this project submitted (2026-11-20);
- a full 8-GPU training in `dev` once the user has approved that run, and the evaluations of a finished one. Every
  approval so far named one run and is used up; a full run to confirm an optimization needs the user's word again;
- the log-replay data (user, 2026-12-04, "ok." to "Cluster jobs. I need your OK for conversion and packing as CPU
  jobs on low. They would read your 123Drive, py123d and alpasim-training checkouts and write only under
  experiments/ in the project folder."): CPU-only jobs in `low` that convert and pack the scenarios of log-replay training
  (`docs/history/log_replay.md`). They read the user's checkouts `123Drive`, `py123d` and `alpasim-training` and the data folders
  `/cephfs/data/nuplan` and `/cephfs/data/nurec`, and write only under `experiments/` in the project folder. The
  conversions that write into `/cephfs/data/nuplan` are the user's own to run (`docs/history/log_replay.md`);
- the single runs and studies approved from 2026-11-26 to 2026-12-08 (the on-policy and the Muon study, the runs of
  the tuned kernels, the log-replay runs up to `k_0153_1000`): used up, they approve nothing any more. What each
  covered and on which words: `docs/history/approvals.md`;
- (user, 2026-12-08: "you can use idle gpus via the low partition") tests on idle GPUs of any node in `low`, where every `dev` job
  takes precedence;
- (user, 2026-12-09, while the local tests of `env.human_pose_reward` ran: "Once you are confident you found a decent config you
  can copy the code onto the cluster and start a full training run already I will review later and we can revise if
  necessary") the full run `k_0154_1000`: `k_0151_1000`'s command (the defaults, 300 B samples, seed 1000, 7 ranks in `dev` on
  `rtx-01` or `rtx-06`, its five evaluations) with the reward at the human's pose in the configuration the local tests
  gave (`docs/history/human_pose_reward.md`, "A reward for being where the human is", names it). The code goes to the cluster as the scratch tree
  `experiments/scratch/trees/human_pose`: the clone's own commit 72801ee unpacked there, and the dev PC's uncommitted working
  tree as one patch file (`experiments/scratch/human_pose_run/`). A job that builds that tree, runs its suite and trains the
  run's settings for three epochs comes first, and the run starts only if it succeeds;
- (user, 2026-12-09, after `k_0154_1000`'s dip: "add that as a configurable value and option. Turn it on and rerun 154 with
  that option") the full run `k_0155_1000`: `k_0154_1000`'s command (300 B self-play samples, seed 1000, 7 ranks in `dev` on
  `rtx-06`, `env.human_pose_reward=0.01`, its five evaluations) with `extensions.truncation_value_max=30` and nothing else
  changed. Its code is the scratch tree `experiments/scratch/trees/truncation_bound`: `k_0154_1000`'s tree with the option
  as one patch file (`experiments/scratch/truncation_bound/`, which also has the check job and `submit.sh`). The check job
  (build, whole suite, three epochs of the run's settings) comes first, and the run starts only if it succeeds;
- (user, 2026-12-09: "ok so update the longest6 eval script for future runs so that it only requests the ressources
  that it effectively uses", "*longest6 v2") the longest6 v2 evaluation of a run, as a job of its own, asks for 128
  CPUs and 160 GB in `dev`, no GPU and not the whole node, so Slurm starts it on any node with that much free, beside
  other jobs (`eval/scripts/kesai/6_eval_longest6_v2.sh`). Likewise the Town13 validation since 2026-12-11 (user, on
  its two jobs of `k_0161_1000` that waited for whole 8-GPU nodes: "So update it for future training runs to only
  request the ressources they need"): 160 CPUs and 480 GB in `dev` for 4 hours, no GPU
  (`eval/scripts/kesai/8_eval_town13_val.sh`). The other evaluations keep their whole 8-GPU node;
- (user, 2026-12-09: "I would like to train a couple of ablations where we systematically increase the strength of the
  human reward (to the point where its reasonable) to study the effect. Can you queue three runs maybe at 10x, 100x and
  1000x (if 1000x does not eceed the goal rewards too much). Also make sure the clipping from 155 causes no problems")
  three full runs, `k_0156_1000`, `k_0157_1000` and `k_0158_1000`: `k_0155_1000`'s command from its tree (300 B
  self-play samples, seed 1000, 7 ranks in `dev` on `rtx-01` or `rtx-06`, `extensions.truncation_value_max=30`, its five
  evaluations) with `env.human_pose_reward` at 0.1, 0.3 and 1.0 and nothing else changed. 1000 times failed the user's
  condition and is not among them. A probe on the idle GPUs of `rtx-01` in `low` came first
  (`experiments/scratch/human_pose_strength/`, which also has `submit.sh`; `docs/history/human_pose_reward.md`, the
  item on the strength). `k_0158_1000` (1.0) was cancelled before it started, with its two evaluation jobs (user,
  the same day, of `k_0157_1000`: "if that was 30x maybe we need to tune more around 10x and cancel the 100x run");
  runs at other strengths are not approved by these words;
  - **Two more at 5 and 15 times** (user, 2026-12-10: "ok now submit 2 more runs to tune around the 10x model which seems to
    learn fine and then we finish and wait for results tomorrow. Maybe 5x and 15x?"): `k_0159_1000` (0.05, job 14790) and
    `k_0160_1000` (0.15, job 14793), bound 30, tree `truncation_bound`, evaluations as for `k_0156_1000`.
- (user, 2026-12-09, after the first Town13 map turned out to hold parking lanes as holes of the road: "Once you have
  the fixed town 13 map put it on the cluster and rerun the Town 13 evaluation including all the other fixes from the
  recent commits from other agetns.") the rebuilt `opendrive__Town13.bin` in `experiments/carla_large_maps/` (the
  first one moved into `replaced_20261209_parking_lanes_closed/` there, nothing deleted) and one Town13 validation of
  `k_0151_1000` from the clone at `7e92244`: job 14772, in `dev` with 160 CPUs and 536 GB, no GPU and not the whole
  node, 48 route runs at a time (`docs/history/town13_val.md`, "The map from an old py123d"). Used up by that job;
- (user, 2026-12-09, to the report that py123d_flow lacks the stage that puts a light's stop line where the
  leaderboard scores it: "Ah I see we forgot to merge 0_bernhard_dev. Use that branch then to convert the maps.") the
  Town13 map converted with that branch in `experiments/carla_large_maps/` (the second one moved into
  `replaced_20261210_lights_off_the_scored_lines/` there, nothing deleted). It names no evaluation: what was run
  for it are debugging jobs on `rtx-06` in `low` (14777 and 14796: CARLA dumps on 4 CPUs; 14797 and 14798:
  try-outs of two routes on 4 CPUs);
- (user, 2026-12-10, to "Rerun the whole Town13 validation of k_0151_1000 on the new map with the fixed agent?":
  "yes queue it", and "I pulled this repos changes onto the cluster.") one Town13 validation of `k_0151_1000` from
  the clone at `3f3341e`: job 14799, in `dev` with 96 CPUs and 260 GB, no GPU, 24 route runs at a time (what
  `rtx-00` had free; no node had the 536 GB of job 14772), 3 hours at most. Used up by that job;
- (user, 2026-12-11, to the finding that route 7 seed 0 of job 14998 gives up its last right turn, a channel of 2.45
  to 2.9 m that the ego's box padded by the reference's `eval_perceived_size_margin_m` of 0.2 m per side does not
  fit: "queue the whole eval again with a smaller margin that you think will work", "but you can do only 1 seed for
  now", "so 20 routes") one Town13 validation of `k_0151_1000`, seed 0 (20 route runs), with the margin at 0.05 m:
  the scratch tree `experiments/scratch/trees/size_margin` (the clone's `0b528ac` with
  `experiments/scratch/size_margin/size_margin_005.patch`), the model copy `experiments/scratch/town13_tryout/k_0151_1000`,
  in `dev` with 12 CPUs and 36 GB, no GPU, 3 route runs at a time (no node had more memory free), 4 hours at most,
  no wandb report. Used up by that job;
- (user, 2026-12-11, after job 15015's routes 7 and 17 stood at InvadingTurn_1 asking to creep forward below the
  standstill deadband: "Try to lower the deadband to 0 plus the padding to 0 and queue an ablation on Town 13 val with
  1 seed.") one Town13 validation of `k_0151_1000`, seed 0 (20 route runs), with `eval_standstill_jerk_deadband_mps3`
  and `eval_perceived_size_margin_m` at 0 (the reference's 1.5 and 0.2): the scratch tree
  `experiments/scratch/trees/deadband0_margin0` (the clone's `fb52d34` with
  `experiments/scratch/size_margin/deadband0_margin0.patch`), the model copy, `dev` on `rtx-01` with 12 CPUs and 36 GB,
  no GPU, 3 route runs at a time (37 GB was the most any node had free), 4 hours at most, no wandb report. Used up by
  that job;
- (user, 2026-12-11, after the finding that log replay trains on cyclists at their logged size, in whose range CARLA's
  bicycles lie unpadded: "So you suggest splitting the setting for bicycles and pedestrians and turning it off for
  bicycles on Town 13? If yes do it and queue a one seed Town 13 eval run with this change + all the other fixes we
  did today") one Town13 validation of `k_0151_1000`, seed 0 (20 route runs), with `COSIM_TWO_WHEELER_SIZE_PAD_M` at
  Town13's new default 0: the scratch tree `experiments/scratch/trees/bike_pad` (the clone's `c4025be` with
  `experiments/scratch/bike_pad/bike_pad.patch`, checked by `bike_pad.sha256`), the model copy, `dev` with 12 CPUs
  and 36 GB, no GPU, 3 route runs at a time, 4 hours at most, no wandb report: job 15018 (rtx-02). Used up by that
  job;
- (user, 2026-12-11: "can you tune the eval parameters such that the model can use the full range of the vehicle
  physics both in breaking and acceleration", "afterward you can queue a third eval of that model", and after the
  proposal: "Queue an ablation with brake limit 7 m/s², acceleration limit 3.75 m/s² (C_acc 1.5)") one Town13
  validation of `k_0161_1000` beside its jobs 15024 and 15025, all three seeds, with `COSIM_BRAKE_LIMIT_MPS2=7` and
  `COSIM_ACCEL_LIMIT_MPS2=3.75`: the scratch tree `experiments/scratch/trees/accel_cap` (the clone's `4c2efd3` with
  `experiments/scratch/accel_cap/accel_cap.patch`, checked by `accel_cap.files.sha256`), the model copy
  `experiments/scratch/town13_tryout/k_0161_1000`, the site script's 160 CPUs and 480 GB in `dev`, no GPU, no wandb
  report: job 15027, behind the tree's build and suite on `rtx-06` (job 15026). Used up by that job;
- (user, 2026-12-11, after committing the stop signs' fix as 110f846 and pulling it on the cluster: "I pulled your
  changes onto the cluster can you queue a Town 13 eval to test it") one Town13 validation of `k_0151_1000`, all
  three seeds, from the clone at 110f846 with its defaults (`COSIM_STOP_SIGN_LANE_LINES` 1 among them), into the run's
  own `eval/`, no wandb report: job 15068, in `low` on `rtx-06` with 128 CPUs and 384 GB, no GPU, 32 route runs at a
  time, 4 hours at most. In `dev` it would have started on 2026-12-13 at the earliest (job 15045, cancelled): a node
  keeps 64 GB for the system (`MemSpecLimit`), so beside another user's jobs of 900 GB four nodes had 37 GB left, and
  `rtx-06` is planned for Town13 job 15027 and then `k_0162_1000` (15030). In `low` a `dev` job that needs the room
  requeues it; 384 GB leave 15027 its 480 GB. Used up by that job;
- (user, 2026-12-11, to the design of a training with a higher acceleration limit: "ok implement k_0162_1000 and queue
  the training run") the full run `k_0162_1000`: `k_0161_1000`'s command (7 ranks in `dev` on `rtx-01` or `rtx-06`, seed
  1000, the default 375 B rows, `env.brake_limit_random_max_mps2=11`, nuPlan and self-play in the job) with
  `env.accel_scale_random_max=3.0` and the store's path, from the scratch tree `experiments/scratch/trees/accel_range`
  (the clone's `b740e2a` with `experiments/scratch/accel_range/accel_range.patch`, checked by
  `accel_range.files.sha256`; `check.sbatch` and `submit.sh` beside them), behind its check job (build, whole suite,
  three epochs on one GPU of `rtx-06`), and its evaluations: AlpaSim, longest6 v2 and Town13 at brake 7 with 6.1 m/s²
  (reporting) and at brake 7 alone (no report). Jobs 15029 (check, failed on its own test), 15040 (check with
  `accel_range_fix.patch`), 15030 (run), 15031 to 15035;
- (user, 2026-12-12, to "I'd start with 2.95" and the question whether to queue longest6 v2 and Town13 with that limit:
  "Ok start a run with that") the longest6 v2 and the Town13 evaluation of `k_0162_1000` with
  `COSIM_ACCEL_LIMIT_MPS2=2.95` and `COSIM_BRAKE_LIMIT_MPS2=7`, all seeds, from the tree `accel_range` as the run's
  others, CPU only, no wandb report: jobs 15088 and 15089. Used up by them;
- (user, 2026-12-12: "can also run another ablation on top where you put the goal radius to 2 meters? Want to see if
  this improves Route completion") the same two evaluations with the goal radius at 2 m instead of 10, from the scratch
  tree `experiments/scratch/trees/accel_goal2` (the tree `accel_range` with
  `experiments/scratch/accel_goal2/accel_goal2.patch`), no wandb report: jobs 15091 (Town13) and 15092 (longest6 v2).
  Used up by them;
- (user, 2026-12-12: "Try to do some runs to tune this. How 2.6, 2.7, 2.8, 2.9 Also for the goal radius try to find the
  optimal radius (3,4,5,6,7,8,9). Do this independently of each other. Queue all runs since the computer might be turned
  off") longest6 v2 and Town13 of `k_0162_1000` at brake 7 for each of the 4 caps (tree `accel_range`, jobs 15094 to
  15101) and the 7 radii (tree `goal_radius`: `accel_range` with `experiments/scratch/sweep_0162/goal_radius.patch`,
  jobs 15103 to 15116), all seeds, CPU only, `dev`, no wandb report, and a summary job on one CPU in `low` (15117);
  the Town13 jobs among them with 468 GB each, so that two fit on a node (section 9.3). Used up by them;
- (user, 2026-12-12, to those sweeps: "Ok so lets queue a run that combines the best config. Use 5m radius, limit of 2.6
  and the stop sign fix.", and "Also put the same values on longest6 than on Town 13.") Town13 and longest6 v2 of
  `k_0162_1000` at brake 7 with a goal radius of 5 m, a cap of 2.6 m/s² and stop lines across the lanes, all seeds, from
  the tree `goal_radius_head` (the clone's `36a7749` with `goal_radius.patch`), CPU only, `dev`, no wandb report: jobs
  15125 (468 GB) and 15126. Used up by them;
- (user, 2026-12-12, to why the policy holds back under a high acceleration cap: "Try a run with comfort 0 and the highest
  value you tested.", "eval run I mean") one Town13 validation of `k_0162_1000` at brake 7 and 6.1 m/s² with the policy told
  a comfort weight of 0 instead of 0.05, goal radius 5 m and stop lines across the lanes, all seeds, from the scratch tree
  `comfort0` (`goal_radius_head` with `experiments/scratch/comfort0/comfort0.patch`), CPU only, `dev`, 468 GB, no wandb
  report: job 15127. Used up by it;
- (user, 2026-12-13, to the policy server's step cap that had ended 4 Town13 route runs: "should not cut any route") a
  check of the fix on `rtx-06` with one GPU, 64 CPUs and 120 GB: the scratch tree `no_route_cut` (the clone's `2003dbb`
  with `experiments/scratch/no_route_cut/no_route_cut.patch`), its build, the whole suite, and Town13's route 8 driven
  with the old and the new server into the model copy `town13_tryout/k_0161_1000`: jobs 15131 (did not compile: a test
  of its own), 15132 (a test's settings were wrong, the drives did not start) and 15133, which repeated those two parts.
  Used up by them;
- (user, 2026-12-13, to the finding that nearly every vehicle that stands for long in training is a wreck, which never
  moves: "Implement that and queue a training run as an ablation.") the full run `k_0163_1000`: `k_0162_1000`'s command (7
  ranks in `dev` on `rtx-01` or `rtx-06`, seed 1000, the default 375 B rows, `env.brake_limit_random_max_mps2=11`,
  `env.accel_scale_random_max=3.0`, nuPlan and self-play in the job) with `env.wreck_clear_share=0.75`, from the scratch tree
  `experiments/scratch/trees/wreck_clear` (the clone's `d76d9f5` with `experiments/scratch/wreck_clear/wreck_clear.patch`,
  checked by `wreck_clear.files.sha256`; the scripts beside them), behind its check job (build, whole suite, three epochs on
  one GPU of `rtx-06`), and its evaluations, all reporting: AlpaSim, longest6 v2 and Town13 at brake 7 with the jobs'
  defaults. Jobs 15135 (check: the suite passed, the trainer refused the run's wandb tag of 66 characters, 64 are allowed;
  15136 to 15140 behind it were cancelled), 15151 (the rest of the check, passed), 15152 (run), 15153 to 15155 (evaluations),
  and 15156, a comparison with `k_0162_1000` on 64 CPUs in `low`. `submit.sh` lets the trainer check the settings first now;
- (user, 2026-12-13, to the plan of the vehicle dynamics report: "Ok implement it and execute the plan doing the 4 ablations
  individually and a 5th one combining all. There is a lot of free GPUs right now you can queue many runs in parallel.") the
  full runs `k_0164_1000` to `k_0168_1000`: `k_0162_1000`'s command (7 ranks, seed 1000, the default 375 B rows,
  `env.brake_limit_random_max_mps2=11`, `env.accel_scale_random_max=3.0`, nuPlan and self-play in the job) with one group of
  the car's options each (`docs/training.md` section 4.2) and all of them in the last, side by side on any free node, in
  `dev` and, beyond what `dev` allows this account, in `low`; from the scratch tree `experiments/scratch/trees/car_options`
  (the clone's `e83e7bc` with `car_options.patch` and `car_options_eval.patch` of `experiments/scratch/car_options/`, checked by
  `car_options_eval.files.sha256`; the scripts beside them), behind check jobs on `rtx-01` (build, suite, three epochs of each
  run's settings); and
  their evaluations: AlpaSim, longest6 v2 and Town13, reporting, and for `k_0166_1000` and `k_0168_1000` AlpaSim without the
  correction of the commands too, without a report. All ran on 2026-12-13, used up. The job numbers are in
  `docs/history/vehicle_dynamics.md`;
- (user, 2026-12-14: "Ok make 168 the default + 163. Afterwards queue a new run since this is a new total setting so we need another
  training.") the full run `k_0169_2000`: the defaults since that day with no setting named, seed 2000, 7 ranks in `dev` on any node
  but `rtx-03`, from the scratch tree `experiments/scratch/trees/default_168`, behind its check job on `rtx-01`, and its evaluations,
  all reporting. Jobs 15248 (check), 15249 (run), 15250 to 15252 (longest6 v2, Town13, AlpaSim);
- (user, 2026-12-14, to the pending CARLA evaluations of the goals' lanes, turn gates and parked cars, which asked for `rtx-01` and
  `rtx-06` alone while `rtx-04` and `rtx-07` stood idle: "lets them run on any node is that they finiish faster") those evaluations of
  `k_0163_1000` and `k_0169_2000` on any node, CPU only, in `low`, where every `dev` job goes first, not on `rtx-03`: jobs 15326 to
  15328, 15335 to 15352 (`docs/history/town13_val.md`, "Turn gates, the goals' lanes, ..."), and that evening, for "try to see if you can improve it with
  your careful version", 15375 to 15405 and 15412 to 15416 from the trees `careful_lanes` and `careful_final` (its next section);
- (user, 2026-12-14: "Now queue a training run with the fixes we made today based on 169. I think the main one was the smaller action
  space.", and "I pulled on the cluster") the full run `k_0170_2000`: the defaults of the clone's f6bd5a7 with no setting named, and
  `k_0169_2000`'s command (seed 2000, 7 ranks in `dev` on any node but `rtx-03`, nuPlan and self-play in the job), behind a check
  job, and its evaluations, all reporting. All of it from `experiments/scratch/trees/k_0170`, a copy of that commit that stays what
  it is while the clone moves on (`experiments/scratch/twelve_actions/`: `tree.sh`, `check.sbatch`, `submit.sh`). Jobs 15358 (check, CPU
  only, on `rtx-06`), 15359 (run, which also waits for two Town13 jobs of ours to leave `rtx-07`), 15360 to 15362 (longest6 v2, Town13,
  AlpaSim). Submitted from the clone itself first, 15353 to 15357: the check waited 47 minutes for room, the clone had moved on by
  then and the check refused it. **Then again with `extensions.truncation_value_max=30`** (user, the same evening: "ok add this as default
  to run 170", to the question whether to cancel the training and its three evaluations and resubmit them with the cap): 15359 was
  cancelled after its first epoch and 15360 to 15362 with it; jobs 15365 (run) and 15366 to 15368 (longest6 v2, Town13, AlpaSim), the same
  tree and programs, `twelve_actions/submit_truncation_max30.sh`;
- (user, 2026-12-14: "I pulled on the cluster. Can you queue 171 ablation with the comfort ignores gas ablation?", to the proposal of
  `k_0170_2000`'s command plus the option, the usual evaluations and one extra longest6 v2 told 4.2 m/s²) the full run `k_0171_2000`:
  `k_0170_2000`'s command as it runs in job 15365 (seed 2000, 7 ranks in `dev`, `extensions.truncation_value_max=30`, nuPlan and
  self-play in the job) with `env.comfort_ignores_gas=true`, from `experiments/scratch/trees/k_0171`, a copy of the clone's bd523ca, behind a
  check job on `rtx-01`, and its evaluations: longest6 v2, Town13 and AlpaSim, reporting, and longest6 v2 once more with
  `COSIM_ACCEL_LIMIT_MPS2=4.2` without a report (`experiments/scratch/comfort_ignores_gas/`: `tree.sh`, `settings.sh`, `check.sbatch`,
  `submit.sh`). Jobs 15369 (check), 15370 (run), 15371 to 15374 (longest6 v2, Town13, AlpaSim, longest6 v2 at 4.2);
- (user, 2026-12-14, to the statement that the Town13 evaluations of `k_0170_2000` and `k_0171_2000` use the old goal settings: "Queue
  them with the new settings as well then.") one more Town13 validation of each with the new default goal settings, from the tree
  `careful_final`, CPU only, in `low`, without a report, not on `rtx-01` (job 15399 waits for it) or `rtx-03`: jobs 15418 and 15419.
  And (user, a few minutes later: "also queue the two longest6 v2 runs with the new eval settings") one more longest6 v2 of each with
  the same three settings (`c5g2t3`), the same tree, in `low`, without a report: jobs 15420 and 15421, on `rtx-01`;
- (user, 2026-12-15: "Did we run 170 with the new settings on that? If not queue it", of Town 13 1.0) the Town 13 1.0 evaluation of
  `k_0170_2000`, as `k_0169_2000`'s job 15417 ran: `9_eval_town13_1_0.sh` from the clone at 27cbce6, `dev`, not on `rtx-03`, without a
  report: job 15429. And (user, the same day: "Also queue an eval on 163 on Town 13 1.0 with the new settings as that was the best model
  for Town 13 so far I think") the same for `k_0163_1000`, with 456 GB instead of 480 (38 route runs at a time, the most any node had
  free): job 15430;
- (user, 2026-12-15, after AlpaSim's protocol 441 became the default and they had pulled it on the cluster, 26b346f: "ok queue
  Alpasim evals on the 441 setting for the policies 163, 170 and 171.") one AlpaSim evaluation each of `k_0163_1000`, `k_0170_2000`
  and `k_0171_2000` with the clone's defaults (protocol 441 with the corrected steering), reporting: `EVALUATIONS=7_eval_alpasim.sh`
  of `submit_run_evals.sh`, a whole 8-GPU node each in `dev`, not on `rtx-03` and not on `rtx-07`, where another user's `low` job had
  run for 7 h 45 min (every GPU was taken; the `low` job on `rtx-04` had run for 2 h). Jobs 15432 (`k_0163_1000`, started on
  `rtx-04` at 18:20, which requeued that `low` job), 15433 (`k_0170_2000`) and 15434 (`k_0171_2000`), one after the other
  on `rtx-04`, 35 min each, all reported by 20:05. Used up by them;
- requests to the wandb server that create or update this trainer's runs in the projects `self_play_cpp` and
  `self_play_cpp_scratch` of the team `bern_jaeger-ke-sai`. No model upload, no deletion, no other project.

Once, for one benchmark (2026-11-24): a CPU-only job on another node with free CPUs.

### 9.3 Recipes and pitfalls

- **`srun --mpi=pmix` always:** the cluster has no default MPI plugin, and a plain `srun` starts every task as its own
  one-rank world. Open MPI's start-up can hang; `spc_train` exits with code 75 when `MPI_Init` does not return in
  time, and the job script retries. If `MPI_Init` ever fails again with the PMIx `gds_shmem2` error or a two-node job
  hangs, these worked around it: `PMIX_MCA_gds=hash`, `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,sm,tcp`,
  `OMPI_MCA_btl_tcp_if_include=192.168.20.0/24`.
- **Hundreds of processes that open files of CephFS at the same time spend the node's CPU time in the kernel**
  (2026-12-04, the nuPlan evaluation, section 8.1): 74 % system against 7 % user time with 384 workers, 81 ms for an
  SQLite query that opens its database against 1 ms from a local disk, two minutes of Python imports before the
  first task. Reading in bulk is not the problem: 87 GB of databases copy to the job's memory disk at 14 to 18 GB/s
  when the node has not read them (job 12990), in 3 s when it has. For a job with many workers: copy what they read
  to `/dev/shm` first when the job's memory holds it (private to the job, counted in its memory, removed with it),
  else to the job's `/tmp` (the node's 1 TB local SSD, an XFS image that every job sees as its own `/tmp`: 20 s for
  the same 87 GB); fork the workers from one process that has imported everything in place of an interpreter each;
  and read the system share of `/proc/stat`, not only the load.
- **The nodes' Ceph daemons listen on ports from 6800 on, at the node's storage address only** (`rtx-01`,
  2026-12-04, job 13025: 6800 to 6831 on `192.168.100.32`, with connections from the other nodes' `192.168.100.x`).
  A program that calls a port free when a connect to localhost fails hands those out and then cannot bind them on all
  interfaces: AlpaSim's wizard on the fork's branch `damiano/e2e-corridor-fix` (job 13016, "Address already in use"
  for its process exporter on 6803). Test a port by binding it (`eval/scripts/eval/alpasim_port_window.py`), or look
  with `ss -ltn`, which lists them.
- **CephFS shows a compute node new files late.** A job submitted in the command that created its checkout read an
  empty `CMakePresets.json`. Create the tree in one command and submit in a later one (`test -s CMakePresets.json`).
- **Preemption looks like success.** At SIGTERM the trainer finishes the epoch, writes its state and exits 0; a
  requeued job resumes with fresh simulator states. A check job therefore gets `--no-requeue` and one training per
  job, and the epoch count is read before any conclusion. `low` jobs lived 1 to 9 minutes on a busy night.
- **A node with a GPU fault takes every queued job in turn.** On 2026-12-01 23:57 `rtx-03` gave
  `cudaGetDeviceCount` error 999; three queued 8-GPU trainings started there one after the other and each failed
  within 2 seconds (jobs 12345 to 12347), as did another user's job. A failed job is not requeued. After a start,
  look at `sacct` and the log, not only at the queue. Again on 2026-12-13: `rtx-03` lost a GPU under a training that had
  run for 3 minutes (job 15176, error 999 in `cudaStreamSynchronize`); the node's health check drained it (`sinfo -N -o
  "%N %t %E"` names the reason), and the run went to another node.
- **A started run is not a running run.** Look for the first epochs in `metrics.jsonl` a few minutes after the start:
  a training can hang without an error and hold its node until the time limit (section 6.12 has the signs and the
  way to find where).
- **A run whose job died resumes from its last checkpoint** (jobs 11078 and 11320, 2026-11-26): submit the same
  command from the same tree, and the job takes the run directory's `programs/` and `trainer_state.safetensors` and
  continues at the checkpoint's epoch with fresh simulator states (the score dips for about 10 epochs). First cut
  `metrics.jsonl` to the checkpoint's epoch (`head -n <epoch>`; keep the cut lines): the trainer appends on a resume,
  and the wandb server already has the lines past the checkpoint, so without the cut the folder's lines would no
  longer be the server's by position. With it the uploader sends nothing until the folder passes the server's count,
  and the server keeps the dead job's lines for the repeated epochs. A preempted or cancelled job needs no cut: it
  writes its state at the end of its last epoch. Pending jobs that waited for the dead one:
  `scontrol update JobId=<id> Dependency=afterok:<new job>`.
- **The dev PC's suite does not cover a cluster node:** 2 cache domains against 15 per NUMA node, 32 against 95 GiB of
  GPU memory, another GPU model for cuBLAS. Two tests that expected "other maps with pinned workers on more than one
  cache domain" passed on the dev PC and failed on a node (corrected in commits 818d8ea and bb41014). After a change
  to worker placement, memory sizing or a test whose expectation depends on the machine, run the whole suite in a
  cluster job too (`tools/cluster_build_test.sbatch`). Last whole suite on a PRO 6000: job 12743 (2026-12-03,
  `rtx-01`, commit 2de5c1b; 10 minutes with the build), 95 passed and 1 skipped (`eval_python_tests`). Before it,
  jobs 12539 (2026-12-02, commit c8c1548), 12475 (commit 235d073), 12343 (2026-12-01, commit 249b514) and 12323
  (commit 7b76c0b, the fresh clone with the copied toolchain) had the same, and job 11077 (commit 00d4832
  with the chunk-sizing fix) 91 passed and 1 skipped. Their logs and those of the minibatch-size check (section 6.8) were deleted on 2026-12-01. The
  suite writes its runs into `build/test_scratch/` (2.1 GB after a whole suite); every test empties its own folder
  there before it writes, so the folder can be deleted at any time.
- **The self-play evaluation writes a replay page of 430 to 770 MB for each failed episode it renders**
  (`RENDER_FILTER=all_infractions`, the default of `eval/scripts/slurm/eval_selfplay_cpp.sh`). Since 2026-11-26
  `spc_eval` renders at most the first failed episodes of each shard (`eval.max_rendered_failures`, the job's
  `MAX_RENDERED_FAILURES`; `null` for every one): 10 since 2026-12-10 (the user had the number halved), so an
  evaluation writes at most 80 pages, about 50 to 62 GB; 20 before, at most 160 pages. The full runs' evaluations
  before the cap had 18 to 127 failed episodes, at most 23 on a shard: under the cap of 20, 11 of those 12
  evaluations would have kept every page, job 10770's 124 of its 127 (not counted for 10). Before the cap the CaRL run's policy had 6,613, and its job wrote
  1.31 TiB until the home directory's quota was full (2026-11-26 05:01). **A full quota ends every job of the
  account that writes at that moment:** the 2 T training failed in the same second, without a line in its log,
  because the log is on the same file system. The quota is 5.0 TiB for `/cephfs/home/bjaeger`
  (`getfattr -n ceph.quota.max_bytes <folder>`; `ceph.dir.rbytes` gives a folder's size at once; 3.7 TiB were in
  use after the pages were deleted). Trees from before the cap (commit 2811827) still render every failed episode:
  give their jobs `RENDER_FILTER=` for a weak policy.
- **A small job gets whatever CPUs are free.** Read every rank's "bound to N CPUs" and worker-plan lines before
  trusting a timing; name an idle node with `-w` when the layout matters (`sinfo -N -n rtx-01,rtx-06 -o "%N %C %t"`).
- **A pending small job may be waiting for memory,** not GPUs: another user's CPU-only array held 896 GB of a node's 1
  TB. `sbatch --test-only` gives a start estimate without submitting; a request of 4 CPUs and 8 to 12 GB started the
  same hour. Binaries built on the dev PC run on the cluster unchanged (same Ubuntu and glibc).
- **A node gives jobs 936.8 GB, not its 1,000.8** (`scontrol show node`: `MemSpecLimit=65536` beside `RealMemory`):
  beside another user's job of 900 GB 37 GB are left, whatever `sinfo`'s free memory says (2026-12-11). Where `dev`
  plans a node for the jobs queued before, a small `dev` job waits for them all (job 15045, 32 CPUs and 100 GB:
  2026-12-13 at the earliest), while `low` starts it in their gap and requeues it when one of them needs the room.
  Two Town13 validations at their 480 GB do not fit on one node either; at 468 GB they do, 39 route runs at a time each
  instead of 40 (`sbatch --mem=468G`; a queued job: `scontrol update JobId=<job> MinMemoryNode=479232`). **`dev` jobs
  that fill the nodes cost our own `low` job its place too:** another user's `dev` job of 160 GB then requeued job 15068
  after 48 min (2026-12-12), because our `dev` jobs had filled both nodes that still had memory free.
- **A CARLA server can freeze without dying** (jobs 15100 and 15113, 2026-12-12; 2 of some 1,600 Town13 route runs, never
  on longest6). At 100 % of a core it answers nothing, the evaluator waits 300 s for each actor it then destroys, and the
  job would stand there until its time limit with 59 of 60 route runs done. Since 2026-12-12 `eval_longest6_v2.sh` ends
  such a server at the first time-out and drives the route again (`watch_for_frozen_server`). In a job from before: end
  it by hand (its `-carla-rpc-port` is the port base + 50 x the worker; signs: a job far over the others' time,
  `timing.csv` a line short, "failed to destroy actor" in the route run's `evaluator_attempt1.log`):
  `srun --jobid=<job> --overlap --ntasks=1 --mem=0 kill -9 <pid of CarlaUE4-Linux-Shipping>`.
  The cause is CARLA's: on a large map (Town12, Town13) it puts far actors to sleep, and
  `FActorRegistry::PutActorToSleep` looks the actor up in a table without a check that it is there. One that a scenario
  has just destroyed is not, and the shipping build then walks the table's end for ever (both stacks and registers of job
  15113: `experiments/scratch/carla_hang/`). It cannot be prevented from here without another CARLA or benchmark code.
  Where a server does the same again: `hang_stack.py <pid>` and `hang_loop.py <pid>` in that folder (perf is not allowed on
  the nodes, ptrace is).
- CPUs on the 7-GPU nodes: ask for 68 per rank so that the ranks on NUMA node 0 get about 60.
- `#SBATCH --exclusive` in an evaluation script cannot be taken back by any option; for a try-out on part of a node
  use `sbatch <options> --wrap="bash scripts/kesai/<script>"`. The wrapped line runs under dash: no `source`.
- Two CARLA jobs on one node take different port ranges by themselves since 2026-12-09 (longest6 v2 and Town13
  validation: `claim_port_base` of `eval/scripts/slurm/job_env.sh`, a lock file per node and range in
  `experiments/scratch/carla_port_locks/` of the project folder, up to four jobs of 32 workers); a longest6 v1 try-out
  beside another CARLA job still needs its own `PORT_BASE`. **A lock that jobs of one node share cannot lie in
  `/dev/shm` or `/tmp`:** Slurm gives every job its own (jobs 14747 and 14748 started in one second, each saw an
  empty `/dev/shm`, both took 12000 and drove each other's servers until they were cancelled).
- **A nuPlan evaluation can hang at its end** (once, 2026-12-08, `k_0142_1000`'s job 14138): all 1,118 scenarios had been played at
  08:39:45, the worker pool's processes and pipes were gone, and the main process slept in a futex, with no other thread but
  jemalloc's, until it was killed at 08:55. Cause unknown; it happened after the pool (`eval/cosim/nuplan_worker.py`), so in the
  metrics' aggregation or the exit. `cuda-gdb` gave no trace in 100 s. To see it: the log's last line is minutes old and the node
  idle. What helped: `srun --jobid=<job> --overlap ... kill <pid of run_simulation.py>` (the job goes on with its next evaluation and
  ends with code 1, so set the dependent jobs to `Dependency=afterany:<job>` before), then the evaluation once more as a step of
  the same job.
- **When every 8-GPU node is taken, the nuPlan evaluations run on a 7-GPU node** (2026-12-03, `k_0117_3000`): they
  are CPU-bound (384 workers, the network on the CPU) and deterministic for a model, and `rtx-01` has the 8-GPU
  nodes' CPUs and memory. `EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh" RUN_DIR=<run> bash
  eval/scripts/kesai/submit_run_evals.sh -w rtx-01 --gres=gpu:7` (`--gres` replaces the scripts' `gpu:8`, which
  that node cannot give; the jobs are exclusive, so they run one after the other and each holds the node's 7 GPUs,
  this project's whole allowance on the two 7-GPU nodes): 13 min 17 s and 11 min 26 s, as on `rtx-03` (13 min 20 s
  and 11 min 30 s). Not the others as they are: self-play evaluates 8 shards with one GPU each, AlpaSim's topology
  pins its services to 8 GPUs. longest6 v2 computes on no GPU and asks for none since 2026-12-09 (section 9.2), so it
  waits for no 8-GPU node.
- `submit_eval.sh` (so also `submit_run_evals.sh`) refuses a run directory that does not exist. To queue the
  evaluations of a training that has not started yet, make its run directory first, empty: the trainer starts afresh
  in it (it resumes only from a `trainer_state.safetensors`).
- **A queued training builds the clone's code when it starts,** and its evaluations build theirs when they run. To
  keep a queued run on the commit it was meant for while the clone moves on, copy `spc_train` and `spc_wandb` (and a
  `built_from.txt`) into `<run directory>/programs/` before it starts, and give its evaluations their programs at
  submission: `SPC_EVAL`, `SPC_NUPLAN_SERVER`, `SPC_COSIM_SERVER`, `SPC_COSIM_PAGES`, `SPC_ALPASIM`,
  `SPC_WANDB_BINARY` (2026-12-01, the runs of `docs/history/tuned_kernels.md`).
- **Replacing a running 8-GPU run without giving up its node** (2026-12-02, `docs/history/tuned_kernels.md`; every other 8-GPU node was
  taken, and a job submitted now stands behind every job submitted before it). Submit the replacement behind the
  build and suite of its commit (`afterok`) while the old job still runs, put its programs in place when the suite
  has passed, and cancel the old job last: the node went to the replacement 10 seconds later, as the first eligible
  job in submission order that fits it. Another user's pending job can take the node only if it may run there
  (`scontrol show job <id>`: `ReqNodeList`, `ExcNodeList`, and whether its CPUs, memory and GPUs leave room). To let a
  newer job of this project start before older ones that keep their place, give the older ones
  `Dependency=after:<newer job>`: they become eligible when it starts. A fresh training cannot take over a wandb run
  that has lines (the run id is `run_name`, `src/wandb/README.md`), so a replacement gets a new name.
- **A `dev` job on a 7-GPU node ends another user's `low` job there** (2026-12-03, `rtx-01`). `sinfo` showed the
  node idle, a `low` job of another user took its 7 GPUs two minutes later, and Slurm preempted that job after 6
  minutes for the 1-GPU build job 12743, as it had its predecessor for job 12741 (`sacct -a`: PREEMPTED one
  minute before each started; its owner submits it again). That is what `low` is for. Look at `squeue -w
  rtx-01,rtx-06` right before submitting; with `-p low` a check queues behind such a job instead of ending it.
- **Another session may be using `rtx-06` for short benchmark jobs** (`low`, one GPU, seconds each; 2026-12-02): a
  7-GPU job there makes them wait. Look at `sacct -u bjaeger -S <an hour ago> -X` before taking the whole node.
- Chain jobs with `--dependency`; never let two chained 4-GPU jobs become eligible at once (the 7-GPU limit).
  `scontrol update JobId=<id> Dependency=... ReqNodeList=...` changes a pending job.
- A clean end under `scancel` needs `trap ':' TERM INT` in the batch script, a step shell that hands SIGTERM to its
  children and waits, and children that act within 30 s.
- **Profiling tools must not write outside the project folder:** call `perf record` as
  `perf --buildid-dir "$PWD/experiments/scratch/perf_buildid" record -N ...` and run `ncu --import` with `HOME` set
  inside the project folder.
- A queued job holds a copy of its batch script but reads the files it sources when it starts. Slurm's start estimates
  come from time limits and were far too late several times.
- `sacct -j <job> -o SubmitLine%2000` recovers a job's command. A waiter for a job must stop on `squeue`'s state
  alone, never on a log line.
- Ranks other than 0 reach the log only when the job ends.
- wandb: the key in `.wandb_key` can write to `bern_jaeger-ke-sai` only, the login in `~/.netrc` to `emerge_` only, so
  a wrong team cannot receive runs. The server limits posts per run (HTTP 429 at 15 posts in two seconds); never read
  a run back with `scan_history` (it takes 32-bit steps). Protocol facts: `src/wandb/README.md`.

### 9.4 Where the finished runs are

On 2026-12-01 the user kept four models and the evaluations of three of them; the rest of `experiments/` in the
project folder was deleted (job 12337; user: "I only need the best models 114, 109,
cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000 and the original 0085 model, since the logs are in wandb").
What is left under `experiments/` there:
- `k_0114_3000`, `k_0109_3000` and `cpp_design2_bf16heads_shared_fp8native_sticky_0085_3000` (job 10770):
  `final_model.safetensors`, `best_models/`, `config.yaml` and `config_full.yaml` (the evaluation tools read the
  model's design from them), `trainer_state.safetensors`, and in `eval/` every evaluation of section 1.2 without the
  replay pages (HTML) of its failed episodes.
- `reference_runs/k_scaled_0085_1000`: the reference's run 0085, seed 1000 (`final_model.pt`, `config.yaml`).
- `reference_runs/opengigaflow_v_1_0_0_seed_1000` (2026-12-04): the same model, released as opengigaflow v1.0.0,
  set up for this repository's evaluations: `final_model.safetensors` converted from that `final_model.pt` (byte for
  byte the same tensors), the release's `config.yaml` without the two keys this repository's settings refuse
  (`env.eval_mode`, `env.max_scenarios_per_batch`), `SOURCE.txt` with the hashes and the converter (the removed
  `tools/convert_checkpoint.py`, git history), and in `eval/` its AlpaSim evaluations (`docs/history/alpasim.md`).
  `reference_runs/opengigaflow_v_1_0_0_seed_2000` and `..._seed_3000` (2026-12-04): the release's other two seeds
  (the reference's `k_scaled_0085_2000` and `_3000`, the same `final_model.pt` files), set up the same way.
- `alpasim_eval441/` (2026-12-04): the scenes of AlpaSim's protocol 441, `bins/` (real copies, 644 MB) and `usdz/`
  (links into `/cephfs/data/nurec/sample_set`), with `SOURCE.txt` (`eval/README.md`, "AlpaSim's protocol"). Every
  AlpaSim evaluation reads them since 2026-12-15, when protocol 441 became the only one.
- The runs of the tuned kernels (2026-12-02 and 03, sections 1.6 and 12), which came after that clean-up:
  `k_0120_3000` and `k_0117_3000` (500 and 300 B; their evaluations in `eval/`), `k_0118_3000` and `k_0119_3000`
  (200 and 100 B), each with `final_model.safetensors`, `best_models/`, `models/`, `metrics.jsonl`,
  `trainer_state.safetensors`, the two configuration files and `programs/` (the programs of commit c8c1548 that
  trained it); `k_0121_1000` (500 B, 2026-12-04, no evaluations) with the same files and the programs of commit
  2de5c1b; `k_0116_3000`, the run of commit 235d073 that was cancelled after 696 epochs. Their Slurm logs are
  `experiments/logs/train_<job>.log`, the checks' folders `experiments/scratch/half_scale_c8c1548`,
  `hang_check_c8c1548` and `bin_7b76c0b` (the programs of commit 7b76c0b).
- The log-replay runs (2026-12-05 to 07, `docs/history/log_replay.md`): `k_0123_1000`, `k_0124_1000`, `k_0124_3000`, `k_0125_1000`,
  `k_0126_3000` and `k_0127_1000` (the defaults), each with its models, `metrics.jsonl`, `programs/` and evaluations
  (`k_0123_3000` was cancelled before it started). `scratch/log_replay_trees_records/` (6 MB, 2026-12-07) has an archive
  for each of their six scratch trees: the source files that differ from commit 0a2a1de (the red-light rule
  `k_0126_3000` trained with is in no commit) and the trees' logs, metrics and job scripts. The clone has the code since
  that day; the user deleted the seven trees (48 GB, `alpasim_route` included) and the replay pages of those runs'
  self-play evaluations (`eval/selfplay_*/*/obs_html`; `k_0127_1000` keeps its own).

Every other run directory of sections 1.1, 1.5 and 1.6, the studies' trees and job scripts in `scratch/`, the Slurm
logs, `wandb_ref/`, `port_validation_run1/`, `exp_misc/` and `tests/golden_large/` are gone, so a path into the
project folder that this file names elsewhere and that is not listed here names deleted data. The runs' metrics are
in wandb (`bern_jaeger-ke-sai/self_play_cpp`), the evaluations' headline numbers there and in section 1.2. The
reference's own runs and evaluations (all three seeds of run 0085, and run 86's model of section 1.2's AlpaSim score)
stay in `/cephfs/home/bjaeger/PufferDrive/experiments/`, which is only read.

On the dev PC the studies' records remain:
- The on-policy study (sections 1.3 and 1.5): `experiments/scratch/onpolicy_study/scratchpad/` holds the scripts of
  the session that ran it (the analysis scripts named in sections 1.3 and 1.5, the watchers, the job scripts and
  queues in `carl_study/`), and in `trees/` each of its trees' `TREE_COMMIT.txt` with the new files its diff leaves
  out, so commit, diff and those files rebuild the tree: `onpolicy` (commit 36ec38c with `plan_cache.patch` and
  `value_logging.patch`), and `carl`, `carl_gf`, `carl_len` (commit d69a53f with the CaRL reward, then its GigaFlow
  penalties, then its fixed length). Its Muon job lines name `extensions.optimizer=muon`, which the binaries refuse
  since 2026-12-01: drop it, and pass `extensions.muon_momentum=0.95` to match those runs.
- The Muon study (section 1.6): `experiments/scratch/muon_study/` holds its job scripts (`study.sbatch`, `queue.txt`,
  `build_tree.sbatch`, `build_eval_programs.sbatch`), the tarballs and diffs of its trees (`muon`: commit 4911894;
  `muon_wd`: commit 045707b with `muon_wd_045707b.diff`; `muon_fix`: that with `sampler_fix.diff`, the programs of
  every run from `k_0094_3000` on), the analysis scripts (`compare.py` against the baselines in `baseline/`,
  `run_row.py` for the rows of section 1.1, `longest6_spread.py`, `adam_update_rms.py`), each run's
  `metrics.jsonl`, and in `scratchpad/` the other scripts of the session that ran it (the watchers, the KL,
  Newton-Schulz and weight-norm analyses) with the 2 T run's `metrics.jsonl` (`run_2t_metrics.jsonl`). The local
  checks before the study (20 epochs with AdamW, with Muon at steps 0.4 and 0.2, and a resume) are
  `experiments/adamw_smoke`, `muon_smoke` and `muon_smoke_rms02`.
- The runs of the tuned kernels (sections 1.6, 6.11 and 12): `experiments/scratch/muon_samples/` holds each run's
  `metrics.jsonl` (`<run>_metrics.jsonl`), the analysis scripts (`marks.py` for the returns at sample marks,
  `ceiling.py` for the simulator ceiling a run measures itself, `like_for_like.py`, `kept_bins.py` and
  `compare_runs.py` for two runs over the same epochs or at equal kept fractions, `profile_keys.py`, `eval_row.py`
  for a run's evaluation numbers, `l6_infractions.py` for a longest6 evaluation's infraction events by kind and
  its red lights, `sp_metrics.py` for the self-play
  metrics of several runs side by side; the last three read the cluster's run directories over SSH), the watchers
  (`watch_run_end.sh`, `watch_job_end.sh`, `watch_jobs_end.sh`) and the job scripts of the two checks
  (`half_scale_c8c1548.sbatch`, `hang_check.sbatch`).
