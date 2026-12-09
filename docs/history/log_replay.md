# Log-replay training

A log, moved out of `README.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `README.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `README.md` is right. "Section N" in the text is a section by the number it had in `README.md`: the table at the top of `README.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **Log-replay training: the first full run, `k_0123_1000`, failed at self-play (score 0.0008 against 0.78): the
  goal at a route's end paid again at every step, and the advantage filter then trained on about 1 % of the
  self-play rows. Fixed (`extensions.log_replay_retire_at_route_end`): with the fix, `k_0124_1000` scores nuPlan
  non-reactive 0.9057 and reactive 0.9130 (`k_0117_3000`: 0.8780 and 0.9066), but self-play 0.63 in training (0.78):
  in its last 40 % the replay rows' advantages grow to 2.5 times self-play's (job 13482) and the filter keeps 5 % of
  the self-play rows. `k_0124_3000` waits for an 8-GPU node (job 13457)** (user, 2026-12-04; the decisions are in
  section 11, the approvals for the data jobs and for these runs in section 9.2).
  *State (2026-12-05, 12:45).* Stages 0 to 3 are written and tested, all of it uncommitted in the dev PC's working
  tree. On the store of the whole nuPlan train split a 2-rank training collects 7.10 M self-play steps per second
  against 11.31 M without the option (-37 %): the rollout takes 55 % longer and the update 62 % (job 13172, below).
  A full run takes about 3 h 30 min instead of `k_0117_3000`'s 2 h 13 min. Most of the difference is the update's:
  the advantage filter keeps 74 % of the replay rows and 31 % of the self-play rows, so 43 % of what the update
  trains on is replay data (`log_replay/kept_share`) where 20 % of the rows are; whether that share falls as the
  policy learns the logged scenes, eight epochs do not show. The user kept it (2026-12-05: "the higher time is
  fine. We will see how it goes"; the alternatives were a filter that keeps replay rows as often as self-play
  rows, about 3 h, and a lower `extensions.log_replay_ratio`) and, NuRec not being converted, chose a run on the
  nuPlan split alone ("do the nuPlan only run now").
  - **The full run `k_0123_3000`** (job 13250, submitted 2026-12-05 12:41 to `dev`), cancelled with its five
    evaluations on 2026-12-06 before it started: its code had no fix of the route's end (user: "yes do all three").
    It waited for an 8-GPU node. The two that freed in the afternoon (`rtx-04` at 13:49, `rtx-05` at 16:04, their
    jobs cancelled by their owner) went to jobs submitted before it: another user's CPU-only jobs, which held 72
    CPUs of `rtx-04` until 16:32, and two 8-GPU jobs of a third user that had waited for a dependency (section 9.1:
    a job's place is fixed when it is submitted). One more of those is ahead of it; at 17:00 Slurm's estimate from
    the time limits was 2026-12-07 19:27. `k_0117_3000`'s command (job 12477) with `extensions.log_replay=true`, the
    project folder's `experiments/log_replay_store_nuplan` as `extensions.log_replay_store_dir` and
    `extensions.log_replay_dataset_weights=nuplan=1` (the default names NuRec, which that store refuses), run
    directory `experiments/k_0123_3000`, wandb group `log_replay` and tag `nuplan_only_300b`; `--mem=320G` (the
    store's 67 GB in `/dev/shm`, about 6 GiB per rank) and a limit of 6 h. Against `k_0117_3000` the printed
    configuration differs in nothing else (`--print-config` against its `config_full.yaml`); the code differs by
    commit 2de5c1b's kernels and simulator (`k_0121_1000`, section 1.1), the fix of the MFU count (logging only),
    the evaluations' changes and the uncommitted log-replay code. Its programs are the tree's tested build
    (`spc_train` of job 13176, the others of job 13177), copied into the run directory's `programs/` with
    `built_from.txt` and the tree's file list (`tree_files.sha256`), so the run and its evaluations keep them
    whatever the tree holds later. The five evaluations (jobs 13251 to 13255: nuPlan reactive and non-reactive,
    longest6 v2, self-play, AlpaSim) wait for the training (`afterok`) and run the same programs (section 9.3). The
    training reads the CARLA maps from the tree (`SPC_RESOURCE_ROOT`) and the evaluations run from the tree's
    `eval/`, so the tree stays until they have ended. Expected: about 3 h 30 min, 300 B self-play and about 75 B
    replay samples. `k_0117_3000`'s evaluations to compare with (section 1.2): nuPlan reactive 0.9066 and
    non-reactive 0.8780, longest6 v2 61.57, self-play 182,778 km per infraction (96 infractions in 80,000 scenarios;
    the new run's evaluation has 20,000, so about a quarter of the infractions and a counting error near 20 %),
    AlpaSim 0.8138 (checkout b04a6ad, job 13030; 0.7338 in the table is b52dbf2's).
  - **`k_0123_1000`** (job 13360, submitted 2026-12-05 17:10; evaluations 13361 to 13365): the same with
    `train.seed=1000` as 7 ranks on `rtx-01` or `rtx-06`, whichever frees first (`--ntasks=7 --gres=gpu:7
    --cpus-per-task=68 --mem=320G`, the 8-GPU nodes excluded; wandb tag `nuplan_only_300b_7gpu`). Not exactly
    `k_0123_3000`'s training: the sizes are per rank, so 7 ranks collect 7/8 of the rows of an epoch, the gradient
    is the mean of 7 ranks, and the same 300 B samples take 2,554 epochs instead of 2,235. The user chose it instead
    of a run of 4 + 4 GPUs over both nodes (job 13353, cancelled before it started). Its two nuPlan evaluations run
    on a 7-GPU node (`--gres=gpu:7`, section 9.3), the other three on an 8-GPU node; of those, longest6 v2 and
    self-play (13363, 13364: CARLA's towns, where it scores 0.0008 in training) were cancelled on 2026-12-06,
    AlpaSim (13365) waits. Its programs are copies of `k_0123_3000`'s. It started at 18:42 on `rtx-06`: the store
    copied into `/dev/shm` in 24 s, mapped in 2.1 s, its 4 maps loaded in 18.2 s; rank 0 bound to 58 CPUs (4 ranks
    on its NUMA node).
    *The run* (2,554 epochs in 1 h 56 min, 18:44 to 20:40, 2.72 s an epoch: rollout 2.21 s, update 0.51 s; on
    wandb). The advantage filter does not do what the 8 epochs of job 13172 from a trained state showed. Its
    threshold is 1 % of an average of the largest |advantage| of an epoch (`losses/ema_max`): 12.7 at the first
    epoch, medians of 42, 51, 54 and 75 in the four quarters of the run (`k_0117_3000`: 3.4 at the first epoch,
    medians of 9.0, 12.3, 14.5 and 15.6). From 3.4 B steps on the update keeps 1.3 to 14 % of the rows, 63 to 98 %
    of them replay rows (`log_replay/kept_share`); from 6 B steps on the self-play rows it trains on are, per rank
    and epoch, 0.07 M in the median (0.02 to 0.25 M; 0.2 to 2 % of them), where `k_0117_3000` trains on 4 to 7.7 M
    (29 to 62 %). The policy learnt the logged scenes and not self-play. In the last 20 epochs: self-play score
    0.0008 (`k_0117_3000`: 0.78), 1.25 m/s (5.84), off-road rate 0.31 (0.017), 0.04 goals per episode (6.7),
    episodes of 63 steps (1,200); in the logged scenes score 0.048, 5.57 m/s, 1.09 goals per episode, collision rate
    0.065, off-road rate 0.053, red light run 0.126. nuPlan reactive 0.8580 and non-reactive 0.8437 (jobs 13361 and
    13362, 3 min 29 s and 2 min 34 s; `k_0117_3000` 0.9066 and 0.8780). It loses on speed limits (SLC 0.900 and
    0.883, against 0.996 and 0.988), time to collision (TTC 0.904 and 0.897, against 0.954 and 0.915), the drivable
    area (DAC 0.978 and 0.979, against 0.993 and 0.995) and, reactive, at-fault collisions (NAC 0.960, against
    0.981), and gains on progress along the expert's route (EPAR 0.908 and 0.918, against 0.860 and 0.874; the runs'
    `overview.csv`): it drives further and less carefully. In the logged scenes 11 to 13 % of the episodes end with
    a red light run in every quarter of the run (5 % in its first five epochs; the self-play policy of `k_0117_3000`
    8.7 %, job 13172), and the overspeed penalty per episode grew from 0.009 to 0.125 (per step about 3.5 times: the
    episodes grew from 14 to 53 steps), while collisions and off-road fell. The large advantages came from the
    route's end (the fix and its checks below): an ego between the two radii collects `reward_goal` at every step,
    worth tens with γ = 0.999. At the first epoch `ema_max` is that epoch's own largest |advantage|, of an untrained
    value function (self-play's is 3.4 there), and 12.7 takes about 20 rewards of 1 in a row (λ = 0.95). Nothing
    else comes near that: an infraction ends the agent's episode (at most about -5), the shaping terms are a few
    tenths a step at most, and two goals lie at least 20 m apart, so it is most likely the same goal reached again,
    which only the route's end allows. The filter also keeps only the replay rows of the largest advantages, so the
    replay training is skewed toward them as well. Because the update normalises the advantages per minibatch, a
    threshold of its own for each kind of row would still leave such replay rows the scale of every minibatch.
  - **The fix of the route's end** (2026-12-06; user, to the offer of a check of the logged drivers, the fix behind
    an option with a 2-GPU check, and the cancellations: "yes do all three").
    `extensions.log_replay_retire_at_route_end` (true by default; `SimTapeOptions.retire_at_route_end`,
    `sim/README.md`): reaching the goal at its route's end
    ends the ego's episode with that goal's reward, where the reference's replay gives the same goal again until less
    than 2 m of the route is left. `sim/fast_step.h` replaces the reference's `generate_new_goals_from_route` (the
    build renames it, as the other replaced functions), so the option holds in both forms of the step; off, every
    bit is the reference's. Tests: `test_replay_tape` (a scenario of its own, an ego standing 5 m before its route's
    end: the reference pays the goal at every step, with the option the first step ends the episode; every scenario
    otherwise the reference's, in both forms of the step), `test_tape_worker` (that ego: 39.9 goals per episode by
    default, 0.70 with the option), the config, goldens and start-up lines. The dev PC's whole suite passes (104
    tests, 2026-12-06).
    *The check* (jobs 13454 and 13456, 2026-12-06 00:22 to 00:36: 2 ranks each from scratch on `rtx-01` and
    `rtx-06`, seed 1000, the nuPlan store, `train.stop_after_epochs=150`, 5.0 B self-play steps; the new tree's
    `experiments/scratch/ab_retire_false`, `ab_retire_true`), means over the epochs named:

    | | epoch 0 | 10 | 28 to 31 | 70 to 79 | 140 to 149 |
    |---|---|---|---|---|---|
    | `losses/ema_max`, without the fix | 10.3 | 14.5 | 27.0 | 43.0 | 46.5 |
    | with the fix | 6.5 | 4.3 | 4.5 | 5.8 | 7.0 |
    | self-play rows kept, without | 80 % | 17 % | 3.6 % | 1.1 % | 0.8 % |
    | with | 85 % | 54 % | 37 % | 29 % | 29 % |
    | replay rows kept, without | 96 % | 42 % | 24 % | 15 % | 14 % |
    | with | 97 % | 75 % | 69 % | 71 % | 67 % |
    | value loss, without | 0.45 | 0.10 | 0.23 | 0.50 | 0.79 |
    | with | 0.45 | 0.04 | 0.03 | 0.04 | 0.06 |

    Without the fix the run is `k_0123_1000` again (`ema_max` 43 at epoch 30, self-play rows kept 1.6 %); with it
    the maximum stays near self-play's (`k_0117_3000`: 3.3 to 4.6 over its first 150 epochs) and self-play keeps
    about 30 % of its rows. At 5.0 B steps the self-play score is 0.0149 with the fix and 0.0000 without (episode
    return -0.13 and -0.35). The replay rows are still kept about twice as often as the self-play rows, as in job
    13172 from a trained state (74 against 31 %; the user kept that on 2026-12-05).
    *What the logged scenes give an ego* (`tests/env/replay_audit.cpp`, a measurement program beside
    `env_throughput`, on the dev PC's 200-scenario sample of the train split, `experiments/scratch/
    log_replay_sample/store`, with the replay workers' config; 3,000 episodes each). The route's end lies within the
    first set of goals in 18.5 % of the episodes (fewer than three goals placed). The goal's reward in consecutive
    steps, which only the same goal reached again gives (two goals lie at least 20 m apart): 0.13 % of the episodes
    with random actions (the longest run 10 steps), 0.57 % with the ego replaying its log (`SimTapeOptions.
    ego_follows_log`; 9 steps), none with the fix. The logged drivers, scored as the ego: no collision, but 10.3 %
    of the episodes end with a red light run, 3.1 % off the road and 2.0 % with a stop-sign violation, and their
    overspeed penalty is 0.057 per episode. That red-light rate is the one `k_0123_1000`'s policy kept in those
    scenes (11 to 13 %): the light check, not driving (below, "Red lights in the logged scenes"). Where the goals lie: in replay the first goal of a set is 98 m from the ego in the mean (median 95,
    p90 166; along its route), two in a row 92 m apart (median 87), and 81.5 % of the sets have three goals. In
    self-play (`replay_audit selfplay 4`: 4,096 sets at the reset on the 128 training maps) a set starts at a
    random place of the map: its first goal is 285 m from the agent in the mean (median 209, p90 544), two in a
    row 82 m apart (median 73), one to three goals in equal shares. So replay pays goals more often per step
    (`k_0123_1000`'s last 20 epochs: 1.09 goals in an episode of 53 steps, self-play 6.7 in 1,200), which is why
    the filter keeps its rows about twice as often.
  - **`k_0124_3000`** (job 13457, submitted 2026-12-06 00:28 to `dev`; user, 2026-12-06: "once you think you have
    identified a working fix apply it and start an 8 gpu run to test it"): `k_0123_3000`'s command with
    `extensions.log_replay_retire_at_route_end=true` (the new default, set explicitly), run directory
    `experiments/k_0124_3000`, wandb tag `nuplan_only_300b_retire`. Submitted from the tree of the fix,
    `experiments/scratch/trees/log_replay_end_goal`: the old tree without its build and job output, plus the 31
    files that differed from the dev PC's working tree, sent one by one; all 831 files of that working tree checked
    by checksum (`TREE_FILES.sha256`, `TREE_NOTE.txt`; the audit program and its two simulator additions,
    `ego_follows_log` and `sim_test_agent_goals`, came later and are in the dev PC's working tree only, whose whole
    suite passes with them: 104 tests). Its programs are that tree's build of job 13459 (the
    change's tests in full and the whole suite on `rtx-06`), pinned in `programs/` before the run starts. Every
    8-GPU node is busy: at 00:28 Slurm's estimate from the time limits was 2026-12-07 19:23. Its five evaluations:
    jobs 13461 to 13465 (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim; `afterok`, the run's
    pinned programs). It ran from 14:30 to 17:28 on `rtx-00` (2 h 58 min). nuPlan reactive 0.9070, non-reactive
    0.9111, longest6 v2 64.37, self-play 171 infractions over 4.16 M km, 24,337 km per infraction (`k_0117_3000`
    182,778), lane-centre rate 0.8287 (section 1.2); AlpaSim failed in every scene (job 13465; "AlpaSim without its
    renderer" below).
  - **`k_0124_1000`** (job 13460, submitted 2026-12-06 00:45; user: "ok also queue a 7 gpu job"): `k_0123_1000`'s
    command (7 ranks on `rtx-01` or `rtx-06`, the 8-GPU nodes excluded, seed 1000) with the fix, tag
    `nuplan_only_300b_7gpu_retire`, from the same tree, after job 13459 (`afterok`: the project then holds no more
    than 7 GPUs on those nodes). The only difference to `k_0123_1000` is the fix. Its evaluations, as
    `k_0123_1000`'s (the two nuPlan ones on a 7-GPU node): jobs 13466 to 13470. Its programs are the same pinned
    build (identical checksums). It ran from 00:46 to 04:00 on `rtx-06` (the store copied into `/dev/shm` in 24 s):
    2,555 epochs in 3 h 12 min, 4.5 s an epoch (rollout 2.22 s; update 3.2 s in the first quarter, 0.74 s in the
    last). Its first 30 epochs against `k_0123_1000`'s: `losses/ema_max` 5.0 at the first epoch (12.7) and 4.8 at
    the 30th (43.1), self-play rows kept 85 % and 36 % (71 % and 1.8 %), value loss 0.22 and 0.031 (0.23 and 0.47).
    *nuPlan* (jobs 13466 and 13467, 3 min 22 s and 2 min 35 s; the runs' `overview.csv`): reactive 0.9130
    (`k_0117_3000` 0.9066, `k_0123_1000` 0.8580), non-reactive 0.9057 (0.8780, 0.8437). Non-reactive is above every
    run of this repository (best 0.8922, `k_0114_3000`) and of the reference's ten (0.8526 to 0.8864); there the
    other agents follow their logs, as in the logged scenes. Against `k_0117_3000`, reactive: progress along the
    expert's route up (EPAR 0.898 against 0.860), speed limits down (SLC 0.979 against 0.996), the rest within 0.01;
    non-reactive: at-fault collisions (NAC 0.982 against 0.958), time to collision (TTC 0.945 against 0.915), EPAR
    (0.905 against 0.874) and EIC (0.945 against 0.930) up, SLC down (0.961 against 0.988). Speeding is what replay
    costs (`k_0123_1000`: SLC 0.900 and 0.883): in the logged scenes the overspeed penalty per step is four times
    self-play's (0.0015 against 0.00034, last 20 epochs). Another seed and GPU count than `k_0117_3000`: run 0085's
    three seeds spread 0.003 reactive and 0.010 non-reactive (section 1.2). Longest6 v2 64.32 (job 13468), self-play
    177 infractions over 2.51 M km, 14,162 km per infraction (job 13469; its agents drove 2.5 km each where
    `k_0124_3000`'s drove 4.2), lane-centre rate 0.8080; AlpaSim failed in every scene (job 13470, below).
    *Training*, medians by quarter of the run and of its last 20 epochs, against `k_0117_3000` (8 GPUs, seed 3000,
    no replay) and `k_0123_1000` (without the fix):

    | | Q1 | Q2 | Q3 | Q4 | last 20 epochs |
    |---|---|---|---|---|---|
    | `losses/ema_max` | 11.2 | 14.6 | 17.9 | 35.1 | 34.7 |
    | `k_0117_3000` | 9.0 | 12.3 | 14.5 | 15.6 | 15.9 |
    | `k_0123_1000` | 42.4 | 51.0 | 53.5 | 74.6 | 76.1 |
    | self-play rows kept | 37 % | 32 % | 24 % | 4.8 % | 5.4 % |
    | `k_0117_3000` | 44 % | 39 % | 34 % | 30 % | 29 % |
    | `k_0123_1000` | 0.8 % | 0.9 % | 1.2 % | 0.3 % | 0.3 % |
    | replay rows kept | 61 % | 55 % | 47 % | 17 % | 17 % |
    | replay share of the kept rows | 34 % | 35 % | 37 % | 50 % | 49 % |
    | value loss | 0.12 | 0.16 | 0.21 | 0.53 | 0.50 |
    | `k_0117_3000` | 0.054 | 0.089 | 0.11 | 0.13 | 0.13 |
    | self-play score | 0.43 | 0.57 | 0.63 | 0.63 | 0.63 |
    | `k_0117_3000` | 0.45 | 0.67 | 0.74 | 0.78 | 0.78 |

    At the end in self-play (last 20 epochs; `k_0117_3000` in brackets): return 3.71 (5.67), 4.76 goals per episode
    (6.71), 4.64 m/s (5.84), collision rate 0.072 (0.076), off-road 0.039 (0.017), red light 0.016 (0.004), 12.9 km
    per infraction (23.7; 1,669 m and 0.129 infractions per episode against 2,103 m and 0.089). Its km per
    infraction by tenth of the run (medians): 1.2, 6.0, 8.5, 9.5, 10.2, 12.1, 14.0, 16.9, 13.6, 12.1 (`k_0117_3000`:
    0.1, 8.8, 13.1, 14.4, 14.7, 17.0, 19.1, 21.0, 23.7, 24.6), so it fell back when the replay rows took over the
    filter. These are training numbers (sampled actions, the training's coefficients and time step); the measure
    that counts is the self-play evaluation's (section 8.3; job 13469). In the logged scenes (`k_0123_1000` in
    brackets): collision rate 0.008 (0.065), off-road 0.003 (0.053), red light run 0.025 (0.126; the logged drivers
    0.103, above), 0.64 goals in an episode of 60 steps (1.09 in 53), 5.3 m/s (5.6). The fix held for the first
    half: the filter's maximum and the self-play rows kept stayed near `k_0117_3000`'s. Then each epoch's own
    largest |advantage| (from `losses/ema_max`, an EMA of weight 0.25) left `k_0117_3000`'s 14 to 16: medians of
    15.6, 17.9, 22.1, 36.6 and 36.0 in the sixth to tenth tenth of the run (`k_0117_3000` 13.7 to 15.7). In the last
    quarter the update kept 5 % of the self-play rows and half of what it trained on was replay data, and the
    self-play score stayed at 0.63 from the third quarter on. The value loss rose while the explained variance rose
    too (0.984 to 0.992): the value loss over (1 - explained variance), which goes with the returns' variance, grew
    fivefold from the third quarter to the fourth and is seven times `k_0117_3000`'s, so a small set of rows has
    large returns.
    *Which rows* (job 13482, 2026-12-06 04:11, 4 min on `rtx-06`; the tree's `experiments/scratch/adv_probe.sbatch`,
    output in its `experiments/scratch/adv_probe/13482`): one rank continues from the run's final state (its
    programs, weights and trainer state) for 6 epochs at a learning rate below 1e-8, three ways. Each epoch's own
    largest |advantage| in epochs 2 to 5: log replay as in the run 36 to 38, log replay off 13 to 15 (`k_0117_3000`
    16), replay with `extensions.log_replay_at_fault_collisions_only=true` 35 to 46. So the large advantages are
    replay rows', and not those of collisions the ego is not at fault for. The value loss is 0.41 with replay and
    0.09 without; with the replay rows' share of the valid rows (23 %), their mean value is about 8.6 against
    self-play's 2.4 (self-play episodes fresh from a reset; the run's own were higher) and their value loss about
    1.5. The likely reason: a replay episode is a window of at most 66 steps of 0.3 s (60 on average) in a problem
    of γ = 0.999, a horizon of 1,000 steps, and it ends in a truncation that bootstraps with γ·V, so about 94 % of a
    replay row's value is the critic's own estimate at the log's end: the value of driving on at the logged scenes'
    rate of reward. Replay pays 2.7 times as many goals per step as self-play (0.0107 against 0.0039; the goals'
    geometry above) and 2.6 times the reward (0.0081 against 0.0031), and the values follow (8.6 against 2.4). An
    episode that ends in a terminal (a collision, off the road, the goal at the route's end) falls from such a value
    to about 0. One threshold for both kinds of rows then keeps replay rows over self-play rows (17 % against 5 % in
    the last quarter). Which replay rows exactly (the route's end, collisions, the first steps of an episode) the
    probe does not show.
  - Stage 0, the scenario store and its packer `spc_replay_pack`: `src/replay/README.md` (format, commands, what
    was measured). A tape holds, per frame, the state the reference's replay shows for the replayed agents; the
    tests compare it with the reference bit for bit at every frame.
  - Stage 1, the tape environments (`sim/replay_tape.h`; `sim/README.md`, "Tape environments"): an episode is, bit
    for bit, the first episode of a reference environment created on the same scenario with the same seed
    (observation rows, rewards, terminals, truncations, masks, agent states, the episode's log; `test_replay_tape`
    on 15 scenarios, on the dev PC's six real nuPlan scenarios and on the cluster's 200). One difference, in rows
    that nothing trains on (mask 0, terminal 1): an ego that was removed at the end of its route sees no partners
    where the reference lists the agents parked with it at the invalid position. `tests/replay/mutate_replay_tape.py`
    changes one place of that code at a time and requires the test to fail (163 mutations: 144 caught, 19
    equivalent, each with its reason).
  - Stage 2, the trainer (`src/ppo/README.md`, "Log replay"; `src/env/README.md`, "Tape workers";
    `src/config/README.md`): tape workers in the env pool beside the self-play workers, the five settings (in
    brackets their defaults then; today's: section 4.3) `extensions.log_replay` (false), `log_replay_store_dir`, `log_replay_ratio` (0.25: 4 replay workers beside the
    16 self-play workers of an env batch), `log_replay_dataset_weights` (`nuplan=0.9,nurec=0.1`) and
    `log_replay_at_fault_collisions_only` (false; the user's ablation), the `log_replay/*` metrics, and the
    advantage filter's counts per source. `environment/*` is self-play's alone, and until 2026-12-09 the budget, the
    schedules, a line's `step` and `SPS` were too (since then they count the replay rows, section 4.3); the replay rows
    are trained on beside them.
  - Stage 3, speed (`sim/README.md`: "The lean step", "The store's pages", "What a replay row costs"):
    - The lean step: a replay step reads its replayed agents from the tape's frame block instead of copying each
      into an `Agent` struct, and what is the same for a whole scenario is done once, at its switch. The bits stay
      the reference's: every case of `test_replay_tape` runs lean and is compared with the reference, and one
      steps a lean worker beside a copying one. `log_replay/lean_step_fraction` is 1 in a training.
    - Every rank maps all pages of the store when it opens it (`sim_replay_store_populate`). Left to the steps,
      the first touches of the tapes (on CephFS a page fault per 4 KB page, and the ranks' faults wait for each
      other) slowed the first six epochs of a run (job 13166: 1.42 M SPS in the first epoch, 6.95 M in the
      eighth; with the populate 6.84 M in the first). From CephFS one rank maps the store in 7 s, two at once take
      38 to 44 s each, eight at once 190 s each; from a copy in tmpfs eight take 2 s (jobs 13172, 13174). So
      `tools/cluster_train.sbatch` copies the store into the job's `/dev/shm` when the option is on
      (`tools/stage_log_replay_store.sh`; Slurm gives every job a private one and removes it with the job) and
      hands the trainer the copy, in 20 s on a node that holds the store in its page cache (job 13175).
      `LOG_REPLAY_STAGE=no` reads the store where it is. CephFS gave 0.53 GB/s to one stream and 0.74 GB/s to
      eight that bypass the page cache, so a node without the store in its page cache takes one to two minutes
      (not measured).
    - A replay row on one thread: 4.3 ms per 1,024 rows on the whole split against 2.17 ms for self-play, 2.0
      self-play rows (before the lean step 2.3, on 200 scenarios). What is left is memory: the egos of 169,726
      scenarios stand at as many places, so the map data around each comes from memory, where a self-play row
      shares it with its scene. With the tapes in the memory of the step's own NUMA node a step took 3.96 ms, on
      the other node 4.47 ms (job 13174). The staged copy lies on both nodes in turn, so every rank reads half of
      its tapes from its own node; a copy per node would save another 6 % of a replay row for 67 GB more memory
      (not done).
  - The `gpu` tests cannot run on the dev PC, whose GPU trains `k_0122_3000` until about 2026-12-05 20:45, and the
    cluster's clone is at 8376477. They ran on `rtx-01` from a copy of the uncommitted tree (section 9.1's recipe:
    the clone's `git archive HEAD` in the project folder's `experiments/scratch/trees/log_replay`, then the 133
    files that differ from that commit sent one by one and compared by checksum, `TREE_FILES.sha256`). Jobs 13142
    (2026-12-04, after stage 2), 13167 (2026-12-05 00:57, after the lean step) and 13177 (01:49, after the populate
    and the staging; the tree's `experiments/scratch/log_replay_tests.sbatch`) built it without a warning and passed
    the tests of the change in full and then the whole suite (104 tests; `eval_python_tests` is skipped there).
    Among them is `test_trainer_log_replay` (the trainer with the option on a test store: what counts as a step,
    the metrics, reproducibility, every collection mode, resume, off means identical, start-up lines and refusals,
    two ranks). The dev PC's CPU suite passes too (80 tests, 2026-12-05 01:50), and the replay tests pass with the
    200 real scenarios (job 13172). The jobs from that tree ran in `dev` with limits of 15 to 40 minutes, as
    `tools/cluster_build_test.sbatch` does: in `low` they were planned hours ahead behind another user's jobs. Logs
    in the tree's `experiments/logs/`. **Delete that tree once the code is committed and pulled and
    `k_0123_1000`'s AlpaSim evaluation (13365, which runs from its `eval/`) has ended**; the same for the tree of
    the fix, `experiments/scratch/trees/log_replay_end_goal`, once `k_0124_3000` and its evaluations have ended.
  - Two ranks from `k_0117_3000`'s final state, 8 epochs, the option off and on in turns (job 13172, 2026-12-05
    01:31, `rtx-01` with another user's jobs on it, 2 GPUs, 60 CPUs per rank; the tree's
    `experiments/scratch/log_replay_populate.sbatch`; weights `nuplan=1`, the store read from CephFS, most of its
    pages in the other NUMA node's memory); means of epochs 3 to 8, of two runs where there are two values:

    | | SPS, M | Epoch, s | Rollout, s | Update, s | Rows kept | MFU, % |
    |---|---|---|---|---|---|---|
    | off | 11.33, 11.29 | 2.96, 2.97 | 1.22, 1.23 | 1.74, 1.74 | 0.308 | 31.1, 31.0 |
    | on, the whole nuPlan split | 7.09, 7.10 | 4.73, 4.73 | 1.91, 1.90 | 2.83, 2.82 | 0.382 | 28.4, 28.4 |
    | on, 200 scenarios (the sample of job 13144) | 7.22 | 4.65 | 1.73 | 2.91 | 0.395 | 29.4 |
    | on, the 200, before stage 3 (job 13144) | 6.89, 6.88 | 4.87, 4.87 | 1.96, 1.98 | 2.91, 2.90 | 0.395 | 28.0, 28.0 |

    On the whole split the replay workers collect 1.78 M rows per second (`log_replay/SPS`), 84 replayed agents in
    a step's scene. The self-play policy has not seen such scenes: of their episodes 15.4 % end in a collision,
    10.2 % off the road and 8.7 % with a red light run (`log_replay/collision_rate`, `offroad_rate`,
    `red_light_violation_rate`; self-play's collision and off-road rates are 5.5 % and 0.9 %), and the update
    keeps 74 % of their rows. `log_replay/score` (0.007) says nothing: a route's end is out of reach in 19.8 s. The
    two runs with the option have the same `log_replay/*` values to the last digit, and `environment/*` is the
    same with and without it (score 0.574 and 0.576). Estimates for a full run from these: about 3 h 30 min while
    the kept share stays, about 3 h once the replay rows are kept like the self-play rows (the update then a
    quarter longer than without the option). Two ranks on a node that was not idle: a first look, not the
    measurement of a full run.
  - Chosen while implementing, not yet seen by the user: a ratio as the setting (not a worker count); the names of
    the metrics (also `log_replay/lean_step_fraction`); that a line's `step` and `SPS` count self-play alone, so
    that a run with the option has the x axis and the schedules of the run without it (the user saw it on 2026-12-09
    and had both and the budget count every row, section 11); that the job script copies
    the store into the job's memory.
  - Answered (user, 2026-12-05: "yes do all three", to retiring the ego at its route's last goal; the fix above):
    with random reward coefficients a goal counts as reached within a drawn radius of 2 to 12 m, but the ego is
    retired only within `env.goal_radius` (2 m) of its route's end, and the goals of a route that is nearly used up
    are aligned to its end. An ego that stands or creeps between those two radii of the route's end reaches the same
    end goal again at every step, `reward_goal` each time. On the dev PC's sample (six nuPlan scenarios, four NuRec
    scenes) the routes are 288 to 957 m long and 277 to 947 m of them lie ahead of the ego at the start, so the end
    is out of reach in most 19.8 s episodes, but not on a fast road with a short route. Whether to retire the ego at
    its last goal instead is the user's call; how many scenarios of the full store have their route's end within
    reach can be counted from the store.
  - A 2-rank run through `tools/cluster_train.sbatch` with the store staged (job 13176, 10 epochs from
    `k_0117_3000`'s final state): the copy took 43 s beside another job that copied the same store, each rank mapped
    it in 1.4 to 1.6 s, 6.92 M SPS in the first epoch and 7.12 M on average from the third, `profile/host_memory_gib`
    74 for the two ranks with the store counted once.
  - **`k_0125_1000`** (job 13550, submitted 2026-12-06 12:20; user: "ok implement the change with the goals and test
    it on either 7 or 8 gpu node"): `k_0124_1000`'s command with `extensions.log_replay_min_goal_spacing=35
    extensions.log_replay_max_goal_spacing=350`, tag `nuplan_only_300b_7gpu_retire_spacing35_350`, run directory
    `experiments/k_0125_1000`. The spacing, chosen to pay self-play's goals per km driven: with the logged ego on
    the dev PC's 200-scenario sample (`replay_audit tape ... expert retire spacing=<min>,<max>`, 3,000 episodes
    each) 20 to 200 m give 5.63 goals per km, 30 to 300 3.25, 35 to 350 2.59, 40 to 400 2.05, 50 to 500 1.51, 60 to
    600 1.08; the policy drives further in a window than the logged drivers (101 against 76 m) and got 6.35 with 20
    to 200 m, 1.13 times their 5.63, so 35 to 350 should give it about 2.9, self-play's 2.85 (`k_0124_1000`) to 3.2
    (`k_0117_3000`). The first goal then lies 156 m ahead in the mean (98 before; self-play's first goal 285 m,
    straight line), two in a row 117 m apart (92). From the scratch tree
    `experiments/scratch/trees/log_replay_goal_spacing` (`log_replay_end_goal` without its build plus the 43 files
    that differed from the dev PC's working tree, all 835 checked by checksum, `TREE_NOTE.txt`), after its build and
    tests (job 13545, 2026-12-06 11:23 to 11:42 on `rtx-01`: no build warning, every test of the change passes, the
    whole suite 104 of 105; the one failure, twice, is `test_tape_worker`'s check that reading every page of a
    freshly opened store takes no page fault, 1 fault, which passed in job 13459 on `rtx-06` and on the dev PC and
    which nothing of this change touches; job 13549 ran the previous tree's binary of that test on `rtx-01`: the
    same 1 fault, so the node, not the code). The first submission, job 13546 behind job 13545 (`afterok`), was
    cancelled with its evaluations 13547 and 13548 and submitted again without the dependency. Its first evaluations
    run in the training job after the training (`EVALUATE=1`, section 11): nuPlan reactive and non-reactive and
    self-play, the latter on 7 shards (`GPUS_PER_NODE=7`: the same 20,000 scenarios over 7 ranks, so the rate
    compares with the 8-shard evaluations and single scenarios do not); `--mem=480G` for them. longest6 v2 and
    AlpaSim need 8 GPUs: jobs 13551 and 13552 in `dev` (`afterok`). Against `k_0124_1000` it changes only the replay
    goals' spacing. It started at 11:47 on `rtx-01` (the store copied in 24 s). Its first 93 epochs pay 2.8 to 3.0
    replay goals per km driven (the policy's distance per replay episode growing from 13 to 76 m), as the
    calibration expected (`k_0124_1000`: 6.35 at its end). The training ended at 15:28 (2,555 epochs, 3 h 41 min with
    the build), the three evaluations in the job took 20 min (`training_finished.txt` was there; the in-job
    evaluations' first use). *Evaluations* (section 1.2): nuPlan reactive 0.9327 and non-reactive 0.9198, the best
    reactive score of this repository, inside the reference's ten (0.9166 to 0.9298 reactive, 0.8526 to 0.8864
    non-reactive: above them); longest6 v2 70.77 (job 13551; `k_0124_1000` 64.32, `k_0117_3000` 61.57); self-play
    47 infractions over 4.40 M km, 93,514 km per infraction (`k_0124_1000` 14,162; the four self-play runs with
    Muon 0.98, `k_0109_3000` to `k_0117_3000`, 148,706 to 257,296; 47 carries about 15 %), lane-centre rate 0.8208;
    AlpaSim failed in every scene (job 13552, below). *Training*, last epoch (`k_0124_1000` in brackets): replay
    goals per km 2.83 (6.35), `losses/ema_max` 15.5 (34.1; `k_0117_3000` 15.8), rows kept 30 % of all and 29 % of
    the replay rows (7.8 % and 17 %; `k_0117_3000` 29 %), self-play score 0.765 (0.615; 0.776), return 5.46 (3.64;
    5.66), self-play km per infraction 22.6 (12.9; 23.7). So the sparser goals did what they were for: the advantage
    filter keeps rows as in `k_0117_3000`, and self-play's training numbers are near its; in the self-play
    evaluation it makes half `k_0117_3000`'s km per infraction.
  - **Red lights in the logged scenes** (2026-12-06; user: "my guess is that the way we define red light infractions
    in carla maps (extending the lines) leads tonproblems in real maps which are more complex. the challenge is to
    have a red light infraction test that cant be cheated and has (almost) no false positive."). The check
    (`drive.h` `check_red_light_footprint`): every light that is red at the step, within 30 m, with a heading within
    90 degrees of the ego's, whose stop line the segment from 1 m behind the ego's rear to 0.3 m before its front
    crosses anywhere within the line's length plus 15 m beyond each end (`RED_LIGHT_LATERAL_EXTENSION_M`). A
    violation ends the ego's episode (`traffic_light_behavior` stop). `replay_audit redlights` (the logged ego on
    the dev PC's 200-scenario sample, 3,000 episodes, 12.8 % with a violation; the hooks `sim_test_traffic_controls`
    and `sim_test_agent_lights`): 27 distinct violations in 24 of the 200 scenes. 13 (48 %) cross only the 15 m
    beyond a line's end, another lane's light; 4 (15 %) cross the line where a green light's own line lies too or a
    green light governs the ego's logged route, another movement's light at a shared line; 6 (22 %) are on the line
    of a light that neither governs the route nor is green, also another movement's (the ego's own has none); 3 (11
    %) are the red light of the ego's route with the ego standing at or creeping over the line (below 2 m/s; 5 of
    the 27 come in an episode's first two steps, the scene starting with the ego on the line); 1 (4 %) drives
    through the red light of its route at 5.3 m/s, the only candidate for a real run. In none was the light yellow a
    step before. The maps: nuPlan's lights control 1.96 lanes each, 23.7 % share their stop line with another light,
    the lines are one lane wide (median 4.2 m); the CARLA training maps' lights control 4.94 lanes each, none shares
    a line, and a line spans the approach (median 7.0 m). The 15 m and the missing test of the lane were made for
    CARLA's one light per approach. Every light of both kinds of maps has its controlled lanes
    (`TrafficControlElement.controlled_lanes`; only the IDM controller reads them). The rule by lane (user, 2026-12-06:
    "yes try your red light idea"): `extensions.red_light_rule=lanes` (`lines`, the reference's, by default until
    2026-12-07), for the self-play and the replay workers; `sim/README.md`, "Red lights by lane". A light counts only
    for the agent that enters one of its movement lanes, its centre past the line, while the light is red: a controlled
    lane that reaches more than 3 m past the line is one, the successors of one that ends before are. While the agent
    fits a movement lane of a light that is not red (within 1.5 m and 20 degrees: the movements
    overlap right past a line), that light clears it; an agent on no lane is held to the reference's check; the
    first check after a reset is not judged (the reference ends an episode at its reset when that check finds a
    violation, so an ego that starts in a junction would lose its episode). Measured where the controlled lanes lie:
    on CARLA's training maps 1,407 of 2,239 start within 3 m of their line, 735 end there, 97 neither; in the nuPlan
    scenes 739, 1,266 and 652 (lines built from nuPlan's stop polygons lie a few metres before the lanes' ends),
    which is why a lane is classed by where it ends along the light's heading. The logged drivers on the
    200-scenario sample (`replay_audit tape ... expert retire rule=lanes` and `redlights ... rule=lanes`): 3.2 % of
    the episodes end with a red light at first (9 violations in 8 scenes, 6 of them the lane association naming an
    overlapping movement's lane), then with the fit 7 in 6, then, without the lanes after a movement lane (which
    also catch unlit merges, a right turn from the cross street into the lane after a red straight movement), 1
    violation in 1 scene, 0.67 % of the episodes: the Boston scene at 4.9 m/s through the red light that the
    reference's check also gives on the ego's route, a run or a wrong light state. By line: 27 in 24 scenes, 10.3 %.
    Episodes run 62.8 steps instead of 57.5 (a false violation ends one); off-road (3.1 %) and stop signs (1.9 %) as
    before. Not caught by lane: an agent that leaves one movement for another inside a junction without ever fitting
    or being associated with the other's lane. Tests: `test_tape_worker` (an intersection,
    `replay_store_test_util.hpp` `intersection_scenario`, with both rules: straight on green beside the red arrow of
    its line, the left turn on that arrow, the neighbouring lane's red light, stopping with the front 1 m over the
    line, starting in the junction on red, straight on red and on green; with the latch's fresh mark removed the
    case that starts in the junction loses its episodes), `test_drive_worker`, the config, goldens and start-up
    lines. Not yet in a training: a run with it is the user's to decide.
  - **`k_0126_3000`** (job 13593, submitted 2026-12-06 13:10; user: "yes queue the red light as well. if there is a
    free node use 7 gpu, else 8"): `k_0125_1000`'s settings (the fix of the route's end, replay goals 35 to 350 m
    apart) with `extensions.red_light_rule=lanes`, seed 3000 as the 8-GPU runs before, tag
    `nuplan_only_300b_retire_spacing35_350_redlanes`, run directory `experiments/k_0126_3000`. No node was free:
    every 8-GPU node ran other users' jobs of one to four days, and the project's 7 GPUs on `rtx-01` and `rtx-06`
    were `k_0125_1000`'s; so 8 GPUs in `dev` (Slurm's earliest estimate for an 8-GPU node 2026-12-07 19:27, behind
    five 8-GPU jobs of this project). All five evaluations run in its training job after the training (`EVALUATE=1`,
    `--mem=0`, `--time=8:00:00`). From the scratch tree `experiments/scratch/trees/log_replay_red_lights`
    (`log_replay_goal_spacing` without its build plus the 36 files that differed from the dev PC's working tree at
    13:00, all 835 checked by checksum, `TREE_NOTE.txt`). Its CPU tests passed in job 13594 on `rtx-06` (2026-12-06
    12:47 to 12:55: no build warning, the changed CPU tests in full and the batch script's test pass, every one of
    the 81 tests labelled cpu; job 13592 had stopped at the toolchain check, whose CUDA probe needs a GPU) (no GPU:
    the project's 7 were taken; the GPU tests of the change passed on the dev PC, whose whole suite passes, 105
    tests); the run has no dependency on them, as it waits for its node far longer. Against `k_0125_1000` it changes
    the red-light rule, the GPU count (8 against 7) and the seed. It got `rtx-00` at 18:13, trained until 21:40 (2,236
    epochs, 3 h 27 min with the build; `k_0124_3000` 2 h 58 min on the same node, its rollout 2.43 s an epoch against
    2.57 s here and its update 1.72 s against 2.39 s: this run's update keeps 31 % of the rows, that one's 23 %), then ran nuPlan,
    self-play and longest6 v2 in the job (30 min); its AlpaSim step failed in every scene, so the job ended with exit
    code 1 at 22:13 (below). *Evaluations* (section 1.2): nuPlan reactive 0.9324 and non-reactive 0.9342 (the best
    non-reactive score of this repository), longest6 v2 63.58, self-play 63 infractions over 4.26 M km, 67,687 km
    per infraction, lane-centre rate 0.8540 (`k_0125_1000`: 0.9327, 0.9198, 70.77, 93,514, 0.8208). The self-play
    difference is 1.7 standard errors of the two counts (47 and 63), longest6's 7 DS is beyond the 5 that one
    evaluation resolves, and seed and GPU count differ too. *Training*, last epoch (`k_0125_1000` in brackets): red
    light runs in the logged scenes 0.0019 of the episodes (0.027, by line), replay episodes 65.0 steps (60.2) and
    134 m (103), 2.89 replay goals per km (2.83), `losses/ema_max` 14.3 (15.5). *Its self-play return is lower*
    (medians of the last 20 epochs 5.03 against 5.38, `k_0117_3000` 5.67), from the second tenth of the run on by
    0.2 to 0.45. All of it is goals: 5.92 against 6.38 an episode (-0.46), while the lane, alignment and overspeed
    penalties are 0.11 smaller; the agents drive 3 % slower (5.52 against 5.69 m/s) and reach 4.5 % fewer goals per
    km, with a higher lane-centre rate (0.568 against 0.553). The rule by lane holds in self-play too, and on the
    CARLA maps it counts far more: in the first epoch, with `k_0124_3000`'s seed, GPU count and so its initial
    policy, 0.0143 red light runs per agent and episode against that run's 0.0052 by line (collisions, off-road and
    goals the same), and 0.0154 against `k_0125_1000`'s 0.0046 at the end. A counted run stops the agent for the rest
    of its 1,200-step episode (`traffic_light_behavior: stop`: masked, no more goals, and it stays where it stopped,
    right past a stop line, an obstacle that others collide with or queue behind). So the likely cause is the rule,
    through those stopped cars and a more careful policy; seed and GPU count differ from `k_0125_1000` too.
    *Why the rule by lane counts more on the CARLA maps* (2026-12-06; user: "why does your method flag more than the
    old carla one?"; `tests/env/replay_audit.cpp` mode `selfplay_redlights`: two DriveWorkers of a run's self-play
    config, one per rule, the same seed and actions, the step's own check off and each rule's check run after it,
    `sim_test_check_red_light`, so the drives are the same at every step; 6,000 steps, 6,144 agent-episodes each, on the
    dev PC with the runs' models on the CPU): with `k_0125_1000`'s policy the line counts 0.6 % of the agent-episodes
    and the lane 31 %; with `k_0126_3000`'s the lane 1.1 % and the line 37 %; with random actions 0.45 and 1.2 % (the
    first epochs: 0.52 and 1.43 %). The two rules count almost disjoint events. What only the lane counts
    (`k_0125_1000`'s drives, 1,882): 85 % never crossed that light's line, 91 % do not fit the lane, 45 % cross it at
    90 degrees or more (the reference's heading test excludes those), 93 % in the step the lane association jumped,
    77 % after leaving the movement of a light entered while not red. In CARLA's junctions the movements of the
    approaches cross; find_lane_and_offroad scores lanes by distance and heading (0.7 d / 4 m + 0.3 |dh| / pi, 0.05
    hysteresis), so an agent more than about 1.1 m off its own lane where a crossing lane passes is associated with
    that lane, whose light is red while its own is green; its own light protects it only while it fits its own
    lane (1.5 m, 20 degrees). False runs, then, inside the junction. `k_0126_3000`'s policy learned to avoid them by
    keeping to its lanes and driving slower (its lower return), and, since the lane rule judges only the centre past
    the line, to stand with its front over the line: what only the line counts on its drives (2,295) is 92 % centre
    before the line at 1 to 3 m/s. CARLA's own check in longest6 v2 counts 0.144 red light infractions per km for
    `k_0126_3000` against 0.0064 for `k_0125_1000` (`k_0117_3000` 0.0066, `k_0124_3000` 0.099). So the rule by lane is
    too strict inside junctions and too lenient at the line; hence its second version (below). The self-play
    evaluation reports no red light run for any run because its benchmark, as the reference's
    (`opengigaflow/config/evaluation/benchmark.yaml`), turns the red-light and stop-sign checks off
    (`disable_red_light_infractions`, `disable_stop_sign_infractions` in `src/eval/benchmark.yaml`): its infractions
    are collisions and leaving the road (`spc_eval ... eval.disable_red_light_infractions=false` counts red lights).
  - **The rule by lane, second version** (2026-12-07; user: "ok apply a fix and then queue another run to test it";
    `sim/README.md`, "Red lights by lane"; `sim/fast_step.h`). The reference's footprint test, latch included, finds
    the red light; it counts at once for an agent off the lanes or on the light's approach lane (on CARLA's maps the
    reference's verdicts, a front over the line included), on one of its movement lanes, or on a lane all of whose
    successors are; where the lane at the line leads to several movements (nuPlan's approach lanes), the movement the
    agent then follows decides, by fit and not by the lane association: the light's (or another red light's from the
    same lanes) counts, a sibling movement on green or without a light does not; a light whose lane the agent only
    crosses in a junction counts nothing, nor does the neighbouring lane's light through the 15 m beyond its line.
    Measured (`replay_audit`, as above): on the CARLA maps the second version counts a subset of what the line counts,
    nothing else: random actions 0.42 % of the agent-episodes (the line 0.45 %), `k_0125_1000`'s policy 0.57 % (0.63
    %), `k_0126_3000`'s 36.8 % (37.5 %: its front over the line); the logged drivers of the 200-scenario nuPlan sample
    2 violations in 2 scenes (the line 27 in 24): Boston's run at 4.9 m/s and one in Las Vegas at 4.4 m/s straight
    through the middle of a red line on that light's own lane, no green or unlit movement there, a run or a wrong light
    state. Tests: `test_tape_worker` (three cases more: a light that controls the approach lane, the front over its line
    counted; straight on red under it; a left turn on green cutting across the neighbouring lane's connector, on which
    the lane association names that lane while its light is red, the case of the first version, now uncounted).
  - **`k_0127_1000`** (job 13712, submitted 2026-12-07 00:50; user: "ok apply a fix and then queue another run to
    test it"): `k_0125_1000`'s command (7 ranks, seed 1000, 68 CPUs a rank, a 7-GPU node: `rtx-06` and `rtx-01` were
    free) with the second version of `extensions.red_light_rule=lanes`, tag
    `nuplan_only_300b_7gpu_retire_spacing35_350_redlanes2`, run directory `experiments/k_0127_1000`: against
    `k_0125_1000` the rule is the only difference. nuPlan and self-play in its training job (`EVALUATE=1`, 7 shards),
    longest6 v2 and AlpaSim in `dev` after it (jobs 13713 and 13714, `afterok`). From the scratch tree
    `experiments/scratch/trees/red_lights_v2` (`alpasim_headless` without its build plus the 12 files that differed
    from the dev PC's working tree at 00:40, all 835 checked by checksum, `TREE_NOTE.txt`), whose CPU tests passed on
    `rtx-06` (job 13711, 00:21 to 00:26: no build warning, the changed and related CPU tests in full, the batch
    script's test, all 81 tests labelled cpu); the dev PC's whole suite passes (105 tests). It started at 00:26 on
    `rtx-01` (the store copied in 20 s), trained until 04:10 (2,555 epochs, 3 h 44 min with the build; `k_0125_1000`
    3 h 41 min) and ran nuPlan and self-play in the job (21 min); longest6 v2 and AlpaSim ran from 04:31 to 04:44 and
    05:08 (`rtx-00`, `rtx-07`); every evaluation reported to wandb. *Evaluations* (section 1.2; `k_0125_1000` in
    brackets): nuPlan reactive 0.9359 (0.9327; the best of this repository) and non-reactive 0.9265 (0.9198),
    longest6 v2 72.03 (70.77; inside the 5 DS one evaluation resolves), self-play 57 infractions over 4.35 M km,
    76,243 km per infraction (47, 93,514: 1.0 standard errors of the two counts), lane-centre rate 0.8448 (0.8208),
    AlpaSim 0.8853 (0.8770; 8.72 km between at-fault incidents against 5.45). longest6's red lights, counted from
    `results.csv` (36 routes with 3 traffic seeds, 145 to 157 km driven): 5 in 5 routes (1; `k_0117_3000` 1 and
    `k_0124_3000` 15 in 8 routes, both trained by line; `k_0126_3000` 21 in 11), 0.034 per km; its collisions with
    vehicles 8 (34; `k_0117_3000` 60, `k_0124_3000` 31, `k_0126_3000` 22). *Training*, medians of the last 20 epochs
    (`k_0125_1000` in brackets, `k_0126_3000` after the semicolon): self-play return 5.46 (5.38; 5.03), goals 6.45
    (6.38; 5.92), 5.72 m/s (5.69; 5.52), red light runs per agent and episode 0.0039 (0.0045; 0.0156), collisions
    0.077 (0.078; 0.076), km per infraction 22.9 (22.5; 19.6); in the logged scenes red light runs 0.0019 of the
    episodes (0.027; 0.0020), episodes 65.0 steps (60.2; 65.0) and 139 m (103; 134), 0.40 replay goals (0.29; 0.39),
    collisions 0.0091 (0.0105; 0.0086). Its self-play return was below `k_0125_1000`'s in the second to fourth tenth
    of the run (by 0.21 to 0.04) and above it from the fifth on (by 0.05 to 0.15). So the second version does what it
    was for: on the CARLA maps it counts as the line does and self-play's return and goals are `k_0125_1000`'s
    again; in the logged scenes it counts as rarely as the first version, 14 times less than the line; no evaluation
    differs from `k_0125_1000`'s by more than one evaluation resolves, longest6's red lights within the 1 to 15 of
    the runs trained by line. Its settings are the defaults since 2026-12-07 (section 4.3).
  - **Replay pages of `k_0127_1000`'s training scenes** (2026-12-07; user: "I want to visually see what is happening
    during trianing"): the dev PC's `experiments/k_0127_1000/training_replays/index.html`, made by the program in
    `experiments/scratch/training_replays/` (its `README.md`; outside the repository, on commit 0a2a1de), which plays the
    training's workers with the final model on the CPU. What they show, measured over 5,000 replay episodes on the
    200-scenario sample (episodes of 64.5 steps and 129 m, collisions 0.88 %, off-road 1.6 %; the training's end 65.0,
    139, 0.91 and 0.27 %):
    *The policy drives past red lights uncounted.* In 764 episodes (31 scenes) the logged human stands for 2 s or more
    within 15 m of a red light that controls a lane of its route. In 319 of them (42 %, 15 scenes, in most of these
    nearly every episode) the ego passes that light while it is red and drives on along the human's route: through a
    turn lane, the oncoming lane or over the line itself. The latch when its centre crosses the line: 77 started with
    the footprint on a red line (the first check judges nothing and latches it); in 67 another lane's red light holds
    the latch, so the ego's own is never judged (the lines of an approach are collinear, the first in the list is
    latched); in 83 its own light was judged not to be its movement (beside the line's end); 92 were undecided there and
    not counted later. With the humans further back in the queue (up to 60 m before the line): 384 of 1,501 episodes
    (26 %, 18 of 60 scenes), 7.7 % of all 5,000, of which the rule counted 2. Two of them step by step (`trace=2`; the
    user's questions of 2026-12-07): *`1_random_02`* drives straight over its own red line from a standstill, in all 36
    episodes of the scene. Its lane leads only to that light's connector, which would count at once, but the approach's
    five lines are collinear and 15 m longer at each end, so the neighbouring lane's light, earlier in the list, is
    latched and judged as not its own, and no other light is judged until the footprint has left the line.
    *`1_random_01`* leaves the through lanes for the left-turn lane beside them, whose light has no recorded state,
    passes the end of the red lines with its centre about 1 m beyond it and returns to the through lanes inside the
    junction (24 of 31 episodes): the verdict falls at the line and is final. Not measured: the whole split. What is
    fixed since: the next item.
    *Collisions without contact:* 7 of 44, 6 of them in the step in which the logged heading of the other, standing car
    flips by about 180 degrees: `check_moving_obb_collision` sweeps the corners in that car's frame, where the flip
    moves the ego through its box; not fixed. *Off-road:* 65 of 79 within the first 0.9 s, from where the log starts;
    fixed ("Starts off the road", below).
  - **Starts off the road** (2026-12-07; user, about `5_offroad_03_pittsburgh`: "There are a couple of examples where
    the car spawns offroad. [...] Think this shouldn't happen in training can you look into it?"). That ego is a car
    parked at the kerb, its box 3.7 cm over the map's road edge. An episode starts where the recorded car stood, and the
    reference's spawn test for logged vehicles leaves out the ego of log replay. Every scenario's start and two episodes
    from each with `k_0127_1000`'s policy (job 13850, the whole nuPlan split; the dev PC for NuRec, 8 episodes each):

    | Start | nuPlan (169,726) | off the road later, of its episodes | NuRec (1,739) |
    |---|---|---|---|
    | over a road edge (half of nuPlan's by up to 10 cm): dead at the reset, mask 0, nothing trained | 1,185 (0.70 %) | | 7 |
    | the route used up: dead at the reset too | 35 (0.02 %) | | 2 |
    | alive, but the box 10 % larger crosses an edge | 1,307 (0.77 %) | 20.7 %, two thirds of them within 0.9 s | 4 |
    | the others | 167,199 (98.51 %) | 0.13 % | 1,726 |

    By city 4.1 % of Pittsburgh's starts are in the first three rows, 3.1 % of Singapore's, 0.8 % of Las Vegas's and 0.7
    % of Boston's. No ego starts inside another agent, and none wholly beyond an edge without being flagged. The third
    row is the one that did harm: the pose noise (2.5 cm a step) puts such an ego over the edge before it can steer, and
    it is penalised; these 0.8 % of the episodes were 56 % of the off-road ends that a training counts.
    The fix: `extensions.log_replay_valid_starts_only`, on by default (`sim/README.md`, "`valid_starts_only`"): a reset
    draws another scenario for the first three rows. 20,000 drawn episodes of the 200-scenario sample, off and on: dead
    at the start 0.47 % and none, off the road later 0.97 and 0.10 %. Expected of a full run: `log_replay/offroad_rate`
    about halved (0.27 % at `k_0127_1000`'s end), the evaluations as before, so no run of its own was started;
    `k_0128_1000` trains without it. Programs and tables: `experiments/scratch/offroad_starts/`.
  - **The rule by lane, third version** (2026-12-07; `sim/fast_step.h` and `sim/README.md`, "Red lights by lane";
    commits c897591 and 58a6d6a, and one fix after them, below). The user's goal for it: "the challenge is to have a red
    light infraction test that cant be cheated and has (almost) no false positive" (2026-12-06). What the second version
    let through, and what is done about it: (1) `1_random_02`, only the first red light in the scenario's list was
    judged: now every red light whose line is under the footprint. (2) `1_random_24_pittsburgh`, the car cuts the corner
    and fits no connector: a light counts when the car's centre passes its line and no way on is open. (3)
    `1_random_01`, beside the line's end and back inside the junction, in self-play too: 15 m beside the line is passing
    it as well, and then the way the car takes decides. (4) A start with the front on the line, which was never judged:
    it is undecided now. (5) Short or fast agents that jump over a line in one step, which the reference misses too: the
    footprint reaches back to the last one. *Measured* (`experiments/scratch/red_light_lines/`, its `README.md`; the
    drives are `k_0127_1000`'s policy):

    | | second version | third |
    |---|---|---|
    | replay episodes that end with a counted red light (5,000 on the 200-scenario sample) | 0.04 % | 9.6 % |
    | episodes in which a red light holds the human and the ego passes it uncounted | 384 of 1,501 | 23 of 1,502 |
    | CARLA maps, 6,144 agent-episodes (by line 188) | 43 | 167 |
    | logged drivers counted, 200-scenario sample (by line 12 % of the scenes) | 2 scenes | none |
    | logged drivers counted, the whole nuPlan split (by line 16.9 %) | not measured | 1,548 of 169,726 (0.91 %) |

    The 23 are one scene (52, Boston): the recorded light jumps from green to red as the car arrives, which the 2 s in
    place of the yellow allow. Of the 21 fewer on the CARLA maps than by line 18 pass after the light has turned green.
    *The logged drivers it counts* (`human_flags/` there; jobs 13881, 13885, 13893): 954 get less than 3.6 m past the
    line while it is red and 173 stop further on, because the map's line lies before the painted one. Those are no fault
    of a policy: it sees the map's line, and 94 % of the 954 can stay behind it with less than 4 m/s2. Counting only
    once the whole car is past the line would excuse them, and would let the policy wait there; not done. About 420
    drive through a light that is recorded as red: 128 turn right, others pass in its last seconds. Fewer than 20 look
    like the rule's mistake.
    *The fix* (2026-12-07, after commit 58a6d6a): 150 more were counted on green, 140 of them at two places in Las
    Vegas, where a long way through and a red turn lead into the same lane: at their common end the rule did not look at
    the lane after the long one (`sim_way_distance_m`). With the fix these 150 are gone and no other verdict on the
    split changed.
    *NuRec has no red lights:* the 24,996 traffic lights of its 1,744 train scenes are "unknown" in every frame, so
    neither rule counts anything there, and an ego learns nothing about lights from them.
    *Cost* (instructions per row and step, by line and by lane): self-play 16,499 and 16,573 (+0.4 %), replay 17,832 and
    18,261 with logged egos (+2.4 %), 20,648 and 20,850 with random actions (+1.0 %).
    *Trainings:* `k_0127_1000` and `k_0128_1000` have the second version; `k_0129_1000` is the first with the third, the
    fix included (commit 9ee022f). Open: whether its policy finds another way around. To see it, play its final model
    with `experiments/scratch/training_replays/` and compare the uncounted passes with the 23 above.
    *The ego that stops behind a bus and never drives on* (`1_random_11_singapore`, scene 20 of the sample; user,
    2026-12-07: is the bus's input or its normalisation broken? then "yes look into it further"). The input is right:
    length / 10 m and width / 5 m without a clip, 16.8 m reads 1.68, the relative pose is the world's. The bus stands in
    the ego's lane with a logged heading about 180 degrees off; self-play spawns nothing longer than 7 m. Measured with
    `experiments/scratch/standing_ego/` (its `README.md`: the replay workers' episodes on the CPU, with changes to what
    the policy sees). The scene 320 times each: passed in 0 % as it is, with the heading turned, with the bus shown 7 or
    4.5 m long, and by the self-play run `k_0122_3000`; in 38 % with the heading turned and 4.5 m together.
    *How often an ego is stuck* (within 2 m of one place for 5 s or more while the human gets 15 m or more past it; 5,000
    episodes on the 200-scenario sample, `k_0127_1000`'s environment): `k_0127_1000` 3.0 % of the episodes (0.4 % at a
    red light; 5 scenes in at least half of their episodes), `k_0126_3000` 2.2, `k_0125_1000` 5.2, `k_0122_3000` 4.9
    (30 % of its episodes end with an infraction). Of `k_0127_1000`'s 130 that are not at a red light 62 stand at a stop
    sign (scenes 6, 114 = `1_random_21_boston`, 158), in 6 and 114 one that is not the ego's: without stop signs in the
    observation those two are never stuck (100 and 89 % with them). The others stand mostly behind vehicles. The sign
    rule is not the reason: the logged drivers violate one in 2.0 % of the episodes (4 scenes), each at a sign of their
    own lane.
    *Why training does not remove it:* standing costs nothing. The stuck episodes collect 0.01 of reward, and the
    bootstrap at the log's end pays 2.78, what the critic said at the first step (2.79). Their standing steps have a
    mean advantage of -0.003 and the filter keeps 10 % of them. Without the bootstrap for an ego that is stuck when the
    log ends (1.6 % of the episodes, none at a red light) it would be -1.07 and 94 %. Proposed, not built: that rule as
    an option, then one full run. In nuPlan Val14 `k_0127_1000` scores 0 for too little progress, without an at-fault
    collision or leaving the road, in 15 (reactive) and 14 (non-reactive) of 1,118 scenarios, 0.013 of the score; those
    scenarios were not looked at.
    *Not the reason:* the ego's own stopped time (hidden, the ego creeps on the spot: 2.5 % stuck). What-ifs on recorded
    rows pointed to it and to the heading alone; only episodes played to their end showed otherwise. *Beside it:*
    reaching the route's end counts against the policy, because the critic expects more than the 1 it pays (1.83 just
    before; advantage of the last step -0.83); 0.5 % of the episodes get there.
    *The ego that stops on an empty road* (`1_random_21_boston`, the sample's scenario 114; user, 2026-12-07: why?). The
    policy does it, not the simulator: no phantom braking, no agent ahead when it brakes, no light, and the four stop
    signs it sees are never its own. It is systematic: in this scene `k_0127_1000` stands for 5 s or more in 26 of 30
    episodes, `k_0126_3000` in 20 of 31, `k_0125_1000` in 12 of 30, the self-play run `k_0122_3000` in 0 of 31.
    What triggers it is where the last goal lies, in most episodes on the route's end 395 m ahead: on rows driving up to
    the stop, `k_0127_1000`'s probability to brake is 0.91 with the goal there, 0.33 with it 100 m nearer and 0.42 with
    it 300 m further; `k_0122_3000`'s is 0.36 to 0.38 throughout. In 144 other scenes the last goal's distance changes
    nothing (0.27 to 0.30), and in scenario 34, which comes through the same junction, `k_0127_1000` never brakes for it
    (24 of 24 episodes, 10 m/s and more). So it is a response learned for this training scene (each is replayed about
    6,800 times).
    Why training leaves it: standing costs almost nothing. The log's end pays the critic's estimate either way, and the
    goals up to the route's end are a fixed stock: the critic reads 3.8, 2.8 and 2.0 with three, two and one left, so a
    collected goal's +1 is nearly cancelled. Driving through (`k_0122_3000`'s drives from the same starts with the same
    goals) instead of standing is worth +0.12 by `k_0127_1000`'s critic, +0.15 and +0.24 by `k_0125_1000`'s and
    `k_0126_3000`'s, +1.16 by `k_0122_3000`'s; 98 % of the standing steps are below the filter's threshold (median
    |advantage| 0.04 against 0.156).
    Not known: what first made it stop here. A pedestrian walks in the ego's lane 90 m further on (the self-play drives
    pass it with a median gap of 0.7 m and hit it once in 31), but without it in the rows every model stops all the
    same. Scripts: `experiments/scratch/boston_stop/`. Nothing is changed: the user's call.
    *The goal the ego drives through unpaid* (`4_collision_04_singapore`, the sample's scenario 191; user, 2026-12-07:
    where does this bug come from?). The detection works. The last goal of a set counts only at `env.goal_speed` (3
    m/s) or less (`env.goal_reach_requires_speed`, `drive.h` `final_goal_too_fast`, GigaFlow's rule), and the ego is
    inside its 4.2 m radius at steps 27 to 33 at 4.3 to 6.1 m/s. The same drive again (scenario, seed and actions, the
    recorded poses to the digit) with `goal_speed=100` is paid +1 at step 27.
    *Why it stays too fast:* the terminal at the route's end again (the next two items): this goal pays +1 and ends the
    episode, while the critic reads 1.6 for driving on. Scenario 191, 300 episodes per model in `k_0127_1000`'s replay
    workers, paid of those that came within the radius: the self-play run `k_0122_3000` 161 of 163, `k_0123_1000`
    (without `extensions.log_replay_retire_at_route_end`) 269 of 269, `k_0124_1000` (the same training with it) 1 of
    262, `k_0125_1000` 4 of 264, `k_0126_3000` 4 of 272, `k_0127_1000` 79 of 271; its other 192 pass at no less than
    3.4 to 4.8 m/s (p10 to p90).
    *The goal's place* is made up: the human's log ends 5 m into the loop's lane 57, and the converter's extension goes
    on round the loop to lane 1197, which ends where the loop is entered. The check measures only the straight-line
    distance, so the ego is at the goal one lap early (its lane input reads 64 m to the goal's lane there).
    *The speed condition in the logged scenes* is self-play's (`tape_env_config` keeps it; the reference's nuPlan
    replay benchmarks switch `goal_reach_requires_speed` off). Dropping it needs both places: without
    `goal_reach_requires_speed` alone the goal is used up unpaid, because `compute_rewards_gigaflow` has the same
    condition. While the terminal is there it would only make the ego avoid the place altogether (not tested). Where
    the last goal of a full set lies on the open road `k_0127_1000` brakes to 3 m/s for it (paid in 11 of 14 passes in
    5,000 episodes on the sample); in three of those scenes the logged humans pass it at 12 to 15 m/s. In one of the
    200 scenes the human drives on past its route's end (scenario 6, 52 m; its last lane has no exit). Scripts:
    `experiments/scratch/goal_speed/`. Nothing is changed: the user's call.
    *The ego that drives past its right turn* (`1_random_19_las-vegas`, the sample's scenario 147; user, 2026-12-07:
    why?). Neither an input error nor chance: the goal, 136 m to the right, and the lanes' distances to it are correct
    (the turn 137 m, the straight lane unreachable), and `k_0127_1000` drives straight on in 400 of 400 episodes. The
    cause is the terminal at the route's end (`extensions.log_replay_retire_at_route_end`): `k_0123_1000`, trained
    without it, turns right in 100 of 100 episodes and reaches the route's end in 87; `k_0124_1000`, the same training
    with it, drives straight on in 100 of 100. One seed each, and `k_0123_1000` is also drawn to that goal by its pay at
    every step, so the pair does not show what a neutral rule would give.
    The side street ends 153 m ahead where the map ends (lane 1993 has no exit), and there the episode ends without a
    value. Just after the turn `k_0127_1000`'s critic reads 1.1, 2.1 and 3.4 with one, two and three goals left: the
    goals and nothing after them. Straight on it reads 2.5, 3.2 and 4.3 at the same step and 2.9, 3.7 and 5.1 at the
    log's end, which pays that estimate, 4.4 km by road from the goal. Nothing in the policy's row changes the choice
    (100 episodes each, no right turn): goals shown after the last one (they raise the value on both roads alike), no
    bollards, no pedestrians, no other agents, another ego size, limits of 13.4 m/s. The self-play run `k_0122_3000`
    turns right in 100 of 100; in 65 the replayed car that follows the human at 6 to 8 m (track 55) hits it from behind.
    *How often an ego leaves its route* (more than 20 m from the route's lanes; 5,000 episodes per model on the
    200-scenario sample, recorded in `experiments/scratch/standing_ego/`), with less than 300 m of route at the start
    and with more: `k_0127_1000` 18.5 and 2.9 % of the episodes (7.4 % of all), `k_0126_3000` 14.0 and 1.5 %,
    `k_0125_1000` 14.6 and 2.2 %, `k_0122_3000` 1.8 and 0.7 %, the humans never. `k_0127_1000` leaves 15 of the 200
    scenes in most episodes, `k_0122_3000` none of these; six of the 15 end in this side street (163 of 163 episodes).
    Not checked: wrong turns in the nuPlan evaluation, where the goals come from outside and nothing ends at the route's
    end. Programs: `experiments/scratch/wrong_turn/`. Nothing is changed: the user's call.
    *The ego that avoids its last goal* (`1_random_14_singapore`, the sample's scenario 48; user, 2026-12-07: why the
    wrong turn although the goal is to the right?). The same cause as `1_random_19` above and `1_random_22_las-vegas`
    (scenario 127). The goal left after step 32 is the route's end. Reaching it is a terminal, +1 and nothing after it,
    while the log's end pays the critic's estimate, 1.2 there: the ego leaves the loop by the other exit, stops and waits.
    The pair `k_0123_1000` (without `extensions.log_replay_retire_at_route_end`) and `k_0124_1000` (with it; the caveat is
    above): with only that goal left, in scenarios 6, 48 and 95, they reach it in 166 of 168 and 0 of 165 episodes. Over
    all 200 scenarios, 25 episodes each, of the 729 that start with only the route's end as goal they end 0 and 123 (16.9
    %) more than 20 m off the route and reach that end in 195 and 0; of the 2,226 that start with three goals 0.4 and 0.5
    % end off the route. `k_0127_1000`: 146 (20.0 %) off and 5 at the end, 4.0 % with three goals; `k_0122_3000`: 16 (2.2
    %) and 65, 0.7 %. By the lane graph (every lane around the ego more than 30 m further from the goal than at the
    start; 5,000 other episodes) 6.6 and 27.7 % of those with only that goal leave the way, `k_0127_1000` 30.3 %.
    Scenario 48 alone: `k_0125_1000` 0 of 87, `k_0126_3000` 1 of 87, `k_0127_1000` 0 of 87, the self-play run
    `k_0122_3000` 58 of 86; `k_0127_1000` with goals shown after the last one 35 of 87, so here it reads the goal slots.
    Scenario 127, straight on past the turn to its end: `k_0122_3000` and `k_0123_1000` 0 of 25, `k_0124_1000`,
    `k_0125_1000` and `k_0127_1000` 25 of 25, `k_0126_3000` 24 of 24. Its route ends at the map end of `1_random_19`'s
    side street, as those of scenarios 51, 85, 151 and 189 do, so there it cannot go on.
    Likely why the critic stays above 1 (not tested): in self-play the last goal of a three-goal set looks the same in the
    goal slots and one to three new ones follow it, and an ego that never reaches the end never sees the terminal.
    *The goal can be made up.* The converter continues a route past the log by the straightest exit not visited yet,
    until there is none (`routes.py`, `_extend_route_to_dead_end`). In scenario 48 the human drove only the loop's lane 57;
    the extension, lane 1197, leads back to the start. So the route ends 5 m from where the ego starts, and in 168 of 256
    episodes the drawn goal radius covers it at once, which ends them. Scenario 95's route goes round a block: the ego
    starts 2 m before its end, and `generate_new_goals_from_route` takes the closest lane of the whole route, so that end
    is its only goal. Six NuRec scenes look alike (0 to 63 m of route left, the human drives 249 to 337 m; not looked
    into). Less than 200 m of route at the start: 12 % of the 200 nuPlan scenes, 3.2 % of the 1,739 NuRec scenes.
    *In `k_0127_1000`'s saved evaluation pages* all 52 longest6 runs that came to their last goal drove up to it. The goal
    window has a single goal in 1 of 43 (nuPlan reactive), 1 of 48 (non-reactive) and 0 of 101 pages (AlpaSim).
    *The fix* (user, 2026-12-07: "Ok implement your idea"): `extensions.log_replay_truncate_at_route_end`, off by default
    until a run has shown what it does (`sim/README.md`, "`truncate_at_route_end`"). Reaching the route's end ends the
    episode as the log's end does, a truncation: the goal is still in the last observation and its +1 is not paid (the
    critic's estimate holds it; with both the value would feed on itself). The one-step advantage of driving into the
    route's end, scenarios 6, 48 and 95, with the terminal and with the truncation: `k_0122_3000` -2.89 and -0.01,
    `k_0123_1000` -21.47 and -0.02, `k_0127_1000` (7 and 8 episodes) -1.41 and +0.04. `log_replay/route_end_rate` shows in
    a run how often an episode ends there. What it relies on: the critic carrying over, from self-play and from goals on
    the way, that more goals follow a last one; nothing in these scenes confirms it.
    *A short test: it takes the penalty away, but the ego still does not drive to that goal* (2026-12-07,
    `experiments/scratch/route_end/smoke/`: `run.sh`, `trend.py`, `ends.py`). `k_0127_1000`'s final state continued on the dev
    PC's store for 250 epochs (1.05 B self-play samples, 9 min, learning rate 1e-4, one seed), with the option and without
    it, then the 200 scenarios, 25 episodes each. Of the 704 that start with only the route's end as goal (scenario 95 left
    out: 25 of 25 reach it with the option, 0 without) 7 reach it with the option and 0 without (4 before the test), 12.9
    and 17.6 % end more than 20 m off the route (16.6), 33.5 and 30.1 % stand on it. Scenario 48 stands and waits in 8 of 8.
    `log_replay/route_end_rate` rose from 0.5 to 1.5 % until epoch 165 and fell to 1.1 % (0.36 % without). Likely why:
    reaching the goal and waiting for the log's end both pay the critic's own estimate, and no reward in these scenes tells
    the two apart. A run from scratch, which never learns the avoidance, may do better: not tested. (Red lights: 0.48
    against 0.02 % of the replay episodes, scenario 139 alone, a violation in the first three steps, far from its route's
    end and the same before the test.)
    *Why the short test failed: the critic it started from* (2026-12-07, `experiments/scratch/k_0129_value_check/`,
    `judge.py`). 101 starts in 6 scenes from which the self-play run `k_0122_3000` drives to its only goal and `k_0127_1000`
    does not; every critic judges the same two drives, rewards plus the value of the last observation, as the option pays
    them. `k_0127_1000`'s critic, trained with the terminal, says going is worth 0.31 +- 0.09 less than not going (with the
    terminal 0.92 less); `k_0122_3000`'s, which never saw that terminal, 0.90 +- 0.22 more, in all 6 scenes. After the 250
    epochs with the option the critic still says 0.24 +- 0.05 less where the ego still does not go (65 starts, 5 scenes),
    so the ego does what its critic says, and no reward there corrects it. A run from scratch does not start with that
    critic, so the short test says nothing against one. Not known: whether the preference holds over 300 B samples.
    `k_0129_1000` trains with the option on (user, 2026-12-07, to the proposal to switch it off after the short test:
    "only change things if we actually understand what is going wrong").
    *The other answer* (user, 2026-12-07: "I guess fix it then"): `extensions.log_replay_next_scenario_at_route_end`, off by
    default, no run yet (`sim/README.md`, "`next_scenario_at_route_end`"). The goal is paid and the ego goes on in a newly
    drawn scenario, whose first observation's value stands for what follows, so a reward corrects a critic that has learned
    to avoid the goal. The same short test from `k_0127_1000`'s state (`smoke/run_second.sh`; its program had commit
    58a6d6a's red-light rule, the other two an earlier one), with the numbers of the truncation, of the terminal and from
    before the test behind it: 93 of the 704 episodes reach the goal (7, 0, 4), 2.4 % end more than 20 m off the route
    (12.9, 17.6, 16.6), 11.2 % stand on it (33.5, 30.1, 29.4). Scenario 48 reaches it in 8 of 8, scenarios 6 and 95 in 25 of
    25. `log_replay/route_end_rate` stays at 3.6 to 3.8 % from epoch 100 on. By the red-light rule it trained with it has
    the fewest infractions of the four models (`newrule/`): 3.7 % of all 5,000 episodes, 1.2 % of those with only that goal.
    To watch in a run: the critic's value at the log's end rose to 7.1 (5.6, 4.9, 3.9), and replay rows are 21.8 % of what
    the update trains on (19.3, 18.0). Self-play's score in the last 25 epochs: 0.62 (0.66, 0.62). Not tested: from scratch,
    and from a critic that never saw the terminal.
    Not done: let the route go on where the map does, as gigaflow mode does
    (`compute_new_route`): the last lane has an exit in 67.5 % of the sample's nuPlan routes and 1.4 % of NuRec's, and in
    23 of 59 and 8 of 329 of the scenes with less than 300 m of route at the start, the ones it is about. Programs:
    `experiments/scratch/route_end/`, `experiments/scratch/wrong_turn_las_vegas_22/`.
  - **AlpaSim without its renderer** (2026-12-06; `eval/README.md`, "AlpaSim without its renderer"): no AlpaSim
    evaluation since commit 8088a43 ran a scene (jobs 13365, 13465, 13470, 13552 and `k_0126_3000`'s in-job step).
    Without the renderer the job still declared the cameras, which AlpaSim refuses; with no camera (`spc_alpasim
    cameras --headless 1`) the rollouts run, 32 scenes in about a minute on 2 GPUs, but AlpaSim b04a6ad's scorer
    refuses every headless rollout (job 13652, `k_0117_3000`'s model on `rtx-06`). So the renderer is the default
    again (`RENDERER=1`), the protocol of every AlpaSim score here: job 13654 (`k_0117_3000`'s first 12 scenes, one
    GPU on `rtx-06`) gives job 13030's values bit for bit (372 of 372). The five runs' AlpaSim evaluations ran again
    with it, jobs 13655 (`k_0125_1000`), 13656 (`k_0126_3000`), 13657 (`k_0124_3000`), 13658 (`k_0124_1000`) and
    13659 (`k_0123_1000`) in `dev` (2026-12-06 22:34 to 2026-12-07 01:01, 35 to 37 min each, all 400 scenes; scores in
    section 1.2), each reporting to wandb, from the scratch tree
    `experiments/scratch/trees/alpasim_headless` (`log_replay_red_lights` without its build plus the changed files,
    all 835 checked by checksum, `TREE_NOTE.txt`). Headless scoring needs a change of
    AlpaSim's (its first step logs the actors' poses twice when the policy starts at the trajectory's start): the
    user's call, and then a new baseline, since the headless protocol's start and step times differ.
  - Next: what to do about the replay rows' larger values and advantages (job 13482 above; the user's call). Replay
    goals as sparse as self-play's (the user's question of 2026-12-05, the goals' geometry above; the user on
    2026-12-06: "this sounds good", asking for its downsides): replay pays 6.35 goals per km against self-play's
    2.85 (`k_0124_1000`'s last 20 epochs). Its costs: a replay window covers about 100 m, so with the first goal as
    far as self-play's most windows would reach none and the ego would drive on by the critic's estimate of nearing
    a goal, which may cost part of nuPlan's progress gain (EPAR 0.860 to 0.898 reactive); and a full run to judge it
    (the trouble starts after epoch 1,300). It should help the speed limits (dense goals pay more per metre, so
    speeding pays more in replay: the overspeed penalty per step is four times self-play's). Not fixed by it: the
    goal at a route's end ends the episode in a terminal, while the window's end bootstraps the critic's estimate,
    so finishing the route costs the ego that estimate (about 8.6 now, 2.4 with sparser goals); the reference does
    the same; what it does: "The ego that avoids its last goal" above. The other options: a filter
    threshold of its own for each kind of row, advantages normalised per kind of row, a lower
    `extensions.log_replay_ratio`. Then `k_0124_3000` and the other three evaluations of both runs; the logged
    drivers' red light runs and off-road episodes in the converted scenes (10.3 % and 3.1 %, the audit above), to
    look into; the user's answers to the choices made while implementing; the store of both datasets once NuRec is
    converted (step 3, the user's), and a run with it. The next full run evaluates itself in its training job
    (`EVALUATE=1`, section 11).
    Not measured yet: the option off against the commit before on an idle node (the simulator's
    collision check has one branch more; the runs above give the same 11.3 M SPS as job 13144 did) and the
    half-scale copy with the option on (section 6.11).
  Data: step 2 is done: job 13080 converted the nuPlan train split into
  `/cephfs/data/nuplan/PufferDrive_log_replay/train` (169,726 scenarios; 4 failed, "Route computation failed for
  ego vehicle"), and job 13157 packed it into the project folder's `experiments/log_replay_store_nuplan` (67.17 GB,
  no drop; `src/replay/README.md`, "Measured"). Step 3 (NuRec's conversion) is not needed: a colleague's folder has the
  bins of all 1,744 train scenes (user, 2026-12-07, with its path and scene lists from that colleague, asking for the
  commands to bring them into our format), made on 2026-11-05 with the converter versions step 3 pins. It holds 2,202
  scenes, AlpaSim's 441 evaluation scenes among them, so the packer gets links to the train scenes alone. Every lane's
  speed limit is 130 km/h, as in the evaluation's bins: overspeed costs nothing below that. 37 of the 1,744 fail the
  converter's replay check and 8 its source check; they stay in. The user linked the scenes and submitted the packing on
  2026-12-07 (job 13829: 1,739 of the 1,744 packed, 5 too short, `src/replay/README.md`, "Measured"), with:
  ```bash
  cd /cephfs/home/bjaeger/self_play_cpp
  D=/cephfs/home/ddacol/repro65/alpasim-training
  B=$D/data/challenge/bins_2202_130kmh_ndshoulders_stopmark
  N=experiments/log_replay_data/nurec/train_links
  mkdir -p $N
  ls $B | grep '\.bin$' | grep -F -f <(sed 's/^clipgt-//' $D/scene_splits/train_1744.txt) | sed "s|^|$B/|" | xargs ln -s -t $N
  ls $N | wc -l    # must print 1744
  sbatch -p low -w rtx-01 -c 64 --mem=64G -t 60 -J pack_nuplan_nurec -o experiments/logs/pack_nuplan_nurec_%j.log --wrap '
  set -e
  pack=$(bash eval/scripts/slurm/build_spc_program.sh spc_replay_pack | tail -n 1)
  data=experiments/log_replay_data
  store=experiments/log_replay_store_nuplan_nurec
  rm -rf $store.part
  $pack pack --output $store.part --threads 64 \
      --nuplan /cephfs/data/nuplan/PufferDrive_log_replay/train \
      --nuplan-city $data/nuplan/city --nuplan-city-source-ids $data/nuplan/city_source_ids \
      --nurec $data/nurec/train_links
  $pack check $store.part
  mv $store.part $store'
  ```
  A trial with 80 random train scenes on the dev PC. The logged drivers in them (`replay_audit tape ... expert retire
  spacing=35,350 rule=lanes`, 3,000 episodes): no red light and no collision, off-road 1.2 %, stop signs 2.9 %, 3.00
  goals per km.
  *What NuRec costs a training* (2026-12-07; 2 ranks with 68 CPUs each on `rtx-06`, 20 epochs from `k_0127_1000`'s final
  model, nuPlan alone against 90 % nuPlan and 10 % NuRec; job 13830, commit 0a2a1de): the 1,743 maps took 387 s to load
  in every rank and 32 GB of host memory per rank (`profile/host_memory_gib`, which adds up the ranks: 133.6 against 73.9
  GiB for the two), because each map had the reference's road lists of all its grid cells. SPS 7.95 M against 8.34 M: the
  update takes 6 % longer because more transitions pass the advantage filter (kept fraction 0.374 against 0.351; the model
  has not seen NuRec), the rollout 2.7 %.
  *Road lists on demand* (2026-12-07, commit 0b8c376; `sim/README.md`, "The maps' road lists"): a tape map's lists are built
  for the cells the egos visit. NuRec's maps then take 5 GB per rank and all maps load in 6.6 s (nuPlan's alone in 0.4
  instead of 18 s; job 13831). The whole suite passes on the dev PC, `test_replay_tape` also on the 200 real scenarios.
  Old (commit 0a2a1de) against new programs in one allocation (job 13832, one rank, 20 epochs): both datasets and nuPlan
  alone give the same 83 logged values in every epoch, bit for bit; nuPlan's rollout 1.566 against 1.609 s. The pair with
  NuRec has no clean speed (the new program ran while job 13831 used the node). Two allocations do not compare: what a
  training computes depends on the CPUs a rank gets (the maps are dealt out by cache domain, section 6.3), and the speed
  on whether two ranks share a socket. Also clean: TSan on `test_replay_tape` and `test_env_pool_replay`, the 11 new
  mutations of `tests/replay/mutate_replay_tape.py`.
  *The full run* `k_0128_1000` (job 13838, on `rtx-01` since 2026-12-07 14:44, longest6 v2 and AlpaSim jobs 13839 and 13840
  behind it; submitted with `experiments/scratch/nurec_check/submit_k_0128_1000.sh`): `k_0127_1000`'s command (7 ranks, seed 1000, 300 B samples) with
  `extensions.log_replay_store_dir=experiments/log_replay_store_nuplan_nurec` and
  `extensions.log_replay_dataset_weights=nuplan=0.9,nurec=0.1`, tag `nuplan90_nurec10_300b_7gpu`, from the clone at commit
  0a2a1de: without the road lists on demand, which change no number, so each start loads the maps for 6.5 minutes and a
  rank holds 35 GiB. nuPlan and self-play in its training job, longest6 v2 and AlpaSim after it. Told to the user before:
  each NuRec scene is replayed about 65,000 times in it, a nuPlan scenario about 6,000 times, and NuRec's 130 km/h limits.
  *Its training* ended at 18:00 after 3 h 16 min. Median of the last 20 epochs: return 5.22 (`k_0127_1000` 5.46), goals 6.24
  (6.45). It trained on far fewer transitions: the filter kept 17 % in the second half of the run (32 %), and only 5 to 8 %
  in the worst twentieth of those epochs. `k_0129_1000` does the same.
  *AlpaSim, what NuRec is for* (user, 2026-12-07: "the point of neurec data was to improve the alpasim score"): 0.9001, the
  best so far, 0.015 +- 0.016 above `k_0127_1000` scene by scene. A scene scores 0 after an at-fault collision, leaving the
  road or leaving the logged corridor sideways, else its progress / 0.8, at most 1. NuRec raised the progress: 0.871 of the
  human's in the scored parts (0.058 +- 0.007 above `k_0127_1000`; the three runs without NuRec 0.80 to 0.82), and 339 of
  the 400 scenes have the full score (299 to 307). It did not make the ego fail less: 34 scenes at 0 (34, 21 and 28 in
  `k_0125_1000`, `k_0126_3000` and `k_0127_1000`), 22 of them out of the corridor, 9 off the road, 3 at-fault collisions. The
  other 366 average 0.984, so what is left to gain is in the scenes at 0.
  *longest6 v2* 63.84 (`k_0127_1000` 72.03): 12 red lights (5; `k_0126_3000` 21, `k_0125_1000` 1), 24 vehicle collisions (8;
  22 and 34), 40 scenario timeouts (24; 39 and 15).
  *What still fails on AlpaSim and nuPlan* (2026-12-07; user: "Analyze the remaining infractions on alpasim and nuplan and
  give me a report"; the dev PC's `experiments/k_0128_1000/infraction_report/index.html` with a picture of every case,
  scripts in `experiments/scratch/k_0128_report/`). *AlpaSim*, 10.0 points lost: 4.2 on highways (14 scenes at 0, 16 with
  partial scores), 2.5 in turns (10 scenes), 1.5 by the evaluation itself (6: goals that do not follow the human's log, the
  steering restarted from zero at the handover in a curve), 1.8 elsewhere. *nuPlan*, 7.0 points reactive and 7.7
  non-reactive: 34 and 38 scenarios at 0 cost 3.0 and 3.4, less progress than the human in ordinary scenarios 2.4 and 1.7.
  17 of the 34 and 8 of the 38 are also at 0 in at least 7 of 8 other runs (reactive: the car ahead stands still at the
  first frame in 8 of the 9 crashes within 1.8 s). Ours: in 10 scenarios of each mode the ego stands with nothing within 6
  m ahead and, but for part of one, no red light; in 11 non-reactive ones it pulls out of a standing queue and touches a car.
  *Highways:* the ego slows down with a free road ahead, and then leaves its lane for the recorded cars behind it. In this
  trainer's simulator too: 0.66 times the human's speed in NuRec's highway passes (human 20 m/s and more), and 18 m/s where
  the drawn top speed (C_vel) allows 37 to 40. Not the main cause: road edges seen only
  25 to 50 m ahead on wide highways (2 m/s).
  *Why it does not drive faster* (2026-12-07; user: is the 0.3 s step too long at 130 km/h? and Town06 has fast roads too;
  `experiments/scratch/highway_speed/`, `k_0128_1000`'s final model). *Not the step:* the best possible controller with our
  lateral actions and the simulator's pose noise keeps a straight lane within 0.27 m 99 % of the time at 36 m/s and 0.3 s
  (0.15 m at 10 m/s); AlpaSim asks for an action every 0.1 s. *Not a lack of fast roads* (an earlier guess): 86 % of
  Town06's lane metres have a 29 m/s limit, and in self-play there, on a straight road free for 150 m with 25 to 37 m/s
  allowed, the agents drive 12 m/s (15 without a light or sign ahead and with the last goal 300 m away and more); 0.1 % of
  all steps are at 25 m/s or more. *Little pays for speed:* the velocity term is the same from 2.5 m/s on, so only the discount
  does. Being a second faster is worth the reward rate, on Town06 0.018 (a goal every 565 m), whatever gamma is; an
  infraction costs about 7 (1.7 and the value of 5.3). One more push on the gas has no measurable advantage there (below
  0.02, the filter's threshold is 0.18). *And it cannot drive fast yet:* on NuRec's highways (218 scenes, 1,317 passes whose
  top speed allows the human's), held at the human's speed while the policy steers, it leaves the road in 7.1 % of the
  passes (0.1 % at its own speed) and hits the car ahead in 11 % (mostly after a lane change the speed control did not know
  of). Probabilities tilted towards the gas by e: +1 m/s and +0.04 +- 0.015 a pass on NuRec, no gain on Town06; by e^2 a
  loss in both. So "faster passes earn more" (1.71 against 1.05), read off the recorded passes, was no effect of the speed.
  *A candidate: the scripted pedestrians* (30 % as many as cars; `drive.h` `place_scripted_pedestrian`). 40 % of their
  appearances step out 10 to 14 m ahead of a moving car (1.5 m more per lane), whatever its speed and the road's limit,
  timed to meet it. In the lane at the kerb even a driver who knows the walk and brakes, holds or accelerates cannot avoid
  43 % of them at 8 m/s, 85 % at 10, 43 % at 14, 9 % at 20 and none at 30; below 6 m/s all (`town06_test/pop_in_risk.py`;
  no swerving). So learning to drive faster leads through a dangerous band. Not proven: the trained policy drives no
  faster where there are none (its habit stays).
  *More samples are not the answer:* mean speed 5.3 m/s at the end of the 100 B run `k_0119_3000`, 5.8 at 300 B, 6.0 at 500 B.
  *The Town06 test* (user, 2026-12-07: "setup a simple setting with only training in Town 06 and eval in self-play in town
  06 ... get the whole thing under 1 hour ... And then we systematically test different hypothesis", with the average speed
  per agent as a metric; `experiments/scratch/town06_test/` here and on the cluster). Seven one-GPU trainings side by side
  in one 7-GPU job on `rtx-06` (`town06.sbatch`), 14.3 B samples each on Town06's 16 variants, self-play only, seed 1000, one
  change each. They have as many updates as a 100 B run on 7 GPUs, and more samples on Town06 than such a run gives it
  (an eighth). Round 1 (job 13948, started 20:33): `t06_base`, `t06_noped` (no pedestrians), `t06_nostop` (the last goal
  counts at any speed), `t06_sparse` (at most 8 cars on the map), `t06_goals` (goals along the own route: one every 114 m
  in place of 579), `t06_fast` (top speed 40 m/s for all, the map's own limits) and `t06_easy` (all of it, no phantom
  braking or blindness, no lights or signs: can it drive at full speed at all?).
  *The speed test* (`eval130.sh`, `free_road.py`; user, 2026-12-07: "set all speed limits to 130km/h", "drive with the mean
  action of course during eval", "no noise on the car"): driven as in the self-play benchmark (mean action, no noise, starts on
  the lane centre, 0.0667 s steps, no pedestrians or erratic drivers, light and sign infractions off), every limit 130 km/h,
  top speed 40 m/s, at most 8 cars, the run's own goals and lights. Speed on free road (nobody within 150 m ahead, no light or
  sign within 200 m, straight, the last goal 300 m away and more), share of 36.1 m/s, infractions per 100 km:
  | run | m/s | share | infractions |
  |---|---|---|---|
  | `k_0129_1000` (full run) | 19.3 | 53 % | 0.0 (846 km) |
  | `t06_base` | 18.3 | 51 % | 1.1 |
  | `t06_noped` | 18.5 | 51 % | 1.4 |
  | `t06_nostop` | 19.2 | 53 % | 0.7 |
  | `t06_fast` | 19.7 | 55 % | 19.4 (trained with limits of at most 29 m/s) |
  | `t06_sparse` | 21.3 | 59 % | 0.2 |
  | `t06_easy` | 26.0 | 72 % | 20.1 (the same; in its own setting 25.1 of 29.1 m/s, 0.2) |

  `t06_goals` (9.9) does not compare: every third of its close goals asks for a stop. So the small runs are as slow as a full
  one, the policy can learn full speed (and the 0.3 s step allows it), and of the single changes only fewer cars matter.
  Round 2 (jobs 13967 to 13973) was cancelled after 4 minutes: its limits were the map's own, so it never saw 130 km/h.
  Round 3 (jobs 13974 to 13981, since 21:36, `round3.sh`): everything easy with the limits randomised as in a training, and
  the same with one difficulty back: `t06r_traffic`, `_fargoals`, `_erratic`, `_lights`, `_stop`, `_topspeed`, `_ped`. Beside
  it the easy run at steps of 0.1 s with three times the samples on 3 GPUs of `rtx-01` (user, 2026-12-07: "there are 7 free
  gpus also queue the easy run at dt = 0.1 with 3x the sample budget (maybe use 3 gpus so the time stays the same)", so 10
  GPUs in debugging jobs for that hour; `t06r_easy_dt01_1000`, job 13982, `easy_dt01.sh`): discount, lambda, episode length
  and noise converted to the shorter step, the comfort penalty not (it counts per step, so three times a second).
  *Round 3's result.* Training's mean speed, then in the speed test the speed on free road and after 8 s of it:
  | everything easy and | mean in training | free road (share of 36.1 m/s) | after 8 s |
  |---|---|---|---|
  | nothing (`t06r_easy`) | 22.5 | 27.4 (76 %) | 30.9 |
  | erratic drivers | 22.6 | 28.0 (78 %) | 29.7 |
  | random top speeds | 17.3 | 27.1 (75 %) | 29.3 |
  | lights and signs | 19.4 | 26.3 (73 %) | 35.1 |
  | heavy traffic (up to 150 cars; the test has at most 8) | 13.3 | 23.8 (66 %) | 26.3 |
  | goals far apart (one every 719 m, not 112 m) | 16.6 | 19.9 (55 %) | 23.3 |
  | the stop at the last goal, here every 340 m | 13.5 | 11.5 (32 %) | 14.7 |

  So goals far apart and heavy traffic are what makes it slow; erratic drivers, random top speeds and lights are not. The easy
  policy can drive 130 km/h: after 12 to 16 s of free road it is at 34 m/s and more 45 % of the time and above the limit in
  36 % (the test's style hardly weighs speeding); Town06's straights end before it cruises (`by_time.py`: it accelerates or
  brakes 96 % of the time). `k_0129_1000` cruises there at 21 to 24 m/s.
  *Round 4* (jobs 13990 to 13995, since 22:57, `round4.sh`): in today's setting close goals without the stop
  (`t06n_goals_nostop`; with at most 30 cars `t06n_goals_nostop_30cars`), and far goals that pay 6.4 and so as much per metre as
  close ones (`t06n_pay`, without the stop `t06n_pay_nostop`); in the easy setting far goals that pay 6.4
  (`t06r_fargoals_pay`: pay or geometry?) and at most 30 cars (`t06r_traffic30`).
  *The measure since then* (user, 2026-12-07: "maybe we need to look at the top 10% or so"; `top10.py`): the speed exceeded in the
  fastest 10 % of the time on free road, in km/h, and infractions per 100 km in the same test:
  | run | fastest 10 % | infractions |
  |---|---|---|
  | `k_0129_1000` / `t06_base` | 94 / 84 | 0.0 / 1.1 |
  | `t06n_pay` / `t06n_pay_nostop` | 104 / 106 | 0.1 / 0.1 |
  | `t06n_goals_nostop` / with at most 30 cars | 111 / 122 | 0.3 / 0.0 |
  | `t06r_easy` / at 0.1 s steps / with pedestrians | 141 / 144 / 141 | 0.1 / 0.6 / 0.1 |
  | `t06r_fargoals` / paying 6.4 | 114 / 130 | 3.1 / 0.0 |
  | `t06r_traffic` (up to 150 cars) / `t06r_traffic30` | 112 / 139 | 0.4 / 0.2 |

  So the control step and the pedestrians are ruled out; pay per metre repairs most of the far goals' effect, and up to 30
  cars cost almost nothing. `t06r_fargoals` given close goals stays slow (108) and the easy policy given far goals is lost (83,
  15 infractions): it is the pay, not the turns, and close goals alone are no fix, they teach no way-finding (`cross.sh`). In
  training the paid runs crash more (16 to 18 % of the cars against 9): the traffic there has 150 of them.
  The 20 infractions of `t06_easy` and `t06_fast` are cars leaving the road at 7 to 8 m/s: they had trained with the map's own
  limits, at most 105 km/h, and in the test every lane says 130 (`t06r_easy`, trained with random limits: 1 in 1,343 km).
  *Round 5* (since 2026-12-08 00:13, `round5.sh`): in the normal setting at most 30 cars (`t06n_30cars`), with goals that pay 3
  and 6.4 (`t06n_pay3_30cars`, `t06n_pay_30cars`, `t06n_pay_nostop_30cars`); and whether wrecks make 150 cars slow. A crashed car
  stands where it crashed until the episode ends, 7 per map with `t06_base`'s final model; `t06n_nowrecks`, `t06n_pay_nowrecks`
  and `t06r_traffic_nowrecks` let it leave the map at the next step: a test patch (`experiments/scratch/wrecks/patch.py`,
  switch `SPC_REMOVE_WRECKS`; off, the recordings are the same bytes), built in the cluster's scratch tree `trees/wrecks`, not
  in the repository. Delete that tree after these jobs.
  *Standing obstacles* (user, 2026-12-08: the crashed cars are "the only mechanism that the ego knows about static obstacles in
  self-play (log replay training should now have statics so it might be fine actually to remove them from self-play?)").
  `parked.sh`: the speed test with up to 30 cars, every third parked in its lane. Parked cars hit, of 256: `k_0129_1000`,
  `t06_base` and `t06n_pay` 0, `t06r_easy`, which hardly met a wreck, 15. So wrecks should not go altogether without a check.
  *Two options for a full run* (both off by default): `extensions.overspeed_reward_scale`, a factor on the speeding penalty (with
  goals that pay 6.4 the penalty per km was seven times the baseline's), and `extensions.crashed_agent_seconds`, how long a
  crashed self-play car stays on the map (`sim/sim_api.h`, `SimTrainingRules`).
  *All towns* (user, 2026-12-08: "adapting speeding penalty sounds fine. continue your investigation. once you are confident in an
  ablation setting do the full runs you mentioned. try to finish before 11:59 am"): runs of 100 B samples with today's defaults
  and log replay, 7 ranks, seed 1000, all five evaluations, from the scratch tree `trees/high_speed` (c78c137 plus 35 files):
  `k_0132_1000` the defaults (job 14020), `k_0133_1000` with `env.reward_goal=3 extensions.overspeed_reward_scale=3` (job 14023),
  both since 00:42. A goal comes every 323 m there (329 m in replay), so 3 pays per metre what 6.4 does on Town06 alone. Then
  the same with a change to the traffic, and one run of 300 B with the winner against `k_0129_1000`.
  *Round 5's result* (2026-12-08 01:15), normal Town06 setting unless it says easy; parked cars hit of 256 (`parked.sh`):
  | run | fastest 10 %, km/h | infractions per 100 km | parked cars hit |
  |---|---|---|---|
  | `t06_base` / without wrecks | 84 / 91 | 1.1 / 0.5 | 0 / 90 |
  | `t06n_pay` / without wrecks | 104 / 105 | 0.1 / 0.0 | 0 / 75 |
  | easy with 150 cars / without wrecks | 112 / 120 | 0.4 / 0.1 | 3 / 0 (it stands behind them) |
  | at most 30 cars / goals pay 3 / pay 6.4 / pay 6.4, no stop | 103 / 117 / 121 / 124 | 0.1 / 0.0 / 0.1 / 0.2 | 1 / 0 / 0 / - |

  So the wrecks stay: without them the policy drives into standing cars and is hardly faster. Fewer cars and more pay do it.
  `k_0134_1000` (job 14026 on `rtx-01`, since 01:16): `k_0133_1000`'s settings with `env.max_agents_per_env=30`.
  *More pay fails on all towns* (2026-12-08 02:25). `k_0133_1000` against `k_0132_1000`: self-play 3,884 km per infraction against
  58,698, lane-centre rate 0.592 against 0.837, nuPlan 0.9159 and 0.8934 against 0.9310 and 0.9304 (-0.015 +- 0.005 and -0.037 +-
  0.006: comfort, collisions, time to collision, speed limit), and in the speed test 101 km/h against 92. The infractions by
  town: Town01, 02, 03 and 07 960 against 65, Town10HD 58 against 3, Town06 46 against 2, Town04 and 05 8 against 2. One reason
  why pay is no clean lever: a crash costs the future goals too, so paying more hardly changes goal against crash (by a quarter
  with 6.4 on Town06) but makes the comfort, lane and speeding terms small.
  *Only the highway towns* (from 02:36, the scratch tree `trees/highway_towns`): `extensions.light_traffic_maps=Town04,Town06` gives
  those self-play maps at most `light_traffic_max_agents` (30) cars and every reward term but the goal's and the speeding one
  times `light_traffic_penalty_scale`; below 1 a goal weighs more there without larger values for the critic, which would upset
  the advantage filter. Everything else stays as it is. `k_0135_1000` (100 B, job 14029, penalties times 1/3), `k_0136_1000` (100 B,
  job 14035, the cars alone) and the full run `k_0137_1000` (300 B, job 14032, as `k_0135_1000`; to be cancelled if that fails).
  *Results of 100 B on all towns* against the baseline `k_0132_1000` (self-play 58,698 km per infraction, nuPlan 0.9310 and 0.9304,
  longest6 v2 73.62, AlpaSim 0.9165, 92 km/h; with a third of the samples it beats `k_0129_1000` on longest6 and AlpaSim, 62.64
  and 0.9023, one seed each): `k_0134_1000` 1,476 km per infraction (2,844 of 2,896 in Town01, 02, 03 and 07), nuPlan 0.9121 and
  0.9127, 99 km/h; `k_0135_1000` 30,480 km, nuPlan 0.9340 and 0.9232 (+0.003 +- 0.004, -0.007 +- 0.006), 112 km/h, no parked car
  hit, lane-centre rate 0.62 on the highway towns (0.85), longest6 v2 61.67, AlpaSim 0.8994 (-0.017 +- 0.013); `k_0136_1000`, the
  cars alone, 58,420 km, nuPlan 0.9337 and 0.9294 (+0.003 +- 0.004, -0.001 +- 0.005), lane-centre rate 0.845, longest6 v2 73.34,
  AlpaSim 0.9008 (-0.016 +- 0.015), 102 km/h: no clear loss. So `k_0137_1000` was cancelled at 04:47 (half way) for the full run
  `k_0139_1000` (300 B, job 14057) with `k_0136_1000`'s setting.
  *The full run disappoints* (training ended 2026-12-08 08:06). `k_0139_1000` against `k_0129_1000`: 97 km/h in the speed test against 94
  (the 100 B pair 102 against 92), nuPlan 0.9367 and 0.9174 against 0.9352 and 0.9314 (+0.002 +- 0.004, -0.014 +- 0.006; two
  trainings of one recipe have differed by 0.014, section 1.2), return 5.52 against 5.25, no parked car hit, self-play 88,099 km per
  infraction against 88,970, longest6 v2 63.30 against 62.64, AlpaSim 0.9094 against 0.9023 (+0.007 +- 0.014). So lighter traffic
  on the highway towns is no clear win at full length.
  *AlpaSim's 77 highway scenes* (`eval_car/alpasim_highways.py` and `alpasim_highways2.py`; human above 17 m/s): scenes at 0 in `k_0132_1000` 9,
  `k_0136_1000` 13, `k_0135_1000` 13, `k_0129_1000` 16, `k_0130_1000` 12; in 7 to 13 of them the car leaves its corridor sideways, and all
  runs cover 78 to 83 % of the human's distance. Light traffic does not cure the swerving.
  *Round 6* (Town06 alone, 30 cars, fastest 10 % in km/h): two seeds 103 and 104; at most 10 cars 108; every limit 130 km/h 109; no
  speeding penalty 111; penalties times 1/3 113 (with speeding 109), times 0.16 117. No single lever reaches 130.
  *Goals paid along the way* (2026-12-08 04:05, `extensions.goal_reward_spread`; `sim/drive/drive.h`, `pay_goal_approach`). The idea: a
  goal 700 m away pays half a minute later, while GAE's credit reaches back about 6 s (1 / (1 - gamma lambda) is 20 steps), so
  nothing tells the policy that driving faster now is good. A share of the goal's reward is paid whenever the agent is closer
  to the goal, in a straight line, than ever before; a reached goal pays 1 in all, as before. The lane graph's distances cannot
  serve: they know no lane change (the lane beside is 3 km away on Town06). Self-play only. Round 7 on Town06 alone (jobs 14047
  to 14053, tree `trees/goal_spread`): no gain (easy with far goals 115 km/h against 114, 150 cars 84 against 84, 30 cars 104 to
  108 against 103 and 104). `k_0138_1000`, the same on all towns, was cancelled.
  *Which reward term* (round 8, 2026-12-08 05:21; the test patch `experiments/scratch/terms/patch.py` in the scratch tree
  `trees/terms`, switch `SPC_TERM_SCALES`). Town06, 30 cars (103 and 104 km/h): no comfort penalty **118**, a third of it 107, no
  speed part in the crash penalty 104, crash, road-edge and light penalties a third 107, lane terms a third 99, no velocity term
  107. Easy with far goals (114 and 115): no comfort penalty **126**, lane and velocity terms times 0.15 115. But without the
  penalty the cars break a comfort bound in 26 to 38 % of the steps (0.3 %): they brake with 5 m/s^2 and corner with 4, as hard as
  the car can. With it they brake from high speed with at most 2 (`comfort_parts.py`): the jerk actions move the acceleration in
  steps of 1.2 m/s^2, so 2.4 is the last one below the bound of 3. Asked for no comfort at test time, existing models gain 2 to 7
  km/h (`style.sh`).
  *It drives in fog, but that is not why it is slow* (2026-12-08 06:35, refuted 07:45; `highway_speed/view.cpp` and `view_replay.cpp`, made by the `*_patch.py` beside them). The 70 lane
  and 50 edge rows are the nearest pieces of every lane and edge around the car, so many lanes use them up. Own lane seen
  ahead on straight roads, median (best tenth): Town06 85 m (166), Town04 51 m (82), Town05 41 m, Town03 49 m, nuPlan 43 m (71), NuRec's
  highways 126 m (203); the road edge 35 m on Town06 and NuRec's highways. In training a random half of the lane rows and
  40 % of the edge rows are hidden as well. Slowing down from 36 to 10 m/s takes 300 m with 2 m/s^2 and 200 m with 3: at 130 km/h
  it cannot know in time that it has to brake. Within 85 m, 3 m/s^2 allow 89 km/h and 5 m/s^2 111. It fits the goals' effect too:
  three goals 112 m apart show the way 340 m ahead. Longer pieces see further with the same rows
  (`env.obs_lane_stride` and `obs_boundary_stride`; a piece ends where the heading turns by 15 degrees):
  | lane / edge stride | Town06 | Town04 | nuPlan | NuRec's highways | longest piece | furthest off the lane |
  |---|---|---|---|---|---|---|
  | 2 / 1 (default) | 85 m (166) | 50 m (85) | 43 m (71) | 126 m (203) | 20 m | 0.65 m (radius 76 m) |
  | 4 / 2 | 137 m (206) | 76 m (154) | 48 m (102) | 184 m (211) | 40 m | 1.3 m (153 m) |
  | 8 / 4 | 156 m (213) | 103 m (199) | 53 m (118) | 187 m (214) | 80 m | 2.6 m (300 m) |

  With `env.obs_range_road_front_m=400` the best tenth on Town06 is 301 m (stride 4) and 383 m (stride 8; 7.3 GB of maps a rank instead of
  5.0). `env.obs_merge_max_deviation_m` (new, off by default; `sim/README.md`, "How far the road rows reach") ends a piece before
  the lane is further than that from it: with 0.5 m the view is 133 and 151 m on Town06 in place of 137 and 156. *Round 9* (jobs
  14113 to 14119, `round9.sh`), trained with a longer view, fastest 10 % in km/h and the training's return:
  | Town06 | longer view | today's |
  |---|---|---|
  | 30 cars: strides 4 / 2 | 97, 7.07 | 103 and 104, 7.22 and 7.11 |
  | 30 cars: strides 8 / 4 | 106, 6.85 | the same |
  | 30 cars: 8 / 4 and 400 m of road, two seeds | 97 and 94, 6.70 and 6.73 | the same |
  | 30 cars: 8 / 4 and 400 m of road, cars and lights | 99, 6.92 | the same |
  | 150 cars: 8 / 4 | 81, 4.31 | 84, 4.73 |
  | easy with far goals: 8 / 4 and 400 m of road | 120, 9.23 | 114, 10.52 |

  So the short view is real and not what holds the speed down; the coarser pieces cost return. Today's policies drive only a
  little faster where they see further (`highway_speed/reach.py`: fastest tenth 105 km/h with 70 to 100 m of view, 113 with 190 m
  and more). `k_0140_1000` (job 14125, 100 B, all towns, `k_0136_1000`'s setting with strides 4 and 2) against `k_0136_1000`: 105 km/h
  against 102, nuPlan 0.9293 and 0.9254 (-0.0045 +- 0.0041, -0.0040 +- 0.0054), no parked car hit, but self-play 21,107 km per
  infraction against 58,420 (200 infractions against 72), and no faster on NuRec's highways. So the strides stay.
  *AlpaSim's stand-in compares models* (`eval_car/closed_loop` with AlpaSim's car, three starts a scene, `models400.py`; failed highway
  scenes of 77, official count in brackets): `k_0132_1000` 14.3 (9), `k_0136_1000` 15.7 (13), `k_0129_1000` 17.7 (16), `k_0139_1000` 15.7,
  `k_0140_1000` 13.3. `k_0136_1000` is a weak run in the other 323 scenes (0.904 against 0.923 to 0.936), so do not judge by it alone.
  *What an uncomfortable step costs* (2026-12-08 07:05): on Town06 a second of driving earns 0.018 and a step above a comfort
  bound costs 0.05 on average, 2.8 s of driving. Our bounds are 3 m/s^2 both ways and 5 m/s^3; nuPlan's score allows braking with 4.05,
  4.89 sideways, 2.40 of gas and 8.37 m/s^3 (4.13 along the road). *Round 10* (jobs 14129 to 14134, `round10.sh`; test patch
  `experiments/scratch/bounds/patch.py` in `trees/bounds`, switch `SPC_COMFORT_BOUNDS`), fastest 10 % and mean speed of all driving in the
  speed test:
  | Town06 | fastest 10 %, km/h | mean, m/s |
  |---|---|---|
  | 30 cars, bounds of 3 (two seeds) | 103 / 104 | 12.8 / 12.8 |
  | 30 cars: braking up to 4.05 / cornering / both (two seeds) | 111 / 109 / 109 and 104 | 13.4 / 13.9 / 14.8 and 14.3 |
  | 30 cars: both and jerk up to 8.37 | 114 | 15.4 |
  | 30 cars, no comfort penalty | 118 | 15.5 |
  | easy with far goals: bounds of 3 / both 4.05 / no penalty | 114 / 126 / 126 | 16.8 / 20.4 / 20.5 |

  The training's return with both 7.81 and 7.62 (7.22 and 7.11), collisions 3.2 and 2.9 % (2.5 and 2.6). Infractions 0.1 to 0.7 per
  100 km. On all towns the wider bounds lost (`k_0147_1000`, above), and their two settings were removed. And the view once more: strides 8 / 4, 400 m and no hidden rows (`t06v_s8_f400_nodrop_1000`) 100 km/h.
  *The slow car on the highway* (2026-12-08 07:10; `highway_speed/fault.py`, `k_0136_1000` in NuRec's 218 highway scenes, human 27 m/s):
  why the policy swerves for cars behind it. A replay ego's top speed is drawn like self-play's, between 10 and 40 m/s, half of
  them below 20. It starts with the log's speed, and the first step cuts that to the top speed: in 65 % of the highway episodes
  from 27.7 to 16.2 m/s on average, 37 m/s^2, with recorded cars behind it that do not brake. A car that drives into it counts as
  its collision, penalty and end of the episode (`extensions.log_replay_at_fault_collisions_only` is false, and no full run had it
  on), so it learns to get out of the way: of the episodes with too slow a car 6.6 % end off the road and 2.8 % hit from behind.
  AlpaSim tells the policy a top speed of 40 m/s, counts no hit from behind and fails a car that leaves its corridor. With that
  option and the new `extensions.log_replay_top_speed_covers_log` (off by default then, on since the evening of 2026-12-08: the top speed is at least 1.1 times the log's
  fastest; `sim/replay_tape.h`, `sim_tape_cover_log_speed`) the same policy ends off the road in 0.1 %. In nuPlan's scenes 1.5 % of the
  episodes had too slow a car. Two runs of 100 B on all towns with `k_0136_1000`'s setting: `k_0141_1000` (job 14135, `rtx-06`, after
  round 9) with the first option, `k_0142_1000` (job 14138, `rtx-07`, tree `trees/long_view`) with both. To compare with `k_0136_1000`:
  AlpaSim, above all its 77 highway scenes (13 at 0, 8 of them out of the corridor).
  *It works in the scenes it trained on* (08:18, `k_0142_1000` at epoch 600 of 852; NuRec's highways, every model with a car that can
  keep up; `lanes.py`, `by_human_speed.py`), `k_0136_1000` in brackets: speed after 6 s 0.81 of the human's (0.71), fastest speed of an
  episode 28.5 m/s (24.4; human 28.5), lane changes with a car close behind 0.17 an episode (0.52). A recorded car drives into
  it in 10.7 % of the episodes (1.4 %). *But a plateau is left:* where the human drives 112 to 144 km/h both slow down to 75 on
  average. Not traffic: with all cars hidden from the policy 83 and 81, with those behind hidden `k_0136_1000` gains 5 to 11 km/h and
  `k_0142_1000` 1 to 4; with the road edges hidden both lose about 10 (`replay` options `hide_cars`, `hide_edges`). So a habit, and
  highways are 1.2 % of the replay episodes. *More highway practice* (user, 2026-12-07: "Explain to me how you would setup this
  training for high speed oversampled?"): the store `experiments/log_replay_store_nuplan_nurec_highway8` (packed 08:22,
  `experiments/scratch/highway_store/`) holds each of the 218 highway scenes eight times (links to the same file); with
  `extensions.log_replay_dataset_weights=nuplan=0.81,nurec=0.19` they are 10 % of the replay episodes and NuRec's other scenes 9 % as
  before. `k_0144_1000` (job 14185, tree `trees/long_view`, 100 B): `k_0142_1000`'s setting with that store.
  *And in AlpaSim's held-out scenes* (the stand-in `eval_car/closed_loop`, AlpaSim's car, three starts a scene; `models400b.py`. Since
  09:05 it ends at the first contact with a car as AlpaSim does, `RemoveTimestepsAfterEvent`: a hit from behind is no failure but
  cuts the progress; before, a recorded car that drove through the ego from behind counted as its collision). The 77 highway
  scenes, a run:
  | run | out of the corridor, off the road, collision | failed | hit from behind | score | distance | with corrected commands: failed, score, distance |
  |---|---|---|---|---|---|---|
  | `k_0132_1000` / `k_0136_1000` / `k_0139_1000` | 8.0, 4.7, 0.3 / 8.3, 4.0, 1.3 / 9.0, 4.0, 1.0 | 13.0 / 13.7 / 14.0 | 1.3 / 2.3 / 2.0 | 0.805 / 0.794 / 0.803 | 0.79 / 0.82 / 0.83 | 5.0, 0.899, 0.82 / 10.3, 0.844, 0.85 / 9.0, 0.862, 0.85 |
  | `k_0141_1000` (its own faults only) | 2.0, 3.3, 0.0 | 5.3 | 21.3 | 0.845 | 0.81 | 2.0, 0.882, 0.83 |
  | `k_0142_1000` (and a car that can keep up) | 2.7, 6.0, 2.3 | 11.0 | 2.0 | 0.853 | 0.90 | 1.3, 0.976, 0.96 |

  All 400 scenes: `k_0142_1000` 0.9016 (0.8977, 0.8792 and 0.9001), corrected 0.9280 (0.9178, 0.8975, 0.9186). So the swerving is gone,
  the fast car halves the hits, and what is left is AlpaSim's car, which turns 0.89, 0.67 and 0.48 of what the policy wants at 10,
  20 and 30 m/s. **The correction is in the driver as an option** (`spc_alpasim --correct-commands 1`, the evaluation's `CORRECT_COMMANDS=1`,
  result folder `alpasim_corrected_*`; `src/cosim/alpasim_driver.hpp` `alpasim_correct_command`; off by default, section 11): the
  driver keeps the state of AlpaSim's two lags itself, and in the stand-in does as well as with the simulator's state (0.9305).
  **AlpaSim itself confirms it** (jobs 14223 to 14225, 10:15; its 77 highway scenes alone, 2 GPUs each, results in
  `experiments/scratch/alpasim_highways`, read by `eval_car/alpasim77.py`), `k_0136_1000`'s full evaluation in the first row:
  | run | score | at 0 (out of the corridor, off the road, collision) | hit from behind | distance |
  |---|---|---|---|---|
  | `k_0136_1000` | 0.8045 | 13 (8, 3, 2) | 2.6 % | 0.871 |
  | `k_0136_1000`, corrected commands | 0.8342 (+0.030 +- 0.017) | 11 (8, 3, 0) | 1.3 % | 0.867 |
  | `k_0142_1000` | 0.8829 (+0.078 +- 0.045) | 8 (3, 3, 2) | 3.9 % | 0.961 |
  | `k_0142_1000`, corrected commands | **0.9766** (+0.172 +- 0.043) | 1 (1, 0, 0) | 5.2 % | 0.967 |

  *The price of "only its own faults"* (09:14): self-play 24,914 (`k_0142_1000`) and 23,339 (`k_0141_1000`) km per infraction, 174 and 182
  infractions, against 58,420 and 58,698 (72 and 72) without the setting; 138 and 164 of them in Town01, 02, 03 and 07
  (`k_0144_1000` the same: 165, 25,611 km; nuPlan 0.9346 and 0.9269). nuPlan 0.9363
  and 0.9230, 0.9366 and 0.9347 (`k_0136_1000` 0.9337 and 0.9294, differences +- 0.004 to 0.005). The rule excuses too much
  (`highway_speed/blameless.py`, nuPlan's scenes, `k_0136_1000` in brackets): an ego that stands is never at fault, and in 3.4 and 1.9 % of
  the episodes a recorded car drives into a standing ego (0.24); from behind 0.8 and 0.7 % (0.17), into its side 1.7 % both (1.07).
  So the policy learns to stop in the way and not to yield. *The narrower rule*, `extensions.log_replay_excuse_hits_from_behind` (new,
  off by default; `sim/fast_step.h`, `sim_collision_counts`): only a hit from behind while the ego drives is excused.
  "From behind" looks at the poses before the step too: a car that closes in at 10 m/s is 3 m inside the ego after one.
  `k_0146_1000` (job 14220 on `rtx-06` since 09:37, tree `trees/rear_hits`, 100 B): `k_0136_1000`'s setting with that rule and the fast car.
  *Its result* (training ended 10:58, against `k_0136_1000`): **self-play safe again**, 79 infractions and 52,827 km each (72 and 58,420).
  The stand-in's 77 highway scenes: 9.3 failed (13.7), hit from behind 6.7 (2.3), score 0.848 (0.794); with corrected commands 1.0
  failed, 6.0 hit, 0.964, distance 0.93 (10.3, 0.3, 0.844, 0.85); all 400 scenes 0.9031, corrected 0.9259. NuRec's highways: 0.83 of the human's speed
  after 6 s (0.71), lane changes with a car close behind 0.05 an episode (0.52), 82 km/h where the human drives 123 (75).
  nuPlan 0.9232 and 0.9279 (-0.011 +- 0.005, -0.002 +- 0.005): less progress along the expert's route (-0.025 +- 0.003, -0.031 +- 0.004),
  fewer at-fault collisions (+0.004 +- 0.002), speed limits kept better (+0.007 +- 0.003); 40 reactive scenarios at 0 (32). `k_0132_1000`
  differs from `k_0136_1000` only in the traffic and has 0.016 and 0.011 less progress, so one run does not show whether it is
  the rule. longest6 v2 68.61 (73.34), AlpaSim 0.9117 (0.9008, +0.011 +- 0.015), of the 77 highway scenes 7 at 0 (13).
  *Faster on NuRec is not faster on Town06* (user, 2026-12-08: "are the policies that learn to drive faster on neurec also driving
  faster on town 06 top 10% low traffic eval setting you had earlier?"): no. NuRec's speed and the speed test's fastest 10 %: `k_0136_1000`
  0.71 and 102 km/h, `k_0141_1000` 0.76 and 102, `k_0144_1000` 0.80 and 96, `k_0142_1000` 0.82 and 108, `k_0146_1000` 0.83 and 102; the mean
  speed there 12.3 to 12.8 m/s in all. They learned to keep up with traffic, not to drive faster on a free road.
  *More highway practice does not help* (`k_0144_1000`, training ended 09:55, against `k_0142_1000`): 0.80 of the human's speed on NuRec's
  highways (0.82), 76 km/h where the human drives 123 (77), hit by a recorded car in 24.5 % of the highway episodes (9.7), Town06
  96 km/h (108), the stand-in 0.8751 (0.9016; 22.7 of the 77 highway scenes end with a hit from behind). Hits cost it nothing.
  **Withdrawn at 14:00, see "The stop at the last goal": why it slows down to 75 km/h: it cannot steer at 120, because it never drives that fast** (10:03; `replay` with `human=1`: the ego
  held at the human's speed, the policy steers; `held.py`). Where the human drives 101 to 144 km/h it leaves the road in 1.7 %
  (`k_0136_1000`), 24.7 % (`k_0142_1000`) and 32.8 % (`k_0144_1000`) of the episodes and hits a car in 16 %; at 72 to 101 km/h 3, 6 and 11 %, and 4
  to 8 %. So slowing down is right for it, and as it always does, it never learns the rest. *The next idea, the user's call:*
  practice at speed, for a share of the highway replay episodes a speed control that keeps the human's speed while the policy
  steers and is trained on it. A penalty for falling behind the human would push the same way and crash more at first.
  Cancelled before they trained: `k_0143_1000` (the comfort bounds on all towns, still to do) and `k_0145_1000` (the fast car alone).
  **The stop at the last goal** (14:00; user, 2026-12-08: "I am not sure whether it is a good idea to count hits from behind as no
  collision. Were both changes really necessary? What other types of self-play randomizations or limits would be sensible to
  remove in log replay training?"; `experiments/scratch/filter_0148/`: `limits.sh`, `limits2.sh`, `held2.sh`). A replay ego gets three
  goals 35 to 350 m apart, and the third counts only below 3 m/s. NuRec's 218 highway scenes, a car that can keep up, every
  collision counted; goals as drawn, and 350 m apart (the third 1,050 m ahead, out of reach):
  | model | speed where the human drives 112 to 144 km/h: drawn, 350 m | hit from behind: drawn, 350 m |
  |---|---|---|
  | `k_0136_1000` (100 B) | 75, 97 km/h | 0.11, 0.02 % of the episodes |
  | `k_0146_1000` (100 B, both fixes) | 82, 112 | 20.9, 3.6 |
  | `k_0129_1000` (300 B) | 74, 100 | 0.14, 0.00 |

  With goals 120 m apart (the third 360 m ahead) `k_0129_1000` falls below 10 m/s in 84 % of the highway episodes and `k_0146_1000` in 93 %.
  *It can steer at that speed:* held at the human's 101 to 144 km/h while the policy steers, it leaves the road in 0.0 %
  (`k_0146_1000`), 0.2 % (`k_0136_1000`) and 0.8 % (`k_0129_1000`) of the episodes with the last goal out of reach, against 25.7, 1.7 and 7.4 % with
  the goals as drawn; collisions 2.6, 12.3 and 12.7 % (4.6, 16.7, 16.5), where the speed control cannot brake for a car ahead.
  *Were both fixes needed?* The car that can keep up: yes. Alone and without training it takes `k_0129_1000`'s hits from behind from
  1.79 to 0.14 % and its episodes off the road from 3.99 to 0.05 %. Excusing hits from behind: not shown, and it has a price:
  `k_0146_1000` is hit 190 times as often as `k_0136_1000` (nuPlan 0.59 %, `k_0129_1000` 0.02), and in two NuRec scenes it brakes to 3 m/s where the human
  drives 14 until the car behind hits it, in nearly every episode: an excused hit pays the critic's own value (27 to 28 there,
  where the episode earns 0.03). What is not known: whether the first fix alone ends the swerving; `k_0145_1000` would have
  shown it. *The other draws:* acceleration limit and throttle gain are harmless (the car falls more than 2 m behind the human
  in 0.3 % of nuPlan's and 1.3 % of the highway episodes). Blindness, phantom braking, pedestrians and random speed limits are off
  in replay already. The driving style (reward weights, up to 0.5 m beside the lane centre) is drawn as in self-play, where it
  makes the other cars different; in replay they are recorded. Not tested.
  *The quantile filter's result* (`k_0131_1000`, 300 B, against `k_0130_1000`): kept 41 % of the transitions in the middle of the run
  against 12 %, with the same return (4.71 against 4.81), nuPlan (0.9263 and 0.9217 against 0.9273 and 0.9248) and self-play
  (91,765 km per infraction against 89,749), longest6 v2 60.15 against 66.48, AlpaSim 0.9037 against 0.9146 (-0.011 +- 0.012). So
  the lost transitions were not why `k_0130_1000` fell behind; the rule is.
  From round 2 on one job per training (user, 2026-12-07: "In the
  future submit those as 1 GPU jobs so they get GPUs easier"; `town06_one.sbatch`).
  *AlpaSim's car is not the training's* (2026-12-07; user: "We are evaluating with a different bicycle model than we are
  training with right?"; `experiments/scratch/eval_car/`). AlpaSim moves the ego with a dynamic bicycle model (tyre slip,
  0.1 s lags of steering and acceleration): with the same steering it turns 11 % less at 10 m/s and half as much at 30,
  and its rear axle cuts corners, while the trainer's car moves along its heading at its centre. The driver sends the
  steering of the trainer's model uncorrected; nuPlan's planner inverts its model's lags. `closed_loop.cpp` runs the
  evaluation's driver and network in its 400 scenes with a car of choice and AlpaSim's scoring rule. With AlpaSim's model
  it repeats the evaluation (32 of the 34 failed scenes fail again, mostly within 0.3 s of the same moment, and 6 others).
  Five slightly different starts each: 38.0 failed scenes a run with AlpaSim's car, 24.6 with the trainer's, 25.0 with
  AlpaSim's and commands that cancel slip and lags (score +0.032 +- 0.008; highways 19.2 to 12.0 of 77 failed), 33.0 with
  the slip alone cancelled (+0.012 +- 0.007). Of the ten failed turns, four fail with every car (decisions), three right
  turns that cut the corner pass only with the trainer's car, three borderline ones only with the corrected commands.
  Nothing is changed: correcting the commands in `alpasim_driver.cpp` is the user's call, to be confirmed by AlpaSim itself.
  *Why so few transitions: the critic's values in NuRec's scenes* (2026-12-07,
  `experiments/scratch/nurec_advantages/`: `k_0128_1000`'s final
  model in 12,000 episodes each on the dev PC's store). The filter's threshold is 1 % of the running largest |advantage|,
  one transition per rank and epoch, and every rank trims to the rank that keeps least. A crash loses the critic's value,
  and that is 12.1 on average in NuRec's scenes (nuPlan 3.3), so the largest |advantage| rose from 15 to 20 and more.
  Two reasons. (1) The log's end pays the critic's own value of the last observation, so a scene that is known is worth
  its own rewards for ever, 15.6 times those of a pass: 10.5 for NuRec (0.67 a pass, the critic says 12.0) and 4.5 for
  nuPlan's sample (0.29, 3.2). (2) Nothing holds that value: in six of 1,663 scenes it has run away, to 154 in scene 910,
  whose passes earn 0.02. There it grows by 7 to 9 % along a pass, as a value does that only feeds on itself (1 / gamma^66
  is 6.8 %). nuPlan's sample has no such scene. The three runs with NuRec compare with each other; against `k_0127_1000`
  they differ by the data and by a third fewer transitions trained on. Nothing is changed: the user's call.
  *The run after it* `k_0129_1000` (job 13877, on `rtx-06` since 2026-12-07 16:55, longest6 v2 and AlpaSim jobs 13878 and
  13879 behind it; `experiments/scratch/k_0129/`): `k_0128_1000`'s command from commit 9ee022f (the job had started at 16:51
  with programs built from 58a6d6a and was requeued before it trained, so that it has the red-light fix), tag
  `nuplan90_nurec10_valid_starts_truncate_300b_7gpu`. Three things differ from `k_0128_1000` at once: the third version of
  the red-light rule by lane (self-play and replay; it has no setting of its own), no start off the road
  (`extensions.log_replay_valid_starts_only`, the default) and the route's end as a truncation
  (`extensions.log_replay_truncate_at_route_end=true`). Above, "The rule by lane, third version", "Starts off the road" and
  "The ego that avoids its last goal" say what each should do. The replay workers' red-light rate does not compare with
  `k_0128_1000`'s: the rule counts more. Before it: the whole suite on the dev PC with 58a6d6a (104 passed,
  `eval_python_tests` skipped), the 81 CPU tests with 9ee022f, a local training of 20 epochs with both options, and 21
  simulator, replay and config tests on `rtx-06` (job 13880), of which `test_tape_worker` failed: it took the page faults of
  its own code, whose pages CephFS maps one by one, for the store's. Fixed in
  `tests/replay/replay_store_test_util.hpp` (9ee022f; 5 of 5 on `rtx-06`).
  *Its results* (training ended 2026-12-07 20:12): nuPlan 0.9352 and 0.9314 (`k_0128_1000` 0.9301 and 0.9225,
  `k_0127_1000` 0.9359 and 0.9265), self-play 88,970 km per infraction (49; 78,867 and 76,243), lane-centre rate 0.8264. Median
  of the last 20 epochs: return 5.27, mean speed 5.63 m/s, 0.52 % of the replay episodes end at the route's end; the filter
  kept 22 % in the second half (18 %). longest6 v2 62.64 (`k_0128_1000` 63.84, `k_0127_1000` 72.03; job 13878): 9 red lights
  (12 and 5), 48 vehicle collisions (24 and 8), 29 scenario timeouts (40 and 24).
  AlpaSim 0.9023 (0.9001 and 0.8853; job 13879), 8.30 km between at-fault incidents (6.25 and 8.72).
  *The other rule at the route's end* `k_0130_1000` (job 13900, queued 2026-12-07 17:21 for the first free 7-GPU node,
  longest6 v2 and AlpaSim jobs 13901 and 13902 behind it; `experiments/scratch/k_0130/`): `k_0129_1000`'s command from
  commit 743b0da with `extensions.log_replay_next_scenario_at_route_end=true` and `log_replay_truncate_at_route_end=false`,
  tag `nuplan90_nurec10_valid_starts_next_scenario_300b_7gpu`. Nothing else differs from `k_0129_1000`, so the pair compares
  the two rules; above, "The other answer", has what to watch in it. Job 13904 built that commit into the run's `programs/`
  (a later pull does not change the run) and ran `test_tape_worker`, `test_replay_tape` and `test_trainer_config` there.
  *Its results* (training ended 2026-12-07 21:21): nuPlan 0.9273 and 0.9248 (`k_0129_1000` 0.9352 and 0.9314), self-play 89,749
  km per infraction (47; 88,970), longest6 v2 66.48 (62.64). Median of the last 20 epochs: return 4.84 (5.27), mean speed 5.42
  m/s (5.63), 1.17 % of the replay episodes end at the route's end (0.52 %). AlpaSim 0.9146 (0.9023; job 13902; scene by scene
  +0.012 +- 0.013), 6.95 km between at-fault incidents (8.30), 28 scenes at 0 (33).
  *Why its return is lower and where it lost on nuPlan* (2026-12-07; user: "check in the background why 130 got lower return
  and where it lost on nuPlan"; `experiments/scratch/k_0130_compare/`). *Return:* the gap is goals (5.82 against 6.27 an
  episode). Likely cause: it trained on about half as many transitions from epoch 900 on. The filter kept 9 to 14 % (22 to 25),
  threshold 0.22 to 0.23 (0.18 to 0.19), an estimated 71,000 optimizer steps against 91,000; at equal steps the gap nearly
  closes (4.82 and 4.88 at 70,000). The rule sets the filter off: a route's end pays 1 plus the value of a random other
  scene's start minus the value now, +4.7 on average with a spread of 10.7, +81.7 at most (a jump into a scene whose value
  had run away; 62 such steps with the final model), and the threshold is 1 % of the largest |advantage|. Beyond chance:
  probably (earlier 7-GPU runs 5.22 to 5.46). *nuPlan*, -0.79 +- 0.47 and -0.66 +- 0.54 points: what is clear is that it
  speeds. The speed-limit part is -0.59 +- 0.10 and -0.50 +- 0.09; below 0.9 in 52 and 74 scenarios (11 and 33), most of all
  in pick-up and drop-off zones. In the reactive mode 10 scenarios newly end in an at-fault collision and 1 no longer does.
  Not established: why it speeds in replay (overspeed penalty 0.101 an episode against 0.070, self-play unchanged).
  *The filter on a quantile* (user, 2026-12-07: "yes test the more robust filter idea and submit a run to test it";
  `extensions.adv_filter_quantile`, removed on 2026-12-08). The threshold followed the |advantage| that a share of 1 -
  quantile of a rank's valid transitions exceeds, so a few outliers do not decide what trains. Calibrated on `k_0129_1000`'s
  final model (`experiments/scratch/robust_filter/calibrate.py`; self-play and replay rows four to one): with `k_0130_1000`'s
  replay rows in place of `k_0129_1000`'s the maximum goes from 16.6 to 81.7, the 0.9999 quantile from 8.8 to 10.2. 0.0175
  times that quantile is the threshold healthy runs end with (0.155), which keeps 31 % of the rows. Only the final model was
  measured: how the ratio of quantile and maximum moves early in a training is not known. The run `k_0131_1000`:
  `k_0130_1000`'s command with `extensions.adv_filter_quantile=0.9999 train.adv_filter_threshold_scale=0.0175`, nothing else.
  Job 13998 on `rtx-06` since 2026-12-07 23:18 (longest6 v2 and AlpaSim jobs 13999 and 14000 behind it), from the scratch tree
  `experiments/scratch/trees/robust_filter`: the code was not committed (user: "cant commit right now you need to copy the
  code onto the cluster yourself"), so it is the clone's c78c137 plus the 23 changed files, all 835 checked by checksum. The
  dev PC's whole suite passes with it (105 tests). Delete the tree after the commit, the pull and these jobs.
  *What it is.* Next to the 128 self-play workers of a rank, replay workers whose sub-environments each hold one
  logged scenario: the ego is the policy's, every other agent replays its log, and the rows train together with the
  self-play rows. Off by default until 2026-12-07 (`extensions.log_replay`), and off means the bytes of a training
  without it.
  *Design.* The reference's replay mode (`simulation_mode: replay`, `control_mode: control_sdc_only`) loads one
  `.bin` per sub-environment and keeps it; a new scenario means a new environment (`resample_frequency`), which
  reads, allocates and builds a map's grid each time. Here the maps stay loaded (nuPlan's four city maps, one small
  map per NuRec scene), and a scenario is a tape in one memory-mapped store: per frame the agents' poses,
  velocities and validity, their sizes and types, the light states, the ego's route. A reset points the
  sub-environment at another tape, drawn from the whole store. The tapes hold every third 10 Hz frame, so a step is
  0.3 s as in self-play and a 20 s scenario is 66 steps.
  *Mix.* 4 replay workers of 1,024 single-ego scenarios beside the 16 self-play workers of every env batch (a
  rank: 131,072 self-play and 32,768 replay rows). `train.total_timesteps` counted self-play steps alone until 2026-12-09
  (section 4.3); the advantage filter runs over all rows and logs what it kept per source; `environment/*` stays self-play,
  `log_replay/*` is new.
  *How it is checked.* (1) The reference's replay mode gets its first tests. (2) A tape environment gives the bits
  of the reference's loader and step on the same scenario. (3) A reset by switching tapes gives the bits of a
  fresh environment. (4) The lean step gives the bits of (2).
  *Stages.* 0 data and the packer; 1 simulator (tape environment, reset by switch, tests, the cost of a replay
  step); 2 trainer (replay workers, the setting, metrics, resume, the off-means-identical test, 2-GPU checks on
  `rtx-01` or `rtx-06`); 3 speed; 4 the full run, after the list of changes against `k_0117_3000` and the user's
  go, with the evaluation suite.
  *Memory a run with the option needs more:* the rollout holds a quarter more rows, on a rank of the production
  shape 20,971,520 instead of 16,777,216, so its observations take about 32.2 GiB of device memory instead of
  25.75 (section 6.8; measured in job 13144: 52.2 GiB allocated on a rank's GPU against 45.5). Each rank loads the
  store's maps: 0.3 GB of host memory for the four city maps, 5 GB more for NuRec's 1,739 scenes (2026-12-07,
  `sim/README.md`, "The maps' road lists"). The store is mapped by every rank and held once per node: in the job's `/dev/shm`, whose
  pages count against the job's `--mem` (the nuPlan split: 67 GB, with NuRec somewhat more), or in the page cache
  when the ranks read it from CephFS. `profile/host_memory_gib` counts it once.
  *Data, which the user runs.* The converter is the user's checkout `/cephfs/home/bjaeger/py123d_flow`
  (`github.com/OpenGigaflow/py123d_flow`, version 0.3.2, commit aae6d5e; "The converter now is here, it was
  renamed"). It is the older checkout `123Drive` (commit 74696f2) without the CARLA stop-line option; for nuPlan
  the code and the options are the same. It has no resume: it rewrites `metadata.jsonl` and every scene at each
  start, so step 2b must not be preempted.
  Step 1 is done (2026-12-04 18:07): the four city maps twice, as the simulator loads them
  (`experiments/log_replay_data/nuplan/city` in the project folder) and with the source lane ids
  (`.../nuplan/city_source_ids`), each with its `metadata.jsonl` (the city's centre) and no failures:
  ```bash
  cd /cephfs/home/bjaeger/py123d_flow && uv sync
  D=/cephfs/data/nuplan/123D
  P=/cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nuplan
  uv run convert --preset nuplan --map_only --emit_metadata --py123d_path $D --output $P/city
  uv run convert --preset nuplan --map_only --no_reindex --emit_metadata --py123d_path $D --output $P/city_source_ids
  ```
  They are not the city maps of 2026-09-02 in `/cephfs/data/nuplan/PufferDrive`, which the nuPlan evaluation
  keeps reading. Pittsburgh: the new file has the speed-zone section the old one lacks (962 lanes, 81 zones; the
  simulator refuses `speed_limit_random_prob > 0` on a map without it) and one road point fewer (39,198 against
  39,199); the numbers of elements per type, of traffic controls and of lanes in the lane graph are equal. The other
  three cities were not compared beyond `cmp` (all differ).
  Posted to the user on 2026-12-04 (2a done, 2b running, 3 open; see the state above):
  ```bash
  cd /cephfs/home/bjaeger/py123d_flow
  D=/cephfs/data/nuplan/123D
  # 2a. 200 scenarios into the project folder: what the packer's join is built and tested against
  uv run convert --preset nuplan --split_names nuplan_train --no_reindex --emit_metadata --py123d_path $D \
      --output /cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nuplan/train_sample \
      --num_scenes 200 --workers 16
  # 2b. all train scenarios (13,180 logs; about 170k files and 475 GB by the reference's docs)
  mkdir -p /cephfs/data/nuplan/PufferDrive_log_replay
  sbatch -p dev -c 64 --mem=256G -t 1-00:00 -J nuplan_train_bins \
    -o /cephfs/data/nuplan/PufferDrive_log_replay/convert_%j.log --wrap \
    "cd /cephfs/home/bjaeger/py123d_flow && uv run convert --preset nuplan --split_names nuplan_train \
     --no_reindex --emit_metadata --py123d_path /cephfs/data/nuplan/123D \
     --output /cephfs/data/nuplan/PufferDrive_log_replay/train --workers 64"
  # 3. NuRec's train scenes with the converter of the 405 evaluation scenes
  AT=/cephfs/home/bjaeger/alpasim-training; NUREC=/cephfs/data/nurec
  Q=/cephfs/home/bjaeger/self_play_cpp/experiments/log_replay_data/nurec
  mkdir -p $Q/train_bins $Q/train_arrow
  comm -12 <(sed 's/^clipgt-//' $AT/scene_splits/train_1744.txt | sort) \
           <( (ls $NUREC/sample_set/26.01_release; ls $NUREC/sample_set/26.04_release) | sort -u) \
    | sed 's/^/clipgt-/' > $Q/train_scenes.txt        # 1,201 scenes
  uv sync --project $AT/tools/converters
  cd $Q/train_bins && PUFFERDRIVE_ROOT=/cephfs/home/bjaeger/PufferDrive uv run --project $AT --no-sync \
    python -m alpagym_teacher_maps.convert --root $NUREC --usdz-release-root $NUREC/sample_set \
    --scene-list $Q/train_scenes.txt --output $Q/train_bins --arrow-dir $Q/train_arrow --workers 16
  ```
  Why the scenarios are converted again although the reference published train bins
  (`s3://pufferdrive-bins/nuplan/0.3.2/train/`): those are crops around the ego's path, recentred on its mean
  position, with lane ids renumbered per file and no record of the centre, so they cannot be placed on a city map.
  `--no_reindex --emit_metadata` keeps the source lane ids and writes each scenario's centre; the city maps
  converted the same way give the element order and the city's centre, and the packer joins them. The CPUs,
  memory and time of 2b's job are a guess, not measured.
  *NuRec's split needs no exclusion:* the train scenes (`alpasim-training/scene_splits/train_1744.txt`) share no
  scene with the 441 held out for AlpaSim (`eval_441.txt`, which contains the 405 evaluated); 1,201 of the 1,744
  have their files on the cluster, the other 543 would need a download from Hugging Face with the user's token.
  *Read from the tools, not run:* `--usdz-release-root $NUREC/sample_set` is from the converter's docstring; the
  evaluation scenes were made with py123d `70a6ff66` and 123Drive `d993101e`, `tools/converters` now pins py123d
  `f736f22f` and still names the converter as `github.com/vcharraut/123Drive.git` at `d993101e` (whether that
  address still answers after the rename is not checked); the last stage needs a built PufferDrive checkout, and the
  scene files and `metadata.jsonl` are written before it.
  *Not measured yet:* self-play's SPS with the option off after the changes to the simulator's collision check
  (one branch more per check; needs an idle machine), the staging on a node without the store in its page cache, how
  the kept share of the replay rows moves over a training.
