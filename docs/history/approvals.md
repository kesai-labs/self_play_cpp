# Approvals of single runs that are used up

Moved out of `README.md` section 9.2 on 2026-12-09 as it stood. Nobody reads it by default: that section keeps the
verdict, this file the detail behind it (settings, runs, jobs, numbers, the user's words). Where the two differ,
the section is right. "Section N" in the text is a section by the number it had in `README.md`: the table at the top of `README.md`
says which file holds it.

Each entry is the user's word for one run or one study and what it covered. All of them are used up: they approve
nothing any more, and a new run needs the user's word again (`CLAUDE.md`, `README.md` section 9.2). They stay as the
record of what ran on whose word, and of how each word was read.

- the on-policy study (user, 2026-11-26, section 1.5): any number of 8-GPU trainings in `dev`, at most two jobs at a
  time (16 GPUs, its evaluations included), until Tuesday 2026-12-01 12:00, and the evaluations of its best run only;
  within it (user, 2026-11-27, "Yes" to "Do you approve the two full runs and the CaRL baseline's evaluations?"): the
  CaRL-reward baseline (job 10770's command with `env.reward_mode=carl`), the CaRL-reward on-policy run, and the
  evaluations of the CaRL-reward baseline; and (user, 2026-11-28, "yes" to "Do you approve both runs and `k_0105`'s
  evaluations?", "yes lets try" to the overspeed and wrong-way strengths of 0.9) `k_0105_3000` (the CaRL baseline
  with Muon and those strengths), `k_0106_3000` (the CaRL on-policy run with the same) and the evaluations of
  `k_0105_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play); and (user, 2026-11-29, "Yes to 1 and 2,
  no to 3") `k_0111_3000` (`k_0105_3000`'s command with `env.carl_gigaflow_penalties=true`) with its five
  evaluations (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim), and the AlpaSim evaluations of
  `k_0105_3000` and of job 10770's run; not the parallel run with the velocity term ("We will only add the velocity
  term if it becomes clear the training is getting stuck in a local minimum"); and (user, 2026-11-30, "Yes and yes"
  to "Do I start k_0113_3000? And should its five evaluations ... run right after training, as for k_0111?")
  `k_0113_3000` (`k_0111_3000`'s command with `env.carl_share_length_m=30`) with its five evaluations (nuPlan
  reactive and non-reactive, longest6 v2, self-play, AlpaSim), of the model the study's deadline leaves (about
  0.88 T; user, 2026-12-01: "No evaluate the model we want to know whether it does well."); and (user, 2026-11-30, "Then queue it" to the
  on-policy test with 8.4 M rows per step) `k_0115_3000` (`k_0106_3000`'s command with 32 instead of 128
  environments per GPU), no evaluations;
- the Muon study (user, 2026-11-26, section 1.6: "Ablate it ontop of the config from above. You may run at most 1 8 GPU
  job for training. We need to tune the hyperparameters to see if muon is better. The target metric is
  environment/episode_return not eval performance ... You have until next Tuesday 12:00"): 8-GPU trainings of Muon on
  top of job 10770's configuration in `dev`, all inside one job at a time (the study runs them one after another in
  one job), until Tuesday 2026-12-01 12:00; no evaluations. In the same job also one AdamW training of job 10770's
  command with the fixed action sampler (section 7) if the fix improves Muon noticeably (user, 2026-11-27, "Yes" to
  that question), and the evaluations of `k_0094_3000` once it has finished (user, 2026-11-27: "After k_0094_3000
  finishes training also run a full evaluation suite on the model"); and (user, 2026-11-30: "after you are done
  tuning later run a run with the best found configuration and 500B samples, including all evals (with alpasim).
  ... Also do all evals on the best run with 1T samples so we can compare") in the same job one training of the
  best setting with 500 B samples (`k_0114_3000`), its five evaluations (nuPlan reactive and non-reactive,
  longest6 v2, self-play, AlpaSim), and the same five of the best setting's 1 T run;
- (user, 2026-12-01, "ok, lets do this: (b) four separate jobs ... you can start", to the plan that named them) four
  8-GPU trainings of commit 249b514 in `dev`, one job each: `k_0116_3000` (`k_0114_3000`'s settings, 500 B samples)
  and `k_0117_3000`, `k_0118_3000`, `k_0119_3000` (the same with 300, 200 and 100 B), and the five evaluations of
  `k_0116_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim); the plan left the evaluations of
  the three shorter runs for later. None of them ran to an end (`docs/history/tuned_kernels.md`), and after the fix of the hang (user,
  2026-12-02: "i pushed and pulled restart all the jobs that crashed before") the same four trainings and the same
  five evaluations were submitted again with commit 235d073; and (user, 2026-12-02: "The current 500B run is slower
  and so its not so interesting. Can you cancel it and run the new code for the 4 runs?") the same four trainings
  with commit c8c1548, the 500 B one under the new name `k_0120_3000` (the wandb run `k_0116_3000` holds the
  cancelled training's lines), with that run's five evaluations in place of `k_0116_3000`'s (the user named the four
  runs; that the evaluations move with the 500 B run is this file's reading of the plan they replace); and (user,
  2026-12-03: "I would like you to run the full eval suite on the 300B on since its similar to the baseline") the
  five evaluations of the 300 B run `k_0117_3000` (nuPlan reactive and non-reactive, longest6 v2, self-play,
  AlpaSim: the suite `submit_run_evals.sh` submits; longest6 v1 runs only when it is named); and (user,
  2026-12-03: "I updated the cluster repo with a new code that should be a few % faster. Can you requeue a run
  based on k_0114_3000 maybe with another seed, so I can compare the SPS.") one 8-GPU training of commit 2de5c1b
  with `k_0114_3000`'s settings (500 B samples), `k_0121_1000`; the user named no evaluations for it;
- (user, 2026-12-05, "copy the new code to the cluster (i cant commit currently) and do a training run. the higher
  time is fine. We will see how it goes", then "do the nuPlan only run now") one 8-GPU training of the uncommitted
  log-replay code in `dev`, `k_0123_3000` (`k_0117_3000`'s command with log replay on the nuPlan train split,
  `docs/history/log_replay.md`), and its five evaluations (nuPlan reactive and non-reactive, longest6 v2, self-play, AlpaSim);
- (user, 2026-12-05, "submit this as well with another seed", to the offer of a run of 4 + 4 GPUs over `rtx-01` and
  `rtx-06`, then "just do a 7 gpu run then instead of a 2x4") `k_0123_1000`: `k_0123_3000` with `train.seed=1000`
  as 7 ranks on one 7-GPU node in `dev`, and its five evaluations (the two nuPlan ones on a 7-GPU node);
- (user, 2026-12-06, "once you think you have identified a working fix apply it and start an 8 gpu run to test it")
  `k_0124_3000`: `k_0123_3000` with the fix of the route's end (`docs/history/log_replay.md`), one 8-GPU training in `dev`, and its
  five evaluations;
- (user, 2026-12-06, "ok also queue a 7 gpu job", to the offer of a 7-GPU run that starts sooner) `k_0124_1000`:
  `k_0123_1000` with the fix, 7 ranks on one 7-GPU node in `dev`, and its five evaluations (the two nuPlan ones on a
  7-GPU node);
- (user, 2026-12-06, "ok implement the change with the goals and test it on either 7 or 8 gpu node", after the
  downsides of replay goals as sparse as self-play's) `k_0125_1000`: `k_0124_1000` with the replay goals 35 to 350 m
  apart, 7 ranks on one 7-GPU node in `dev`, its tree's build and tests before it, and its five evaluations (nuPlan
  and self-play in the training job, longest6 v2 and AlpaSim on 8-GPU nodes);
- (user, 2026-12-06, "yes queue the red light as well. if there is a free node use 7 gpu, else 8", to the offer of a
  run with the red-light rule by lane) `k_0126_3000`: `k_0125_1000`'s settings with
  `extensions.red_light_rule=lanes`, on 8 GPUs in `dev` (no node was free), and its five evaluations in its training
  job;
- (user, 2026-12-07, "ok apply a fix and then queue another run to test it", to the proposal of the reference's
  footprint test counted only for a light that governs the agent's lane) `k_0127_1000`: `k_0125_1000`'s command
  with the fixed `extensions.red_light_rule=lanes`, 7 ranks on `rtx-06` or `rtx-01` (a 7-GPU node was free; the
  rule of 2026-12-06: "if there is a free node use 7 gpu, else 8"), its CPU tests on `rtx-06` first, and its five
  evaluations (nuPlan and self-play in its training job, longest6 v2 and AlpaSim in `dev` after it);
- (user, 2026-12-07, "Can we already start the full training run? Do I need to push pull before?", after its settings
  and consequences were shown) `k_0128_1000`: `k_0127_1000`'s command with the store of both datasets, 90 % nuPlan and
  10 % NuRec, 7 ranks on `rtx-01` or `rtx-06` in `dev`, and its five evaluations as `k_0127_1000`'s;
- (user, 2026-12-07, "In the last commit I introduces a bunch new bugfixes and options which I need to ablate. Can you
  queue a run with the new options on build on top of 128?"; then "pulled the small red light fix onto the cluster")
  `k_0129_1000`: `k_0128_1000`'s command from commit 9ee022f with `extensions.log_replay_valid_starts_only` and
  `extensions.log_replay_truncate_at_route_end` on, 7 ranks on `rtx-01` or `rtx-06` in `dev`, CPU-only test jobs on `rtx-06`
  before it, and its five evaluations as `k_0127_1000`'s;
- (user, 2026-12-07, "So submit an ablation to the cluster I guess", to the short test of the new setting)
  `k_0130_1000`: `k_0129_1000`'s command from commit 743b0da with `extensions.log_replay_next_scenario_at_route_end` in
  place of `extensions.log_replay_truncate_at_route_end`, 7 ranks on `rtx-01` or `rtx-06` in `dev`, and its five evaluations
  as `k_0127_1000`'s;
- (user, 2026-12-07: "yes test the more robust filter idea and submit a run to test it") `k_0131_1000`: `k_0130_1000`'s command
  with `extensions.adv_filter_quantile=0.9999` and `train.adv_filter_threshold_scale=0.0175`, 7 ranks on `rtx-01` or `rtx-06`
  in `dev`, and the same five evaluations;
- (user, 2026-12-08: "once you are confident in an ablation setting do the full runs you mentioned. try to finish before 11:59
  am", to the plan that named them) three trainings of 100 B samples on all towns (today's defaults; goals that pay 3 with the
  speeding penalty times 3; that with the change to the traffic) and one full run with the winner, each with its evaluations;
  the agent read the same message ("continue your investigation") as covering more 100 B runs of one change each: `k_0135_1000`,
  `k_0136_1000`, `k_0140_1000`, `k_0141_1000`, `k_0142_1000`, `k_0144_1000` and `k_0146_1000`. The user had not been asked; that reading ends with
  that morning;
- (user, 2026-12-08: "yes start the run", to the list of its two changes) the full run `k_0148_1000`: `k_0129_1000`'s setting with
  `extensions.log_replay_top_speed_covers_log=true` and `extensions.log_replay_excuse_hits_from_behind=true`, 300 B samples, 7 ranks in
  `dev`, and its five evaluations;
- (user, 2026-12-08: "Do it.", to "Should I test the comfort bounds on all towns? I'd give them one 100 B run") `k_0147_1000`:
  `k_0132_1000`'s setting (the defaults, 100 B samples) with `env.comfort_max_brake_mps2=4.05` and `env.comfort_max_lateral_mps2=4.05`,
  7 ranks in `dev`, and its five evaluations;
- (user, 2026-12-08: "Yes", to "Can I replace the queued AlpaSim jobs and add a corrected one for k_0132_1000?") the queued AlpaSim
  jobs of `k_0147_1000` and `k_0148_1000` cancelled and submitted again with the corrected steering and the report to wandb, and one
  with it for `k_0132_1000`;
- (user, 2026-12-08, to "Should I make the last goal count at any speed in replay, then start two 100 B runs once the nodes are
  free? One would have only the top-speed fix, the other both changes.": "Make an option where the policy gets some sort of flag
  with the last goal ...", `docs/history/highway_130.md`) `k_0149_1000`, `k_0132_1000`'s setting with `extensions.log_replay_top_speed_covers_log=true`, and
  after the option is written a second run with both, 100 B samples and 7 ranks in `dev` each, with their five evaluations;
- (user, 2026-12-08: "Then make a 300B version of 149, seems to also be good on nuPlan") the full run `k_0151_1000`: `k_0129_1000`'s
  setting with `extensions.log_replay_top_speed_covers_log=true`, 300 B samples, 7 ranks in `dev`, and its five evaluations;
- (user, 2026-12-08: "Yes you can do that", to replacing the AlpaSim scores on wandb of `k_0129_1000`, `k_0132_1000` and `k_0146_1000` with
  the corrected ones) `report_run_evals.sh alpasim` for these runs, as a step inside a job that runs;
- (user, 2026-12-08: "Ok try your idea.", to "Should I build it and start that run?") the run `k_0152_1000` once the option is
  committed and pulled: `k_0149_1000`'s setting (the defaults with `extensions.log_replay_top_speed_covers_log=true`) with
  `env.parking_goal_share=0.1` (none in replay, as `k_0150_1000` had it) and `extensions.log_replay_end_value=next_scene`, 100 B
  samples, seed 1000, 7 ranks, and its five evaluations. Any other change to that list (closer replay goals, every end a terminal,
  the remaining time for the critic) needs the user's go first. **Withdrawn the same evening** (user: "yeah lets drop the next
  scene idea", section 11): the run was never started and is not to be;
- (user, 2026-12-08, 22:25, to "Highway speed: parking goals plus a log's end that is a terminal [...] Not done: a full run with
  both": "Since there are idle gpus just do the full run with both you mentioned", and "also I can't commit right now so you
  need to copy the code onto the cluster yourself to do a run") the full run `k_0153_1000`: `k_0151_1000`'s command (the
  defaults, 300 B samples, seed 1000, 7 ranks in `dev` on `rtx-01` or `rtx-06`, its five evaluations in the job) with the
  finite-episode rule as it was tested (`docs/history/highway_130.md`, `near_log_limit`): `env.parking_goal_share=0.1` (none in replay),
  `env.time_limit_terminal=true`, `extensions.log_replay_route_ends_with_log=true`,
  `extensions.log_replay_truncate_at_route_end=false`, `extensions.log_replay_min_goal_spacing=20` and
  `extensions.log_replay_max_goal_spacing=60`. The code goes to the cluster as the scratch tree
  `experiments/scratch/trees/finite`: the clone's own commit unpacked there, and the dev PC's uncommitted working tree as one
  patch file. A job that builds that tree, runs its suite and trains the settings for three epochs comes first, and the run
  starts only if it succeeds. (`k_0152_1000` stays unused: the withdrawn run above.);
