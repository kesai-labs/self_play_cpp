# docs/history

The logs of pieces of work (what was tried and found, in the order it happened, with run and job numbers and the
user's words) and the detail of studies that have ended. Nobody reads these by default. `AGENTS.md` in the repository's root holds what is true now, and its
section 12 has at most five lines for each open or running item, with a pointer to a file here.

Read a file when you need the detail behind a result, a default or a comment in the code that cites it. A citation
names the file and a title in quotes: search the file for the title. To find a run: `grep -rn k_0127_1000 docs/history`.

Write here, not into `AGENTS.md`, what a piece of work tried in which order: one file per topic, a new file for a
new topic, a line for it in the table below.

| File | What it logs | Written |
|---|---|---|
| `human_pose_reward.md` | The reward for being where the human is in log replay: the local tests behind the rate, and the full run `k_0154_1000` | 2026-12-09 |
| `highway_130.md` | Driving up to 130 km/h on highways: where it stood on 2026-12-08, the runs `k_0146_1000` to `k_0151_1000`, what a log's end is worth (`k_0153_1000`), what was proposed to delete. Its tests from "Why it does not drive faster" to "The stop at the last goal" are in `log_replay.md` | 2026-12-08 and 09 |
| `selfplay_loss.md` | Why the log-replay runs are half as safe in self-play: Town07's jams, Town02's collisions | 2026-12-08 |
| `town13_val.md` | Setting up CARLA's Town13 validation as an evaluation: the map, its offset with a height, the lane-search grid, the try-outs, the parking starts, what the policy is not shown, the replay pages, the reverse gear | 2026-12-09 to 11 |
| `alpasim.md` | Model 148 as a PyTorch teacher for the colleague's distillation; AlpaSim of the released weights (opengigaflow v1.0.0) on protocols 405 and 441 | 2026-12-04 to 08 |
| `log_replay.md` | Log-replay training from the plan to the defaults: the stages, the runs from `k_0123_1000` on, the route's end, red lights by lane, starts off the road, NuRec, the filter on a quantile, the highway-speed tests, the data conversion | 2026-12-04 to 08 |
| `nuplan_eval_speed.md` | The nuPlan evaluation six times faster (commit 449320c) and what was left undone | 2026-12-04 |
| `tuned_kernels.md` | The 500 B run `k_0121_1000` of commit 2de5c1b and the four runs of commit c8c1548 (500, 300, 200 and 100 B), with their builds, hang checks and evaluations | 2026-12-01 to 04 |
| `approvals.md` | The approvals of single runs and studies that are used up, from the on-policy study to `k_0153_1000`: the user's words and what each covered | 2026-11-26 to 12-08 |
| `on_policy_study.md` | One optimizer step per rollout against PPO, point by point (section 1.5 in `docs/results.md` keeps the verdict) | 2026-11-26 to 12-01 |
| `muon_study.md` | Muon against AdamW, point by point, with "Fewer than 500 B samples" and the evaluations (section 1.6 keeps the verdict) | 2026-11-26 to 12-03 |
| `carl_reward.md` | The CaRL-style reward's four runs and the lane-centre rate under it (section 1.3 keeps the verdict) | 2026-11-28 to 12-01 |
| `vehicle_dynamics.md` | The vehicle model compared with nuPlan's and AlpaSim's, what is randomized in it, PufferDrive's earlier attempts, the proposal (rear axle, understeer, lag, limits), the five runs with it and their results, the crash of `spc_alpasim`, and the lateral limit in the co-simulations | 2026-12-13 |
| `launch_accel.md` | Why a car that is told a stronger engine launches slower (the comfort term's 3 m/s² and the evaluations' finer step), another model's plan for 3.5 to 6 m/s² launches checked point by point, and the option that came of it, `env.comfort_ignores_gas` | 2026-12-14 |
| `advantage_filter.md` | The advantage filter with self-play and log replay in one update: another model's plan to split it, checked against the logs and five models; what starves the filter | 2026-12-14 |
| `carla_1_0.md` | Town 13 1.0, Town13 validation on CARLA 1.0 with the `benchmarking` repository's leaderboard: what carried over, what broke and what was done about it, how the new car's pedal map was found, the drives | 2026-12-14 |

The first seven files were section 12 of `AGENTS.md` until 2026-12-09 and came here unchanged, in this order.
`approvals.md` to `carl_reward.md` came out of its sections 9.2, 1.5, 1.6 and 1.3 the same day, also unchanged. The development log of the port
itself (2026-11-20 to 25) is `PLAN.md` in git history: `AGENTS.md` section 13.
