# A CaRL-style reward (`env.reward_mode=carl`)

Moved out of `AGENTS.md` section 1.3 on 2026-12-09 as it stood. Nobody reads it by default: that section keeps the
verdict, this file the detail behind it (settings, runs, jobs, numbers, the user's words). Where the two differ,
the section is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it.

- **A CaRL-style reward** (`k_0101_3000` against job 10770, same command and seed with `env.reward_mode=carl`,
  2026-11-28; the user's design, `sim/README.md` "CaRL reward mode": a goal pays 1 times the soft-penalty factors of
  the ride to it, strengths drawn up to 0.5, terminal penalty 0, the ride's state in the value head's own inputs):
  more goals and more infractions. In training 16 % more goals per episode at job 10770's wall time (7.88 against
  6.80; 8.06 after its 1 T samples, which took 8.1 h at 34.5 M SPS: the threshold filter keeps more rows, 52 to 62 %
  early on), faster (speed 6.19 against 5.85), at about twice the off-road and collision rates (0.029 against 0.015,
  0.134 against 0.074); its wrong-way and overspeed shares rose through the run (0.14 and 0.23 at the end), and a
  paid goal kept 0.86 of its value. Every evaluation is worse: nuPlan reactive 0.8830 against 0.9063 (below in
  at-fault collisions, driving direction, speed limit, TTC; above in route progress), non-reactive 0.8492 against
  0.8804; longest6 v2 58.1 against 76.4 (route completion 78 % against 96 %; per km 3 times the off-road
  infractions, 5 to 8 times the blocked agents and scenario timeouts); self-play 806 infractions against 136 (22,386
  against 128,529 km per infraction; driving-direction score 0.28 against 0.75, speed-limit compliance 0.894 against
  0.9996), with a better lane-centre rate (0.877 against 0.824) and comfort score (0.66 against 0.61). At these
  strengths the soft penalties let the infractions through; for that case the user's plan named a larger overspeed
  strength. On-policy training with this reward: section 1.5.
- **The CaRL reward with Muon and the overspeed and wrong-way strengths at 0.9** (`k_0105_3000` against `k_0101_3000`
  and job 10770, 2026-11-29; the user's choice of 2026-11-28, both changes in one run): the
  larger strengths fixed what they price, not the hard infractions. The evaluations run at the strengths' maximum:
  speed-limit compliance 0.9947 against 0.894 (job 10770: 0.9996), driving-direction score 0.53 against 0.28 (0.75),
  overspeed share 0.003 against 0.057 and wrong-way share 0.002 against 0.013, lane-centre rate 0.905 against 0.877
  (0.824; all self-play). nuPlan reactive 0.9049 against 0.8830 (0.9063): driving direction (DDC 0.987 against
  0.980), speed limit (SLC 0.993 against 0.977), TTC (0.942 against 0.926) and progress made (EIMP 0.981 against
  0.971) recovered, at-fault collisions did not (NAC 0.972 in both; 0.987); non-reactive 0.8587 against 0.8492
  (0.8804). longest6 v2 59.96 +- 2.23 against 58.13 (76.41), within what one evaluation resolves: route completion
  78 % in both (96 %), off-road per km halved (0.95 against 1.90; 0.65), but more agent-blocked events (0.24 against
  0.19 per km; 0.035) and scenario timeouts (0.23 against 0.19; 0.023). Self-play 682 infractions against 806
  (26,072 against 22,386 km per infraction; job 10770: 136 and 128,529; `k_0094_3000`, Muon with the GigaFlow
  reward: 32 and 564,025): collision rate 3.0e-4 against 3.2e-4 (5.6e-5), at fault 1.4e-4 against 1.7e-4 (3.0e-5),
  off-road 1.2e-5 against 3.7e-5 (5e-6). What is left of the gap to job 10770 is collisions (5.4 times its
  self-play rate, NAC) and getting stuck in CARLA (blocked agents, scenario timeouts), which no term of this reward
  prices while the terminal penalty is 0; the terminal penalty is tuned next (user, 2026-11-28).
  In training (`k_0101` in brackets) it took off at 10 minutes and 7.8 k optimizer steps (24 minutes, 16.1 k; section
  1.5) and ended at 8.25 goals per episode (8.09), speed 6.27 (6.19), off-road 0.024 (0.028), collisions 0.126
  (0.131), with 15 to 17 % lower wrong-way and overspeed shares (0.116 and 0.196 against 0.140 and 0.231) and a paid
  goal's factor of 0.855 (0.865); 1 T took 503 minutes (483: Muon's step adds about 2 ms per optimizer step). Those
  shares are means over strengths drawn from U(0, 0.9), and the policy follows the strength it is given: `k_0101`'s
  final model in self-play on the dev PC (320 scenarios) at the fixed 0.5 against strengths drawn as in training had
  overspeed share 0.064 against 0.123, wrong way 0.015 against 0.025, speed-limit compliance 0.879 against 0.750 and
  driving-direction score 0.64 against 0.52, so a larger maximum also makes the evaluation, which runs at the
  maximum, stricter. Muon in this and every later CaRL run: step 0.4, momentum 0.95, weight decay 0.01, its first
  defaults; the momentum default is 0.98 since 2026-12-01, so a run compared with these passes
  `extensions.muon_momentum=0.95`.
- **GigaFlow's infraction penalties in the CaRL reward** (`k_0111_3000` against `k_0105_3000` and job 10770,
  2026-11-29; the user's choice, `env.carl_gigaflow_penalties=true`: collision U(0, 3) + 0.1 per m/s, off-road
  U(0, 3), red light and stop sign U(0, 1), drawn per agent and seen by the actor, 3, 3 and 1 in the evaluations):
  self-play's hard infractions fell to the GigaFlow reward's level, the other evaluations
  did not follow, and wrong-way driving doubled. Self-play 78 infractions against 682 (227,443 against 26,072 km per
  infraction; job 10770 136 and 128,529, its recipe's three seeds 128,529 to 307,443): collision rate 2.9e-5 against
  3.0e-4 (5.6e-5), at fault 1.5e-5 against 1.4e-4 (3.0e-5), off-road 4e-6 against 1.2e-5 (5e-6); but
  driving-direction score 0.43 against 0.53 (0.75) at twice the wrong-way share (0.0034 against 0.0017),
  speed-limit compliance 0.9925 against 0.9947 (0.9996), lane-centre rate 0.876 against 0.905 (0.824). nuPlan,
  scenario by scenario (mean difference +- its standard error): reactive 0.8891 against 0.9049 (0.9063), -0.016 +-
  0.006, from TTC (-0.020 +- 0.007) and route progress (EPAR -0.012 +- 0.005), at-fault collisions the same (NAC
  +0.004 +- 0.004; against job 10770 -0.010 +- 0.004); non-reactive 0.8497 against 0.8587 (0.8804), -0.009 +- 0.009:
  fewer at-fault collisions (NAC +0.015 +- 0.008), less progress (EPAR -0.029 +- 0.005, EIMP -0.013 +- 0.005);
  against job 10770 -0.031 +- 0.009 (driving direction -0.020 +- 0.004, comfort -0.039 +- 0.010). longest6 v2 63.17
  +- 2.34 against 59.96 (76.41), per route +3.2 +- 3.9 (against job 10770 -13.2 +- 4.1): route completion 82 % (78 %;
  96 %), per km fewer vehicle collisions (0.19 against 0.28; 0.22) and blocked agents (0.17 against 0.24; 0.035),
  more off-road (1.63 against 0.95; 0.65). AlpaSim 0.7218 against 0.7498 (0.7427): a collision in 15.0 % of the
  scenes (14.0 %; 11.5 %), in front in 11.5 % (6.75 %; 9.0 %: 46 scenes against 27), relative progress 0.710 (0.739;
  0.735). A reading, not checked: a collision now costs up to 3 goals plus 0.1 per m/s, while CaRL prices wrong-way
  driving at about 1 % of a goal per metre (GigaFlow 2.75 %, with the same collision penalty), so swerving into the
  oncoming lane became the cheap way out.
  Where nuPlan reactive loses against job 10770 (-0.0172; `nuplan_breakdown_nocoll.py` in the dev PC's
  `experiments/scratch/onpolicy_study/scratchpad/`, with the study's other scripts (section 9.4):
  a scenario with an at-fault collision in either run counts wholly as collisions, because nuPlan also sets TTC to 0
  at one, and the other scenarios' score differences are split exactly over the metrics by Shapley values; `k_0105`
  in brackets): collisions -0.0098 +- 0.0032 (-0.0098; an at-fault collision in 28 scenarios against 16, `k_0105`
  32: a trait of the CaRL reward, not of the penalties, `k_0111` against `k_0105` -0.0002 +- 0.0035, although
  `k_0111` collides half as often as job 10770 in self-play; 8 of its 15 extra vehicle collisions in slow, dense
  traffic), TTC -0.0041 +- 0.0019 (+0.0010; TTC 0 without a collision in 59 scenarios against 43, `k_0105` 33: new
  with the penalties, `k_0111` against `k_0105` -0.0052 +- 0.0017; nuPlan skips TTC while the ego stands still, so
  these happen while moving, mostly in slow traffic: pickup and drop-off, stationary in traffic, right turns,
  waiting for pedestrians), no progress -0.0038 +- 0.0030 (+0.0008; in 9 of 98 starting_right_turn scenarios the ego
  covers only 6 to 18 % of the expert route, of which job 10770 fails 2 and `k_0105` 1), driving direction -0.0030
  (-0.0007), speed limit -0.0014 (-0.0011), comfort -0.0011 (-0.0001), drivable area +0.0006 (+0.0009), route
  progress +0.0056 +- 0.0012 (+0.0076). Braking hardly differs (below -6 m/s^2 in 1.5 % of the scenarios against
  0.4 %, median strongest braking -1.2 m/s^2 in all three runs). A reading for the stalls, not checked: only a
  reached goal pays, so waiting costs nothing but time, while the penalty makes a gap in crossing traffic expensive;
  GigaFlow's velocity term pays for every second of driving. It explains neither the collisions (`k_0105` has as
  many without stalling) nor the TTC failures (none while standing); creeping towards other cars at low speed would
  fail TTC and also leave a right turn unfinished, which the metrics cannot show. Replays of the worst scenarios: the
  evaluation folder's `obs_html` (`s0.00_STALL_starting_right_turn_*.html`, `s0.00_COL_stationary_in_traffic_*.html`).
  nuPlan non-reactive, split the same way (-0.0307 against job 10770; `k_0105` -0.0217 in brackets): driving
  direction -0.0128 +- 0.0029 (-0.0098), no progress -0.0071 +- 0.0034 (+0.0016), TTC -0.0053 +- 0.0025 (-0.0027),
  comfort -0.0035 +- 0.0010 (-0.0023), route progress -0.0011 (+0.0046), speed limit -0.0009 (-0.0009), collisions
  -0.0006 +- 0.0060 (-0.0122; an at-fault collision in 45 scenarios against 48, `k_0105` 62).
  In training (`k_0105` in brackets) it took off at 6 minutes and 5.3 k optimizer steps (10 minutes, 7.8 k; section
  1.5) and ended at 8.83 goals per episode (8.25; job 10770 6.80) with fewer collisions and off-road events (0.087
  and 0.017 against 0.126 and 0.024; job 10770 0.074 and 0.015), 24.3 km per infraction (16.8; 24.7) and the same
  wrong-way and overspeed shares (0.114 and 0.199 against 0.116 and 0.196); 1 T took 7.6 h at 36.5 M SPS.
- **Wrong way and overspeed priced over a fixed 30 m** (`k_0113_3000` against `k_0111_3000` and job 10770,
  2026-12-01; the user's choice, `env.carl_share_length_m=30`: a metre of full wrong-way driving costs 3 % of the goal
  at the evaluation's strength 0.9; the model of 10:00, when the study's deadline stopped the training at 877 B of its
  1 T samples, the learning rate at 4 % of its start; `k_0111` at the same samples had 0.14 less return than at its
  end). nuPlan reactive 0.9021 against 0.8891 (0.9063), +0.0129 (`nuplan_breakdown_nocoll.py`,
  split as for `k_0111`): TTC without a collision +0.0047 +- 0.0018 (TTC 0 in 41 scenarios against 59; job 10770
  43), collisions +0.0047 +- 0.0038 (an at-fault collision in 23 scenarios against 28; job 10770 16), no progress
  +0.0035 +- 0.0028, driving direction +0.0020 +- 0.0022, speed limit +0.0011 +- 0.0002, route progress -0.0029 +-
  0.0011. Against job 10770 -0.0042: collisions -0.0040 +- 0.0029, comfort -0.0011, driving direction -0.0009, no
  progress -0.0009, route progress +0.0026, the rest within 0.0005. Components (k_0113 / k_0111 / job 10770): NAC
  0.981 / 0.976 / 0.987, DDC 0.988 / 0.983 / 0.988, TTC 0.943 / 0.922 / 0.947, EPAR 0.862 / 0.870 / 0.856, SLC 0.997
  / 0.992 / 0.998, EIC 0.940 / 0.937 / 0.948. longest6 v2 66.63 +- 1.51 against 63.17 (76.41; the +- of the table:
  the population standard deviation over the three traffic seeds), per route (each route's mean over the seeds,
  mean +- standard error over the 36 routes; `longest6_compare.py`, next to `nuplan_breakdown_nocoll.py`) +3.5 +- 3.6
  against
  `k_0111`, +6.7 +- 3.6 against `k_0105`, -9.8 +- 3.6 against job 10770: route completion 88 % (82 %; 96 %), per km
  vehicle collisions 0.27 (0.19; 0.22), off-road 0.77 (1.63; 0.65), blocked 0.09 (0.17; 0.035). AlpaSim 0.7218,
  the same as `k_0111` (0.7218; `k_0105` 0.7498, job 10770 0.7427): fewer collisions (in 13.3 % of the scenes
  against 15.0 %; `k_0105` 14.0 %, job 10770 11.5 %; in front 10.3 % against 11.5 %), 6.77 km per at-fault incident
  (4.74; 5.19; 5.83), left the corridor laterally in 15.0 % (17.3 %; 15.3 %; 15.5 %), relative progress 0.707
  (0.710; 0.739; 0.735). nuPlan non-reactive 0.8507 against 0.8497 (0.8804), +0.0010, split as above: driving
  direction +0.0098 +- 0.0029 (DDC 0.983 against 0.972; job 10770 0.992), no progress +0.0041 +- 0.0028, comfort
  +0.0021 +- 0.0009, speed limit +0.0009, against collisions -0.0085 +- 0.0057 (an at-fault collision in 54 scenarios
  against 45; `k_0105` 62, job 10770 48), route progress -0.0040 +- 0.0010, drivable area -0.0029 +- 0.0014. Against
  job 10770 -0.0296 (`k_0111` -0.0307): collisions -0.0081 +- 0.0062, driving direction -0.0060 +- 0.0026 (`k_0111`
  -0.0128), route progress -0.0052, TTC -0.0043 (TTC 0 without a collision in 75 scenarios against 62), no
  progress -0.0033, drivable area -0.0015, comfort -0.0011. Self-play: 73 infractions against 78 (236,763 against
  227,443 km per infraction, the same within the counting error; job 10770 136 and 128,529), at-fault collision rate
  1.5e-5 (1.5e-5; 3.0e-5), off-road 2.8e-6 (4e-6; 5e-6); driving-direction score 0.72 against 0.43 (`k_0105` 0.53,
  job 10770 0.75) at a fifth of the wrong-way share (0.00065 against 0.0034), speed-limit compliance 0.9997 against
  0.9925 (0.9996; overspeed share 0.00015 against 0.0039), lane-centre rate 0.904 (0.876; 0.824), goals 40.2 (41.1;
  40.2), progress ratio 0.720 (0.739; 0.728), comfort 0.581 (0.577; 0.615). In sum: the fixed length did what it was
  for (driving direction and speed limit in self-play, driving direction in nuPlan non-reactive), kept `k_0111`'s
  low self-play infraction rate, and gained in nuPlan reactive (+0.013, now within 0.004 of job 10770) and longest6
  v2 (+3.5 per route); nuPlan non-reactive stayed level (more at-fault collisions), AlpaSim too. The GigaFlow reward
  (job 10770) still leads nuPlan non-reactive (+0.030), longest6 v2 (+9.8 per route) and AlpaSim (+0.021).
  In training (`k_0111` at the same 399 minutes in brackets): goals 8.12 per episode (8.57), speed 6.14 (6.38),
  collisions 0.081 (0.089), off-road 0.017 (0.018), 24.0 km per infraction (23.2), wrong-way share 0.068 (0.113),
  overspeed share 0.153 (0.196), a paid goal's factor 0.812 (0.854), return 6.42 (7.13). Of the return's gap at 345
  minutes (-0.76), -0.34 is the lower factor (on rides longer than 30 m a violating metre now costs more, so a goal
  keeps less though the shares are lower) and -0.42 the 6 % fewer goals at 4 % less speed. Before, a share divided
  by the ride's length (goals 20 to 200 m apart), so short excursions cost little whatever the strength: 0.99 instead
  of 0.9 would have raised every price by 10 %.
- **The lane-centre rate under the CaRL reward** (asked by the user, 2026-12-01): in training
  (`environment/lane_center_rate`, the share of agent steps within 0.5 m of the centre shifted by the agent's centre
  bias) the CaRL runs end at 0.31 to 0.43 (`k_0101` 0.37, `k_0105` 0.38, `k_0106` 0.31, `k_0111` 0.41, `k_0113` 0.43
  at 362 minutes), the GigaFlow runs at 0.54 to 0.56 (job 10770 0.54, `k_0094` 0.56, `k_0109` 0.55); in the
  self-play evaluation it is the other way round (0.88 to 0.91 against 0.82 to 0.84, section 1.2). The likely reason
  is the price's shape: CaRL charges nothing within 0.5 m of that centre, the metric's own threshold, and beyond it a
  severity rising slowly to 1 at the lane marking (0.08 at 0.6 m in a 3.5 m lane), times a strength drawn from
  U(0, 0.5) and only as a cut of the next goal's pay, while GigaFlow charges every step in proportion to the
  distance from the centre, with a small bonus at the centre. Nothing holds a CaRL agent well inside the line, and
  only goals pay, so the fastest line (curves, drift) crosses it whenever the drawn strength is low. The evaluation
  fixes CaRL's strength at 0.5, the top of its draws, and GigaFlow's coefficient at 0.0038, about the middle of its
  range 0.00025 to 0.0075, with the bias at 0 and the spawn offsets and noise off (training's own conditions cost
  GigaFlow 0.28 of the rate too). Not measured per draw: the logs average over agents.
