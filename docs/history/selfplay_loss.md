# Why the log-replay runs are half as safe in self-play

A log, moved out of `AGENTS.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `AGENTS.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `AGENTS.md` is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **Why the log-replay runs are half as safe in self-play: in Town07 their cars stand at junctions with a free road until jams form;
  Town02's extra collisions are not explained** (2026-12-08; user: "Self-play's loss has no diagnosis. Look into it. Could just be that
  noise in the training which comes with real data makes the policy less robust but maybe there is something systematic"). A third to
  a half of the loss is one behaviour (Town07, part of Town03); the rest (Town02, Town06) is more of what self-play-only runs do too.
  How strong the behaviour is differs from run to run and follows no single setting; what in the training causes it is not known.
  Scripts, data and the definitions: `experiments/scratch/selfplay_loss/README.md`. No code is changed.
  - *Where the loss is.* Failed episodes per 2,500 scenarios (a town's share of an evaluation), the five self-play-only Muon runs
    (`k_0109_3000`, `k_0114_3000`, `k_0117_3000`, `k_0120_3000`, run 0085; 80,000 scenarios each) against the nine 300 B replay runs
    `k_0125_1000` to `k_0131_1000` (`k_0126_3000` among them), `k_0139_1000` and `k_0148_1000`: Town02 17.7 and 24.9, Town07 1.5 and 8.9,
    Town03 1.1 and 5.2, Town06 0.9 and 2.6, Town10HD 1.1 and 1.9, the other three 1.3 and 1.0; 23.4 and 44.5 per 20,000. In standard
    errors of the spread between runs: Town02 2.3, Town07 4.5, Town03 2.9, Town06 3.7, the total 6.7. Of the 21 more, Town07 has 35 %,
    Town02 34 %, Town03 20 %, Town06 8 %. Town02: every kind of collision 1.4 times as often, off-road ends the same. Town07: off-road
    ends 0.8 and 4.0, collisions 0.65 and 4.9. Town03: off-road ends 0.8 and 4.4. Failed scenarios do not repeat (of 1,378 failed
    pairs of town and seed 32 fail in a second run). The training's own self-play numbers show nothing: collisions per agent 0.062
    to 0.077 (`k_0117_3000` 0.075), only less speed (5.2 to 5.9 m/s against 5.8 to 6.0) and fewer goals.
  - *Town07's failures happen in jams.* The replay pages of the failed episodes of `k_0129_1000`, `k_0148_1000` and `k_0151_1000` (the
    runs that still have them; CPU jobs 14621, 14622 and 14625; `scripts/jam2_an.py`). When the first infraction of a Town07 episode
    happens, four or more agents (5 to 20) have stood for 20 s or more (below 0.5 m/s, not stopped by an infraction) in 18 of 24
    episodes, nobody in 4; in Town02 in 6 of 69 (nobody in 59), in Town03 in 0 of 15, in Town06 in 0 of 10. The agent of that
    infraction has itself crept below 0.5 m/s for 38 to 291 s before it in 16 of the 24 (7 of 9 off-road ends, 9 of 15 collisions):
    a standing car is not still, it creeps and drifts until it leaves the road or touches a neighbour (all 17 collisions of the first
    two runs with both cars under 1 m/s). The first infraction comes after 465 s in the median, none in the first 150 s. The dev
    PC's control (2,000 scenarios a town with one program and a page of each failed episode; `run_ctl_pages.sh`,
    `scripts/fail_pages_an.py`): `k_0148_1000` 6 failed Town07 episodes, 5 of them with 8 to 15 agents standing; `k_0117_3000` 2, with
    5 and 3 standing: the rare Town07 failures of a self-play-only model are jams too.
  - *The sign in every evaluation: slow episodes.* An episode is slow when its mean speed per agent is more than 5 % below its run's
    median in that town (`details/episode_metrics.csv`; `scripts/town_table.py`, 30 runs). Town07: self-play-only 0.8 to 1.2 % of the
    episodes (four runs of 500 B and 1 T) and 3.1 % (`k_0117_3000`, 300 B); replay runs of 300 B 2.0 (`k_0125_1000`), 3.6
    (`k_0151_1000`), 4.9 to 7.6 (six runs), 10.1 (`k_0148_1000`) and 17.4 % (`k_0130_1000`); of 100 B 2.3 to 17.0 %. A slow Town07 episode
    fails in 2.2 % (self-play-only) and 3.9 % (replay) of the cases, another one in 0.03 and 0.08 %: three quarters of Town07's loss
    is the larger number of slow episodes. 96 to 98 % of them have no infraction, so a count of infractions hardly sees them. (In
    Town02 a crash itself makes the episode slow, the stopped cars block the road: the share says nothing about cause there, except
    for `k_0130_1000` and `k_0148_1000`, 8.3 and 10.8 % against 1.5 to 5.2 %.)
  - *How a jam starts: a car stands at a junction although its road is free.* The same scenarios with nine models and one program
    (dev PC, `run_pages.sh`: Town07 and Town02, 15 scenarios a town and seed, a page of every episode; `scripts/standing_table.py`). A
    standing spell is 20 s or more below 0.5 m/s; the road is free when the agent is not stopped by an infraction, has no red or
    yellow light within 15 m and nobody within 12 m ahead in its corridor.
    | per episode of 600 s, Town07; Town02 | episodes a town | agent-seconds standing with a free road | behind another car | free-road spells, of them to the episode's end | episodes with one of 60 s or more | slow episodes in the run's evaluation |
    |---|---|---|---|---|---|---|
    | `k_0117_3000` (self-play only) | 45 | 16; 11 | 15; 31 | 20, 4; 19, 0 | 4 %; 0 % | 3.1 %; 2.7 % |
    | `k_0122_3000` (self-play only, the dev PC's run) | 30 | 13; 4 | 33; 10 | 15, 1; 4, 0 | 0 %; 0 % | not evaluated |
    | `k_0125_1000` | 30 | 10; 12 | 9; 30 | 6, 0; 13, 2 | 3 %; 0 % | 2.0 %; 4.0 % |
    | `k_0126_3000` | 30 | 48; 9 | 198; 30 | 32, 5; 7, 0 | 3 %; 3 % | 5.1 %; 2.0 % |
    | `k_0127_1000` | 30 | 67; 7 | 100; 22 | 23, 5; 7, 0 | 10 %; 0 % | 5.4 %; 2.2 % |
    | `k_0128_1000` | 30 | 21; 14 | 32; 68 | 15, 0; 12, 0 | 7 %; 3 % | 4.9 %; 5.2 % |
    | `k_0129_1000` (the defaults) | 30 | 44; 15 | 69; 35 | 34, 3; 11, 0 | 13 %; 3 % | 6.4 %; 2.2 % |
    | `k_0130_1000` | 30 | 141; 22 | 415; 110 | 77, 17; 21, 1 | 20 %; 0 % | 17.4 %; 8.3 % |
    | `k_0148_1000` | 45 | 211; 108 | 557; 653 | 118, 21; 81, 6 | 31 %; 13 % | 10.1 %; 10.8 % |

    The local measure and the evaluations' slow share put the runs in nearly the same order. The spells begin at junctions and at
    the same places in every model (in Town07 the stop-sign junction at (-30, -20) and the junctions along x = -80): of the 284 in
    Town07 of the five replay models that stand most, 158 on an open road, 110 at a stop sign, 12 at a green light; 169 begin with
    another standing agent within 10 m, two cars that wait for each other; half are over after 40 s, 51 last to the episode's end
    (the two self-play-only models: 35 spells, 5 to the end). It is the policy's choice: while it stands, its probabilities for the
    longitudinal jerk (-15, -4, 0, +4 m/s^3) are 0.01, 0.10, 0.72 and 0.17 (`k_0148_1000`; `k_0117_3000` 0.00, 0.07, 0.85, 0.08). One
    case: Town07, seed 42, episode 23, agent 3 reaches the junction at (-80, -100) after 8 to 12 s with a car standing 5 m away at a
    right angle; `k_0117_3000`'s creeps through by 20 s and drives for the rest of the episode, `k_0148_1000`'s stops at 16 s and
    stands for 570 s, agent 41 behind it. Only the narrow towns: on Town03 and Town06 (30 episodes each) `k_0148_1000` stands 11 and
    14 agent-seconds, `k_0117_3000` 9 and 11.
  - *It follows no single setting.* `k_0125_1000`, the first good replay run, does not have it (Town07 3 failed episodes, 2.0 % slow),
    nor has `k_0151_1000` (6, 3.6 %); `k_0127_1000`, which differs from `k_0125_1000` only in the red-light rule by lane, has 14 and 5.4 %;
    `k_0129_1000` 7 and 6.4 %, the same with `log_replay_top_speed_covers_log` 6 and 3.6 % (`k_0151_1000`), with hits from behind excused
    as well 11 and 10.1 % (`k_0148_1000`), with the goal paid at the route's end and another scenario after it 6 and 17.4 %
    (`k_0130_1000`), that with the filter's quantile 3 and 7.6 % (`k_0131_1000`). One run per setting cannot tell a setting from a
    seed here: the five self-play-only runs span 0.8 to 3.1 %, the ten replay runs 2.0 to 17.4 %. In nuPlan only `k_0148_1000` stands
    out (scenarios without progress, reactive and non-reactive: 27 and 19; the other replay runs 10 to 19 and 9 to 17; self-play-only
    14 to 26 and 20 to 23; `scripts/nuplan_progress.sh`) and `k_0130_1000` has the fewest (12 and 9): standing in logged scenes and
    standing in self-play do not go together across runs.
  - *Not the cause.* The evaluation's program: `k_0117_3000` with today's program on 2,000 scenarios a town gives Town07 4.513 m/s in
    the median, 3.4 % slow, 2 infractions and Town02 4.899 m/s, 2.4 %, 16, against 4.515, 3.1 %, 1.0 and 4.901, 2.7 %, 15.8 per 2,000
    with its own; `k_0148_1000` 11.3 and 10.1 % slow against 10.1 and 10.8 %. The stop signs: without them (`env.stop_signs_enabled=false`, the same 30 Town07 scenarios) both models stand more
    (`k_0117_3000` 39 agent-seconds against 11, `k_0148_1000` 323 against 231). The mean action: while a car stands, zero jerk is also
    its most probable class (+4 m/s^3 in 8 % of the steps). The evaluation's standstill deadband (a longitudinal jerk under 1.5
    m/s^3 is zeroed at standstill): without it (`env.eval_standstill_jerk_deadband_mps3=0`, the same 30 scenarios a town)
    `k_0148_1000` stands 62 agent-seconds in Town07 (231 with it; spells to the episode's end 2 against 14) and 83 in Town02 (48),
    `k_0117_3000` 6 and 5 (11 and 14): it makes Town07's waiting permanent more often, it does not start it. Red lights: the
    benchmark counts none for any run. Cars stopped by an infraction: under 2 of 50 in the jams, the first car of 1 of 26 jams. Overtaking a queue through the oncoming lane: the replay
    runs keep their lanes more (direction score in Town07 0.573 against 0.530). Fewer self-play samples: `k_0125_1000` and
    `k_0151_1000` have as few. The advantage filter's kept share: 19 to 42 % in runs of 2.0 to 17.4 % slow episodes, without order.
  - *Open.* Town02 (7 of the 21): collisions as in the self-play-only runs, 1.4 times as many. They are not jams (nobody standing in
    59 of 69 failed episodes) and they are slow: in 42 of 63 the slower car is under 0.5 m/s, the faster one at about 1 m/s. On the
    control's 2,000 Town02 scenarios `k_0117_3000` fails in 15 and `k_0148_1000` in 16, and the kind is the same, a moving car hits
    one that hardly moves (the slower car under 0.5 m/s in 15 of 24 and in 18 of 23 colliding pairs, the faster one 2.6 and 1.4 m/s
    in the median, nobody standing in 13 of 15 and 10 of 16 episodes; `scripts/coll_an.py`): what is open is a rate, not another kind
    of failure, and one pair of models on 2,000 scenarios does not show it. Town03
    (4): off-road ends at creeping speed (6 of 9 under 1 m/s through the 5 s before; `k_0129_1000` 6 of its 8 on one lane, 128 near
    (80, 68), cars 2 to 3.4 m long), 0 to 12 per run. Town06 (2): collisions at crossings and off-road ends at speed, no standing.
  - *For a new run.* The share of slow episodes costs nothing (`scripts/town_table.py` reads the evaluation's `episode_metrics.csv`)
    and resolves what the infractions of one evaluation cannot: 50 to 430 slow Town07 episodes against 3 to 16 failed ones. The
    direct measure takes 4 minutes of the dev PC for a model (`run_pages.sh`, `scripts/spells_run.sh`, `scripts/standing_table.py`).
- **The wreck rule and the jams** (2026-12-14, with `k_0169_2000`). That run has the most slow episodes of all sound runs of 300 B:
  21.8 % in Town07 (the most before was `k_0130_1000`'s 17.4 %) and 15.8 % in Town02, almost all of them without an infraction. Yet
  it has the fewest infractions of any run with log replay (30, 141,056 km each): the jams cost speed, not safety so far.
  - *Town02 follows `env.wreck_clear_share`:* 13.4 % (`k_0163_1000`) and 15.8 % (`k_0169_2000`) in the two runs trained with it at 0.75, at
    most 10.8 % (`k_0148_1000`) in the sound 300 B runs without it. *Town07 does not:* 7.6 and 21.8 % with it, 8.1 and 11.4 % in the
    two runs that differ from them in it (and, for `k_0169_2000`, in the seed).
  - *The same 90 scenarios with four models and one program* (6f81515's; Town02 and Town07, seeds 42 to 44, 45 episodes a town;
    `experiments/scratch/run_0169/` on `bernhard-jaeger-kesai`). Agent-seconds standing per episode, with a free road; behind another car:

    | | wreck rule | car's options | Town02 | Town07 |
    |---|---|---|---|---|
    | `k_0162_1000` | no | no | 9; 31 | 141; 285 |
    | `k_0163_1000` | yes | no | 72; 316 | 44; 123 |
    | `k_0168_1000` | no | yes | 24; 108 | 234; 184 |
    | `k_0169_2000` | yes | yes | 146; 447 | 312; 632 |

    Both kinds together, the rule's difference over the 45 scenarios: Town02 +349 +- 146 without and +461 +- 205 with the car's options,
    Town07 -259 +- 166 and +527 +- 282. The three worst episodes hold about half of each sum.
  - *Why it may be so, not shown:* with the rule three in four wrecks leave once an agent has waited within 10 m of them, so waiting
    beside a standing car pays in training. In the evaluation the rule is off and the standing car is mostly another agent that
    waits as well. One training for each combination; what would tell is `k_0169_2000` trained on for a while with the rule off and,
    as the control, with it on, and then the 90 scenarios again.
