# Driving up to 130 km/h on highways

A log, moved out of `AGENTS.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `AGENTS.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `AGENTS.md` is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **Driving up to 130 km/h on highways without losing the other evaluations** (user, 2026-12-08; "as a side I think the policy
  should then not do these evasive manuevers for cars coming from behind anymore on alpasim"). Where it stands at 15:15 that
  day; the details are below from "Why it does not drive faster" on.
  - *Swerving: solved on AlpaSim.* Log replay taught it: 65 % of the highway episodes gave the
    ego a car too slow for the recorded traffic, and a hit from behind counted as its crash. With
    `extensions.log_replay_top_speed_covers_log`, `extensions.log_replay_at_fault_collisions_only` and the driver's
    `CORRECT_COMMANDS=1` AlpaSim's 77 highway scenes score 0.977 instead of 0.805 (1 failed instead of 13). The second setting makes
    self-play 2.5 times less safe (a standing ego is never at fault); with the narrower `extensions.log_replay_excuse_hits_from_behind`
    in its place (`k_0146_1000`) self-play is as safe as before and the highways as good in the stand-in (0.964 with corrected
    commands, 1 failed). Open: its nuPlan reactive score is 0.011 +- 0.005 lower, perhaps by chance. The full run with both
    settings is `k_0148_1000` (job 14328, submitted 2026-12-08 11:30, tree `trees/rear_hits`, without the lighter highway traffic), to
    compare with `k_0129_1000`.
  - *130 km/h: the main cause in log replay is found* (14:00; "The stop at the last goal" below). In replay the last goal of a set counts
    only below 3 m/s (self-play's rule; nuPlan's own replay benchmarks switch it off), so the policy brakes to a stop on the
    highway. With the last goal out of reach the same models drive 100 and 112 km/h where the human drives 112 to 144 (74 and 82).
    The explanation given until then, that it cannot steer at 120, came from a test with that same goal and is withdrawn. On
    Town06 fewer cars (+10 km/h at 100 B samples, +3 at 300 B), nuPlan's comfort bounds (+14 % mean speed) and more pay help,
    none of them to 130; the stop does not matter there (goals far apart). Not the cause: the 0.3 s step, the view, the hidden
    road rows, pedestrians, lights, when a goal pays, too few highway scenes.
  - *Corrected steering* (section 11: an option; the user wants to look for a way without knowledge of the vehicle model later).
    AlpaSim with it on all 400 scenes (jobs 14338 and 14339, `eval_car/corrected.py`): `k_0129_1000` 0.9183 (0.9023, +0.016 +- 0.007),
    of the 77 highway scenes 11 at 0 (16); `k_0146_1000` 0.9306 (0.9117, +0.019 +- 0.007), highways 0.965 and 1 at 0 (0.868 and 7). The
    other 323 scenes hardly change (+0.006 and 0.000). `k_0148_1000` gets one after its training (job 14340).
  - *`k_0148_1000`, the full run with both replay settings, is worse on nuPlan* (training ended 14:36, against `k_0129_1000`): 0.9224 and
    0.9111 (-0.013 +- 0.005, -0.020 +- 0.006): less progress (-0.010, -0.013), more scenarios without any (-0.009, -0.008), more
    speeding (-0.011 both), comfort (-0.011, -0.018). Self-play 95,714 km per infraction (88,970), return 5.16 (5.27), the speed test 94
    km/h (94), no parked car hit. The stand-in's 400 scenes without the correction 0.9326, of the 77 highway ones 7.0 failed (`k_0139_1000`
    0.9001 and 14.0). longest6 v2 70.66 (62.64). **AlpaSim with the corrected steering 0.9630 against 0.9183 (+0.045 +- 0.012), 11 scenes
    at 0 (27)**. For nuPlan two suspects, not told
    apart: the excused hits (`k_0146_1000` lost progress too) and the advantage filter, which kept 10 % of the transitions from 240 B on
    (`k_0129_1000` 22 %) and 4 % at 190 to 196 B. Why so few: one NuRec scene (1877 of the dev PC's store) whose value had run away, 78
    to 92 where an episode earns about 0: the ego stands beside a car, and the log's end pays the critic's own value of the same
    view (`experiments/scratch/filter_0148/probe.sh`). So the two settings do not become defaults together.
  - *`k_0147_1000`, the comfort bounds at 4.05 on all towns, is faster and half as safe* (15:22, against `k_0132_1000`): self-play 145
    infractions, 31,456 km each (72, 58,698), at 7.60 m/s (7.04); Town06's fastest 10 % 102 km/h (92); nuPlan -0.005 +- 0.005 and -0.009
    +- 0.006, with more speeding (-0.005, -0.012); longest6 v2 57.15 (73.62); AlpaSim with the corrected steering 0.9316 (+0.007 +-
    0.013). So the bounds stay at 3.
  - *`k_0151_1000`, the replay car that can keep up at 300 B* (`k_0149_1000`'s setting with 300 B samples; training ended 20:06, against
    `k_0129_1000`). Its advantage filter stayed
    healthy without anything holding the critic's value at a log's end: 25 % kept at the end and never under 20 % (`k_0129_1000` 21 %, at
    its worst 5.5 %), largest |advantage| 17.8, at most 19.4 (19.3, 24.5). nuPlan 0.9382 and 0.9309 (+0.003 +- 0.004, -0.001 +- 0.005;
    `k_0148_1000` with both settings -0.013 and -0.020), self-play 42 infractions, 104,181 km each, 7.29 m/s (49, 88,970, 7.26), return
    5.30 (5.26). Locally (`experiments/scratch/town06_test/after_goal_runs.sh k_0129_1000 k_0151_1000`): the AlpaSim stand-in with
    corrected steering 0.9330 (+0.026 +- 0.012), its 77 highway scenes 0.955 with 2.7 failed (0.826, 10.7; `k_0149_1000` at 100 B 0.942,
    3.7), the other scenes 0.928 (0.926); NuRec's highways: 0.78 of the human's speed after 6 s (0.71), lane changes with a car close
    behind 0.35 an episode (0.50), no hit from behind while driving (6, 0.14 %), other collisions while driving 6 (2); 76 km/h where
    the human drives 112 to 144 (74; the human 123); Town06 93 km/h (94). longest6 v2 65.89 (62.64; `k_0148_1000` 70.66).
    **AlpaSim itself** (21:05, corrected steering, job 14615): 0.9338 (+0.016 +- 0.013), 23 scenes at 0 (27): 14 left the corridor
    to the side, 6 off the road, 3 collisions at fault. Its 77 highway scenes 0.942 with 4 at 0 (0.824 and 11; `k_0149_1000` at 100
    B 0.964 and 2; `k_0148_1000` 0.986 and 0), the other 323 scenes 0.932 with 19 at 0 (0.941 and 16; `k_0148_1000` 0.958 and 11).
    Against `k_0148_1000`, scene by scene: -0.029 +- 0.012 (17 scenes at 0 only here, 5 only there, 6 in both). So the highway
    gain of the car that can keep up holds at 300 B without excusing hits from behind, and nuPlan and self-play keep their scores
    (the best self-play and reactive nuPlan of the replay runs); but it is three quarters of `k_0148_1000`'s gain on the highway
    scenes and none of its gain on the others, so the excused hits (or that run's luck: 2.4 standard errors) are worth 0.03 on
    AlpaSim and cost 0.013 to 0.020 on nuPlan. 300 B brought nothing on AlpaSim over 100 B (`k_0149_1000` 0.9364).
  - *What is left of `k_0151_1000`'s AlpaSim problems* (2026-12-08, 22:00; the user: "I think I first need to be able to understand the
    remaining Alpasim problems of that model"). The page for the user is the Claude artifact "Remaining AlpaSim problems of
    k_0151_1000" (a map and the speeds of each of the 38 scenes that lost score); its sources are in
    `experiments/scratch/alpasim_0151/`: `lib.py` (reads `results-summary.json`, the per-step parquet and the replay pages of an
    evaluation copied to `data/<run>`), `scenes.py`, `speed.py <run>...`, `goals.py`, `goal_check.py`, `export.py`, `artifact/`.
    Of the 0.0662 lost, 23 scenes at 0 cost 0.0575 and 15 scenes that fell behind the human 0.0087.
    - **The run does not hold 130 km/h, and AlpaSim's score cannot show it.** From the per-step metrics of all 400 scenes (the human's
      average: the logged way after the handover over the scored time): where the human averages 120 km/h or more (7 scenes,
      130.3) the ego starts at 128.7 km/h and ends at 87.1 (average 106.5, 0.82 of the human's way), and 4 of the 7 score 1.00, as
      80 % of the way is the full progress score. On the 23 scenes where the human averages 100 km/h or more: 0.87 of the human's
      way and 85 km/h at the end (`k_0149_1000` 0.87 and 86, `k_0148_1000` 0.93 and 88, `k_0129_1000` 0.76 and 75); this run loses 6
      km/h in the first two seconds, `k_0148_1000` holds the handover speed for six. In town the ego is faster than the human: 1.58
      times its way where the human averages 5 to 20 km/h (109 scenes), 1.20 times at 20 to 40 (140 scenes).
    - **The braking is not the goals running out.** The evaluation gives a goal every 5 s of the log and then along the bin's route:
      3 to 10 goals, on highways 4 or 5 with the last one 40 to 210 m past the log's end, so a goal slot empties from second 10 to
      13 on (the pages show an empty slot as a goal at (0, 0); the observation has zeros there, `sim/drive/drive.h`). But the ego
      brakes in the first six seconds with three goals 110 to 550 m ahead (`32be03e4`: 137 to 98 km/h), and in scenes whose three
      slots stay filled to the end (`4a863a41`, `4f779a92`, `a817c74a`, `f7ded74f`). Why it brakes on a free highway is open.
    - **The 23 scenes at 0 by what their replay shows** (a reading, one group a scene): misses a turn 5 (arrives 4 to 12 km/h faster
      than the human, the turn in its goals three seconds ahead); touches the road edge 6 (5 on the inside of a tight right turn at
      12 to 15 km/h, 1 a median's tip at 52 km/h where the human drove 28); slows on the highway and then moves sideways 4 (in 3 a
      replayed car closes in from behind first: `61e73e86` and `4a863a41` leave the corridor, `200c6367` hits a car beside it; the
      evasive manoeuvres for cars from behind follow the slowing); follows the evaluation's goals off the human's line 3 (`0fd06bc3`:
      a goal snapped 3.3 m into the next lane; `cbd87234` and `e6fc5ab4`: the ego has driven the human's whole path in half the time
      and follows the next goal, while the corridor past the path's end is the ray of its last metre); turns wider than the human
      2; stands behind parked cars the human drove around 1 (2 more with partial progress); single cases 2. 5 of the 23 are at 0 in
      all four runs compared (`k_0148_1000`, `k_0129_1000`, `k_0149_1000`), 8 only here.
    - **What holding the speed could gain on AlpaSim:** at most 0.0111 (the 4 highway scenes at 0 and the 6 that fell behind), one
      standard error of a comparison of two runs. The measure that shows it directly is the way against the human on the 23 fast
      scenes and the speed at their end (`speed.py <run>` on any evaluation's `metrics_unprocessed.parquet`).
    - **Which failures are the car's** (22:20; `alpasim_0151/cars.py` on the stand-in's `eval_car/out_c1_k_0151_1000.txt`: three
      starts a scene, the driver's corrected commands as in the evaluation). The stand-in scores 0.9330 with AlpaSim's car (AlpaSim
      itself 0.9338) and fails 19.3 of AlpaSim's 23 scenes a run. The five tight right turns that touch the road edge are the car:
      `232d240e`, `37d660b1`, `a174faed` and `de9db5dc` fail at every start with AlpaSim's car and at none with the training's,
      `268949d2` at one of three and none. The training's car moves its centre along its heading (`sim/drive/drive.h`, "bicycle
      model: arc of length d"), AlpaSim's its rear axle, so on a radius of 5 to 6 m its body passes 0.2 to 0.3 m further inside
      (by geometry, not measured), and the corrected commands do not change that. All else fails with both cars, so it is the
      policy's decision or the evaluation's goals: the 5 missed turns and the 2 wide ones at every start, the median's tip
      (`c5da4975`), the highway scenes, `0fd06bc3` and `e6fc5ab4`. Three scenes fail only with the training's car (`cdf95fd1`,
      `4a863a41`, `a68ad579`), so both cars fail 21.0 scenes a run (training's car 0.9289). Not built or decided: a training car
      that turns about its rear axle; not tested: whether the missed turns pass at the human's speed.
    - **`0fd06bc3`: the scene's map, not the goal builder** (22:55; the user: "If its a bug that is caused by our harness fix it";
      `experiments/scratch/goal_snap/`: `goal_snap.cpp`, `lane_dirs.cpp`, `read_bin.py`, `compare.py`). It is not our harness. The
      scene's bin stores eight lanes, seven of them one chain of 163 m (100, 102, 61, 22, 18, 48, 71), in the direction against
      which every recorded car on them drives (three or more one-second samples against each, none with; stored headings and
      point order agree), and the human drives the chain's centre for its last 6 s. `alpasim_snap_to_lane` takes only lanes that
      point the ego's way, so the goal at 15 s lies on the next lane, 3.25 m to the right, and the policy, which is shown the same
      lanes, drives that lane and leaves the corridor at 12.4 s. *A rule tested and dropped:* a time goal that stays at the logged
      pose when the lane centre found is more than 1.75 m away (a scratch switch in a copy of the bridge, the stand-in with three
      starts). `0fd06bc3` fails as before at every start: the ego drives the same line 3.3 m beside the human whether the goal is
      moved or not. `300465f7`, whose human drives 2.1 m beside a lane centre for 10 s, fails at every start where it passed. Score
      0.9330 to 0.9305, 26 scenes' goals change. Nothing in the tree was changed. *How common:* of the 937 time goals of the 400
      scenes 824 lie within 1 m of the logged pose, 21 two metres or more off and this one alone more than 3 m. Recorded vehicles
      drive with their lane's stored direction in 99.5 % of 68,881 samples; 6 scenes have a lane that two or more vehicles drive
      only against, and the ego drives against a lane for 3 s or more in 6 (`c92137b4` 16 s, `a68ad579` and `5cdc4c2f` 13,
      `0fd06bc3` 6, `1bfad87c` 4, `b44a4a44` 3: the last passes parked cars), of which `0fd06bc3` and `b44a4a44` lose score in
      `k_0151_1000`. The bins are alpasim-training's conversion of NuRec's maps (`convert_eval405.sh` in the bins' folder), which
      this project only reads. *Where the direction comes from: NuRec's data, not the conversion* (23:00; the user: "if
      the problem is neurec that is outside of scope. if it is py123d or 123drive that is something we can fix"; the scene's map
      layers from its USDZ are in `goal_snap/nurec_0fd06bc3/`). The conversion is py123d (USDZ to Arrow) and then 123Drive (Arrow
      to bin). All 137 lanes of the bin run in the point order of NuRec's own record of them (`clipgt/lane.parquet`, matched by
      geometry; bin coordinates are NuRec's minus the manifest's centroid), the chain's eight included; py123d builds a centreline
      from the two rails in the stored order (`_centerline_from_rails`) and NuRec's record has no field for the travel direction
      (`lane_direction` is the manoeuvre). NuRec's second layer, `map.xodr`, has the chain's roads in the same direction (the
      frames differ by 158 degrees for these as for every road), and its lane links agree (`NEXT_LANE` along the chain,
      `RIGHT_LANE` the outer oncoming lane, `LEFT_OPPOSITE_LANE` the ego side's inner lane). NuRec's map there is a road of two
      lanes each way with a solid line between; the recording shows other traffic: all eight vehicles that drive the ego's way,
      the ego among them, move from their side's inner lane over that line onto the chain and stay on its centre (within 0.4 m),
      all six oncoming ones drive the outer oncoming lane, and no vehicle uses the ego side's outer lane. So the traffic was led
      otherwise when the scene was recorded than NuRec's map says (a lane shift such as road works, or a map older than the
      markings; no camera image was looked at). That is NuRec's data and by the user's rule out of scope: nothing to change in
      py123d, 123Drive or this project. Not looked at: how many of the store's 1,739 NuRec training scenes have such lanes.
    - Not checked: whether the policy sees traffic lights in these scenes (the ego often drives ahead of a human who waits); the
      362 scenes with a full score have no replay page, so their goals are not known.
  - *Replay pages of `k_0151_1000`'s training scenes* (2026-12-09; user: "I want to inspect the current log replay training with
    a few dozen html examples [...] make them ~50/50" between nuPlan and NuRec): the dev PC's
    `experiments/k_0151_1000/training_replays/index.html`, 50 pages: nuPlan 12 random and 13 failures, NuRec 17 random and 8
    failures (NuRec has no light states and few failures). Made by `experiments/scratch/training_replays_0151/` (its `README.md`:
    the program of 2026-12-07 ported to commit 19e5317, the run's code, with one pass per dataset and a page kind for a stuck
    ego), which plays the training's replay workers with the final model on the CPU, as a resumed training at learning rate 0
    would. 3,000 episodes per dataset; nuPlan is the dev PC's 200-scenario sample, NuRec all 1,739 train scenes:

    | Per episode | nuPlan | NuRec |
    |---|---|---|
    | steps, metres, goals, return | 64.6, 125, 0.37, 0.225 | 65.9, 244, 0.85, 0.838 |
    | collision (at fault) | 1.33 % (1.00 %) | 0.13 % (0.10 %) |
    | off the road | 0.23 % | 0.07 % |
    | red light counted | 0.07 % | none |
    | truncated at the route's end | 2.8 % | 0.4 % |
    | stuck: within 2 m for 5 s or more while the human drives 15 m or more | 2.5 % | 1.8 % |

    In the six stuck pages the ego stands on a free road while its human drives away; the policy puts on average 0.2 to 11 %
    per step on a positive jerk and the value stays at 2 to 10 (cause not looked into; related: "How a jam starts" below).
    *`nuplan_8_stuck_01_boston`* (user, 2026-12-09: "strange why the policy learned to brake even though it seemed possible to
    reach the goal"; read from the page's own data, no model run) is the sample's scenario 114, the scene of
    `docs/history/log_replay.md`, "The ego that stops on an empty road", and `k_0151_1000` does there what `k_0127_1000` did.
    The goal was in reach: the first of three, 180 m ahead (the other two lie 100 and 215 m past the log's end), which the human
    enters at step 64 of 66 and the ego, 5.6 m ahead of the human at 10.4 m/s, would have entered near step 56. It brakes from
    step 13 on (65, 67 and 96 % on a jerk of -4), abreast of the stop line of the side street on its right (10 m beside it, a
    sign that is not its own; no light, no agent ahead), stands from step 30 at x = 1,136 and puts less than 0.001 % a step on
    a positive jerk. The critic reads 4.69 while it drives, 4.99 while it stands (4.83 to 5.14), and the episode's return is
    0.01: the log's end pays the standing view's own value, so no standing step has an advantage. Not measured for
    `k_0151_1000`: what its critic gives for driving through, and whether it passes without the stop signs in its view as
    `k_0127_1000` did (the scripts are the dev PC's `experiments/scratch/boston_stop/` and `standing_ego/`).
    *`nurec_1_random_05_scene-59a2e98b`* (user, 2026-12-09: "it is strange that the policy slows down on the highway which leads
    to it missing the goal. Can you check if the fault is also the value function here?"; again from the pages' data, no model
    run). The ego starts at 25 m/s, changes one lane to the left at steps 3 to 7, reaches 30 m/s and enters goal 1 at step 19
    (the human at 22). From step 12 it brakes: first 21 m behind a car in the next lane on the right that drives 25 m/s, then
    on, with that car pulling away to 53 m, down to 6.4 m/s at step 59 (85 % a step on holding -2.19 m/s2 at steps 36 to 51),
    and accelerates again in the last six steps. It ends 41 m before goal 2, which the human (26.7 m/s) enters at step 53; from
    step 36 a mean of 15.6 m/s would still have been enough. Nothing asks for it: limit 36 m/s in its row, no light or sign
    within 100 m of its path, no car ahead in its lane; cars pass it on the right at 26 m/s from step 51 on.
    The critic does not charge for it. Goal 1 pays 1 and the value falls from 14.04 to 13.03 (means of six steps; TD residual
    of the step -0.21). After that the value goes against the speed (correlation -0.70, 0.018 per m/s): 13.04 at 21 m/s, 13.37
    at 6 to 9 m/s, residuals of the braking steps 36 to 58 +0.22 in sum (step-to-step sd of the value 0.13). The log's end pays
    12.94, so the pass is worth 13.09 with one goal; with both it would be 1.93 + 0.936 V(end), the same if the value falls by
    1 again. In the 17 random NuRec pages the value changes by -0.97 at a collected goal (9 collections, -1.21 to -0.76), and
    V(start) is the pass's rewards + 0.936 V(end) to within 1.2 (7.5 to 15.0, also where the pass earns nothing); this is the
    only one of the 17 in which the ego collects fewer goals than its human inside the log. Not shown by a page: what makes it
    brake (on record for replay's highways: "The stop at the last goal", `docs/history/log_replay.md`; goal 3, the last, is 380
    m ahead at the end) and what the critic reads for a pass at the human's speed.
    Three counted collisions have boxes that never touch in the last step: two with the partner's logged heading flipping by
    about 180 degrees (known since 2026-12-07, "Collisions without contact"), one with a static object (agent 104 of
    `nuplan_3_collision-without-contact_02_las-vegas`, heading unchanged; not looked into).
    *`nurec_1_random_12_scene-22ab49c5`* (user, 2026-12-09: "Sometimes many cars are missing during the very first frame is
    that a bug?"; from the pages' data and the scene's file, no model run). It is NuRec's scene files, not the page, the packer
    or the simulator. The page shows the ego and 1 car (74 m away) in frame 0 and the ego and 36 cars from frame 1: 35 appear at
    once, 16 of them within 30 m, the nearest 3.0 m beside the ego, most of them parked. The policy's observation is the same:
    1 partner slot filled in frame 0, all 20 from frame 1. In the scene's file (`experiments/log_replay_data/nurec/train_links`,
    the colleague's `bins_2202_130kmh_ndshoulders_stopmark`) 2 of the 49 agents are valid in log frame 0, 32 in frame 1, 36 in
    frame 2 and 37 in frame 3 (first valid frame: 1 for 30 agents, 2 for 4, 3 for 1; an invalid frame's position is 0, 0), and a
    tape takes the log frames 0, 3, 6, ... as they are. It is every NuRec scene looked at: in the 25 NuRec pages (24 scenes)
    frame 0 has 0.9 agents beside the ego and frame 1 has 44.4, 98 % of frame 1's agents are missing in frame 0, and in 12 pages
    the ego is alone; in the 25 nuPlan pages it is 83.6 and 83.1, with 2 % new in frame 1 (tracks that begin). In the four NuRec
    files of `tests/golden/alpasim` the ego alone is valid in log frame 0 and 1, 16, 8 and 9 others from frame 1. AlpaSim itself
    hands its driver the actors at the first tick (3, 20, 8 and 9 in those scenes' `inputs.jsonl.gz`), so the cars were there:
    the conversion starts the tracks one to three frames late. The cause (user, 2026-12-09, pointing to
    `/home/jaeger/ordnung/kesai/py123d_flow` on `jaeger-home`) is one stage before that converter, which copies what py123d returns per frame
    (`loader/extractor.py`, `_extract_objects`): py123d's NuRec parser (`py123d/parser/nurec/nurec_parser.py`,
    `_uniform_grid_us`) starts its 10 Hz grid at the second rig timestamp minus 100 ms, extrapolates the ego to grid times
    outside the recording and gives a track a box only inside the track's own samples. In this scene's archive
    (`/cephfs/data/nurec/sample_set/26.04_release`) the first rig timestamp is 12 ms before the second, so grid frame 0 lies
    88 ms before the recording begins; one of the 62 tracks has a sample by then, 34 more start 1 to 100 ms after it,
    4 by 200 ms and 2 by 201 ms: 1, 35, 39 and 41 tracks alive in frames 0 to 3, which is the file's 2, 32, 36 and 37
    with the ego and the parser's short-track filter. So frame 0 is a frame the recording does not have. Read in the checkouts
    on `jaeger-home`, which may not be the version the files were made with; the numbers fit. The evaluations are not touched
    (AlpaSim reads these files for the map). In training the
    first observation of every NuRec episode shows a road with almost no traffic: 1 step of 66 in a tenth of the replay rows,
    0.03 % of a training's rows; the ego starts on its human's pose, so nothing is hit at the reset. Not done: the count over
    all 1,739 scenes of the store, and a remedy, which is the user's call: the packer could start NuRec's tapes at log frame 2
    (the five logs read have 201 frames and a tape needs 199, so offsets 0 to 2 fit; here frame 2 has 36 of the 37), which needs a new store
    and changes what the NuRec rows train, or py123d's grid starts at the second rig timestamp (one frame fewer, 200 here; the
    same as a tape from log frame 1, here 32 of the 37) and the scenes are converted again. Scripts (the computer
    `jaeger-home`): `experiments/scratch/nurec_first_frame/` (`first_frame_table.py <folder of pages>`, `bin_valid.py <file>`).
    The same 50 pages are the artifact "k_0151_1000 training replays" (https://claude.ai/artifact/7aZEugs3cEGiYQU9GmRiB4,
    private until the user shares it), published from `experiments/scratch/training_replays_0151/artifact/`: a copy whose
    files begin with `<!DOCTYPE html>` and whose index is titled with the run's name. `artifact_check.py` there showed that
    the copy decodes, plays and filters under an artifact-like content security policy and in a frame sandboxed to
    `allow-scripts`.
  - *`k_0149_1000`, the replay car that can keep up alone, every collision counted* (training ended 16:23, against `k_0132_1000`): nuPlan 0.9352
    and 0.9288 (+0.004 +- 0.004, -0.002 +- 0.006), self-play 110 infractions, 38,337 km each (72, 58,698), return 4.48, Town06 96 km/h (92). NuRec's highways: 0.79 of the human's speed after 6 s
    (0.69), lane changes with a car close behind 0.33 an episode (0.47; `k_0146_1000` with both settings 0.05). The stand-in's 77 highway
    scenes with corrected steering 0.942, 3.7 failed (0.899, 5.0; `k_0146_1000` 0.964, 1.0).
    **AlpaSim itself** (17:26, corrected steering): 0.9364 (`k_0132_1000` 0.9248, `k_0146_1000` 0.9306), the 77 highway scenes 0.964 and 2 at 0
    (0.901 and 5; 0.965 and 1). So at 100 B the car that can keep up brings the highway gain alone, without excusing hits from behind;
    `k_0151_1000` shows whether that holds at 300 B. longest6 v2 65.21 (73.62).
  - *`k_0150_1000`, the same with parking goals, failed, and shows that they work on highways* (16:30). NuRec's highways: 121 km/h where the
    human drives 112 to 144 (123; `k_0149_1000` 78), hit from behind 0.09 %. But the critic ran away in log replay: largest |advantage|
    447 (15), 0.7 % of the transitions kept, return -0.34, nuPlan 0.7773 and 0.7595. Not the route's end: the log's end. A scene's value is
    the rewards of a pass plus 0.936 (gamma^66) times the critic's own value of the last observation, and where that is more than
    1.068 times the first one's, it grows without end. That holds for 44 % of NuRec's scenes (`k_0149_1000` 11 %, slow ones with
    little reward): an ego that drives on past its goals ends a log fast and with goals ahead, where it used to brake. Scene 202:
    2,174 for a pass that earns 2.7 (`filter_0148/value_ends.py`, `loop_gain.py`). The same weakness as `k_0148_1000`'s scene 1877.
    A cap on the value paid at a log's end (10) was proposed and refused (section 11).
  - *What a log's end is worth* (2026-12-08 18:50; user: "This is want to understand better"). A log has 20 s, gamma 0.999 looks 300 s ahead:
    V(start) = the rewards of a pass + 0.936 V(last view). The simulator masks that last view (no step follows it), so the critic is never
    trained on it. In self-play other episodes drive on from such views; no ego ever drives past a log's end, so nothing corrects the
    guess. It settles at "like this forever" (a pass's rewards / 0.064), or grows without end where the last view looks 7 % better than
    the first. NuRec's highway scenes (`filter_0148/end_views.py`; rewards as the critic sees them, a goal is 0.69): `k_0129_1000` a pass
    earns 1.18, forever 18.4, value 17.7; `k_0150_1000` 1.51, 23.6 (at most 35.5), value 152 in the median and 2,195 at most, above "forever"
    in every scene. `k_0150_1000` parted from `k_0149_1000` at 3 B samples (largest |advantage| 7.1 against 5.3, at 5 B 12.6 against 5.5).
    Milder in the runs before: self-play alone ends with 16, `k_0129_1000` 19.5, `k_0148_1000` up to 30 (6 % kept), `k_0124_1000` 35 (7 %).
    PufferDrive marks no terminal at a log's end either, so its next episode's first view follows, with gamma 0.98 (5 s for logs of 9).
    *Tested on the dev PC* (`experiments/scratch/log_end/`; `arm.sh`, `standing.py`): `k_0150_1000`'s setting from scratch, 200 epochs (0.84 B
    samples), one seed each, so self-play has hardly begun to learn and only the replay rows say something. Four rules for a replay
    episode's end: today's; *another scene follows* (the agent's idea: a log's end pays gamma times the mean value of the replay episodes'
    first views, a route's end its goal and the same; since 2026-12-08 `extensions.log_replay_end_value=next_scene`); *every end a
    terminal* (the user's idea: "Couldn't we just generally terminate instead of truncate when either the time limit is exceeded or the
    final goal is reached"; no new code: `train.use_value_bootstrapping=false extensions.log_replay_truncate_at_route_end=false`,
    self-play's time limit included); and the last with the replay goals 20 to 60 m apart.
    | after 200 epochs | today's rule | another scene follows | every end a terminal | the same, goals 20 to 60 m |
    |---|---|---|---|---|
    | largest advantage (5 at epoch 30), transitions kept | 14.4, 22 % | 6.7, 32 % | 6.2, 15 % | 13.8, 15 % |
    | value of a highway scene's first view, median and largest | 7.3, 20 | 2.7, 4 | 1.9, 3 | 13.0, 19 |
    | nuPlan passes with an infraction | 17.4 % | 3.7 % | 7.1 % | 13.3 % (6.6 % in the last 5 s) |
    | passes of NuRec's highway scenes with an infraction | 11.7 % | 18.3 % | 19.3 % | 12.3 % |
    | speed where the human drives 112 to 144 km/h (123) | 116 | 112 | 119 | 124 |
    | nuPlan passes in which no goal is reached | 70 % | 70 % | 71 % | 6 % |
    | nuPlan passes in which the ego stands (under a fifth of the human's way, the human driving more than 20 m) | 3.4 % | 10.4 % | 8.8 % | 0.8 % |
    | the ego's way against the human's in nuPlan, by the human's way (20 to 50 m, ..., over 200 m) | 0.9 to 1.0 | 0.8 to 1.0 | 0.8 to 1.1 | 1.8 to 2.3 |

    What it shows. (1) All three bounded rules keep the values bounded; the critic even reads the time left from a replay scene (median
    value along a highway scene with close goals: 13.0, 11.2, 9.3, 7.1, 4.8, 2.5, 1.0). (2) With a bounded rule nothing after a log
    depends on how the ego ends it, so progress towards a goal that the log does not reach pays nothing: the replay goals are 35 to 350
    m apart and the human drives 110 to 130 m in a nuPlan log, so 70 % of the passes reach none, and the ego stands in 9 to 10 % of
    them against 3 % (in a few scenes: 15 and 11 of 143 against 6; most where the human drives 50 to 100 m, 18 and 12 % against 4 %).
    The agent's first reading, "the rest learns faster", was wrong in part: fewer nuPlan infractions also because of less driving. Why
    standing pays: without a goal, driving costs more than it brings. `k_0127_1000`'s replay passes at its end: velocity +0.036 a pass,
    overspeed -0.065, lane centre -0.034, comfort -0.009, lane alignment -0.006 (goals +0.40). (3) Goals within reach remove the
    standing (0.8 %) and bring the highway speed to the human's, but the ego then races in town: 2.2 times the human's way, and half of
    its nuPlan infractions in a log's last 5 s. A goal every 40 m pays 25 goals a km (35 to 350 m: 5; self-play 2.85), far more than
    the overspeed penalty costs, and the replay routes go on long after the place where the human's log ends (the route's end ends 6 %
    of the episodes even then).
    *How CaRL does it on nuPlan* (asked by the user; `/home/jaeger/ordnung/internal/CaRL/nuPlan/carl_nuplan/planning/gym`): the reward
    is progress, paid at every step, the share of the human's logged path that the ego newly covered (`calculate_route_completion_human`,
    at most 1 over an episode, times the soft penalties, times 100), so it never pays more than the human's way; the log's end is a
    terminal (`termination or not is_simulation_running`; its PPO adds no value at any end); and the value head alone gets four
    more inputs, remaining time, remaining progress, comfort and time-to-collision score (`_add_value_measurements`); gamma 0.99.
    *The remaining time for the critic* (the user: "We could add the remaining time as a value measurement for the critic as is done in
    CaRL?"; built 20:10 as `env.critic_time_left`, off by default: two columns for the value head alone, `sim/README.md` "The time left
    for the value head"). A fifth arm, every end a terminal with the time left (`all_terminal_time_left`; without the option the tree
    with it trains the fourth column's twin bit for bit): in replay nothing changes that one seed can show, as the critic reads a
    scene's time left already: largest advantage 5.9 and 18 % kept (6.2, 15 %), nuPlan passes with an infraction 6.6 % (7.1 %), NuRec's
    highway passes 15.1 % (19.3 %), no goal in 71 % (71 %), the ego stands in 10.3 % (8.8 %), 116 km/h where the human drives 123
    (119). The critic's explained variance is 0.87 in the last 50 epochs against 0.84 (today's rule 0.97). What the option costs in
    speed is not measured (the dev PC was busy).
    *Finite episodes in self-play* (the user: "Why can't we have finite episodes for both?"): they can, the time limit of 1,200 steps
    is the end and `train.use_value_bootstrapping=false` makes it one (the agent's objection was about a final goal, which self-play
    does not need); an early reset (more than 40 % of an environment's agents out) then ends an episode before its time without a
    word to the critic. **Measured: with no value at any end, self-play learns to stand first and then to drive several times more
    slowly** (cluster jobs 14623 and 14624, one GPU each on `rtx-01`, self-play only, 14.3 B samples, seed 1000, the trainer of
    `k_0151_1000`; `experiments/scratch/finite_episodes/one.sbatch`, `compare.py`):
    | samples | today's rule (`fin_base_1000`): episode length, m/s, goals an episode, return | no value at any end (`fin_terminal_1000`) |
    |---|---|---|
    | 0.5 B | 13 steps, 1.36, 0.006, -0.40 | 629 steps, 0.22, 0.014, -0.60 |
    | 2 B | 22, 1.62, 0.008, -0.32 | 1,099, 0.28, 0.035, -0.43 |
    | 5 B | 561, 2.01, 0.45, +0.10 | 1,197, 0.46, 0.056, -0.20 |
    | 10 B | 1,053, 3.06, 2.21, +1.56 | 1,197, 0.89, 0.110, -0.06 |
    | 14.3 B | 1,185, 3.87, 3.01, +2.29 | 1,200, 1.13, 0.165, +0.03 |

    Not a trap, its goals rise all the way, but at 14.3 B it is where today's rule is at 4.3 B, and its critic explains 0.70 to 0.90
    of the returns against 0.93 to 0.97. The two runs differ in the early reset, not in the time limit: until today's rule drives
    (3 B) its episodes end after 13 to 190 of the 1,200 steps, each by an early reset, which pays the critic's value of the last view
    or, without it, nothing; no episode reaches the time limit before the agents drive. Why that makes the agents stand is not
    shown yet. *The two ends told apart* (jobs 14629 to 14631 on `rtx-01`, 21:05 to 21:57): the same training with
    a scratch build (`experiments/scratch/finite_episodes/programs_limit`, from `build.sbatch`: the clone's commit dfd55f4 with the
    dev PC's two uncommitted options and `time_limit_terminal_patch.py`; without the switch it trains `fin_base_1000`'s first 30
    epochs to the same numbers, `fin_check_1000`, `same.py`). The switch `SPC_TIME_LIMIT_TERMINAL` makes the simulator end an
    episode at its time limit with a terminal for every agent, so the trainer adds no value there, while an early reset stays a
    truncation with the critic's value: the user's wording ("terminate instead of truncate when either the time limit is exceeded
    or the final goal is reached") without the early reset. `fin_limit_1000` (the switch), `fin_limit_tl_1000` (the switch and
    `env.critic_time_left=true`), `fin_terminal_tl_1000` (no value at any end, with the time left).
    **Measured: a time limit that is a terminal costs self-play nothing; the value at an early reset is what the learning needs**
    (episode length, m/s, goals an episode, return; today's rule is the table above):
    | samples | today's rule | the time limit a terminal (`fin_limit_1000`) | the same with the time left (`fin_limit_tl_1000`) | no value at any end, with the time left (`fin_terminal_tl_1000`) |
    |---|---|---|---|---|
    | 2 B | 22 steps, 1.62, 0.008, -0.32 | 19, 1.67, 0.008, -0.35 | 33, 1.45, 0.012, -0.33 | 1,084, 0.29, 0.040, -0.38 |
    | 5 B | 561, 2.01, 0.45, +0.10 | 633, 1.41, 0.33, +0.05 | 660, 1.60, 0.50, +0.15 | 1,130, 0.66, 0.067, -0.24 |
    | 10 B | 1,053, 3.06, 2.21, +1.56 | 1,138, 3.32, 2.46, +1.72 | 1,129, 3.13, 2.12, +1.38 | 1,127, 1.07, 0.169, -0.02 |
    | 14.3 B | 1,185, 3.87, 3.01, +2.29 | 1,173, 3.96, 2.99, +2.22 | 1,169, 3.64, 2.90, +2.13 | 1,172, 1.42, 0.345, +0.14 |

    With the time limit a terminal and the early reset still a truncation, self-play ends where today's rule ends (2.99 goals an
    episode against 3.01, 3.96 m/s against 3.87; one seed each, differences of this size are not told apart). The time left as an
    input of the critic changes nothing measurable there (2.90 goals) and doubles the goals of the rule without any value (0.345
    against 0.165), far from closing the gap. So a finite episode is possible in self-play in this form, and what cannot be dropped
    is the value at an early reset. With the local replay arm below (`near_log_limit`) it is the one finite-episode rule tested
    that neither makes the replay ego stand nor slows self-play. Not measured: a full run with its evaluations, a second seed,
    the speed cost of `env.critic_time_left`. On hold by the user's word of 2026-12-08 (section 11) until a benefit can be measured.
    **The full run is submitted** (2026-12-08 23:20; the user the same evening: "Since there are idle gpus just do the full run
    with both you mentioned"): `k_0153_1000`, job 14642, runs on `rtx-01` since 23:31, after the check job 14641 (`afterok`;
    15 min on `rtx-01`: 0 warnings, the suite passed, three epochs trained). It is `k_0151_1000`'s command
    with `near_log_limit`'s six settings (section 9.2), from the scratch tree `experiments/scratch/trees/finite` (commit dfd55f4
    and the dev PC's working tree as `experiments/scratch/finite_run/tree.patch`, the 63 changed files checked by sha256;
    `submit.sh` and `check.sbatch` beside it). The two scratch switches are keys now, `env.time_limit_terminal` and
    `extensions.log_replay_route_ends_with_log` (section 4.2); on the dev PC the keys train the switches' numbers (the arm's
    first 8 epochs: 9 numbers an epoch equal, `experiments/scratch/finite_run/same_local.sh`), and `config_validate` refuses
    the time limit as a terminal together with the truncation at the route's end and `last_view`, which would leave the goal
    there unpaid. The check job builds the tree, runs its suite and trains the run's settings for three epochs on one GPU.
    *Trained* (2026-12-09 03:05, 3 h 34 min, 300 B samples). In the job ran nuPlan reactive 0.9142 and non-reactive 0.8871
    (`k_0151_1000` 0.9382 and 0.9309) and longest6 v2, 65.54 (65.89; all 108 route runs, on 7 GPUs). Self-play and AlpaSim
    failed there at once and the job ended with exit code 1: `submit.sh` left out what a run on a 7-GPU node needs in the
    submitting shell, `EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 2_eval_selfplay.sh" GPUS_PER_NODE=7`,
    with longest6 v2 and AlpaSim as jobs of their own in `dev` (`afterok`), as `k_0151_1000` was submitted; without them the
    job starts self-play with 8 ranks on 7 GPUs and AlpaSim has no topology for 7 GPUs. The two were submitted again at 03:22
    from the tree's `eval/` (`finite_run/submit_missing_evals.sh`): self-play on 7 shards, job 14657, and AlpaSim, job 14658
    (both ended at 03:56 with exit code 0).
    **Result: it holds the human's speed on AlpaSim's highways and hurries everywhere else** (2026-12-09 04:10; one seed;
    `k_0153_1000` against `k_0151_1000`, the same seed and node type).
    *The measure named beforehand:* on AlpaSim's 23 scenes whose human averages 100 km/h or more the ego drives 1.005 times
    the human's way (0.868): 116, 118 and 119 km/h at 5, 10 and 15 s after the handover where the human averages 116.5 (105,
    101 and 93), and one of them loses score instead of six. The 77 highway scenes score 0.987 (0.942, +0.045 +- 0.029; one
    below 1 instead of ten); the ego's way is 1.05 times the human's (0.94) (`alpasim_0151/speed.py`, data in
    `alpasim_0151/data/k_0153_1000`).
    *What it costs:* the other 323 AlpaSim scenes 0.926 (0.932, -0.006 +- 0.016) with the ego at 1.41 times the human's way
    (1.23) and 36 to 39 km/h where the human averages 26 (31 to 34); AlpaSim as a whole 0.9376 (0.9338, +0.004 +- 0.014) with
    5.3 km per at-fault incident (8.9), a collision in 5.3 % of the scenes (3.3 %), 24 scenes at 0 (23; 8 the same).
    nuPlan reactive 0.9142 (0.9382, -0.024 +- 0.006) and non-reactive 0.8871 (0.9309, -0.044 +- 0.007; paired over the 1,118
    scenarios, `finite_run/nuplan/compare.py`): in the reactive run 161 scenarios break the speed limit (94), 29 the
    driving direction (10), 67 the time to collision (44), 25 have an at-fault collision (13), while the progress along the
    expert's route rises from 0.927 to 0.941; with the old run's driving direction the new one would score 0.009 more, with
    its speed limit 0.009, its collisions 0.004. Self-play: 153 infractions in 4.76 M km, 31,143 km per infraction (42 in
    4.38 M km, 104,181), at 7.94 m/s (7.29) and 44.5 goals an episode (40.2). longest6 v2 65.54 (65.89), route completion 87.5
    (83.6), 0.36 collisions with vehicles per km (0.18).
    *What it does not say:* which of the six settings makes the policy hurry. The run changed three things at once (parking
    goals in self-play and the last goal at any speed in replay; the time limit as a terminal with the route's end at the
    log's end; replay goals 20 to 60 m apart in place of 35 to 350), and no full run has one of them alone.
    *What the local arms say about the hurry: the close goals are part of it* (04:10; the table of eight arms below and one
    more, `far_log_limit`: `near_log_limit` with the default spacing of 35 to 350 m, `log_end/arm_far_log_limit.txt`; one
    seed, 0.84 B samples). Every arm with goals 20 to 60 m apart drives 1.15 to 1.53 times the human's way and every arm
    with the default spacing whose route goes on past the log 0.95 to 0.97, whatever follows the log's end, so the reading
    given below with the table (only being late costs) does not explain it: `near_log_as_now` and `near_log_next_scene` pay
    a value at the log's end and hurry as much. `far_log_limit` lies between: 1.03 times the human's way in sum and 1.09 in
    the median (`near_log_limit` 1.15 and 1.15, today's rule 0.97 and 0.97), 1.13 goals a pass (3.45), infractions in 3.3 %
    of all passes (2.8 %; today's rule 17.4 %), the route's end reached in 80.9 % (92.8 %) at 32 km/h where the human drives
    23 (30), 115 km/h on NuRec's highways where the human drives 123 (118; today's rule 116), and it stands in 3.4 % of the
    passes (0.0 %; today's rule 3.0 %). So the default spacing takes away a third (median) to two thirds (sum) of the
    hurry and keeps the few infractions, and brings back the standing passes of today's rule. Not known: whether that is enough for nuPlan's and
    self-play's scores, which only a full run shows, and what the remaining 0.06 to 0.12 against today's rule is.
    **Closed: a failure, and the options are removed** (2026-12-09 12:00; user: "so 153 was a failure. [...] remove the code that
    is not needed anymore afterward I will commit"). `k_0153_1000` holds the human's speed on highways and loses score in
    nuPlan and self-play, so nothing of it is a default, and the four options of this work are out of the tree:
    `extensions.log_replay_end_value`, `env.critic_time_left`, `env.time_limit_terminal` and
    `extensions.log_replay_route_ends_with_log` (section 11 has what stays and where the removed code is; every arm and run
    named in this entry trained with code that is in that patch and no longer in the tree). Not run: the finite rule with the
    default goal spacing (`far_log_limit`) as a full run. Open as before: a policy that holds 130 km/h on highways without
    losing score elsewhere.
    *What pays progress in a finite replay episode without paying for racing: goals only as far as the human's log goes* (CaRL's
    rule in goals; a scratch test, `experiments/scratch/log_goals/`: a copy of the tree in which `SPC_ROUTE_ENDS_WITH_LOG` ends a tape
    environment's route at the point closest to the logged ego's last pose, unless the human covers less than 15 m of it). On the
    dev PC's nuPlan scenes the human covers 73 m of the route in the median (5 % none, 95 % 230 m; under 15 m in 27 %), and the
    route goes on for 272 m beyond the log's end in the median. Three more arms with it and goals 20 to 60 m apart, 200 epochs
    each as above. Every nuPlan pass by its end, on one scale for all eight arms (`log_end/passes.py`; the first five columns are
    shares of the 5,640 passes of the 137 scenes in which the human drives more than 20 m, "stands" as above; the infractions of
    the first table counted a route's end that is a terminal as one):
    | arm | stands | drives to the log's end | reaches the route's end | infraction | infraction, all 8,000 passes | ego's way / human's in the same rows | highway km/h (human 123) | largest advantage, kept |
    |---|---|---|---|---|---|---|---|---|
    | today's rule (`as_now`) | 3.0 % | 86.6 % | 1.2 % | 9.2 % | 17.4 % | 0.97 | 116 | 14.4, 22 % |
    | another scene follows (`next_scene`) | 9.7 % | 85.5 % | 2.0 % | 2.8 % | 3.6 % | 0.95 | 112 | 6.7, 32 % |
    | every end a terminal (`all_terminal`) | 8.3 % | 86.5 % | 2.0 % | 3.2 % | 5.0 % | 0.95 | 119 | 6.2, 15 % |
    | the same with the time left (`all_terminal_time_left`) | 9.6 % | 85.5 % | 1.9 % | 2.9 % | 4.6 % | 0.95 | 116 | 5.9, 18 % |
    | every end a terminal, goals 20 to 60 m (`all_terminal_near`) | 0.7 % | 86.5 % | 7.6 % | 5.2 % | 6.6 % | 1.53 | 124 | 13.8, 15 % |
    | the same, the route ends with the log (`near_log_terminal`) | 0.7 % | 6.0 % | 91.2 % | 2.2 % | 2.8 % | 1.17 | 117 | 13.0, 13 % |
    | another scene follows, goals 20 to 60 m, route ends with the log (`near_log_next_scene`) | 2.2 % | 13.3 % | 83.4 % | 1.1 % | 1.1 % | 1.18 | 122 | 37.3, 15 % |
    | today's rule, goals 20 to 60 m, route ends with the log (`near_log_as_now`) | 0.7 % | 15.4 % | 82.1 % | 1.8 % | 7.2 % | 1.17 | 121 | 58.3, 13 % |

    What it shows (one seed, 0.84 B samples). (1) With goals as far as the human goes the ego neither stands (0.7 to 2.2 %) nor
    races (1.17 times the human's way against 1.53), reaches the human's last position in 82 to 91 % of the passes and keeps the
    highway speed (117 to 122 km/h). It is 17 % faster than the human (the agent's reading, not tested: a goal that the log's end
    cuts off pays nothing, so being late costs and being early does not) and passes its last goal at 31 to 37 km/h where the human
    drives 23. (2) nuPlan's infractions fall to 1 to 3 % of all passes from 17 % with a bounded rule (7 % with today's). Today's
    rule loses them where the human waits: in the 47 scenes in which the human drives less than 20 m its ego has an infraction in
    25 % of the passes (21 % with the close goals) and moves more than 5 m in 53 to 79 % of them; with every bounded rule 0.7 to
    1.7 % and 26 to 35 %. Ten more scenes never see a full pass under today's rule (91 % infractions; bounded 3 to 49 %). Which
    infractions, and why the value at a log's end makes the ego drive off, is not looked at yet. (3) Only the terminal
    keeps the values small: highway scenes' first view 12 for passes that earn 8.4 (`near_log_terminal`), 36 with another scene
    following (16 passes' worth, as it should) and 42, at most 77, with today's rule, where the route's end pays the critic's own
    value of a view it is never trained on. NuRec's highway passes with an infraction: 8.9 % (`near_log_next_scene`), 9.7 %
    (`near_log_as_now`), for `near_log_terminal` not separated from the route's ends yet (today's rule with far goals 11.7 %).
    *Only the time limit a terminal* (`near_log_limit`, 21:13: the arm `near_log_terminal` with the switch above in place of
    `train.use_value_bootstrapping=false`, `log_goals/arm/limit.sh`): replay stays finite, as a log's end is its time limit, and
    self-play keeps the early reset's value. Replay as `near_log_terminal`: the ego stands in 0.0 % of the passes, reaches the
    route's end in 92.8 %, infractions 1.6 % (2.8 % of all passes), 1.15 times the human's way, 118 km/h on the highways, largest
    advantage 14.1 with 20 % kept. Self-play as today's rule and not as the terminal arms (epochs 181 to 200): episodes of 78
    steps at 1.06 m/s, return -0.29 (`as_now` 79, 1.07, -0.29; `near_log_terminal` 1,122 steps at 0.06 m/s, -0.76; `all_terminal`
    1,158, 0.17, -0.57). What 0.84 B samples cannot show is the stage in which self-play's episodes reach their time limit: the
    cluster's `fin_limit_1000`.
    For `k_0152_1000` as approved (`next_scene` with far goals): that rule tripled the standing passes in this test (9.7 % against
    3.0 %), so the agent proposed to hold the run until these arms are in; the user then dropped the next-scene idea and the run
    (section 11). Whether standing in a log carries over to self-play is
    not known: several runs trained with log replay stand in self-play with a free road in front of them, and jams form behind them
    (this section, "Why the log-replay runs are half as safe in self-play"; `experiments/scratch/selfplay_loss/README.md`), but
    that follows no single setting, and across runs the nuPlan scenarios without progress and the standing in self-play do not go
    together. `k_0151_1000` is like the self-play-only runs there: 3.6 % of its Town07 episodes and 4.0 % of its Town02 episodes are
    more than 5 % slower than its median (`k_0129_1000` 6.3 and 2.2 %, `k_0148_1000` 10.1 and 10.8 %, `k_0117_3000` 3.0 and 2.7 %).
  - *If parking goals work:* try the highway scenes eight times as often again (`k_0144_1000`'s store,
    `experiments/log_replay_store_nuplan_nurec_highway8`, 70 GB, stays for it): that run practised braking for the last goal, and hits
    cost it nothing.
  - *Proposed to delete, not approved* (sizes of 2026-12-08, 18:10; the account has 1.85 of 5.5 TB in use): the replay pages of the cluster's
    self-play evaluations (`k_*/eval/selfplay_*/*/obs_html`, 1.09 TB of `experiments/`'s 1.40, about 620 MB a page, 20 runs since
    `k_0127_1000`) except `k_0129_1000`'s and `k_0148_1000`'s; `experiments/scratch/trees/*` (11 GB; committed and pulled as 19e5317, save
    each tree's changed sources first; `rear_hits`, the code `k_0148_1000` trained with, stays until `k_0151_1000` is judged) and
    `experiments/scratch/town06_test/programs*` (0.4 GB). Dev PC: the pages in the copies of `k_0127_1000` and `k_0128_1000` (59 GB).
