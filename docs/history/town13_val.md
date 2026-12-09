# CARLA Town13 validation

The log of setting up the Town13 validation evaluation (2026-12-09). What is true now is in `eval/README.md`
("CARLA Town13 validation"), `maps/README.md` ("Town13") and `src/cosim/README.md` ("Town13"). "The dev PC" in this
file is the computer the work was done on, `jaeger-home`: the scratch files named here are on its disk.

## The request

User, 2026-12-09: "I would like to setup an eval with Town13 validation benchmark (which should be in the CaRL or
closed-loop training benchmark routes_validation.xml). The benchmark should be 20 routes, which I think should all run
in parallel if possible since they are long. For the teacher we should be able to use similar or the same setup as for
longest6v2 as this is the same eval code with different route files. Can you set this up?"

## What the benchmark is

`routes_validation.xml` of Leaderboard 2.0: 20 routes with ids 0 to 19, all on Town13, with scenarios and weather.
The file is the same (md5 `1e149f17046709687185fb5610a4aafa`) in CaRL's `custom_leaderboard` and
`original_leaderboard`, in carla_garage, and on the cluster
(`/cephfs/home/bjaeger/CaRL/CARLA/original_leaderboard/leaderboard/data/routes_validation.xml`). Routes 10 to 19 have
the waypoints of routes 0 to 9 with other scenarios. The cluster's CARLA 0.9.15 has Town13.

## Why it is more than another routes file

The longest6 v2 job runs any Leaderboard 2.0 routes file, but the policy server needs four things per town, and
Town13 had none of them:

1. **A map bin.** The reference's maps are Town01 to Town07 and Town10HD. Made on the dev PC with the reference's
   pipeline (py123d 0.7.0, then 123Drive 0.3.2's `bin_factory`): `maps/README.md` has the commands. 858 MB, so it
   lives in `experiments/carla_large_maps/` of the project folder, uploaded on 2026-12-09 with a `SOURCE.txt` (the
   cluster's md5 equals the dev PC's). 123Drive's own environment had py123d 0.6.0, which failed on 0.7.0's maps
   ("5 is not a valid LaneType"), so `bin_factory` ran with py123d's interpreter. Town01 through the same commands
   differs from `maps/carla/opendrive__Town01.bin` in one heading (by 2 pi) and in the 36 stop lines (up to 9 mm).
2. **A town offset.** The pipeline centres a map on the mean of its lane centre-line points (123Drive
   `_compute_centroid`): (1100.98, -2642.11, 164.79) for Town13 in OpenDRIVE's frame. So tx, ty = -1100.98, 2642.11,
   and the bin is 164.79 m lower than CARLA, which the reference's height check (5 m) would refuse: the table got a
   tz, and the check is taken against it. Checked before any CARLA run: every waypoint of the 20 routes lies within
   0.13 m of a lane of the bin and 0.11 m of its height (`experiments/scratch/town13_eval/scripts/check_town13_fit.py`
   on the dev PC).
3. **Lane searches that do not scan the town.** 127,700 lane segments: the calibration's four passes over the town's
   waypoints would take six minutes at every route start (0.7 ms a waypoint and pass, measured on the dev PC). The
   grid of `cosim_segment_grid.hpp` gives the scans' exact results; Town13's four passes over 127,700 points take
   0.33 s.
4. **A shadow env without the neighbour cache.** Town13's road grid has 280,559 entries; the simulator's cache
   indexes them with 16 bits and refuses the map. The grid's other limits hold: 5.2 M cells of 100 M, at most 14
   entries in a cell of 64, 32,776 road elements of 65,535 (the same script).

## What was checked without CARLA

- The two new C++ tests (`test_cosim_segment_grid`, `test_cosim_bridge`) were compiled with the dev PC's system
  g++ 15.2 and the project's warning flags and pass; three deliberate faults in the grid (a ring too few, no tie
  rule, a radius 4 m short) each fail `test_cosim_segment_grid`.
- The job script's Town13 cases, the site script and the report: `eval/tests/spc/test_carla_v2_job.py`,
  `test_site_scripts.py`, `test_wandb_report.py`, 116 passed on the dev PC.

## On the cluster: the build, the suite and the first try-out

The uncommitted tree went to `experiments/scratch/trees/town13_eval` (with links to the project's `toolchain` and
`experiments/carla_large_maps`), the model of `k_0151_1000` as a copy to `experiments/scratch/town13_tryout/k_0151_1000`
(`final_model.safetensors`, `config.yaml`, `config_full.yaml`), so that a try-out writes nothing into the run.

- **Job 14722** (`tools/cluster_build_test.sbatch` on `rtx-01`): 372 of 372 build steps without a warning; 108 of 109
  tests passed, among them `test_cosim_bridge`, `test_cosim_segment_grid` and `test_cosim_shadow` (Town01's goldens
  with the neighbour cache off). The one failure, `test_wandb_run_data` (the five designs' settings against
  `tests/golden/wandb/*.config.json`), is not of this work: another session changed `src/config/trainer_config.cpp`
  at 17:46 and the goldens at 17:47, and the copy of the tree caught the code without the goldens.
- **Job 14723**, the first try-out: routes 0 and 3, seed 0, two workers on one GPU of `rtx-01` (`RUN_DIR=<the copy>
  SEEDS=0 ROUTE_SUBSET="0 3" WORKERS=2 sbatch -w rtx-01 -p dev --ntasks=1 --cpus-per-task=32 --mem=96G --gres=gpu:1
  --wrap="bash scripts/kesai/8_eval_town13_val.sh"` from the tree's `eval/`). It ran to its end in 12 min: results
  table, replay pages of the two failed routes, tidying.
  - The world and the agent are up within a minute. The server printed "bin offset calibrated against CARLA lanes:
    shift (-0.00, +0.00) m, z -164.79 m, median lane residual 0.00 -> 0.00 m" and "1064 CARLA trigger volumes replace
    the bin's (traffic elements 2457 -> 3521)"; CARLA lists 1,138 traffic lights.
  - Pace 0.97 and 1.09 times real time. Memory of a route run: CARLA 3.9 to 5.7 GB, the policy server 1.85 GB, the
    evaluator 1.6 GB. CPU: CARLA 108 %, the evaluator 61 %, the server 16 % of a core.
  - **Route 0: DS 0.06.** It starts with ParkingExit and never left the parking lane: `pd_infr_offroad` 1 from the
    first tick, 16 m of creeping in 319 s, a collision with a parked car that the policy does not see
    (`static.prop.mesh`), then Leaderboard 2.0's route timeout (300 s plus what the progress earns:
    `RouteTimeoutBehavior`; the 10,000 s in `route_scenario.py` are only an upper bound). Next section.
  - **Route 3: DS 6.45, route completion 21.95 %** in 783 s of game time. It stood for 175 s behind something in its
    lane until the scenario gave up ("Agent timed out a scenario"), hit a fire truck at a junction, ran a red light
    there and stood until the leaderboard called it blocked (180 s).
  - The job's `.err` ends with "The number of completed routes (2) is not a multiple of the total routes (20)": CaRL's
    result parser on a subset of the routes, as in a longest6 try-out.

## The parking starts

Routes 0, 1, 2, 9, 10, 11, 12 and 19 start with the scenario ParkingExit: the leaderboard puts the ego into the
parking lane to the right of the route's first waypoint, between two parked vehicles 9 m in front and 9 m behind, and
switches its own off-road test off until the ego has pulled out (`srunner/scenarios/parking_exit.py`). In py123d's
maps a parking lane is a hole of the road: at route 0's start the route's lane is 3.0 m wide, a closed line of road
edges runs around the parking lane 1.54 to 4.04 m to its right, and the next edge is at 4.68 m
(`experiments/scratch/town13_eval/scripts/route_frame.py` and `element_points.py` on the dev PC). So the policy's map
has a road edge between the start and the lane, and it does not cross road edges. The other three starts look the
same (edges at 1.46, 3.95, 4.59 m; 1.43, 3.92, 4.57 m; 1.50, 4.00, 4.64 m).

What the leaderboard and CaRL do with static things: Leaderboard 2.0 spawns parked cars as `static.prop.mesh` actors
around the route on Town12 and Town13 only (`leaderboard/utils/parked_vehicles.py`), ConstructionObstacle puts cones
and a warning sign on the lane, Accident and ParkedObstacle a warning sign beside vehicles. CaRL's observation draws
every `*static*` actor except dirt (`team_code/birds_eye_view/bev_observation.py`). This repository's agent sends
vehicles and pedestrians only (`eval/cosim/carla_agent.py`, `_nearby_actors`).

Three things were tried on the parking starts, all with `k_0151_1000`'s model and seed 0:

1. **The map with the parking lane opened** (not kept). `open_parking_exits.py` (dev PC:
   `experiments/scratch/town13_eval/scripts/`, cluster: `experiments/scratch/town13_tryout/scripts/`) reads the
   ParkingExit scenarios of a routes file and turns the parking lane's road edges between the two parked vehicles
   (9 m behind to 9 m in front) into road lines, which the simulator's grid does not hold; ids stay, the bin's tail
   is copied byte for byte, and the cluster's result equals the dev PC's (md5 `8bc580e1...`).
   - Job 14729, only the edge towards the route's lane opened (18 m at each of the four distinct starts): the egos
     still stood with `pd_infr_offroad` 1 on every tick. The scenario moves the ego a quarter of the lane's spare
     width towards the kerb (`_get_displaced_location`): its centre is 3.15 m from the route lane's, and its side
     0.17 m beyond the parking lane's far edge. Cancelled after two minutes.
   - Job 14730, both edges opened (36 m at each start; routes 0, 1, 2, 9 on two GPUs): off-road no longer flagged.
     The egos move 2.6 to 3.3 m, turn 11 to 14 degrees towards the lane and wait, with a car passing in the route's
     lane every few seconds (the scenario's traffic flow), until the scenario times out after 240 s and removes the
     parked cars. Routes 0, 2 and 9 then met the route timeout (DS 0.06, 0.09, 0.06), route 1 pulled out and was
     blocked later (DS 1.55, 823 s).
   So the map alone does not make the policy pull out: it finds no gap in the scenario's traffic.
2. **The routes without the scenario** (a setting until the user ruled it out the same day: "No dropped scenarios"
   below): `DROP_SCENARIOS=ParkingExit` of the job
   (`eval/cosim/drop_route_scenarios.py`; 1,786 scenarios become 1,778, everything else of the 20 routes is equal).
   The ego then starts on the route's first waypoint. Job 14731 used the file made by the scratch version of the tool
   through `ROUTES=`, before the setting existed.
3. Not tried: a scripted pull-out, or sending static actors to the policy.

## The first run of all 20 routes

Job 14731 (`rtx-01`, one GPU, 64 CPUs, 220 GB; 20 workers; seed 0; the routes without ParkingExit; the tree's
programs of job 14722's build). Beside other jobs on the node the pace was 0.43 times real time with all 20
routes driving and 0.98 for the last one alone. `k_0151_1000` has 65.89 DS on longest6 v2; here the mean over the 20
routes is DS 3.72, route completion 20.07 %, infraction factor 0.517 (the job's table): two routes driven to their end (13 and
16), 13 ended blocked, 5 off the route. The job took 1 h 8 min, as long as its slowest route (16: 78,887 ticks, 79 %
of the policy server's cap), and its results folder holds 984 MB, 849 MB of it the 20 replay pages.

| Route | Ended as | RC % | DS | Game time s | What the result and the world log show (`experiments/scratch/town13_eval/scripts/` on the dev PC: `run_summary.py`, `route_follow.py`, `ego_scene.py`, `lights_at_stop.py`) |
|---|---|---|---|---|---|
| 0, 10 | deviated from the route | 7.78, 7.78 | 2.30, 7.78 | 538, 98 | both at route metre 904: 300 m in the lane beside the route's, then the lanes part |
| 1, 11 | blocked | 11.19, 11.20 | 6.71, 6.72 | 430, 431 | both at metre 1,231, inside a junction behind a standing queue on the route's exit |
| 2 | blocked | 12.02 | 3.01 | 733 | metre 1,418, 3 m beside the route |
| 3 | blocked | 35.45 | 1.58 | 1,245 | metre 4,346 |
| 4, 14 | blocked | 7.05, 7.05 | 4.93, 4.93 | 550, 550 | both at metre 931, 14.5 m before a stop sign |
| 5 | blocked | 18.21 | 8.60 | 1,071 | metre 2,307, past a stop sign |
| 6 | deviated | 1.91 | 1.91 | 82 | metre 255: waited 15 s at a junction where the route turns left into a lane with dense traffic, then turned right |
| 7, 17 | blocked | 5.23, 6.16 | 3.66, 4.31 | 536, 624 | metres 642 and 759; route 7 stood 4 m behind a standing vehicle, half a lane to its left |
| 8, 18 | blocked | 4.84, 4.84 | 4.84, 4.84 | 289, 289 | identical world logs: the route changes to the left lane at metre 226, the ego stays in the right one, which leaves the road at metre 600; it stops 20 m beside the route |
| 9 | blocked | 12.89 | 0.67 | 918 | metre 1,654 |
| 12 | deviated | 15.82 | 3.98 | 641 | metre 1,862: straight on where the route turns |
| 13 | **completed** | 100 | 0.01 | 1,881 | the whole 12.4 km in 31 minutes of game time; 10 layout collisions (6 with the warning signs, cones and debris of construction sites, 4 with road and terrain), 7 vehicle collisions, 3 scenario timeouts, 2 minimum-speed infractions, 35 m outside the route's lanes |
| 15 | deviated | 3.32 | 3.19 | 316 | metre 421: stood 35 s across a junction, then left it the other way |
| 16 | **completed** | 100 | 0.26 | 3,944 | the whole 13.5 km in 66 minutes of game time, standing on 56 % of the ticks (route 13: 43 %), the longest stand 226 s; 5 layout collisions (3 warning signs, 2 cones), 2 vehicle collisions, 7 scenario timeouts, a stop sign run, 1 minimum-speed infraction, 126 m outside the route's lanes. Its pair, route 6, left the route at metre 255 |
| 19 | blocked | 28.63 | 0.12 | 1,870 | metre 3,664; 5 layout collisions (warning signs and cones), 4 vehicle collisions, 3 scenario timeouts |

Routes 10 to 19 have the waypoints of routes 0 to 9 with other scenarios, and five such pairs ended at the same
metre: what stops the policy there is the road and the route, not a scenario. The map holds a lane of the route's
direction under every metre of route 6's dense route (`route_on_lanes.py`; single points at junction corners aside),
the calibration's residual is 0.00 m, and routes 13 and 16 were driven from the first metre to the last: the routes and
the map agree. Nothing was changed for these failures: what the policy does on Leaderboard 2.0's routes is the user's
subject.

What the collisions were with (`result.json` of the route runs): 30 layout collisions in the 20 route
runs, 26 of them with what a construction site puts on the lane (17 `static.prop.trafficwarning`, 6
`static.prop.constructioncone`, 3 `static.prop.dirtdebris02`), which the agent does not send to the policy, and 4
with `static.road` and `static.terrain`; none with a parked car (`static.prop.mesh`). 19 collisions with vehicles.

`DROP_SCENARIOS` came after this job; the repository's tool writes, byte for byte, the routes file the job drove
(md5 `35912747...`).

## What the ego hits at a construction site, and the props as partners

User, 2026-12-09, on the replay page of route 13 of job 14731 (`ds000.0_COL_OFF_TIMEOUT_Town13_route13_s0`): "At
13912 there is a leaderboard collision with something that is not visible in our html replay or the policies input.
Can you figure out what it is and if we can add it to the input of the model via the harness?"

**What it is.** The construction site of the scenario `ConstructionObstacleTwoWays_1` (trigger point (1723.0,
1100.1), `distance` 75). `srunner/scenarios/construction_crash_vehicle.py` puts, 75 m along the lane from the trigger
point (here (1648.1, 1103.1) in CARLA's frame): a sign trailer `static.prop.trafficwarning` 5 m before that point,
across the lane; a heap `static.prop.dirtdebris02` 2 m behind it; four cones `static.prop.constructioncone` every
2 m along the lane's left side and three across the lane 8 m behind the point; and a sign `static.prop.warningconstruction`
beside the road at the trigger point. The trailer, the heap and the cones are spawned 200 m underground and lifted
into place, with physics on, when the ego passes the trigger point; they are destroyed when the ego is 50 m past the
site or after 240 s (`ScenarioTimeout`). What the logs of the route run show (`experiments/scratch/town13_eval/scripts/collision_scene.py`
on the dev PC):

- Frame 13,767: the ego passes the trigger point at 15.4 m/s. The policy sees a free lane and holds its speed.
- Frame 13,855: its centre is at x = 1656.6, its front 1.1 m before the sign's place, and CARLA's speed falls from
  14.75 to 5.91 m/s in one tick. The leaderboard books `static.prop.trafficwarning id=4840` at (1656.9, 1102.6).
- Frames 13,855 to 13,896: it pushes on for 8.5 m and comes to rest with its centre at x = 1648.4, its front at the
  dirt heap's place. The leaderboard books `static.road id=0` at (1648.4, 1103.0), speed 0.49 m/s. That is the
  message whose mark the page shows at frame 13,912: `spc_cosim_pages` puts a mark on the ego's nearest frame to the
  message's position (13,895) and holds it for 40 frames, so the sign's mark runs from 13,854 to 13,894 and this
  one from 13,895 to 13,935. Id 0 is no actor: CARLA names a level mesh by its semantic tag, so `static.road` is the
  road surface. `CollisionTest` counts a new collision only more than 5 m from the last one or with another id, which
  is why the second message comes 8.5 m after the first and names whatever the car's body touched then. Whether the
  body met the road because the car rode up on the trailer or on the heap, no log here tells (no camera ran).
- Frames 13,896 to 18,576, 234 s: the car does not move (CARLA's speed 0.01 m/s) while the policy asks for 2.5 m/s2
  during the first 90 s and for about 0.9 to 1.7 m/s2 after. At frame 18,576, 240 s after the trigger point, the scenario
  gives up ("Agent timed out a scenario"), its props are destroyed, and the ego drives on.

So one site cost two layout collisions and a scenario timeout, and the same holds for the run's other sites: route
13's second site (`ConstructionObstacle_1`) gave six messages in 4 s at 10 m/s (the sign twice, the dirt, a cone
twice, `static.road`). Two more id-0 messages of the route are not at a construction site: `static.terrain` at frame
7,800 (12.1 to 1.9 m/s within four ticks, in the lane, 5.6 m past the third dirt patch of `ControlLoss_1`) and
`static.road` at frame 35,423 (14.4 m/s, no loss of speed, no scenario within 160 m); what the body touched there is
not found.

**Whether the harness can show it to the policy.** Yes, without a change to the policy server: a tick's partner rows
are position, yaw, velocity, box, two flags and an id, and `cosim_shadow.cpp` writes whatever rows it gets into the
shadow env's agent slots. The nuPlan evaluation has always done this with nuPlan's cones, barriers and signs where
their box lies on a lane (`partner_tracked_objects`). `eval/cosim/carla_agent.py` got the same rule as an option,
`COSIM_STATIC_PROPS=1` (default 0, so every number so far stands): each `static.prop.*` actor whose bounding box has
its centre or a corner on a driving lane (`get_waypoint(project_to_road=False)`, kept per actor until it moves
0.1 m) is sent as a standing vehicle of the box's size, among the nearest actors; dirt is left out (CaRL's
`bev_observation.py`: "the car can drive over it"; the 254 ControlLoss scenarios of the 20 routes lay three patches
each into the ego's lane), and so is what is more than 20 m above or below the ego (the props before their scenario
starts), as for vehicles. Parked cars (`static.prop.mesh`) stand in parking lanes and stay unsent, as do the signs
beside the road. Tests: `eval/tests/cosim/test_carla_agent.py` (the stand-in world has six props: on a lane, a
turned box with one corner on a lane, dirt, in the parking lane, underground, an empty box),
`eval/tests/spc/test_carla_v2_job.py` (the setting reaches the evaluator; `_staticprops` in the results folder's
name, `static_props` in `run_info.txt`).

## The committed tree, and what is left

The user committed the work as b29e821 while job 14731 ran (and, in 57b085c, a state of this file with three
unfilled placeholders, which the next commit replaces). Job 14740 (`rtx-01`, `tools/cluster_build_test.sbatch`, 14
minutes) then built and tested that commit in the scratch tree, whose files had been checked against the commit's
list (one file apart, `docs/history/highway_130.md` of another session): zero warnings, 109 of 109 tests. CTest
skips `eval_python_tests` on the cluster; on the dev PC 218 of the job and cosim tests pass and 1 fails, as before
this work (`test_nuplan_job`, the shell's `LD_LIBRARY_PATH`).

Left behind, none of it deleted (deleting scratch trees is not approved, README.md section 12):

- cluster, `experiments/scratch/trees/town13_eval` (6.0 GB): the tree with its build. Not needed once the clone has
  the commit.
- cluster, `experiments/scratch/town13_tryout` (2.1 GB): the copy of `k_0151_1000`'s model with the four result
  folders, the job logs (`logs/`), the patched map of the parking starts (`bins_parking/`, 818 MB) and the tree's
  archive.
- dev PC, `experiments/scratch/town13_eval` (2.2 GB): the analysis scripts, the patched map and the world logs of
  three jobs.

## Among a run's evaluations, and longest6 v2 without a GPU

User, 2026-12-09, after the first numbers: "Make town 13 eval one that is automatically queued at the end of training
(or executed in parallel). I see that longest6 v2 eval still requests 8 GPUs why is that? According to what you said we
could run it on CPU only within similar speed?"

**Town13 in the list.** `8_eval_town13_val.sh` became the last of `default_evaluations.sh` (the longest one, so a
training job reports the others first); the time a self-evaluating training asks for went from the training's + 3 h
to + 5 h. On a 7-GPU run it cannot go into the job as that is submitted (`--mem=480G`, the 60 route runs take about
550 GB), so it is one of the jobs behind it. The 60 route runs at once have not run: `rtx-01` was shared with
another session's 7-GPU job (224 CPUs, 480 GB), which left 544 GB.

**Why the CARLA jobs asked for 8 GPUs:** they asked for a whole node (`--gres gpu:8 --mem=0 --exclusive`), as the
reference's job did. Nothing in the Leaderboard 2.0 job computes on a GPU: CARLA runs with `-nullrhi`, the policy
server and the agent on the CPU; a GPU's index only chose the NUMA node a worker was pinned to and what the
evaluator saw as `CUDA_VISIBLE_DEVICES`. The job refused an allocation without one (`NUM_GPUS=0 must be 1..8`); it
now runs with none, unpinned.

**Measured** with `k_0151_1000`'s model, all 108 route runs of longest6 v2 (36 routes x 3 seeds, 32 workers), on
`rtx-01` from the scratch tree:

| Job | Allocation | Job time | Route runs done in | Pace per route | DS | RC |
|---|---|---|---|---|---|---|
| 14614 (the run's own evaluation, 2026-12-08) | whole 8-GPU node, 480 CPUs | 10 min 10 s | 0.14 h | 3.99 | 65.89 | 83.58 |
| 14742 | 128 CPUs (64 cores with both threads: CPUs 0-63 and 256-319), 256 GB, no GPU | 10 min 43 s | 0.18 h | 3.26 | 63.87 | 81.09 |
| 14744 | 256 CPUs, 256 GB, no GPU | 8 min 36 s | 0.14 h | 3.61 | 66.35 | 82.64 |

- CPU and memory of the 32 workers (`ps` in the job, 128 CPUs): CARLA 38 to 43 cores and 84 GB, the evaluators 23
  cores and 6 GB, the policy servers 5 cores and 18 GB: about 66 busy threads. The job's cgroup peaked at 122.1 GB
  (113.7 GiB, job 14744).
- The user asked whether it was slower because the model ran on the CPU: no, the model is on the CPU in every case;
  on 128 CPUs the 66 threads share 64 cores.
- The scores: 70 of the 108 route runs are equal to the last digit in all three jobs, the same 38 differ between any
  two (14742 against 14744, the same programs: 70 equal, mean difference 2.49 DS, standard error 1.42). So the
  difference is CARLA's from run to run, not the missing GPU, and the Town13 work left the policy server's outputs on
  the old towns as they were (14614 ran commit dfd55f4's server). `docs/evaluation.md` section 8.3 has the numbers;
  it said before that v2 repeats exactly.

User, to "Should I change the longest6 v2 and Town13 site scripts to request CPUs and memory only?": "ok so update the
longest6 eval script for future runs so that it only requests the ressources that it effectively uses", "*longest6 v2".
So `6_eval_longest6_v2.sh` asks for 128 CPUs, 160 GB and two hours, no GPU and not the whole node; Town13 validation and
longest6 v1 keep their whole 8-GPU node.

**Two CARLA jobs on one node.** A job that takes part of a node can start beside another, in the same second. The job
looked for a free port range by the ports that listen, which two such jobs both find free. Tried on `rtx-01` through
the changed site script, two jobs at once:

- Jobs 14747 and 14748, with a first claim by lock files in `/dev/shm`: both started at 20:36:39 and both took 12000.
  Slurm gives every job a `/dev/shm` and `/tmp` of its own here (`cluster_env.sh` says so), so neither saw the other's
  lock. The CARLA servers that came second logged "bind: Address already in use" and stayed alive, the port answered,
  and no attempt failed: two evaluators drove one server. Cancelled after 95 s.
- Jobs 14750 and 14751, with the lock files in `experiments/scratch/carla_port_locks/` of the project folder (the
  node's name in the file's name): both started at 20:40:39, one took 12000 and the other, after "port base 12000:
  another CARLA job of this node holds it", 14000. Both drove their 108 route runs without a failed attempt or a bind
  error, in 12 min 34 s and 11 min 49 s (pace 2.62 and 2.71; DS 65.59 and 66.16), beside the other session's 7-GPU
  job: 480 of the node's 512 CPUs were taken, each of the two had 64 cores of its own (CPUs 0-63 with 256-319, and
  64-119, 128-135 with their second threads).

Five evaluations of one model in the end (14614, 14742, 14744, 14750, 14751): DS 65.89, 63.87, 66.35, 66.16, 65.59,
mean 65.57, standard deviation 1.00, with 68 of the 108 route runs equal to the last digit in all five.

Also since then a server whose log has "Address already in use" is not driven (the route run's attempt fails and says
so), for the processes the locks do not cover.

## The other vehicles' stopped time

User, 2026-12-09, asked whether the Town13 evaluation still set the stopped counter of other cars to 0. It did: the
policy server's `COSIM_ZERO_PARTNER_STOPPED_TIME` defaults to 1 (the reference's `COSIM_EVAL_DEFAULTS`), and neither
the generic job nor `8_eval_town13_val.sh` set it. To that: "turn it off for town 13 please." Since then
`eval_longest6_v2.sh` sets 0 for `BENCHMARK=town13_val` when the caller sets none; longest6 is unchanged. Every job
above (14723, 14730, 14731 and the props try-outs) ran with the time zeroed. Checked with the stand-in job tests only
(`eval/tests/spc/test_carla_v2_job.py`); no route has been driven with the measured time.

## Open doors

User, 2026-12-09, on the replay page of route 19 of job 14731 (`ds000.1_COL_BLOCK_TIMEOUT_Town13_route19_s0`): "at
2591 the car is hitting something that is invisible in replay resumably the door of the car. We should add these open
doors into the observation of the policy. I have done something similar here I think which you can use for
inspiration: /home/jaeger/ordnung/kesai/CaRL".

**What it is.** The door. The leaderboard books `vehicle.nissan.patrol_2021 id=4730` at the ego's place of frame
2,574 (the page holds a mark for 40 frames), and CARLA's speed falls from 8.56 to 7.3 m/s within six ticks. The
vehicle is the parked car of `VehicleOpensDoorTwoWays_1` (`srunner/scenarios/vehicle_opens_door.py`): a car with
doors that open, `distance` metres behind the trigger point in the lane to the right of the route's (`direction`
left: to the left), moved a quarter of that lane's spare width towards the route's lane ("or the open door might
not reach the ego vehicle"). When the ego is 3 s or 10 m from the place beside it, the scenario opens the front door
on the ego's side (`carla.Vehicle.open_door`), holds the vehicles behind the ego and, 5 s later, switches off the
leaderboard's wrong-direction test and the background's oncoming traffic ("change the opposite frequency so that the
ego can pass"): the ego is to go around through the oncoming lane. The flow of vehicles it starts then
(`OppositeActorFlow`) gets the route's own lane as its reference (`self._parked_wp.get_left_lane()`), and in the
try-outs below no oncoming vehicle came within 100 m from 11 to 14 s after the door opened. The car is destroyed
when the ego is 50 m past it or after 240 s. The policy was shown the closed car's box (5.57 x 2.15 m, its centre
2.8 m to the right of the ego's): 0.7 m of room between the two bodies.

Every such car the ego reached in job 14731 cost a collision, 6 of the run's 19 with vehicles
(`experiments/scratch/town13_eval/scripts/door_passes.py` on the dev PC; the ego's body is the hero's box around the
world log's pose):

| Route | Scenario | Car | Smallest distance of the ego's body from the car's side while beside the door | Speed there | Booked |
|---|---|---|---|---|---|
| 1 | VehicleOpensDoorTwoWays_1 | 5.57 x 2.15 m | 0.52 m | 5.0 m/s | `vehicle.nissan.patrol_2021` |
| 9 | VehicleOpensDoorTwoWays_1 | 5.57 x 2.15 m | 0.58 m | 6.1 m/s | `vehicle.nissan.patrol_2021` |
| 11 | VehicleOpensDoorTwoWays_1 | 4.55 x 2.10 m | 0.11 m | 2.9 m/s | `vehicle.mini.cooper_s_2021` |
| 19 | VehicleOpensDoorTwoWays_1 | 5.57 x 2.15 m | 0.62 m | 7.2 m/s | `vehicle.nissan.patrol_2021` |
| 19 | VehicleOpensDoorTwoWays_2 | 5.01 x 1.88 m | 0.78 m | 8.2 m/s | `vehicle.dodge.charger_2020` |
| 19 | VehicleOpensDoorTwoWays_3 | 5.57 x 2.15 m | 0.53 m | 6.4 m/s | `vehicle.nissan.patrol_2021` |

The 20 routes hold 40 of these scenarios; the other 34 lie behind the places where the route runs ended.

**What CaRL does.** CARLA's API cannot be asked for a door's state (CaRL cites carla issue 7701). CaRL's
scenario_runner therefore records it: the behaviour `OpenVehicleDoor` writes `CarlaDataProvider._vehicles_with_open_doors`
(`{vehicle id: carla.VehicleDoor}`), which is emptied when a route is cleaned up and by nothing else. Both of CaRL's
leaderboards have it, also the `original_leaderboard` this evaluation runs; the cluster's three files
(`carla_data_provider.py`, `atomic_behaviors.py`, `vehicle_opens_door.py`) have the md5 sums of the dev PC's CaRL
checkout. No other scenario opens a door, and this one opens FL or FR. CaRL's observation
(`birds_eye_view/bev_observation.py`) draws a second box for such a vehicle, `BoxType.DOOR`, in the frame of the
vehicle's bounding box: centre 0.7 m ahead (rear doors: behind) and 1.8 m to the door's side, half sizes 0.2 m along
and 1.0 m across, with the comment "Guess value for where the door should roughly be".

**What the agent does now** (`eval/cosim/carla_agent.py`: `open_door_center`, `open_door_row`,
`_nearby_partner_rows`): for every vehicle it sends whose id the record holds, one more partner row with CaRL's box:
the centre through the vehicle's transform, the vehicle's yaw, velocity, yaw rate, acceleration, box height and
ground, neither walker nor two-wheeler, the vehicle's id negative (the server keeps the standing time by id). The row
takes its place among the nearest actors by the distance of its own centre. A door CaRL has no box for
(`carla.VehicleDoor.All`) is an error. `COSIM_OPEN_DOORS` (default 1) switches it; on Leaderboard 1.0 it does nothing
(CARLA 0.9.10.1 opens no doors), and on 2.0 a scenario_runner without the record is refused at the route's start. The
job passes the setting on, names a results folder without the doors `_nodoors` and writes `open_doors` into
`run_info.txt`. On by default because the user asked for the doors and no number on record moves: CaRL's
`longest6.xml` has no such scenario (its types: DynamicObjectCrossing 116, SignalizedJunctionLeftTurn 112,
ControlLoss 80, SignalizedJunctionRightTurn 76, OppositeVehicleRunningRedLight 43, VehicleTurningRoute 2).

Not measured: how far CARLA's door reaches. CaRL's box reaches 2.8 m from the car's centre line whatever the car's
width, 1.7 m beyond the side of the cars above, which is about the middle of the route's lane; the logs only say
that a door reaches at least 0.78 m (the last column but two of the table). A box that is too wide costs a wider way
around or a wait behind the door until the scenario gives up; one that is too narrow, the collision.

Tests: `eval/tests/cosim/test_carla_agent.py` (the stand-in world's Leaderboard 2.0 provider has the record: the
row's values for each of the four doors on a car whose box is set off from its origin, its place among the nearest,
the setting, a stale entry and a vehicle underground, Leaderboard 1.0, a provider without the record, a door without
a box; the four golden cases are unchanged), `eval/tests/spc/test_carla_v2_job.py` (the setting reaches the
evaluators for both benchmarks; `_nodoors`; `open_doors` in `run_info.txt`; a value that is neither 0 nor 1). Six
deliberate faults in the agent (the wrong side, the vehicle's own id, the vehicle's distance for the row's place, the
box centre's offset left out, the setting ignored, the two half sizes swapped) each fail the agent's tests.

Try-outs on the cluster, with `k_0151_1000`'s model, seed 0, the routes without ParkingExit and the four routes that
came to a door in job 14731 (`ROUTE_SUBSET="1 9 11 19" WORKERS=4`), each a job of 12 CPUs and 64 GB without a GPU in
`low` on `rtx-01` or `rtx-06`, from the scratch tree `experiments/scratch/trees/open_doors` (`eval/cosim` and
`eval/scripts` of the working tree of 2026-12-09 20:47; the programs are those of
`experiments/scratch/trees/town13_eval`, job 14740's build): job 14753 with `COSIM_ZERO_PARTNER_STOPPED_TIME=1`, so
job 14731's settings and the doors, and job 14754 with Town13's own setting since that day, the measured stopped
time. Both started on `rtx-01` at 20:52, once a longest6 v2 job there had ended (the node gives jobs 480 of its 512
CPUs, and they were taken), with `open_doors 1` in `run_info.txt`, and ended after 9 min 56 s and 9 min 18 s
without an error of the agent.

**What the try-outs showed.** Routes 1 and 11 came to their first door in both jobs, and the ego hit none. It brakes
when the door's row appears, creeps up to about the parked car's rear and stands there until the leaderboard ends
the route ("Agent got blocked": 180 s without moving, which is over before the scenario's 240 s). It does not go
around the door, although the oncoming lane is empty for nearly all of the stand (`door_passes.py` and the world
logs; distances along the parked car's axis):

| Job | Route | Car | Door's row from frame | Ego then, before the car's centre | Hardest braking | At rest, its front before the door's box | Box across the ego's 2.13 m | Stood | Of that with no oncoming vehicle within 100 m |
|---|---|---|---|---|---|---|---|---|---|
| 14753 | 1 | 5.37 x 1.80 m | 4,039 | 30.0 m at 10.0 m/s | 3.1 m/s2 | 3.4 m | 1.38 m | 180 s | 178 s |
| 14753 | 11 | 4.55 x 2.10 m | 4,349 | 29.7 m at 10.0 m/s | 3.1 m/s2 | 3.4 m | 1.33 m | 177 s | 176 s |
| 14754 | 1 | 4.55 x 2.10 m | 3,889 | 27.6 m at 9.3 m/s | 1.8 m/s2 | 5.1 m | 1.14 m | 180 s | 172 s |
| 14754 | 11 | 4.89 x 1.84 m | 3,989 | 28.7 m at 9.6 m/s | 2.9 m/s2 | 5.1 m | 1.11 m | 180 s | 176 s |

The ego's centre line runs 2.5 to 2.75 m from the parked car's and the oncoming cars drove 5.5 m from it, so the
lanes are about 3 m wide and CaRL's box, which ends 2.8 m out, reaches past the ego's centre line. To pass it
without touching, the ego's left side has to be 4.93 m out, about 0.9 m inside the oncoming lane. Whether the policy
goes around a narrower box is not tried: with a door that reaches 1.0 m beyond a car 2.1 m wide it would still need
about 0.2 m of the oncoming lane. About the door CARLA has, the logs say only what job 14731's six passes do: all
hits, the widest with the ego's body 0.78 m from the car's side.

Scores: route 1 DS 5.75 (job 14753, with one collision, `vehicle.diamondback.century`, 8 s before the door's row
appeared) and 9.57, route 11 DS 9.58 and 9.57, route completion 9.6 % in all four. Job 14731 hit both doors and then
stood in a junction for 430 s: DS 6.71 and 6.72, 11.2 %. A door that is seen ends the route where it stands, while a
door that is hit costs the factor 0.6 and the route goes on: on a route with several doors (19 has three) the score
can be lower with the doors than without, as long as the policy does not pass them.

Routes 9 and 19 came to no door in either job: the ego stops at a junction at tick 800 to 900 (CARLA (5417.5,
3565.7), 500 m before the first door) and the route ends blocked after 218 s, DS 1.3. Job 14749 of the same evening
(route 19, from a tree without the doors) ends the same way, so the doors are not the cause. In job 14731 the ego
left that junction at frame 1,095; against that run the lights are the same up to frame 2,874, the first difference
among the partners is one vehicle's speed at frame 482 (6.150 and 6.204 m/s) and the ego's place differs by more
than 1 cm from frame 581. Why that evening's runs stand there is not found.

Left behind, not deleted: on the cluster the tree `experiments/scratch/trees/open_doors` and the two results
folders in `experiments/scratch/town13_tryout/k_0151_1000/eval/` (`..._zerostopped1_20261209_205239_14753`,
`..._noParkingExit_20261209_205239_14754`); on the dev PC their copies with the replay pages in
`experiments/scratch/town13_eval/results/`. Open: whether the door's box stays CaRL's guess or becomes the door
CARLA has (a measurement in CARLA, one car of each model with doors), and that the policy does not use the
oncoming lane to pass what stands in its own.

## The turn lanes of 2.5 m (route 16 of job 14731)

User, 2026-12-09, on the replay page of route 16: "there are two places where the car is marked offroad due to the
map inficating the road is tighter than it most likely is. For example at the end at 19999. Can you check if this is
true and how it could be fixed?"

The mark is the shadow env's own test (`pd_infr_offroad` of the telemetry: the ego's box touches a road edge of the
bin). It costs no score. In route 16 it is set at ticks 11,587 to 12,132 (27 s), 17,917 to 27,916 (500 s) and for
16 ticks at 39,921 (at 38 km/h, not looked at). The first two are the two ends of one junction, CARLA (-1113.6, 535.6)
and (-1111.7, 563.0), OpenDRIVE junction 18655, which the route passes twice.

What the map has there (dev PC: `experiments/scratch/town13_eval/scripts/route_corridor.py` for the bin,
`xodr_lanes_at.py` for CARLA 0.9.15's `Town13.xodr`):

- The roads into the junction (735 and 270) have two lanes of 2.75 m and a shoulder of 0.5 m on each side. The bin's
  road edge is 1.88 m from the route, the shoulder's outer border.
- In the junction each arm splits into two turn lanes, which part around a triangle. A turn lane (roads 18667 and
  18656) is one driving lane of 2.50 m at its mouth, 3.5 m 22 m further on, with no shoulder and no other lane beside
  it. The bin has the same widths (2.50 to 2.55 m), a road edge on each border of the lane and the triangle as a
  closed line of road edges: 2.51 m between the edges at the narrowest place of both lanes.
- The ego is 4.9 by 2.13 m (the leaderboard's Lincoln). In 2.51 m it has 0.19 m on each side when it stands straight
  in the middle; 4.5 degrees of heading against the lane take that. So the bin is CARLA's OpenDRIVE, exactly, and
  the mark is what its edges give. What is tighter than CARLA is the edge as a limit: the leaderboard's own test
  (`OutsideRouteLanesTest`) asks for the ego's centre within half the lane's width plus 0.5 m of a driving lane's
  centre line, 1.75 m here, where the bin's edges leave the centre 0.19 m.
- Whether CARLA's surface is wider than the lane there (asphalt beside it, the triangle paved or grass) is not seen:
  job 14731 recorded no camera (`CARLA_VIEW=1` would). Nothing solid stands on the second triangle: the ego drove
  across it without a collision.

What the ego did: at the first mouth it stood for 26 s and then drove through the lane, marked. At the second it
stood for 325 s, then crept across the triangle for 175 s (CARLA's own flag `carla_infr_offroad` is set from tick
24,423 to 27,887) and went on from the main road. At both, two cars waited behind it, and on the main road it turns
into a moving vehicle was within 25 m at every tick of the stand (the longest gap 0.2 s). So the log does not tell
whether it stood for the traffic or for the edges: route 16 again on a bin with wider edges would.

How common: 0.52 % of Town13's lane length (4.7 of 898 km) is narrower than 2.6 m and 34 % narrower than 2.8 m (the
2.75 m lanes, which have the shoulder). The eight towns of the reference have no lane below 3.0 m (Town06 3.00,
Town07 3.09, the others 3.47 or more; `lane_width_scan.py`). A count of such places on the 20 routes is not made:
the scan of the routes is in 2D and also finds the edges of roads that cross over the route.

Ways to change it, none made (the user's call):

1. A patch of the bin, as `open_parking_exits.py` was: every road-edge point closer than a distance to a driving
   lane's centre line moves out to it, and what is left of a triangle between two turn lanes shrinks or goes. With
   1.75 m the narrow lanes get the room of a 3.5 m lane, which is also the 1.75 m of CARLA's test. It gives away an
   edge where something solid does stand beside a narrow lane (a kerb in the city), so the routes' places need a look.
2. The same in the conversion (py123d's drivable area with a junction's whole area): it fills the triangles and
   leaves the lanes' outer edges, and the bin is then no longer what the reference's pipeline gives.
3. Nothing in the map: the mark stays a note of the shadow env, and the page could show CARLA's flag beside it.

## The replay of the whole route

User, 2026-12-09, on the gallery of job 14731: "Is the replay length in these somehow cut? I do not see the parking
exits that I would have expected at the start of the route. Can we store the whole run?"

- The start is not cut. Job 14731 drove the routes without ParkingExit (`run_info.txt`: `routes
  .../routes_validation_no_parking_exit.xml`), so the ego starts in its lane.
- The end is: a page held a route's first 20,000 ticks (`COSIM_OBS_HTML_MAX_STEPS`, the reference's cut). Of the
  job's 340,571 ticks (the telemetry's rows) the pages show 240,499; routes 3, 5, 13, 16 and 19 are cut (24,890,
  21,418, 37,624, 78,887 and 37,402 ticks). What was cut was never written: those pages cannot be completed.
- Why not one longer page: a page of 20,000 ticks inflates to 1,418 MB (measured on the pages of routes 16 and 19;
  70,983 bytes a tick: `traffic_i16` 21,126, `metrics_f32` and `coefs_f32` 10,800 each, `agent_f32` and
  `rewards_f32` 7,800 each, `agent_i32` 6,000, `goals_f32` 3,600, the observation 2,588), which the policy server
  holds until it writes and the viewer inflates into one buffer. Route 16 whole would be 5.6 GB in both.
- What was made: parts (`eval/README.md`, "CARLA Town13 validation"; `src/cosim/cosim_obs_replay.hpp`). The policy
  server writes a file every 20,000 ticks, in the tick, and starts the next; `spc_cosim_pages` renders a page per
  part and places the infractions on the whole route; `tidy_carla_run.py` removes the further files with the first.
  The server's default stays the reference's cut (`COSIM_OBS_HTML_MAX_PARTS` 1), the two CARLA job scripts set 0.
- Tests: `tests/cosim/test_cosim_shadow.cpp` (the golden route of 300 ticks in files of 128: the rows of the three
  files one after the other are the rows of the one file, the route is driven alike; two parts allowed, one
  allowed; the setting), `tests/cosim/test_cosim_pages.cpp` (a route run of three parts with three tracks: the
  pages' names, replays, panels, links and marks; rendered again from its pages; with one file again), and
  `eval/tests/unit_tests/test_tidy_carla_run.py`. Job 14755 (`rtx-01`, scratch tree
  `experiments/scratch/trees/replay_parts`: the working tree of 2026-12-09 21:00): the build without a warning and
  the suite, 109 of 109 tests passed, `eval_python_tests` skipped there; the Python tests of the tidy and of the job
  scripts on `jaeger-home` (132 passed).
- On the cluster: job 14765 (all 20 routes, seed 0, 64 CPUs) was cancelled before it started, because the full run
  `k_0156_1000` had taken `rtx-01` in the meantime and `rtx-06` had `k_0155_1000`. Job 14766 (`low`, the 4 CPUs
  left on `rtx-01`, two workers, 24 minutes) drove routes 0, 13 and 16 of seed 0 with the tree's defaults (the
  routes file as it is, so route 0 with its parking exit; open doors; the measured stopped time). No route reached
  20,000 ticks, so it shows the one-file path only: route 0 timed out in its parking lane after 6,027 ticks (DS
  0.01), route 13 left the route after 14,438 (DS 8.63, RC 17.6 %; 37,624 ticks and the route's end in job 14731),
  route 16 was blocked after 8,718 (DS 0.70, RC 1.0 %; 78,887 ticks and the route's end in job 14731). Each replay
  holds as many frames as the telemetry has rows. The results are on `jaeger-home` under
  `experiments/scratch/town13_eval/results/carla_town13_val_seeds0_20261209_212339_14766`.
- Two jobs for a route in parts, each one route on 2 CPUs of `rtx-01` in `low`, started 21:50: job 14767, route 13
  with the defaults and `COSIM_OBS_HTML_MAX_STEPS=5000`; job 14768, route 16 with job 14731's settings
  (`COSIM_ZERO_PARTNER_STOPPED_TIME=1 COSIM_OPEN_DOORS=0`) and the 20,000 ticks. They were driving when this was
  written.

## No dropped scenarios

User, 2026-12-09, to this session's report that the one-seed result (DS 3.72, job 14731) was from routes without
their parking exits: "No we definetly don't drop scenarios or hack the benchmark in any other way. Fix this. If there
is an issue with parking we work on the harness or policy".

What was changed:

- `DROP_SCENARIOS` is gone from `eval/scripts/slurm/eval_longest6_v2.sh` (the setting, the `_no<types>` tag of the
  results folder, `routes_driven.xml`, the line `dropped_scenarios` of `run_info.txt`), and with it
  `eval/cosim/drop_route_scenarios.py` and its tests.
- The way job 14731 had driven its file before that setting existed is closed too: for `BENCHMARK=town13_val` the job
  refuses a `ROUTES` that is not `routes_validation.xml` of CaRL's `original_leaderboard` (longest6 keeps `ROUTES`,
  the reference's setting). The cluster's file has the md5 of "What the benchmark is" above
  (`1e149f17046709687185fb5610a4aafa`, checked that evening).
- The rule is in `CLAUDE.md` ("Evaluation") and `docs/decisions.md`.
- Left as it was, the reference's and no part of a default: longest6's `SCENARIOS=0` (v2:
  `eval/cosim/longest6_no_scenarios.xml`, results folder `_noscen`; v1: carla_garage's `no_scenarios.json`). Whether
  that switch goes too is the user's call.

Which numbers above are not the benchmark's:

- Job 14731: routes 0, 1, 2, 9, 10, 11, 12 and 19 started in their lane (mean DS 3.91, route completion 13.4 %).
  The other 12 routes are equal in both files and were driven as the benchmark has them: mean DS 3.59, route
  completion 24.5 %. Its mean over the 20, DS 3.72, is no Town13 validation score.
- The door try-outs (jobs 14749, 14753 and 14754): routes 1, 9, 11 and 19, all four with a parking start, driven
  without it (`dropped_scenarios ParkingExit` in their `run_info.txt`, as in job 14769's, a route in parts). What
  they show about doors stands; their scores are not the routes' scores.
- Driven from the parking lane, on the map as it is: route 0 in job 14723 (DS 0.06) and in job 14766 (DS 0.007,
  route completion 0.01 %, the route timeout after 301 s; that job's routes 13 and 16: DS 8.63 and 0.70).

Job 14770 (`low`, 4 CPUs and 40 GB on `rtx-01` or `rtx-06`, which were full with the runs `k_0155_1000` and
`k_0156_1000`; two workers) drives all 20 routes of seed 0 from the official file with the tree's defaults: the
scripts and the agent of the working tree of 21:54 in `experiments/scratch/trees/town13_eval`, the programs of
`experiments/scratch/trees/replay_parts` (job 14755's build), `k_0151_1000`'s model. Submitted at 21:54.
