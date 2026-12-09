# CARLA Town13 validation

The log of setting up the Town13 validation evaluation (2026-12-09). What is true now is in `eval/README.md`
("CARLA Town13 validation"), `maps/README.md` ("Town13") and `src/cosim/README.md` ("Town13").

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
2. **The routes without the scenario** (kept as a setting): `DROP_SCENARIOS=ParkingExit` of the job
   (`eval/cosim/drop_route_scenarios.py`; 1,786 scenarios become 1,778, everything else of the 20 routes is equal).
   The ego then starts on the route's first waypoint. Job 14731 used the file made by the scratch version of the tool
   through `ROUTES=`, before the setting existed.
3. Not tried: a scripted pull-out, or sending static actors to the policy.

## The first run of all 20 routes

Job 14731 (`rtx-01`, one GPU, 64 CPUs, 220 GB; 20 workers; seed 0; the routes without ParkingExit; the tree's
programs of job 14722's build). With 20 route runs beside other jobs on the node the pace was 0.43 to 0.92 times
real time. `k_0151_1000` has 65.89 DS on longest6 v2; here ROUTE16_SUMMARY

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
ROUTE16_ROW
| 19 | blocked | 28.63 | 0.12 | 1,870 | metre 3,664; 5 layout collisions (warning signs and cones), 4 vehicle collisions, 3 scenario timeouts |

Routes 10 to 19 have the waypoints of routes 0 to 9 with other scenarios, and five such pairs ended at the same
metre: what stops the policy there is the road and the route, not a scenario. The map holds a lane of the route's
direction under every metre of route 6's dense route (`route_on_lanes.py`; single points at junction corners aside),
the calibration's residual is 0.00 m, and route 13 was driven from its first metre to its last: the routes and the
map agree. Nothing was changed for these failures: what the policy does on Leaderboard 2.0's routes is the user's
subject.

What the collisions were with (`result.json` of the route runs): ROUTE16_LAYOUT

`DROP_SCENARIOS` came after this job; the repository's tool writes, byte for byte, the routes file the job drove
(md5 `35912747...`).
