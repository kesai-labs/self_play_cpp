# Town13 validation on CARLA 1.0: what a port needs

Analysis of 2026-12-14; nothing of it is built. The user: "we have a new benchmarking folder that contains the CARLA
leaderboard 2.1 with the new CARLA version 1.0.0, (we used to use 0.9.16). I would like for you to analyse what needs
to be done to port our town 13 benchmark to this version (for now we will have both)." Our Town13 validation runs on
CARLA 0.9.15, not 0.9.16 (`eval/scripts/kesai/8_eval_town13_val.sh`).

Scripts, logs and the two dumps of Town13: `experiments/scratch/carla_1_0_port/` on `bernhard-jaeger-kesai` (its
`README.md`). All measurements were made there, with CARLA 1.0 under `-nullrhi` at 20 Hz.

## Where things are

- **The benchmark:** `/home/jaeger/ordnung/internal/benchmarking` (`kesai-labs/benchmarking`, `bb14e40`; on the cluster
  `/cephfs/home/bjaeger/benchmarking`). Its root is the CARLA 1.0 leaderboard with nine fixes; `bench/` has the launcher, the
  scoring and the definition (`bench/BENCHMARK.md`; against 0.9.15: `bench/docs/DIFFERENCES_FROM_0915.md`). Its rules
  (`AGENTS.md` there): no agents or model settings in it, no silent change of the benchmark.
- **CARLA 1.0:** `/home/jaeger/ordnung/internal/CARLA_1.0` and `/cephfs/home/bjaeger/CARLA_1.0`, the same build with Town13
  installed. Built from commit `1ad2c15c`; the benchmark pins `3ea16611`, which is the one commit after it and changes only
  what documentation the package ships (GitHub's comparison of the two). The wheels' checksums differ.
- **Not there yet:** a Python environment for it, on either machine. It needs Python 3.10 to 3.15 (the package has a wheel for
  each), `py_trees` 2.6.0 and the benchmarking repository's `requirements.txt`. CaRL's environment has `py_trees` 0.8.3.

## What carries over unchanged

- **The map.** Town13's OpenDRIVE file differs from 0.9.15's in one thing: 1,485 crosswalks have the type `crosswalk`
  instead of `-1`. The 79,325 lane waypoints are equal to the centimetre. `experiments/carla_large_maps/opendrive__Town13.bin`
  fits as it is (calibration shift 0.00 m).
- **The traffic lights.** All 1,138 match, with the same timers. Every stop point the leaderboard scores in 1.0 is one it scores
  in 0.9.15 (median 0.000 m apart). 1.0 reports the trigger boxes unturned, so 181 lights lose their second scored lane
  (1,139 points, 0.9.15: 1,320).
- **The routes.** The 20 routes and their scenarios are equal but for 12 blockers (`container`, now `dumpster`).
- **The leaderboard towards the agent.** The order of the calls, the route's points and their thinning, 20 Hz. The red light and
  stop sign tests and the constants of every other test are the same.
- **The normalized driving score (NDS).** CaRL's parser computes it from the route completion and the list of infractions.
- **CPU-only jobs.** Under `-nullrhi` the server uses no GPU (the definition allows it for agents without cameras). A route run
  took 1.9 cores (server 1.3) and about 10 GB (server 6 to 8, agent and policy server 4), as on 0.9.15.

## What breaks

1. **The agent does not import.** `srunner` is gone. `CarlaDataProvider.get_hero_actor` and `get_map` have to come from
   `leaderboard.scenariomanager.simulation_data.SimulationData` and the actor with the role name `hero`. CaRL's record of
   open doors is gone too; `Vehicle.is_door_open` replaces it (checked: true after `open_door`, the car's box does not grow).
2. **The policy server refuses the car.** The ego is `vehicle.lincoln.mkz` and has no gains (next section).
3. **There are no stop signs.** 1.0 makes the 1,065 `Sign_Stop` signals of Town13 actors of the type `traffic.unknown`
   (0.9.15: 1,064 `traffic.stop`). The agent asks for `traffic.stop`, sends none, and the server then retires the map's own:
   the policy sees no stop sign. The leaderboard's `RunningStopTest` asks for the same type, so it can never book one. The
   `traffic.unknown` actors cannot stand in: all have one default trigger box, its centre 2.5 to 11.8 m (median 4.0 m) from
   where 0.9.15 has the sign's. The build the benchmark pins has no change there; the pinned package itself was not run.
   Other towns were not looked at.
4. **The box tables are 0.9.15's.** 1.0 reports a turned prop's box as wrongly as 0.9.15 (by its title also upstream's issue 10375), so the
   tables stay, per CARLA version: seven of the eight parked-car meshes have new names, the cone is 0.24 m where it was 0.17,
   the container 2.70 by 0.83 m (0.97 by 0.51), the chain barrier 0.84 by 0.12 m. New on Town13: `dumpster`, `busstop`,
   `haybale`, `kiosk_01` (the leaderboard's replacements for `busstoplb`, `haybalelb` and `foodcart`, which 1.0 lacks). The
   agent stops a route at a prop it does not know.
5. **The telemetry's ground truth** (`_start_ground_truth`) imports CaRL's `run_stop_sign2`, which imports `srunner`. The
   server's own criteria, which Leaderboard 1.0 uses (`cosim_ground_truth.hpp`), need nothing of CaRL.
6. **The driving score is another one.** The evaluator writes Leaderboard 2.1's (`1 / (1 + sum of costs)`) into
   `score_composed`. `bench/common/score.py` computes both from the same records.
7. **The job script** names 0.9.15 throughout: the server's program, `PYTHONPATH`, the evaluator, the routes file, `PY`.

## The car

`vehicle.lincoln.mkz` has the old car's box (4.89 by 1.84 m) and another drive train (Chaos). Measured on a straight flat
road of Town13 and on a generated plane:

| | 1.0 | 0.9.15 (`cosim_pedals.cpp`) |
|---|---|---|
| Throttle that holds a speed | 0.00 to 0.06 up to 11 m/s, 0.19 at 14, 0.28 at 17, 0.4 to 0.5 from 20 | 0.35 to 0.47 from 2.6 m/s |
| Acceleration by throttle 0.3 / 0.5 / 0.75 / 1.0, at 6 m/s | 0.8 / 2.4 / 5.5 / 7.9 m/s² | a straight line per gear |
| Full throttle, m/s² at 0 to 5 / 5 to 15 / 15 to 20 / 25 to 30 m/s | 5.6 / 8.0 / 2.2 / 2.0 | 3.9 / 6 / 4.2 / 2.7 (measured 2026-12-11) |
| Released throttle | 0.13 m/s² at 1 m/s, 0.5 at 8, 1.1 at 32 | 1.3 to 2.0 in the map; 0.87 per m/s measured at walking speed |
| Brake | 6.5 m/s² per unit at every speed, gentle at walking speed too | 4.5 per unit; stops at once below 1.5 m/s |
| Starts to move at throttle | 0.25 (reverse 0.30) | 0.30 (reverse 0.19) |
| Curvature per unit of steer | 0.353 - 0.0042 v | 0.376 - 0.0023 v |
| Turns about, behind its origin | 1.44 to 1.57 m | 1.25 m |
| Corners at up to | 15 to 16 m/s² | not measured |

- With 0.9.15's gains this car would speed up by 0.6 to 2.3 m/s² when asked to hold its speed (2 to 11 m/s) and by 0.3 to 1.5
  when asked to slow down by 1 (worked out from the measured table, not driven).
- A line per gear does not fit the throttle. A table of throttle against acceleration per gear does: a throwaway one by speed
  alone drove with a mean error of 0.16 to 0.22 m/s² (saved 0.9.15 drives: 0.8 to 1.0, on other stretches). Its worst band was
  15 to 20 m/s (0.40), where the gearbox is in another gear than at a held speed: in first up to 18 m/s at full throttle, then
  4, 6, 5 with 0.3 s without drive between.
- The told limits: braking 7 and cornering 7 m/s² hold. The acceleration cap of 2.6 is out of reach above 15 m/s.
- **Standing still has to be designed again.** Let go at 1 m/s the car rolls 4.2 m. Our hold (slower than 0.1 m/s after
  braking) hardly ever engaged: during stops the car read faster than 0.1 m/s on 70 % of the ticks and never stood
  longer than 1.5 s at a time. Part of that is the throwaway adapter, which gave the starting throttle to the smallest request.
  It matters for the score: "blocked" and "stopped at a stop sign" are both a speed below 0.1 m/s, so a car that rocks is
  never blocked. The benchmark's reference agent has a latch for it. The gear reads 0 while the car stands (the pedal map takes
  0 for a shift).

## Driven

`agent_drive.py`: our agent and policy server with `k_0169_2000` on the real routes, with the leaderboard's parked cars
and 24 to 27 cars of the traffic manager, without the leaderboard's scenarios (`py_trees` 2.6.0 is not installed). The changes above
were made from outside. Route 0: 2.3 km in 300 s past 434 parked cars; route 5: 5.6 km in 600 s at up to 24 m/s. No
collision (the collision sensor works), 1.3 times real time on this PC, the first 120 s of route 0 equal in two runs, tick for tick. Not
tried: the evaluator itself with our agent, a whole route, the scenarios, the cluster.

## The work, in order

1. An environment on both machines (the user's; an agent's `pip install` of `py_trees` into a scratch folder was declined).
2. `carla_agent.py`: a third leaderboard (points 1, 3, 4 and 5 above) with a stand-in world for 1.0 in `carla_stub.py`.
3. `cosim_pedals`: gains for `vehicle.lincoln.mkz` in a form with a throttle table per gear, the hold at standstill, the
   defaults told on 1.0. The largest piece.
4. The job: a benchmark of its own beside `town13_val` in `eval_longest6_v2.sh`, with the benchmarking repository's evaluator, routes
   and scoring unchanged, a site script, and a name of its own for wandb (`spc_wandb report`, `report_run_evals.sh`), because the
   driving scores do not compare.
5. Checks: a route here, then the whole benchmark for one model on both versions, and one seed through `bench/eval_agent.sh`
   to see that both ways give the same score.

Why not `bench/eval_agent.sh` for every run: it counts its workers by GPUs (4 each, 32 at most), runs one seed per job, copies
the 22 GB of CARLA to each node and keeps no replay pages. Our job runs 40 route runs on 160 CPUs without a GPU.

## Running CARLA 1.0

- Start the program itself, `CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping CarlaUnreal -nullrhi -nosound
  -carla-rpc-port=<p>`: 5 s until it answers, 20 to 33 s to load Town13. A fresh server per route costs next to nothing.
- A `carla.Client` made before the server listens never connects. Make a new one per try (`carla_ready` does).
- It ignores SIGTERM: SIGKILL. Without a client in synchronous mode it runs free, 35,000 frames/s on 3 cores.
- The client writes the maps into `~/carlaCache/1.0`. Workers that start together on an empty cache write the same
  files at once, as on 0.9.15 (`cluster_env.sh` copies a filled one).

## Left to the user

- **The stop signs.** The benchmark's maintainer should know: on Town13 no policy can be booked for one. Until it is fixed,
  whether ours is shown them. The proposal is yes, from the map, which holds them: then nothing changes when the benchmark scores them.
- **Our job or the benchmark's launcher** (above; the proposal is our job).
