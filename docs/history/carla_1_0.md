# Town13 validation on CARLA 1.0: what it needed, and the port

2026-12-14. The user: "we have a new benchmarking folder that contains the CARLA leaderboard 2.1 with the new CARLA version
1.0.0, (we used to use 0.9.16). I would like for you to analyse what needs to be done to port our town 13 benchmark to this
version (for now we will have both)." Then, to the analysis: "add this as a second town 13 benchmark, which we call Town 13 1.0
for now. In the future we will remove the original one once we successfully transistioned to the new one. Do the Car
calibrations. Do your work on a seperate copy of the code and only copy it into the main folder once I approved, so we don't mix
up commits." Our Town13 validation runs on CARLA 0.9.15, not 0.9.16.

What holds now is in `eval/README.md`, "Town 13 1.0", and `eval/cosim/README.md`, "Leaderboard 2.1 on CARLA 1.0" and "CARLA 1.0's
car". This page is how it came about. Scripts, logs and the two dumps of Town13: `experiments/scratch/carla_1_0_port/` on
`bernhard-jaeger-kesai` (its `README.md`). All measurements were made there, with CARLA 1.0 under `-nullrhi` at 20 Hz.

## Where things are

- **The benchmark:** `/home/jaeger/ordnung/internal/benchmarking` (`kesai-labs/benchmarking`, `bb14e40`; on the cluster
  `/cephfs/home/bjaeger/benchmarking`). Its root is the CARLA 1.0 leaderboard with nine fixes; `bench/` has the launcher, the
  scoring and the definition (`bench/BENCHMARK.md`; against 0.9.15: `bench/docs/DIFFERENCES_FROM_0915.md`). Its rules
  (`AGENTS.md` there): no agents or model settings in it, no silent change of the benchmark.
- **CARLA 1.0:** `/home/jaeger/ordnung/internal/CARLA_1.0` and `/cephfs/home/bjaeger/CARLA_1.0`, the same build with Town13
  installed. Built from commit `1ad2c15c`; the benchmark pins `3ea16611`, which is the one commit after it and changes only
  what documentation the package ships (GitHub's comparison of the two). The wheels' checksums differ.

## What carried over unchanged

- **The map.** Town13's OpenDRIVE file differs from 0.9.15's in one thing: 1,485 crosswalks have the type `crosswalk`
  instead of `-1`. The 79,325 lane waypoints are equal to the centimetre. `experiments/carla_large_maps/opendrive__Town13.bin`
  fits as it is (calibration shift 0.00 m).
- **The traffic lights.** All 1,138 match, with the same timers. Every stop point the leaderboard scores in 1.0 is one it scores
  in 0.9.15 (median 0.000 m apart). 1.0 reports the trigger boxes unturned, so 181 lights lose their second scored lane
  (1,139 points, 0.9.15: 1,320).
- **The routes.** The 20 routes and their scenarios are equal but for 12 blockers (`container`, now `dumpster`).
- **The leaderboard towards the agent.** The order of the calls, the route's points and their thinning, 20 Hz. The red light and
  stop sign tests and the constants of every other test are the same.
- **The normalized driving score (NDS).** CaRL's parser computes it from the route completion and the list of infractions, whose
  names are the same in both leaderboards' records.
- **CPU-only jobs.** Under `-nullrhi` the server uses no GPU (the definition allows it for agents without cameras). A route run
  took 1.9 cores (server 1.3) and about 10 GB (server 6 to 8, agent and policy server 4), as on 0.9.15.

## What broke, and what was done

1. **The agent did not import:** `srunner` is gone. Leaderboard 2.1 has a class of its own (`CosimAgentLeaderboard21`); the module
   imports `srunner` only for the two others. The ego comes by its role name `hero`, an open door from `Vehicle.is_door_open` (true
   after `open_door`; the car's box does not grow).
2. **The policy server refused the car:** next section.
3. **There are no stop signs.** 1.0 makes the 1,065 `Sign_Stop` signals of Town13 actors of the type `traffic.unknown` (0.9.15:
   1,064 `traffic.stop`), all with one default trigger box, its centre 2.5 to 11.8 m (median 4.0 m) from where 0.9.15 has the
   sign's. The leaderboard's `RunningStopTest` asks for `traffic.stop`, so it can never book one. The agent works them out from
   the OpenDRIVE file by 0.9.15's rule (`StopSignComponent.cpp`: the trigger 3 m before the sign, in the lane that leads to it;
   for a sign inside a junction, before that lane's end). It took two tries: a sign's landmark is named again on every road of its
   junction, and the word painted on the road (`Stencil_STOP`) is a landmark of the same type. Result: 1,065 signs in 0.03 s, each of
   0.9.15's 1,064 within 0.011 m. Other towns were not looked at.
4. **The box tables were 0.9.15's.** 1.0 reports a turned prop's box as wrongly (by its title also upstream's issue 10375), so
   there are tables per CARLA version: seven of the eight parked-car meshes have new names, the cone is 0.24 m where it was
   0.17, the container 2.70 by 0.83 m (0.97 by 0.51), the chain barrier 0.84 by 0.12 m. New on Town13: `dumpster`, `busstop`,
   `haybale`, `kiosk_01` (the leaderboard's replacements for `busstoplb`, `haybalelb` and `foodcart`, which 1.0 lacks).
5. **The telemetry's ground truth** imports CaRL's `run_stop_sign2`, which imports `srunner`. Leaderboard 2.1 uses the server's own
   criteria, as 1.0 does.
6. **The driving score is another one.** The evaluator writes Leaderboard 2.1's (`1 / (1 + sum of costs)`) into
   `score_composed`. `bench/common/score.py` computes both from the same records, and the job calls it.
7. **The job script** named 0.9.15 throughout. It has `BENCHMARK=town13_1_0` now, which shares every setting of ours with
   `town13_val` and sets the program, the evaluator, the path, a new server per route run, two attempts and a home per worker.

## The car

`vehicle.lincoln.mkz` has the old car's box (4.89 by 1.84 m) and another drive train. With 0.9.15's gains it would speed up by
0.6 to 2.3 m/s² when asked to hold its speed (worked out from the measurements, not driven).

- **Throttle.** A first look at held throttles by speed (`pedal_probe.py`) showed only that no line per gear fits. Held throttles from
  rest and from 30 m/s, with every tick's gear (`car_map_probe.py`, `fit_car_map.py`), gave the form: (acceleration + drag) /
  throttle² is one number per gear and speed, for throttles of 0.26 to 0.9, and over gears one curve of ratio × speed. Two things
  stood in the way. A throttle of exactly 0 is another regime, with engine braking by gear, so drag is measured with 0.01. And
  full throttle from rest spins the wheels (the tyres hold 8 m/s²): first gear up to 18 m/s, then gears 3, 6 and 5, and 2.2 m/s² from
  15 to 20 m/s. In a car that moves in second gear or higher it does nothing of the kind (`full_throttle_probe.py`). The first analysis
  took the standing start for the car and wrote that the cap of 2.6 m/s² was out of reach above 15 m/s; it is within reach up to 28.8.
- **Slopes.** Driven with this map, route 0 was off by 0.120 m/s² on average and the error followed the road's slope. On slopes of 1 to 3°
  (`slope_probe.py`) the car feels g × sin(slope) whole from 4.4 m/s on, less below, and stays where it stands. The actor's
  pitch is no measure of the slope: the body stands 0.25° nose down and dips when it brakes. So the agent sends the slope of the
  lane under the ego. The error fell to 0.035.
- **Standing still** needed a design of its own. Our hold for the other cars (slower than 0.1 m/s after braking) hardly ever engaged with
  the first, throwaway adapter, and the car rocked: it read faster than 0.1 m/s on 70 % of the ticks of its stops. It matters for
  the score, because "blocked" and "stopped at a stop sign" are both a speed below 0.1 m/s. `low_speed_probe.py`: the standing car
  moves from a throttle of 0.245 on (0.33 m/s²), and from 0.05 m/s on it follows 0.03 m/s². A policy at a red light asks for such
  small accelerations on most ticks, which in training moves its car by millimetres. So the jerk model's own car goes on in the
  held car's place until it has a speed CARLA's car can roll at. One more case turned up in the tests with a stand-in car: the jerk
  model comes to its stop inside a step and then asks for nothing, and the car would roll on at 0.12 m/s; it is now asked for what
  stops it.
- **Steer.** The front wheels' angle per unit of steer falls from 57.4° at 1 m/s to 37.5° at 31 m/s (`steer_table_probe.py`, on a generated
  plane, because CARLA's `EmptyMap` has no ground).

## The job

Rehearsed with the real script, real CARLA 1.0 servers and the benchmark's real scoring, while a stand-in for the evaluator connected,
ticked the world and then wrote the record that the 0.9.15 job 15251 has for the route and seed (`job_rehearsal/`). Six route runs on
three workers and 60 on four: a new server for each, none left over, nothing written into the home or the temporary folder. Eight
more on four workers loaded Town13: 44 to 52 s from the connection to the last tick, where a single server loads the town in 20 to 33.
`results.csv` is that job's (DS 5.4226, route completion 48.87 %, NDS 10.5093), and the benchmark's `score.py` gives the same records 5.42 by
Leaderboard 2.0's rules and 10.72 by 2.1's.

## Driven

Our agent and policy server with `k_0169_2000` on the real routes, with the leaderboard's parked cars and 14 to 27 cars of the traffic
manager, without the leaderboard's scenarios (`tree_drive.py`; no environment with `py_trees` 2.6.0 existed yet). No collision in any
of them; the collision sensor works. The error is the mean of |acceleration reached - asked for| over the driven ticks, the route's
summary line of the policy server:

| Drive | Route 0 | Route 5 |
|---|---|---|
| a throwaway table of throttle by speed | 300 s: 0.16 to 0.22 m/s² | 600 s, up to 24 m/s: the same |
| the pedal map of the car | 300 s: 0.120 | 600 s, up to 29.6 m/s: 0.083 |
| and the road's slope | 280 s: 0.035 | 330 s: 0.028 |
| and the last fix at standstill | 280 s: 0.035 | 330 s from the route's start, up to 8 m/s: 0.033 |
| the state of the code: goal lanes, gates and the parked horizon of cb48f91, `-corelimit=4` | 280 s: 0.036 | the same 330 s: 0.033 |
| the saved 0.9.15 drives, other stretches | 0.8 to 1.0 | |

The yaw rate reached is 0.995 to 0.999 of the one asked for. The car stands at lights and signs for up to 16 s at a time and leaves
the brake when the policy wants to move: the shortest moves in the last drives were 0.2 to 0.5 m.

`-corelimit=4`, with which the benchmark's launcher starts its servers, changes no pace: route 0's first 120 s ran at 1.43 and 1.41
times real time with it and at 1.43 and 1.45 without, in turns (`core_limit_ab.sh`), with 52 threads for 78 and 7 % less CPU
time. The job uses it, since Unreal would otherwise make its threads for all of a node's cores.

## Running CARLA 1.0

- Start the program itself, `CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping CarlaUnreal -nullrhi -nosound
  -carla-rpc-port=<p>`: 5 s until it answers, 20 to 33 s to load Town13. A fresh server per route costs next to nothing.
- A `carla.Client` made before the server listens never connects. Make a new one per try (`carla_ready` does).
- It ignores SIGTERM: SIGKILL. A new server takes the ports of one killed the moment before without trouble, with or without a
  client still connected (`port_reuse.py`, 12 rounds). Without a client in synchronous mode it runs free, 35,000 frames/s on 3 cores.
- The client writes the maps into `~/carlaCache/1.0` (105 MB for Town13), the server a small settings file per start into
  `~/.config/Epic/CarlaUnreal`, whatever `XDG_CONFIG_HOME` says. The job gives every worker a home of its own.

## Open

- **A whole route.** The user installed the environment `carla1` here the same evening, and the evaluator drove routes 0, 3 and 13
  with their scenarios through the job script (`job_rehearsal/real_run.sh`: three at a time, 1.2 to 1.5 times real time, 23 GB in
  all). Ended by hand (SIGINT) after 139, 193 and 192 s of game time: 5.3, 6.4 and 6.4 % of the route, no infraction, three replay
  pages, and records with the status Failed, which the job rightly takes for unfinished. The telemetry's own off-road criterion fired
  for 2 s in one turn of routes 3 and 13, 110 s in; the leaderboard booked nothing. Not seen yet: a door that a scenario opens, a
  prop without an entry in the box table, the end of a route.
- **On the cluster** the user makes the environment, and CARLA 1.0's program there lacked the right to be executed on 2026-12-14
  (`chmod +x .../CarlaUnreal-Linux-Shipping`): the job refuses to start without it.
- **Then the cluster:** the whole benchmark for one model on both versions, and one seed through `bench/eval_agent.sh`, to see that
  both ways give the same score. 40 CARLA 1.0 servers have not been started from the shared file system yet; the benchmark's own
  launcher copies the 22 GB to the node first.
- **The stop signs** (above) are for the benchmark's maintainer to know: on Town13 no policy can be booked for one.
