# src/replay: the data of log-replay training

Host C++ (library `spc_replay`, program `spc_replay_pack` in `src/app`). Log-replay training (AGENTS.md sections 11
and 12) adds sub-environments in which one vehicle, the ego, is the policy's and every other agent replays a logged
scenario. This module turns converted nuPlan and NuRec scenarios into the one file those sub-environments read, the
**scenario store**. The simulator's side (reading the store, the tape environment) is in `sim/`.

State (2026-12-05): the store, its packer, the tape environment that plays the store's tapes (`sim/replay_tape.h`;
`sim/README.md`, "Tape environments"), the trainer's option that trains on them (`extensions.log_replay`,
`src/ppo/README.md`, "Log replay") and their tests are done. In the cluster project folder are the store of the nuPlan
train split (`experiments/log_replay_store_nuplan`) and since 2026-12-07 one of both datasets
(`experiments/log_replay_store_nuplan_nurec`, the default); the dev PC has a small one of both (`experiments/log_replay_store_local`,
AGENTS.md section 2.3). `docs/history/log_replay.md` has the plan's state.

## Files

| File | What it does |
|---|---|
| `scenario_bin.{hpp,cpp}` | The simulator's scenario and map file (`.bin`) as plain C++ data: a complete reader and writer (reading a file and writing it back gives its bytes), `scenario_bin_subsample`. |
| `replay_store.{hpp,cpp}` | From a scenario to a tape (`replay_join_city`, `replay_subsample`, `replay_make_tape`), the file the reference loads for the same scenario (`replay_compose_oracle`), and the store's writer. |
| `replay_pack.{hpp,cpp}` | The packer on folders (`replay_pack`), its report, and the check and the summary of a store directory (`replay_store_check`, `replay_store_info`). |
| `sim/replay_store_format.h` | The store's layout: structs, constants and the description of what a frame block holds. Shared by the C simulator and this module. |
| `sim/replay_store.h` | The simulator's reader: maps the store, checks header and tables at open, checks a tape on request (`sim_api.h` `sim_replay_store_*`). |
| `sim/replay_tape.h` | The tape environments: the store's maps kept loaded (`sim_tape_maps_*`), a worker of single-ego sub-environments that play tapes (`sim_vec_env_create_tape`), a reset that switches to another tape. `sim/README.md` has the API, the config it needs, the lean step and the options. |
| `sim/tape_frame.h` | A frame block as the tape environment and the fast paths read it (`SimTapeFrame`), and what makes one of its entries an `Agent`. |
| `sim/sim.c` (section "Log-replay store") | The simulator's own arithmetic for the packer: `sim_replay_remove_bad_trajectory`, `sim_replay_track_state`, `sim_replay_trig_fingerprint`. |

## What a store is

One file, `store.bin`, mapped read-only, next to a folder `maps/` with the map files its tapes refer to:

- **A tape per scenario**: the ego's log (67 frames: every third frame of a 20 s log at 10 Hz, so a step is 0.3 s
  as in self-play and an episode is 66 steps), its route as road indices of the map, the traffic controls with
  their states, and per frame one block with the agents that are valid in it ("partners").
- **A frame block holds the state the reference's replay shows for these agents at that frame**, as arrays of 16
  entries or a multiple (structure of arrays, 64-byte aligned): position, heading with its cosine and sine, size,
  radius, velocity, signed speed, the distance to the previous pose, and how many steps the agent has been standing.
  A tape environment reads and never computes: a step tests collisions and builds the partner observation on these
  arrays as they are, and makes an `Agent` struct only of an agent the ego comes close to (`sim/README.md`, "The
  lean step"). The check of a tape holds the distance to the previous pose to the two poses it belongs to.
- **Maps stay loaded.** nuPlan's scenarios lie on four city maps; a NuRec scene is its own map. The store's map
  table names the files with size and hash, so a store is never used with other maps than it was packed with.
- **Datasets** (`nuplan`, `nurec`) are contiguous ranges of scenarios: the draw of a scenario picks a dataset by
  weight, then a scenario of it.

Exactness: every number of a block that is derived from the log is computed by the reference's own functions in
`sim/sim.c` (`load_pose_from_log`, `move_expert`, `update_agent_speed`, `remove_bad_trajectories`), not by a copy
of their formulas. `tests/replay/test_replay_store.cpp` steps the reference's replay through each scenario and
compares every replayed agent's state with the tape at every frame, bit for bit. Three behaviours of the
reference that a tape has to reproduce, each with a test:

- **`remove_bad_trajectories`**: at load the reference replays the whole log once and makes the replayed agent
  that the logged ego first runs into invalid at frame 0. The packer runs that function on the logs
  (`sim_replay_remove_bad_trajectory`); the tape leaves the agent out of frame 0. The file a test hands to the
  reference (`replay_compose_oracle`) holds the log as it is: the reference applies the rule itself, and applying
  it twice is not the same as once.
- **Agents of type unknown keep their motion at a reset.** `set_start_position` gives every replayed agent its
  logged pose and clears its velocity, except for type 0, which it leaves alone. In an environment's first episode
  such an agent therefore shows at frame 0 what that first pass over the log left: the logged velocity of the
  second to last frame, or none if the pass found the agent invalid at some frame (it does not move it again). The
  tape's frame 0 holds exactly that (`SimReplayStartMotion`). In nuPlan about half of the agents are of type 0
  (static objects, mostly with zero velocity; a standing agent's signed speed is -0 when cosine and sine of its
  heading are both negative, which is how the test found it).
- **`seconds_stopped`** counts every step at which an agent's speed is below 0.2 m/s, and an invalid agent has
  speed 0: an agent that appears at frame 40 standing has "stood" for 40 steps. The block's `stopped_steps` is that
  count; the time is `dt` added that many times.

A tape matches **the first episode of a reference environment** on the same scenario. That is what a tape
environment is: a reset takes another tape, as if a new environment had been created for it, and what the policy
sees of the episode (observations, rewards, terminals, truncations, masks, the episode's log) is the reference's bit
for bit (`tests/replay/test_replay_tape.cpp`).

cosf and sinf: the tapes hold the cosine and sine of every heading, computed where the store was packed. The
header records a fingerprint of that machine's `cosf` and `sinf` (`sim_replay_trig_fingerprint`), and
`replay_store_check` refuses a store whose fingerprint differs from the machine's. Pack where you train.

## From the converters' folders to a store

```bash
P=experiments/log_replay_data            # in the cluster project folder
build/release/src/app/spc_replay_pack pack --output experiments/log_replay_store \
    --nuplan /cephfs/data/nuplan/PufferDrive_log_replay/train \
    --nuplan-city $P/nuplan/city --nuplan-city-source-ids $P/nuplan/city_source_ids \
    --nurec $P/nurec/train_bins --threads 64
build/release/src/app/spc_replay_pack check experiments/log_replay_store   # every tape, every map file
build/release/src/app/spc_replay_pack info experiments/log_replay_store    # header and tables as text
```

(`docs/history/log_replay.md` has the conversion commands and their state. `--limit <n>` packs the first n files of each
dataset for a trial.)

- **nuPlan.** The converter's scenario files are crops of a city around the ego's path, recentred, with the
  source's lane ids; `metadata.jsonl` names each file's origin. `replay_join_city` finds the city as the one that
  has every lane of the ego's route by id, with the lane's first point within a millimetre of where the scenario
  puts it, moves agents and stop lines into the city's frame (in double, rounded once) and turns lane ids into the
  city file's road indices. The city maps are needed twice: as the simulator loads them, and converted with
  `--no_reindex` for the lane ids. The scenarios packed are the metadata's lines, in the order of their file names.
- **NuRec.** Every `.bin` of the folder is a scene with its own map; the map file of the store is the scene
  without agents, traffic controls and objects (`replay_map_only`).
- **What cannot become a tape is dropped, never repaired**, and counted by its reason (`ReplayDrop`): a file that
  cannot be read, an ego without a route, not valid in every frame or not a vehicle (the reference treats an agent
  of type unknown differently at a reset, and no tape is tested with such an ego; in a sample of 300 of the converted
  train scenarios every ego is a vehicle with a route), a log shorter than 199 frames, numbers that
  are not finite, a valid pose near `INVALID_POSITION` (where the simulator parks invalid agents), a route or
  controlled lane that is no lane of the map, no city for a nuPlan scenario. `report.json` in the store directory
  has the counts, the first five files of each reason, and the statistics (agents and partners per frame, tape
  sizes, scenarios with an agent taken out of frame 0).
- The work per scenario runs on `--threads` threads; one thread writes, in order. The same folders give the same
  bytes whatever the thread count (tested).

## Measured

- Six real nuPlan scenarios (Pittsburgh, from the 200 converted on 2026-12-04) and the four NuRec scenes of
  `tests/golden/alpasim` pack without a drop, and every tape matches the reference's replay on its map at every
  frame (`test_replay_pack` with `SPC_REPLAY_NUPLAN_DATA`, see Tests).
- The join is exact on those six: every route lane is in the city, its first point where the scenario puts it.
- Size: a block entry is 62 bytes and a block is padded to 16 entries. The six nuPlan scenarios are quiet ones (20
  agents, 4.9 partners per frame) and take 77 KB each; the four NuRec scenes (18.5 agents, 9.7 partners per frame)
  86 KB each. The 200 converted scenarios of the four cities (job 13144 on the cluster: Las Vegas 98, Singapore 45,
  Boston 33, Pittsburgh 24) pack without a drop in 1.1 s on 32 threads (0.9 GB at the peak): 343 KB each, 71.4
  partners per frame, at most 402 in a frame, 803 agents, 72 traffic controls and 69 route lanes in a scenario.
- The whole nuPlan train split (job 13157 on `rtx-01`, 2026-12-05; `experiments/log_replay_store_nuplan` in the
  cluster project folder): the conversion wrote 169,726 scenarios (4 failed there, "Route computation failed for ego
  vehicle"), and all of them pack without a drop, in 134 s on 64 threads (3.3 GB at the peak): 67.17 GB of tapes,
  396 KB each (at most 2.5 MB), 84.2 partners per frame (at most 659), at most 1,418 agents, 94 traffic controls and
  90 route lanes in a scenario (35.0 and 12.7 on average), 812 scenarios with an agent taken out of frame 0. Las
  Vegas has 112,557 of the scenarios, Singapore 25,133, Pittsburgh 18,609, Boston 13,427. `spc_replay_pack check`
  finds the store sound in 38 s. The 200 converted first are not a sample of it: 71.4 partners per frame, 343 KB.
- The converted train split, read while its conversion ran (2026-12-04 21:05, 63,403 files of about 170,000; a
  sample of 300): every ego is a vehicle with a route (1 to 71 lanes, median 11) and valid in all of its 201 frames,
  so none of the 300 would be dropped for its ego. A file has 6 to 864 agents, median 170: far more than the six
  scenarios of the test sample (at most 16 replayed agents in a frame), which is what the size of the store and the
  cost of a replay step depend on.
- Tape environments on the same six scenarios and on the fixtures: every episode is the reference's (see Tests).
  With the training defaults and random driving all 12 episodes on the real scenarios end with a terminal.
- Both datasets (job 13829 on `rtx-01`, 2026-12-07; `experiments/log_replay_store_nuplan_nurec`): the nuPlan train split
  as above and 1,739 of the 1,744 NuRec train scenes (5 dropped: 192 log frames, a tape needs 199), each on its own map:
  171,465 scenarios on 1,743 maps, 67.50 GB, packed in 103 s on 64 threads and checked in 35 s. A NuRec tape has 189 KB
  on average, 35.5 partners per frame, at most 220; the NuRec map files are 1.57 GB. The dev PC's store (NuRec's 1,739
  and 200 nuPlan scenarios) has 2.0 GB.
- **A NuRec tape's frame 0 has almost no partners** (2026-12-09; `docs/history/highway_130.md`, the item on
  `nurec_1_random_12_scene-22ab49c5`). NuRec's scene files mark nearly every agent but the ego invalid in log frame 0
  and valid from log frame 1, 2 or 3, and a tape takes the log's frames as they are: in 24 scenes of the store frame 0
  holds 0.9 partners and frame 1 holds 44.4 (nuPlan: 83.6 and 83.1), and the four NuRec files of
  `tests/golden/alpasim` are the same. So the first observation of a NuRec episode shows a road without its traffic.
  The cause is py123d's NuRec parser: its 10 Hz grid starts 100 ms before the second rig timestamp, which is before the
  recording begins (88 ms in the scene read), with the ego extrapolated there and no track sampled yet. Not counted
  over the whole store, and nothing is changed: a later first log frame for NuRec's tapes is the user's call.
- **No nuPlan scenario of the stores is from nuPlan's val or test split, so none is a Val14 scenario** (asked by the
  user, 2026-12-07; job 13833; scripts in `experiments/scratch/nuplan_split_check/` here and in the cluster project
  folder). A scenario's id is the hash of "split:log:timestamp". Each of the 169,726 ids (the same in both stores) is
  the hash of a frame of one of the 13,180 `nuplan_train` logs, none that of a val or test frame; 100 val ids planted
  as a control were all found. Those logs are nuplan-devkit's official train list, which shares no log and no drive
  with val and test; the 1,118 scenarios the evaluations score lie in 328 logs of the official val list. The same car
  never recorded a training scenario within 1.2 h of a val log.
  What the official split does not separate: nuPlan splits by day and city (arXiv 2403.04133; no such pair is shared),
  but one training drive, `2021.07.23.23.47.09_veh-35` in Las Vegas (269 scenarios), ran past midnight into a val day,
  while three val cars drove nearby (within 100 m in 23 of its scenarios, within 300 m in 60), so its tapes replay some
  of the same traffic and the val cars themselves. One Val14 scenario is seen that way,
  `b1034855ca2b526f`, from a car 70 m away (174 of the 451 road users within 50 m of its ego are in the tape); two
  more share 1 to 4 passing cars. One scenario is at most 0.0009 of the score. The drive is still in the stores.
- **The store is the whole nuPlan train split** (asked by the user, 2026-12-07; `hours.py` in the same folder): all
  13,180 logs, 981 h. The 20 s scenarios follow each other from a log's first frame and cover 943 h (96.2 %: Las Vegas
  625 h, Singapore 140, Pittsburgh 103, Boston 75); the other 38 h are the logs' ends, shorter than a scenario. The
  conversion lost nothing: the 5,603 raw train databases on the dev PC (all cities but Las Vegas) hold the same 334 h.
  Val has 94 h and test 100 h, so the public files hold 1,174 h; the paper's 1,282 h are not broken down there.
- Starts (2026-12-07, job 13850; `docs/history/log_replay.md`, "Starts off the road"): of the 169,726 nuPlan scenarios 1,185
  start with the ego's box over a road edge, 35 with its route used up, none inside another agent; of NuRec's 1,739
  scenes 7, 2 and none. A training does not play them (`valid_starts_only`, `sim/README.md`).
- **Static obstacles in a tape** (asked by the user, 2026-12-11; `experiments/scratch/static_obstacles/`): only
  nuPlan's generic objects (poles, bollards, debris; type 0 in the simulator). The converter writes nuPlan's cones,
  barriers and construction signs into the file's object section, which the simulator skips (`load_map_sections`)
  and the packer leaves out, so no tape has them; NuRec's labels have none. In the 200 converted nuPlan scenarios:
  89.5 standing type-0 agents per scenario, 0.39 m across at the median (0.18 m the shortest), 2.7 % of them within
  1.75 m of a drivable lane's centreline and 87 % 1.75 to 5 m from it, beside the road; they are 36 % of the 20
  nearest partners of the logged ego. Not in the tapes: 14.4 cones per scenario (942 of 2,875 within 1.75 m of a
  lane's centreline, 157 within 3 m of the logged ego's path) and 5.1 barriers. Nothing from the converter to the
  simulator removes an agent for standing off the road; the converter's `invalid_agent_overlap` (nuPlan preset: a
  track without route that touches a routed one at any frame loses every frame) zeroed 8 of the 18,118 type-0 tracks.
  NuRec's 1,744 scenes: 0.2 standing type-0 agents per scene, 2.3 m at the median. The evaluations send static
  objects only where their box overlaps a lane (nuPlan's `partner_tracked_objects`, CARLA's `COSIM_STATIC_PROPS`).
- Memory and loading time of the maps a rank keeps loaded: `sim/README.md`, "The maps' road lists". Per
  sub-environment a worker holds 2.4 KB of its own.
- A row on the dev PC, one worker with the lists of the visited cells built (`env_throughput tape`, ms per 1,024 rows,
  2026-12-07): 2.36 for the 200 nuPlan scenarios, 3.36 for NuRec's 1,739 (their 1,739 maps do not stay in the CPU's
  caches; 78 of them: 1.80), 2.53 for nine parts nuPlan and one NuRec; a self-play worker 1.51.
- Tape environments on the cluster's 200 real scenarios: every episode is the reference's (`test_replay_tape`,
  job 13144: 4 episodes per scenario, 1,883,672 replayed agent steps; with the lean step again in jobs 13166 and
  13172, 131,727 checks), and every tape of the 200 is the reference's replay at every frame (`test_replay_pack`,
  jobs 13157 and 13166, 62 to 74 s).
- What a replay row costs (one thread, `env_throughput tape` against `single` on the same core): before the lean
  step 5.0 ms per 1,024 rows against 2.17 ms with random actions, 4.99 against 1.86 ms with zero actions, 2.3 to 2.7
  self-play rows (job 13144, the 200 scenarios). With the lean step 3.40 ms on 200 scenarios of the split and 4.31 ms
  on the whole split, against 2.17: 1.6 and 2.0 self-play rows (job 13172; `sim/README.md`, "What a replay row
  costs", has the counters and where the rest goes). `docs/history/log_replay.md` has what a training with the option costs.

## Tests (`tests/replay/`, label `cpu`)

| Test | What it shows |
|---|---|
| `test_scenario_bin` | Reader and writer on every fixture: the file's bytes come back; the simulator loads what the writer wrote; subsampling. |
| `test_replay_mode` | The reference's replay mode with one policy-controlled ego per scenario, which had no test: replayed agents follow their logs, an infraction ends the episode, the fast paths give the reference's bits, the seed decides everything random. |
| `test_replay_store` | Tapes against the reference's replayed agents at every frame (NuRec scenes, a synthetic scenario for gaps, standing agents and type unknown, a logged collision, a nuPlan-like scenario joined to the Pittsburgh map); the join; drop reasons; damaged stores and tapes are refused (also a displacement that is not the distance to the previous pose); `sim_replay_store_populate` maps every page, and reports a file that lost its end instead of a SIGBUS later. |
| `test_replay_pack` | The packer on folders as the converters write them: tables, map files, report, drop reasons, the tapes against the reference, thread independence, refusals, `replay_store_check` on changed directories. |
| `test_replay_tape` | Tape environments next to the reference's replay of the same scenario with the same seed, bit for bit: observation rows, rewards, terminals, truncations, masks, the state of the ego and of every replayed agent, the episode's log. Whole logs with the ego keeping its logged speed, the training defaults with random driving and staggered first episodes, episode after episode on one sub-environment, sub-environments stepped in turn, evaluation metrics and the CaRL reward mode, the fast paths and float16 rows. `retire_at_route_end` (the goal at the route's end ends the episode, where the reference gives it again at every step to an ego that stands inside its radius, and the option changes nothing else), `truncate_at_route_end` (the goal there ends the episode as its time limit does, unpaid and still in the last row, which is the reference's bit for bit; no step removes the ego, a reset without route left does), `valid_starts_only` (on a store of good and bad starts: the episodes are those without the option, in their order, less the ones that start off the road, next to a road edge, at their route's end or inside another agent; a named scenario is played as it is; the first episode stays the staggered one), `ego_follows_log` (the reference's replay with `sdc_controller` replay; the ego on its log), `env.human_pose_reward` (the reward and the value head's columns are the reference's replay mode's with the training defaults, behind the CaRL mode's columns, in the fast paths and as float16 rows; an ego that follows its log earns the whole rate at every step, so the reward reads the frame the ego is at), the ego's goals at every step, the lean step against the step that copies every replayed agent (every bit), the draw of scenarios (weights, seeds), what is refused. On 16 scenarios of three datasets and six maps: two nuPlan-like ones joined to the Pittsburgh city map, the four NuRec scenes, ten synthetic ones made for one behaviour each (agents that appear and leave, a standing obstacle, a rear-end collision alone and with a pedestrian in the ego's way at the same step, two collisions in one episode whose first partner leaves the scene, an overlap at the reset with a moving and with a standing ego, a red light the ego runs, an ego that starts 2.5 m before the end of its route, inside the drawn radius of its last goal: the reset takes the reached goal back, the first step consumes it, and the ego is removed at the route's end; an ego that stands 5 m before the end of its route); with `SPC_REPLAY_NUPLAN_DATA` also real nuPlan scenarios on their city. The one place where a tape environment's row is not the reference's, the partner slots of a removed ego (`sim/README.md`, "The one difference"), is compared apart: everything else in such a row, and that it has mask 0 and its step a terminal. |
| `mutate_replay_tape.py` | Not a test of the suite: changes one place of `sim/replay_tape.h`, of `sim/tape_frame.h` or of what the fast paths do for a tape sub-environment (the lean step, the at-fault code) at a time, in a copy of the checkout, and requires `test_replay_tape` to fail. Run it after a change of that code (its file comment says how). 2026-12-05: 163 mutations, 144 caught, 19 survive as the equivalents they are (each with its reason in the script), none to look at. |

`SPC_REPLAY_NUPLAN_DATA=<folder with train_sample/, city/, city_source_ids/>` makes `test_replay_pack` also pack
real converted scenarios and compare each tape with the reference, and `test_replay_tape` play each of them next to
the reference on the scenario laid over its city (four episodes each, two of them over the whole log). On the
cluster: `experiments/log_replay_data/nuplan`. Without it those test cases only say that they checked nothing; the
repository holds no nuPlan scenario.

## Open

- The store of a full run, nuPlan and NuRec together, once NuRec's train scenes are converted (AGENTS.md section
  12, step 3): the nuPlan split alone is packed (above).
- Where a full run reads the store from: the job's `/dev/shm` or CephFS, and the NUMA node of its pages
  (`docs/history/log_replay.md`).
