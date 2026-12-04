# src/replay: the data of log-replay training

Host C++ (library `spc_replay`, program `spc_replay_pack` in `src/app`). Log-replay training (README.md sections 11
and 12) adds sub-environments in which one vehicle, the ego, is the policy's and every other agent replays a logged
scenario. This module turns converted nuPlan and NuRec scenarios into the one file those sub-environments read, the
**scenario store**. The simulator's side (reading the store, the tape environment) is in `sim/`.

State (2026-12-04): the store, its packer and their tests are done. The tape environment that reads the store is
not written yet, so nothing trains on it.

## Files

| File | What it does |
|---|---|
| `scenario_bin.{hpp,cpp}` | The simulator's scenario and map file (`.bin`) as plain C++ data: a complete reader and writer (reading a file and writing it back gives its bytes), `scenario_bin_subsample`. |
| `replay_store.{hpp,cpp}` | From a scenario to a tape (`replay_join_city`, `replay_subsample`, `replay_make_tape`), the file the reference loads for the same scenario (`replay_compose_oracle`), and the store's writer. |
| `replay_pack.{hpp,cpp}` | The packer on folders (`replay_pack`), its report, and the check and the summary of a store directory (`replay_store_check`, `replay_store_info`). |
| `sim/replay_store_format.h` | The store's layout: structs, constants and the description of what a frame block holds. Shared by the C simulator and this module. |
| `sim/replay_store.h` | The simulator's reader: maps the store, checks header and tables at open, checks a tape on request (`sim_api.h` `sim_replay_store_*`). |
| `sim/sim.c` (section "Log-replay store") | The simulator's own arithmetic for the packer: `sim_replay_remove_bad_trajectory`, `sim_replay_track_state`, `sim_replay_trig_fingerprint`. |

## What a store is

One file, `store.bin`, mapped read-only, next to a folder `maps/` with the map files its tapes refer to:

- **A tape per scenario**: the ego's log (67 frames: every third frame of a 20 s log at 10 Hz, so a step is 0.3 s
  as in self-play and an episode is 66 steps), its route as road indices of the map, the traffic controls with
  their states, and per frame one block with the agents that are valid in it ("partners").
- **A frame block holds the state the reference's replay shows for these agents at that frame**, as arrays of 16
  entries or a multiple (structure of arrays, 64-byte aligned): position, heading with its cosine and sine, size,
  radius, velocity, signed speed, the distance to the previous pose, and how many steps the agent has been standing.
  A tape environment copies and never computes.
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
environment is: a reset takes another tape, as if a new environment had been created for it.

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

(README.md section 12 has the conversion commands and their state. `--limit <n>` packs the first n files of each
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
  86 KB each. An estimate from the agent counts of the 200 converted scenarios is about 330 KB per scenario and
  roughly 56 GB for the train split's 170,000 scenarios. Not measured on the full set.

## Tests (`tests/replay/`, label `cpu`)

| Test | What it shows |
|---|---|
| `test_scenario_bin` | Reader and writer on every fixture: the file's bytes come back; the simulator loads what the writer wrote; subsampling. |
| `test_replay_mode` | The reference's replay mode with one policy-controlled ego per scenario, which had no test: replayed agents follow their logs, an infraction ends the episode, the fast paths give the reference's bits, the seed decides everything random. |
| `test_replay_store` | Tapes against the reference's replayed agents at every frame (NuRec scenes, a synthetic scenario for gaps, standing agents and type unknown, a logged collision, a nuPlan-like scenario joined to the Pittsburgh map); the join; drop reasons; damaged stores and tapes are refused. |
| `test_replay_pack` | The packer on folders as the converters write them: tables, map files, report, drop reasons, the tapes against the reference, thread independence, refusals, `replay_store_check` on changed directories. |

`SPC_REPLAY_NUPLAN_DATA=<folder with train_sample/, city/, city_source_ids/>` makes `test_replay_pack` also pack
real converted scenarios and compare each tape with the reference (on the cluster:
`experiments/log_replay_data/nuplan`). Without it that test case only says that it checked nothing; the repository
holds no nuPlan scenario.

## Open

- The tape environment in `sim/` (a sub-environment that reads a tape, a reset that switches tapes), tested bit
  for bit against the reference on the oracle files: observations, rewards, terminals.
- A `verify` mode of `spc_replay_pack` on that environment, for a sample of a packed store.
- The full pack on the cluster once the conversions are done; the store's real size.
