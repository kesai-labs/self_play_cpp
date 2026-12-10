# The nuPlan evaluation, six times faster

A log, moved out of `AGENTS.md` section 12 on 2026-12-09 as it stood: what was tried and found, in the order it was
written, with job numbers and the user's words. Nobody reads it by default. What holds now is in `AGENTS.md` (results
in section 1, options and defaults in section 4, decisions in section 11, what is open in section 12); where the two
differ, `AGENTS.md` is right. "Section N" in the text is a section by the number it had in `AGENTS.md`: the table at the top of `AGENTS.md`
says which file holds it. "Section 12", "this section",
"above" and "below" that point beyond an item mean the other files of this folder, which its `README.md` lists in
the order they had. Add to the log as the work goes on.

- **The nuPlan evaluation is six times faster since commit 449320c, and checked through the site scripts** (user,
  2026-12-04: "Try speeding it up then", and whether more than 384 workers help; section 8.1 has the measurements
  and the answer: no; then "I pulled the changed on the cluster. Run 2 nuPlan evals for both settings to test it").
  Jobs 13007 (reactive) and 13008 (non-reactive) ran `3_` and `4_eval_nuplan_*.sh` of the clone on a copy of
  `k_0117_3000`'s model (the project folder's `experiments/scratch/nuplan_speed/run/`), as plain scripts in 400-CPU
  jobs on `rtx-01` beside another user's job, which held the node until the night: both passed with `scenarios.csv`
  and `overview.csv` byte-identical to jobs 12709 and 12710, in 2 min 3 s (after 61 s of building the programs) and
  1 min 31 s. Job 13009 was the reactive one again with `STAGE_DIR=/tmp`, the node's local SSD: byte-identical,
  2 min 23 s; the default stays the job's memory (section 11). The scripts' own
  `#SBATCH` header (a whole 8-GPU node in `dev`) is unchanged and was not used. The records of the measurements
  (jobs 12981 to 12993, the probe, the experiment scripts) are in `experiments/scratch/nuplan_speed/` here and in
  the project folder (1 GB there). **Not done, in the order of what they would bring:** the co-simulation servers
  still link cuBLAS and cuBLASLt (600 MB, through `src/policy`'s parameter layout), which is why the job copies
  them; the two nuPlan evaluations still take a whole 8-GPU node each for 2 min without using a GPU (one job for
  both would leave the suite four jobs, which `dev` runs at once); the last third of the simulations' 78 s is the
  tail of long scenarios; the CARLA and AlpaSim jobs were not looked at for the same file-system pattern (section
  9.3).
