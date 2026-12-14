# The evaluations of a training run, sourced by submit_run_evals.sh (jobs of their own, side by side) and
# run_evals_in_job.sh (one after the other inside the training job): DEFAULT_EVALUATIONS, the site scripts in the order
# they run. nuPlan reactive and non-reactive, self-play, longest6 v2 and AlpaSim (about 2, 1.5, 12, 25 and 38 minutes
# on a whole 8-GPU node: the evaluations of k_0117_3000, nuPlan as it runs since 2026-12-04, self-play estimated for
# its 20,000 scenarios; AlpaSim since 2026-11-29, user: "when you run eval suites include alpasim"), the short ones
# first, so that a training job reports its first results soonest, and CARLA's Town13 validation last (since
# 2026-12-09, user: "Make town 13 eval one that is automatically queued at the end of training (or executed in
# parallel)"; it takes as long as its slowest route, an hour and more: eval/README.md, "CARLA Town13 validation"),
# beside it since 2026-12-14 the same routes on CARLA 1.0, "Town 13 1.0" (user: "add this as a second town 13 benchmark";
# it is to replace the original one; eval/README.md, "Town 13 1.0").
# Not by default: longest6 v1 (user, 2026-11-26: "disable evals for longest6 v1 by default"; add
# 5_eval_longest6_v1.sh to EVALUATIONS for it). Not in the reference.
DEFAULT_EVALUATIONS="3_eval_nuplan_reactive.sh 4_eval_nuplan_nonreactive.sh 2_eval_selfplay.sh 6_eval_longest6_v2.sh 7_eval_alpasim.sh 8_eval_town13_val.sh 9_eval_town13_1_0.sh"
