# Where this project's runs go on Weights & Biases, for the cluster's batch scripts:
#   source tools/wandb_env.sh
# Decided by the user on 2026-11-22: the server the reference trainer's runs use, the team bern_jaeger-ke-sai (not
# emerge_, where the reference's runs are), project self_play_cpp (given to the trainer as wandb_project).
# Each value can be set before sourcing this file to send runs somewhere else.
#
# The key is never in this repository. On the cluster it is the single line of the file .wandb_key in the project
# folder (mode 600; the user put it there on 2026-11-22). It is good for that team only: with it the server
# refuses a run for emerge_. spc_wandb reads the file itself (WANDB_API_KEY_FILE) and never prints the key.
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
export WANDB_ENTITY="${WANDB_ENTITY:-bern_jaeger-ke-sai}"
if [ -z "${WANDB_API_KEY:-}" ] && [ -z "${WANDB_API_KEY_FILE:-}" ] && [ -f /cephfs/home/bjaeger/self_play_cpp/.wandb_key ]; then
    export WANDB_API_KEY_FILE=/cephfs/home/bjaeger/self_play_cpp/.wandb_key
fi
