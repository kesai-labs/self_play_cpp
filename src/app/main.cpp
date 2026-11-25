// spc_train: the trainer executable.
//
//   spc_train [train] [--config <file.yaml>]... [section.key=value]...
//   spc_train --print-config [--config <file.yaml>]... [section.key=value]...
//
// The configuration starts from the compiled-in defaults (equal to the reference's opengigaflow.yaml), then
// applies the YAML files in order, then the overrides in order. The leading word "train" is accepted so that
// command lines written for `python -m opengigaflow.rl train ...` work unchanged.
// Multi-GPU: start one process per GPU with `mpirun -n <gpus> spc_train ...` or `srun --mpi=pmix ...`.
#include "comm/comm.hpp"
#include "config/trainer_config.hpp"
#include "env/env_config.hpp"
#include "ppo/trainer.hpp"

#include <csignal>
#include <print>
#include <string_view>

namespace {

void handle_stop_signal(int signal_number) {
    // first signal: finish the epoch and checkpoint; a second one terminates immediately
    spc::trainer_request_stop();
    std::signal(signal_number, SIG_DFL);
}

}  // namespace

int main(int argc, char **argv) {
    spc::Comm comm;
    spc::comm_init(comm, &argc, &argv);

    spc::TrainerConfig config;
    bool print_config = false;
    for (int arg_idx = 1; arg_idx < argc; ++arg_idx) {
        std::string_view arg = argv[arg_idx];
        spc::ConfigResult result;
        if (arg == "train" && arg_idx == 1) {
            continue;
        } else if (arg == "--print-config") {
            print_config = true;
        } else if (arg == "--config") {
            if (arg_idx + 1 >= argc) spc::comm_abort(comm, "--config needs a file name");
            result = spc::config_load_yaml_file(config, argv[++arg_idx]);
        } else if (arg.starts_with("--")) {
            spc::comm_abort(comm, std::format("unknown option '{}'; settings are written as section.key=value", arg));
        } else {
            result = spc::config_apply_override(config, arg);
        }
        if (!result) spc::comm_abort(comm, result.error());
    }
    if (spc::ConfigResult valid = spc::config_validate(config); !valid) spc::comm_abort(comm, valid.error());
    // before anything resolves env.map_dir (until 2026-11-25 the trainer read the option and did not apply it)
    spc::set_resource_root(config.runtime.resource_root);
    if (std::string env_error = spc::env_config_error(config.env); !env_error.empty()) spc::comm_abort(comm, env_error);
    if (print_config) {
        if (spc::comm_is_root(comm)) std::print("{}", spc::config_to_yaml(config, true));
        spc::comm_finalize(comm);
        return 0;
    }

    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);
    int exit_code = spc::trainer_run(config, comm);
    spc::comm_finalize(comm);
    return exit_code;
}
