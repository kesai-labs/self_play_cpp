// Run folders for the wandb tests: the settings file and metrics lines as the trainer writes them.
#pragma once

#include "io/json.hpp"
#include "io/jsonl_writer.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/run_data.hpp"

#include <format>
#include <string>
#include <string_view>

namespace wandb_test {

// A run folder with its settings and no metrics yet. The run is complete at step total_epochs * 100.
inline std::string new_run_folder(std::string_view name, int total_epochs = 25, std::string_view run_name = "run_a") {
    std::string folder = fresh_directory(name);
    write_file(folder + "/config_full.yaml",
               std::format("wandb: true\nwandb_project: proj\nwandb_group: grp\nrun_name: {}\ntag: null\n"
                           "train:\n  total_timesteps: {}\n  learning_rate: 0.0005\n",
                           run_name, total_epochs * 100));
    return folder;
}

inline std::string epoch_line(int epoch, int64_t steps_per_epoch = 100, double wall_time_offset = 0.0) {
    const spc::JsonlMetric metrics[] = {
        {"SPS", 1000.0 + epoch},
        {"environment/score", epoch / 100.0},
        {"profile/rollout_seconds", 3.0},
        {"profile/update_seconds", 6.0},
    };
    return spc::jsonl_format_line(epoch * steps_per_epoch, 1.7e9 + 10.0 * epoch + wall_time_offset, metrics);
}

// Appends the lines of epochs first..last to the folder's metrics.jsonl, as the trainer does.
inline void write_epochs(const std::string &folder, int first, int last, int64_t steps_per_epoch = 100,
                         double wall_time_offset = 0.0) {
    std::string lines;
    for (int epoch = first; epoch <= last; ++epoch) lines += epoch_line(epoch, steps_per_epoch, wall_time_offset);
    append_file(folder + "/metrics.jsonl", lines);
}

// The settings an upload of the folder leaves on the server: the trainer's, and wandb's own entry next to them.
inline std::string uploaded_config_of(const std::string &folder) {
    spc::JsonValue config = spc::json_parse(spc::wandb_config_json_from_yaml(read_file(folder + "/config_full.yaml")).value()).value();
    spc::json_object_set(config, "_wandb", spc::wandb_own_settings_entry());
    return spc::json_write(config);
}

}  // namespace wandb_test
