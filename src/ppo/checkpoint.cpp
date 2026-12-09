#include "ppo/checkpoint.hpp"

#include "io/file_util.hpp"
#include "io/safetensors.hpp"
#include "policy/policy_io.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>

namespace spc {

namespace {

namespace fs = std::filesystem;

std::string metadata_value(const SafetensorsFile &file, const std::string &key) {
    for (const auto &[metadata_key, value] : file.metadata) {
        if (metadata_key == key) return value;
    }
    return {};
}

template <class Number>
bool parse_number(const std::string &text, Number &value) {
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size();
}

// Doubles go through their shortest round-trip text, with the non-finite values spelled out.
std::string format_double(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value > 0 ? "inf" : "-inf";
    return std::format("{}", value);
}

bool parse_double(const std::string &text, double &value) {
    if (text == "nan") {
        value = std::nan("");
        return true;
    }
    if (text == "inf" || text == "-inf") {
        value = text == "inf" ? INFINITY : -INFINITY;
        return true;
    }
    return parse_number(text, value);
}

void add_design_metadata(const ParamLayout &layout, std::vector<std::pair<std::string, std::string>> &metadata) {
    metadata.emplace_back("design.trunk_activation", trunk_activation_name(layout.design.trunk_activation));
    metadata.emplace_back("design.encoder_norm", encoder_norm_name(layout.design.encoder_norm));
    metadata.emplace_back("design.head_precision", head_precision_name(layout.design.fp32_heads));
    metadata.emplace_back("design.shared_network", shared_network_name(layout.design.shared_network));
}

// An error text when the file records another design than the layout's; empty when it matches or records none.
std::string design_mismatch(const SafetensorsFile &file, const ParamLayout &layout) {
    struct Choice {
        const char *key, *expected, *config_key;
    };
    for (Choice choice :
         {Choice{"design.trunk_activation", trunk_activation_name(layout.design.trunk_activation), "policy.backbone_activation"},
          Choice{"design.encoder_norm", encoder_norm_name(layout.design.encoder_norm), "extensions.encoder_norm"},
          Choice{"design.head_precision", head_precision_name(layout.design.fp32_heads), "policy.fp32_heads"},
          Choice{"design.shared_network", shared_network_name(layout.design.shared_network),
                 "extensions.shared_network"}}) {
        std::string recorded = metadata_value(file, choice.key);
        if (!recorded.empty() && recorded != choice.expected) {
            return std::format("the file holds a network with {} {}, the configuration says {} ({})", choice.key,
                               recorded, choice.expected, choice.config_key);
        }
    }
    return {};
}

std::vector<TensorEntry> prefixed_entries(const ParamLayout &layout, const std::vector<float> &values,
                                          const std::string &prefix) {
    std::vector<TensorEntry> entries = policy_param_entries(layout, values);
    for (TensorEntry &entry : entries) entry.name = prefix + entry.name;
    return entries;
}

}  // namespace

std::string checkpoint_model_path(const std::string &data_dir, int64_t epoch) {
    return std::format("{}/models/model_opengigaflow_{:06d}.safetensors", data_dir, epoch);
}

std::expected<std::string, std::string> checkpoint_save_model(const std::string &data_dir, const ParamLayout &layout,
                                                              const std::vector<float> &params, int64_t epoch) {
    std::string models_dir = data_dir + "/models";
    if (auto created = create_directories(models_dir); !created) return std::unexpected(created.error());
    std::string model_path = checkpoint_model_path(data_dir, epoch);
    if (!fs::exists(model_path)) {
        std::vector<TensorEntry> entries = policy_param_entries(layout, params);
        std::vector<std::pair<std::string, std::string>> metadata = {{"format", "pt"}, {"epoch", std::to_string(epoch)}};
        add_design_metadata(layout, metadata);
        if (auto written = safetensors_write(model_path, entries, metadata); !written) {
            return std::unexpected(written.error());
        }
    }
    std::error_code error;
    for (const fs::directory_entry &entry : fs::directory_iterator(models_dir, error)) {
        std::string name = entry.path().filename().string();
        bool is_model = name.starts_with("model_") && name.ends_with(".safetensors");
        if (is_model && entry.path() != fs::path(model_path)) fs::remove(entry.path(), error);
    }
    return model_path;
}

std::expected<void, std::string> checkpoint_save_trainer_state(const std::string &data_dir, const ParamLayout &layout,
                                                               const TrainerStateTensors &tensors,
                                                               const TrainerCounters &counters,
                                                               const std::string &run_name,
                                                               const std::string &optimizer) {
    if (auto created = create_directories(data_dir); !created) return std::unexpected(created.error());
    std::vector<TensorEntry> entries = prefixed_entries(layout, tensors.params, "policy/");
    for (TensorEntry &entry : prefixed_entries(layout, tensors.first_moment, "adam_first_moment/")) entries.push_back(entry);
    for (TensorEntry &entry : prefixed_entries(layout, tensors.second_moment, "adam_second_moment/")) entries.push_back(entry);
    std::vector<std::pair<std::string, std::string>> metadata = {
        {"state_version", TRAINER_STATE_VERSION},
        {"run_name", run_name},
        {"epoch", std::to_string(counters.epoch)},
        {"global_step", std::to_string(counters.global_step)},
        {"replay_step", std::to_string(counters.replay_step)},
        {"optimizer_step_count", std::to_string(counters.optimizer_step_count)},
        {"permutation_counter", std::to_string(counters.permutation_counter)},
        {"ema_max", format_double(counters.ema_max)},
        {"best_score", format_double(counters.best_score)},
        {"optimizer", optimizer},
    };
    add_design_metadata(layout, metadata);
    return safetensors_write(data_dir + "/" + TRAINER_STATE_FILE_NAME, entries, metadata);
}

std::expected<LoadedTrainerState, std::string> checkpoint_load_trainer_state(const std::string &path,
                                                                            const ParamLayout &layout,
                                                                            const std::string &optimizer) {
    auto file = safetensors_read(path);
    if (!file) return std::unexpected(file.error());
    if (metadata_value(*file, "state_version") != TRAINER_STATE_VERSION) {
        return std::unexpected(std::format("{} is not a state_version {} trainer state", path, TRAINER_STATE_VERSION));
    }
    if (std::string mismatch = design_mismatch(*file, layout); !mismatch.empty()) {
        return std::unexpected(std::format("{}: {}", path, mismatch));
    }
    std::string recorded_optimizer = metadata_value(*file, "optimizer");
    if (recorded_optimizer.empty()) recorded_optimizer = "adamw";  // states written before the key existed
    if (recorded_optimizer != optimizer) {
        return std::unexpected(std::format("{}: the file holds the state of the optimizer {}, not {}: a run continues "
                                           "only with its own optimizer (the trainer steps with muon; adamw alone was "
                                           "the setting extensions.optimizer=adamw until 2026-12-01)",
                                           path, recorded_optimizer, optimizer));
    }
    LoadedTrainerState state;
    struct Group {
        const char *prefix;
        std::vector<float> *target;
    };
    for (Group group : {Group{"policy/", &state.tensors.params},
                        Group{"adam_first_moment/", &state.tensors.first_moment},
                        Group{"adam_second_moment/", &state.tensors.second_moment}}) {
        auto values = policy_params_from_file(layout, *file, group.prefix);
        if (!values) return std::unexpected(std::format("{}: {}", path, values.error()));
        *group.target = std::move(*values);
    }
    // every tensor of the layout was found by name in each of the three groups, so an equal count means the file has
    // no other tensor (a state written before designs were recorded, of a LayerNorm network, for an RMSNorm layout)
    if (file->tensors.size() != 3 * layout.tensors.size()) {
        return std::unexpected(std::format("{}: the file has {} tensors, a trainer state of the configured network has "
                                           "{} (a LayerNorm run for a configuration with extensions.encoder_norm "
                                           "rms_norm, or a run with two backbones for extensions.shared_network true?)",
                                           path, file->tensors.size(), 3 * layout.tensors.size()));
    }
    TrainerCounters &counters = state.counters;
    bool parsed = parse_number(metadata_value(*file, "epoch"), counters.epoch) &&
                  parse_number(metadata_value(*file, "global_step"), counters.global_step) &&
                  parse_number(metadata_value(*file, "optimizer_step_count"), counters.optimizer_step_count) &&
                  parse_number(metadata_value(*file, "permutation_counter"), counters.permutation_counter) &&
                  parse_double(metadata_value(*file, "ema_max"), counters.ema_max) &&
                  parse_double(metadata_value(*file, "best_score"), counters.best_score);
    if (!parsed) return std::unexpected(std::format("{}: a counter is missing or malformed in the metadata", path));
    // the replay rows beside the self-play steps: states written before 2026-12-09 do not have the key
    const std::string replay_step_text = metadata_value(*file, "replay_step");
    state.replay_step_recorded = !replay_step_text.empty();
    const bool replay_step_parsed = parse_number(replay_step_text, counters.replay_step) && counters.replay_step >= 0;
    if (state.replay_step_recorded && !replay_step_parsed) {
        return std::unexpected(std::format("{}: the counter replay_step is malformed in the metadata (\"{}\")", path,
                                           replay_step_text));
    }
    return state;
}

std::expected<std::vector<float>, std::string> checkpoint_load_model(const std::string &path,
                                                                    const ParamLayout &layout) {
    auto file = safetensors_read(path);
    if (!file) return std::unexpected(file.error());
    if (std::string mismatch = design_mismatch(*file, layout); !mismatch.empty()) {
        return std::unexpected(std::format("{}: {}", path, mismatch));
    }
    auto params = policy_params_from_file(layout, *file, "");
    if (!params) {
        return std::unexpected(std::format("{}: {} (is this a policy for the configured network sizes?)", path,
                                           params.error()));
    }
    // every tensor of the layout was found by name, so an equal count means the file has no other tensor
    if (file->tensors.size() != layout.tensors.size()) {
        return std::unexpected(std::format("{}: the file has {} tensors, the configured network has {} (a LayerNorm "
                                           "model for a network with extensions.encoder_norm rms_norm, or a model "
                                           "with two backbones for extensions.shared_network true?)",
                                           path, file->tensors.size(), layout.tensors.size()));
    }
    return params;
}

std::expected<void, std::string> checkpoint_copy_file(const std::string &source_path, const std::string &target_path) {
    std::ifstream source(source_path, std::ios::binary);
    if (!source) return std::unexpected(std::format("cannot open '{}'", source_path));
    std::string bytes((std::istreambuf_iterator<char>(source)), std::istreambuf_iterator<char>());
    auto writer = atomic_file_begin(target_path);
    if (!writer) return std::unexpected(writer.error());
    if (auto written = write_all(writer->file_descriptor, bytes.data(), bytes.size(), target_path); !written) {
        atomic_file_abort(*writer);
        return std::unexpected(written.error());
    }
    return atomic_file_commit(*writer);
}

std::string checkpoint_run_dir_of_model(const std::string &model_path) {
    fs::path directory = fs::path(model_path).parent_path();
    std::string name = directory.filename().string();
    if (name == "models" || name == "best_models") directory = directory.parent_path();
    return directory.empty() ? std::string(".") : directory.string();
}

}  // namespace spc
