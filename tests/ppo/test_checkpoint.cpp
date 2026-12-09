// Checkpoint files: model and trainer state round trips, pruning of older models, and rejected files.
#include "ppo/checkpoint.hpp"
#include "io/safetensors.hpp"
#include "policy/policy_io.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <limits>

namespace {

using namespace spc;
namespace fs = std::filesystem;

ParamLayout small_layout() {
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 64;
    sizes.actor_head_width = sizes.critic_head_width = 64;
    return param_layout(policy_shape(PolicyObservationLayout{}, sizes));
}

std::string metadata_value(const SafetensorsFile &file, std::string_view key) {
    for (const auto &[metadata_key, value] : file.metadata) {
        if (metadata_key == key) return value;
    }
    return {};
}

std::vector<float> ramp(int64_t count, float scale) {
    std::vector<float> values(count);
    for (int64_t index = 0; index < count; ++index) values[index] = scale * (float) (index % 1000) - 3.0f;
    return values;
}

// A fresh, empty directory under the build tree's scratch area.
std::string scratch_dir(const char *name) {
    fs::path path = fs::path(SPC_REPO_ROOT) / "build" / "test_scratch" / name;
    fs::remove_all(path);
    fs::create_directories(path);
    return path.string();
}

}  // namespace

TEST_CASE(trainer_state_round_trips_tensors_and_counters) {
    ParamLayout layout = small_layout();
    std::string dir = scratch_dir("checkpoint_state");
    TrainerStateTensors tensors{ramp(layout.total_count, 0.001f), ramp(layout.total_count, 0.002f),
                                ramp(layout.total_count, 0.003f)};
    TrainerCounters counters{.epoch = 150, .global_step = 314572800, .replay_step = 78643200,
                             .optimizer_step_count = 4321, .permutation_counter = 450, .ema_max = 3.1052068017306738,
                             .best_score = -std::numeric_limits<double>::infinity()};
    REQUIRE(checkpoint_save_trainer_state(dir, layout, tensors, counters, "my_run").has_value());
    auto loaded = checkpoint_load_trainer_state(dir + "/" + TRAINER_STATE_FILE_NAME, layout);
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    CHECK_ARRAY_EQ(loaded->tensors.params, tensors.params);
    CHECK_ARRAY_EQ(loaded->tensors.first_moment, tensors.first_moment);
    CHECK_ARRAY_EQ(loaded->tensors.second_moment, tensors.second_moment);
    CHECK_EQ(loaded->counters.epoch, counters.epoch);
    CHECK_EQ(loaded->counters.global_step, counters.global_step);
    CHECK_EQ(loaded->counters.replay_step, counters.replay_step);
    CHECK(loaded->replay_step_recorded);
    CHECK_EQ(loaded->counters.optimizer_step_count, counters.optimizer_step_count);
    CHECK_EQ(loaded->counters.permutation_counter, counters.permutation_counter);
    CHECK_EQ(loaded->counters.ema_max, counters.ema_max);  // exact: the text form round-trips doubles
    CHECK(std::isinf(loaded->counters.best_score) && loaded->counters.best_score < 0);

    // a layout with other sizes does not accept the file
    PolicySizes other_sizes;
    ParamLayout other_layout = param_layout(policy_shape(PolicyObservationLayout{}, other_sizes));
    auto mismatch = checkpoint_load_trainer_state(dir + "/" + TRAINER_STATE_FILE_NAME, other_layout);
    CHECK(!mismatch.has_value());
    CHECK(!checkpoint_load_trainer_state(dir + "/missing.safetensors", layout).has_value());
}

TEST_CASE(model_files_use_state_dict_names_and_only_the_newest_is_kept) {
    ParamLayout layout = small_layout();
    std::string dir = scratch_dir("checkpoint_models");
    std::vector<float> params = ramp(layout.total_count, 0.001f);
    auto first = checkpoint_save_model(dir, layout, params, 50);
    REQUIRE(first.has_value());
    CHECK_EQ(*first, dir + "/models/model_opengigaflow_000050.safetensors");
    auto second = checkpoint_save_model(dir, layout, params, 100);
    REQUIRE(second.has_value());
    CHECK(!fs::exists(*first));
    CHECK(fs::exists(*second));

    auto file = safetensors_read(*second);
    REQUIRE(file.has_value());
    CHECK_EQ(file->tensors.size(), layout.tensors.size());
    // PyTorch state_dict order: both backbones, then both heads
    CHECK_EQ(file->tensors.front().name, "actor_backbone.ego_encoder.0.weight");
    CHECK_EQ(file->tensors.back().name, "critic_head.2.bias");
    bool critic_backbone_before_actor_head = false;
    for (size_t index = 0; index + 1 < file->tensors.size(); ++index) {
        if (file->tensors[index].name.starts_with("critic_backbone.") && file->tensors[index + 1].name == "actor_head.0.weight") {
            critic_backbone_before_actor_head = true;
        }
    }
    CHECK(critic_backbone_before_actor_head);

    auto loaded = checkpoint_load_model(*second, layout);
    REQUIRE(loaded.has_value());
    CHECK_ARRAY_EQ(*loaded, params);

    // copies are whole and atomic
    std::string copy_path = dir + "/final_model.safetensors";
    REQUIRE(checkpoint_copy_file(*second, copy_path).has_value());
    CHECK_EQ(fs::file_size(copy_path), fs::file_size(*second));
    auto copied = checkpoint_load_model(copy_path, layout);
    REQUIRE(copied.has_value());
    CHECK_ARRAY_EQ(*copied, params);
    CHECK(!checkpoint_copy_file(dir + "/missing", copy_path).has_value());
}

TEST_CASE(files_of_another_network_design_are_refused) {
    PolicySizes sizes;
    auto layout_of = [&](TrunkActivation activation, EncoderNorm norm) {
        return param_layout(policy_shape(PolicyObservationLayout{}, sizes, PolicyDesign{activation, norm}));
    };
    const ParamLayout reference = layout_of(TrunkActivation::gelu, EncoderNorm::layer_norm);
    const ParamLayout relu = layout_of(TrunkActivation::relu, EncoderNorm::layer_norm);
    const ParamLayout rms = layout_of(TrunkActivation::gelu, EncoderNorm::rms_norm);
    const ParamLayout second = layout_of(TrunkActivation::relu, EncoderNorm::rms_norm);
    // a ReLU trunk has the reference's tensors; an RMSNorm has no bias: 1,152 values and 6 tensors fewer per network
    CHECK_EQ(relu.total_count, reference.total_count);
    CHECK_EQ(relu.tensors.size(), reference.tensors.size());
    CHECK_EQ(rms.total_count, reference.total_count - 2 * 1152);
    CHECK_EQ(rms.tensors.size(), reference.tensors.size() - 12);
    for (const ParamTensor &tensor : rms.tensors) CHECK(!tensor.name.ends_with("_encoder.1.bias"));

    struct Case {
        const ParamLayout *saved, *loaded;
        bool accepted;
    };
    int case_idx = 0;
    for (Case test_case : {Case{&reference, &reference, true}, Case{&second, &second, true}, Case{&reference, &relu, false},
                           Case{&relu, &reference, false}, Case{&reference, &rms, false}, Case{&rms, &reference, false},
                           Case{&second, &relu, false}, Case{&relu, &second, false}}) {
        std::string dir = scratch_dir(std::format("checkpoint_design_{}", case_idx++).c_str());
        const ParamLayout &saved = *test_case.saved;
        std::vector<float> params = ramp(saved.total_count, 0.001f);
        auto model_path = checkpoint_save_model(dir, saved, params, 10);
        REQUIRE(model_path.has_value());
        REQUIRE(checkpoint_save_trainer_state(dir, saved, TrainerStateTensors{params, params, params}, TrainerCounters{}, "run")
                    .has_value());
        auto model = checkpoint_load_model(*model_path, *test_case.loaded);
        auto state = checkpoint_load_trainer_state(dir + "/" + TRAINER_STATE_FILE_NAME, *test_case.loaded);
        CHECK_EQ(model.has_value(), test_case.accepted);
        CHECK_EQ(state.has_value(), test_case.accepted);
        if (!test_case.accepted && model.has_value()) test::note("a model of another design was accepted");
    }

    // The heads' precision (policy.fp32_heads) is recorded and checked like the other two choices, although the
    // tensors are the same: a run continues with the numerics it was trained with.
    const ParamLayout bf16_heads = param_layout(policy_shape(
        PolicyObservationLayout{}, sizes, PolicyDesign{TrunkActivation::relu, EncoderNorm::rms_norm, false}));
    CHECK_EQ(bf16_heads.total_count, second.total_count);
    CHECK_EQ(bf16_heads.tensors.size(), second.tensors.size());
    for (Case test_case : {Case{&bf16_heads, &bf16_heads, true}, Case{&bf16_heads, &second, false},
                           Case{&second, &bf16_heads, false}}) {
        std::string dir = scratch_dir(std::format("checkpoint_design_{}", case_idx++).c_str());
        const ParamLayout &saved = *test_case.saved;
        std::vector<float> params = ramp(saved.total_count, 0.001f);
        auto model_path = checkpoint_save_model(dir, saved, params, 10);
        REQUIRE(model_path.has_value());
        REQUIRE(checkpoint_save_trainer_state(dir, saved, TrainerStateTensors{params, params, params}, TrainerCounters{}, "run")
                    .has_value());
        auto file = safetensors_read(*model_path);
        REQUIRE(file.has_value());
        CHECK_EQ(metadata_value(*file, "design.head_precision"), saved.design.fp32_heads ? "float32" : "bfloat16");
        auto model = checkpoint_load_model(*model_path, *test_case.loaded);
        auto state = checkpoint_load_trainer_state(dir + "/" + TRAINER_STATE_FILE_NAME, *test_case.loaded);
        CHECK_EQ(model.has_value(), test_case.accepted);
        CHECK_EQ(state.has_value(), test_case.accepted);
        if (!model) CHECK(model.error().find("policy.fp32_heads") != std::string::npos);
    }

    // A file that records no design (older runs, converted reference checkpoints) loads into a layout with the same
    // tensors, whatever the trunk activation; a LayerNorm model does not load into an RMSNorm layout.
    std::string dir = scratch_dir("checkpoint_design_unrecorded");
    std::vector<float> params = ramp(reference.total_count, 0.001f);
    std::vector<TensorEntry> entries = policy_param_entries(reference, params);
    std::string path = dir + "/plain.safetensors";
    REQUIRE(safetensors_write(path, entries, {}).has_value());
    CHECK(checkpoint_load_model(path, reference).has_value());
    CHECK(checkpoint_load_model(path, relu).has_value());
    auto into_rms = checkpoint_load_model(path, rms);
    CHECK(!into_rms.has_value());
    if (!into_rms) CHECK(into_rms.error().find("rms_norm") != std::string::npos);

    // The same for a trainer state without a recorded design, as the runs before 2026-11-21 15:00 wrote them:
    // relaunching such a run directory with RMSNorm configured must not continue it without its norm biases.
    std::vector<TensorEntry> state_entries;
    std::vector<std::string> state_names;  // TensorEntry::name is a std::string: build the prefixed names first
    for (const char *prefix : {"policy/", "adam_first_moment/", "adam_second_moment/"}) {
        for (TensorEntry entry : policy_param_entries(reference, params)) {
            entry.name = prefix + entry.name;
            state_entries.push_back(entry);
        }
    }
    const std::vector<std::pair<std::string, std::string>> state_metadata = {
        {"state_version", TRAINER_STATE_VERSION}, {"run_name", "old_run"}, {"epoch", "7"},
        {"global_step", "14336"},                {"optimizer_step_count", "63"}, {"permutation_counter", "21"},
        {"ema_max", "1.5"},                      {"best_score", "-inf"},
    };
    const std::string state_path = dir + "/" + TRAINER_STATE_FILE_NAME;
    REQUIRE(safetensors_write(state_path, state_entries, state_metadata).has_value());
    auto old_state = checkpoint_load_trainer_state(state_path, reference);
    if (!old_state) test::note(old_state.error());
    REQUIRE(old_state.has_value());
    CHECK_EQ(old_state->counters.epoch, (int64_t) 7);
    CHECK_ARRAY_EQ(old_state->tensors.second_moment, params);
    // a state from before 2026-12-09 has no count of the replay rows, and says so; one that is not a count is refused
    CHECK(!old_state->replay_step_recorded);
    CHECK_EQ(old_state->counters.replay_step, (int64_t) 0);
    for (const char *malformed : {"many", "-4", "12.5"}) {
        std::vector<std::pair<std::string, std::string>> with_count = state_metadata;
        with_count.emplace_back("replay_step", malformed);
        REQUIRE(safetensors_write(state_path, state_entries, with_count).has_value());
        auto refused = checkpoint_load_trainer_state(state_path, reference);
        CHECK(!refused.has_value());
        if (!refused) CHECK(refused.error().find("replay_step") != std::string::npos);
    }
    REQUIRE(safetensors_write(state_path, state_entries, state_metadata).has_value());
    CHECK(checkpoint_load_trainer_state(state_path, relu).has_value());  // the same tensors: cannot be told apart
    auto state_into_rms = checkpoint_load_trainer_state(state_path, rms);
    CHECK(!state_into_rms.has_value());
    if (!state_into_rms) CHECK(state_into_rms.error().find("rms_norm") != std::string::npos);
    CHECK(!checkpoint_load_trainer_state(state_path, second).has_value());
}

// extensions.shared_network: the one backbone is stored once, under the actor's names, and the choice is recorded
// like the other three. A layout with two backbones does not take such a file and the other way round, with or
// without the record: without it the tensors themselves tell (critic_backbone.* missing, or left over).
TEST_CASE(a_shared_network_is_stored_once_and_not_exchanged_with_two_backbones) {
    PolicySizes sizes;
    const PolicyDesign two_design{TrunkActivation::relu, EncoderNorm::rms_norm, false, false};
    const PolicyDesign shared_design{TrunkActivation::relu, EncoderNorm::rms_norm, false, true};
    const ParamLayout two = param_layout(policy_shape(PolicyObservationLayout{}, sizes, two_design));
    const ParamLayout shared = param_layout(policy_shape(PolicyObservationLayout{}, sizes, shared_design));
    int64_t backbone_tensor_count = 0, backbone_value_count = 0;
    for (const ParamTensor &tensor : two.tensors) {
        if (!tensor.name.starts_with("critic_backbone.")) continue;
        backbone_tensor_count += 1;
        backbone_value_count += tensor.element_count;
    }
    CHECK_EQ(backbone_value_count, (int64_t) 3542784);
    CHECK_EQ(shared.total_count, two.total_count - backbone_value_count);
    CHECK_EQ((int64_t) shared.tensors.size(), (int64_t) two.tensors.size() - backbone_tensor_count);

    struct Case {
        const ParamLayout *saved, *loaded;
        bool accepted;
    };
    int case_idx = 0;
    for (Case test_case : {Case{&shared, &shared, true}, Case{&shared, &two, false}, Case{&two, &shared, false}}) {
        std::string dir = scratch_dir(std::format("checkpoint_shared_{}", case_idx++).c_str());
        const ParamLayout &saved = *test_case.saved;
        std::vector<float> params = ramp(saved.total_count, 0.001f);
        auto model_path = checkpoint_save_model(dir, saved, params, 10);
        REQUIRE(model_path.has_value());
        const TrainerStateTensors tensors{params, ramp(saved.total_count, 0.002f), ramp(saved.total_count, 0.003f)};
        REQUIRE(checkpoint_save_trainer_state(dir, saved, tensors, TrainerCounters{}, "run").has_value());
        const std::string state_path = dir + "/" + TRAINER_STATE_FILE_NAME;

        auto file = safetensors_read(*model_path);
        REQUIRE(file.has_value());
        CHECK_EQ(metadata_value(*file, "design.shared_network"), saved.design.shared_network ? "true" : "false");
        CHECK_EQ(file->tensors.size(), saved.tensors.size());
        auto state_file = safetensors_read(state_path);
        REQUIRE(state_file.has_value());
        CHECK_EQ(metadata_value(*state_file, "design.shared_network"), saved.design.shared_network ? "true" : "false");
        CHECK_EQ(state_file->tensors.size(), 3 * saved.tensors.size());
        if (saved.design.shared_network) {
            // PyTorch's state_dict order without the critic's backbone: the backbone, then both heads
            CHECK_EQ(file->tensors.front().name, "actor_backbone.ego_encoder.0.weight");
            CHECK_EQ(file->tensors.back().name, "critic_head.2.bias");
            for (const TensorEntry &entry : file->tensors) CHECK(!entry.name.starts_with("critic_backbone."));
            for (const TensorEntry &entry : state_file->tensors) CHECK(entry.name.find("critic_backbone.") == std::string::npos);
        }

        auto model = checkpoint_load_model(*model_path, *test_case.loaded);
        auto state = checkpoint_load_trainer_state(state_path, *test_case.loaded);
        CHECK_EQ(model.has_value(), test_case.accepted);
        CHECK_EQ(state.has_value(), test_case.accepted);
        if (test_case.accepted) {
            REQUIRE(model.has_value() && state.has_value());
            CHECK_ARRAY_EQ(*model, params);
            CHECK_ARRAY_EQ(state->tensors.params, tensors.params);
            CHECK_ARRAY_EQ(state->tensors.first_moment, tensors.first_moment);
            CHECK_ARRAY_EQ(state->tensors.second_moment, tensors.second_moment);
        } else {
            // the error names the setting to change
            if (!model) CHECK(model.error().find("extensions.shared_network") != std::string::npos);
            if (!state) CHECK(state.error().find("extensions.shared_network") != std::string::npos);
        }
    }

    // Files that record no design (a converted .pt file; a state written by hand): the tensors decide.
    std::string dir = scratch_dir("checkpoint_shared_unrecorded");
    const std::vector<float> two_params = ramp(two.total_count, 0.001f);
    const std::vector<float> shared_params = ramp(shared.total_count, 0.001f);
    const std::string two_path = dir + "/two.safetensors", shared_path = dir + "/shared.safetensors";
    REQUIRE(safetensors_write(two_path, policy_param_entries(two, two_params), {}).has_value());
    REQUIRE(safetensors_write(shared_path, policy_param_entries(shared, shared_params), {}).has_value());
    CHECK(checkpoint_load_model(two_path, two).has_value());
    CHECK(checkpoint_load_model(shared_path, shared).has_value());
    auto two_into_shared = checkpoint_load_model(two_path, shared);  // every tensor found, the critic's backbone left over
    CHECK(!two_into_shared.has_value());
    if (!two_into_shared) CHECK(two_into_shared.error().find("two backbones") != std::string::npos);
    auto shared_into_two = checkpoint_load_model(shared_path, two);
    CHECK(!shared_into_two.has_value());
    if (!shared_into_two) CHECK(shared_into_two.error().find("critic_backbone.") != std::string::npos);

    const std::vector<std::pair<std::string, std::string>> state_metadata = {
        {"state_version", TRAINER_STATE_VERSION}, {"run_name", "run"}, {"epoch", "7"},
        {"global_step", "14336"},                {"optimizer_step_count", "63"}, {"permutation_counter", "21"},
        {"ema_max", "1.5"},                      {"best_score", "-inf"},
    };
    for (const ParamLayout *saved : {&two, &shared}) {
        const std::vector<float> &params = saved == &two ? two_params : shared_params;
        std::vector<TensorEntry> state_entries;
        for (const char *prefix : {"policy/", "adam_first_moment/", "adam_second_moment/"}) {
            for (TensorEntry entry : policy_param_entries(*saved, params)) {
                entry.name = prefix + entry.name;
                state_entries.push_back(entry);
            }
        }
        const std::string state_path = dir + (saved == &two ? "/two_state.safetensors" : "/shared_state.safetensors");
        REQUIRE(safetensors_write(state_path, state_entries, state_metadata).has_value());
        CHECK(checkpoint_load_trainer_state(state_path, *saved).has_value());
        auto other = checkpoint_load_trainer_state(state_path, saved == &two ? shared : two);
        CHECK(!other.has_value());
        if (!other) CHECK(other.error().find(saved == &two ? "two backbones" : "critic_backbone.") != std::string::npos);
    }
}

// A trainer state records its optimizer and is refused for another one (with Muon the first moment of a hidden matrix
// is Muon's momentum buffer; the trainer asks for muon, so the states of the AdamW runs from before 2026-12-01 are
// refused); a state written before the record existed is AdamW's.
TEST_CASE(trainer_states_record_their_optimizer) {
    ParamLayout layout = small_layout();
    std::string dir = scratch_dir("checkpoint_optimizer");
    const std::string path = dir + "/" + TRAINER_STATE_FILE_NAME;
    TrainerStateTensors tensors{ramp(layout.total_count, 0.001f), ramp(layout.total_count, 0.002f),
                                ramp(layout.total_count, 0.003f)};
    REQUIRE(checkpoint_save_trainer_state(dir, layout, tensors, TrainerCounters{}, "run", "muon").has_value());
    auto file = safetensors_read(path);
    REQUIRE(file.has_value());
    CHECK_EQ(metadata_value(*file, "optimizer"), std::string("muon"));
    auto loaded = checkpoint_load_trainer_state(path, layout, "muon");
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    CHECK_ARRAY_EQ(loaded->tensors.first_moment, tensors.first_moment);
    auto as_adamw = checkpoint_load_trainer_state(path, layout);  // the default: adamw
    CHECK(!as_adamw.has_value());
    if (!as_adamw) {
        CHECK(as_adamw.error().find("holds the state of the optimizer muon, not adamw") != std::string::npos);
    }

    REQUIRE(checkpoint_save_trainer_state(dir, layout, tensors, TrainerCounters{}, "run").has_value());
    file = safetensors_read(path);
    REQUIRE(file.has_value());
    CHECK_EQ(metadata_value(*file, "optimizer"), std::string("adamw"));
    CHECK(checkpoint_load_trainer_state(path, layout, "adamw").has_value());
    CHECK(!checkpoint_load_trainer_state(path, layout, "muon").has_value());

    // the same state without the record
    std::vector<std::pair<std::string, std::string>> metadata;
    for (const auto &entry : file->metadata) {
        if (entry.first != "optimizer") metadata.push_back(entry);
    }
    const std::string old_path = dir + "/old_state.safetensors";
    REQUIRE(safetensors_write(old_path, file->tensors, metadata).has_value());
    CHECK(checkpoint_load_trainer_state(old_path, layout, "adamw").has_value());
    CHECK(!checkpoint_load_trainer_state(old_path, layout, "muon").has_value());
}

TEST_CASE(run_directory_of_a_model_file) {
    CHECK_EQ(checkpoint_run_dir_of_model("/data/run7/models/model_opengigaflow_000050.safetensors"), "/data/run7");
    CHECK_EQ(checkpoint_run_dir_of_model("/data/run7/best_models/best_model_000050.safetensors"), "/data/run7");
    CHECK_EQ(checkpoint_run_dir_of_model("/data/run7/final_model.safetensors"), "/data/run7");
    CHECK_EQ(checkpoint_run_dir_of_model("final_model.safetensors"), ".");
}
