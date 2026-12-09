// The co-sims' CPU policy (src/cosim/cosim_policy.hpp) against the outputs of the same networks for the same
// observation rows (tests/golden/cosim/policy_<run>.safetensors; the committed outputs are PyTorch's float32 CPU ones,
// recorded by tools/export_cosim_goldens.py until 2026-11-25, git history): the reference design and the second design
// with bf16 heads and one shared backbone, both small; and the value head's own inputs of a CaRL-reward run. Golden
// update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): the outputs are written from this policy first
// (write_outputs; obs_rows is the input).
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_policy.hpp"
#include "io/safetensors.hpp"
#include "ppo/policy_config.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/golden_safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

constexpr const char *kGoldenDir = "tests/golden/cosim";

// The run's settings as the co-sim reads them (config_load_run_settings: the files lack the keys that came later, and
// those read as the design the run trained).
spc::TrainerConfig run_config(const std::string &run) {
    auto loaded = spc::config_load_run_settings(std::format("{}/run_{}", kGoldenDir, run));
    if (!loaded) test::note(loaded.error());
    REQUIRE(loaded.has_value());
    return loaded->config;
}

// The shadow env's observation layout (the clean-eval profile keeps every lane and boundary slot; 40 partner slots).
spc::ObservationLayout shadow_layout(const spc::TrainerConfig &config) {
    auto setup = spc::cosim_carla_env_setup(
        config, {.town_bin = "maps/carla/opendrive__Town01.bin", .tick_dt = 0.05,
                 .max_speed_mps = 30.0, .obs_slots_partners_n = 40});
    REQUIRE(setup.has_value());
    return spc::observation_layout(setup->env);
}

template <class T>
std::span<const T> golden_tensor(const spc::SafetensorsFile &file, const std::string &name, const char *dtype) {
    const spc::TensorEntry *entry = file.find(name);
    REQUIRE(entry != nullptr);
    return spc::tensor_entry_as_span<T>(*entry, dtype);
}

bool close(float actual, float expected, float tolerance) {
    return std::fabs(actual - expected) <= tolerance * (1.0f + std::fabs(expected));
}

// Golden update mode: the network's outputs for the file's observation rows, as the file lists them: logits, value,
// entropy, probabilities, action, its index and the slot encoders' pool counts.
void write_outputs(const spc::CosimPolicy &policy, const spc::ObservationLayout &layout, const std::string &golden_path) {
    auto file = spc::safetensors_read(golden_path);
    REQUIRE(file.has_value());
    const auto rows = golden_tensor<float>(*file, "obs_rows", "F32");
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    REQUIRE(rows.size() % row_floats == 0);
    std::vector<float> logits, value, entropy, probs, actions;
    std::vector<int32_t> action_index;
    std::vector<std::pair<std::string, std::vector<int16_t>>> pools;
    for (size_t r = 0; r < rows.size() / row_floats; ++r) {
        spc::CosimPolicyOutput out;
        spc::cosim_policy_forward(policy, rows.subspan(r * row_floats, row_floats), true, out);
        logits.insert(logits.end(), out.logits.begin(), out.logits.end());
        probs.insert(probs.end(), out.probs.begin(), out.probs.end());
        value.push_back(out.value);
        entropy.push_back(out.entropy);
        actions.insert(actions.end(), out.action.begin(), out.action.end());
        action_index.push_back(out.action_index);
        if (pools.empty()) {
            for (const spc::CosimPoolCounts &pool : out.pools) pools.emplace_back(pool.name, std::vector<int16_t>{});
        }
        REQUIRE(out.pools.size() == pools.size());
        for (size_t p = 0; p < pools.size(); ++p) {
            pools[p].second.insert(pools[p].second.end(), out.pools[p].counts.begin(), out.pools[p].counts.end());
        }
    }
    std::vector<golden::TensorBytes> outputs = {
        golden::tensor_bytes("logits", "F32", logits),         golden::tensor_bytes("value", "F32", value),
        golden::tensor_bytes("entropy", "F32", entropy),       golden::tensor_bytes("policy_probs", "F32", probs),
        golden::tensor_bytes("actions", "F32", actions),       golden::tensor_bytes("action_index", "I32", action_index)};
    for (const auto &[name, counts] : pools) outputs.push_back(golden::tensor_bytes(name, "I16", counts));
    golden::replace_tensors(golden_path, outputs,
                            {{"written_by", "test_cosim_policy in its golden update mode (tools/regenerate_goldens.sh)"}});
}

void check_run(const std::string &run) {
    const spc::TrainerConfig config = run_config(run);
    const spc::ObservationLayout layout = shadow_layout(config);
    auto policy = spc::cosim_policy_load(config, layout, std::format("{}/run_{}/final_model.safetensors", kGoldenDir, run));
    REQUIRE(policy.has_value());
    const std::string golden_path = std::format("{}/policy_{}.safetensors", kGoldenDir, run);
    if (test::updating_goldens()) write_outputs(*policy, layout, golden_path);
    auto file = spc::safetensors_read(golden_path);
    REQUIRE(file.has_value());
    const auto rows = golden_tensor<float>(*file, "obs_rows", "F32");
    const auto logits = golden_tensor<float>(*file, "logits", "F32");
    const auto value = golden_tensor<float>(*file, "value", "F32");
    const auto entropy = golden_tensor<float>(*file, "entropy", "F32");
    const auto probs = golden_tensor<float>(*file, "policy_probs", "F32");
    const auto actions = golden_tensor<float>(*file, "actions", "F32");
    const auto action_index = golden_tensor<int32_t>(*file, "action_index", "I32");
    const int row_floats = layout.row_float_count;
    REQUIRE(rows.size() % row_floats == 0);
    const int row_count = static_cast<int>(rows.size() / row_floats);
    const int classes = policy->action_count;
    REQUIRE(row_count >= 10);

    int pool_rows_compared = 0, pool_rows_equal = 0;
    float largest_logit_error = 0.0f;
    for (int r = 0; r < row_count; ++r) {
        spc::CosimPolicyOutput out;
        spc::cosim_policy_forward(*policy, rows.subspan(static_cast<size_t>(r) * row_floats, row_floats), true, out);
        for (int k = 0; k < classes; ++k) {
            const float expected = logits[static_cast<size_t>(r) * classes + k];
            largest_logit_error = std::max(largest_logit_error, std::fabs(out.logits[k] - expected));
            CHECK(close(out.logits[k], expected, 2e-5f));
            CHECK(close(out.probs[k], probs[static_cast<size_t>(r) * classes + k], 2e-5f));
        }
        CHECK(close(out.value, value[r], 2e-5f));
        CHECK(close(out.entropy, entropy[r], 2e-5f));
        CHECK(close(out.action[0], actions[2 * r], 2e-5f));
        CHECK(close(out.action[1], actions[2 * r + 1], 2e-5f));
        // the class is the argmax: compare it where the two largest probabilities are not within rounding
        float best = -1.0f, second = -1.0f;
        for (int k = 0; k < classes; ++k) {
            const float p = probs[static_cast<size_t>(r) * classes + k];
            if (p > best) {
                second = best;
                best = p;
            } else if (p > second) {
                second = p;
            }
        }
        if (best - second > 1e-5f) CHECK_EQ(out.action_index, action_index[r]);
        // pool winners: every slot encoder's counts; a winner within rounding of another slot may differ
        REQUIRE(out.pools.size() == size_t{4});
        bool row_equal = true;
        for (const spc::CosimPoolCounts &pool : out.pools) {
            const auto expected = golden_tensor<int16_t>(*file, pool.name, "I16");
            const size_t slots = pool.counts.size();
            REQUIRE(expected.size() == slots * row_count);
            int total = 0;
            for (size_t s = 0; s < slots; ++s) {
                total += pool.counts[s];
                row_equal = row_equal && pool.counts[s] == expected[r * slots + s];
            }
            CHECK(total > 0);
        }
        ++pool_rows_compared;
        if (row_equal) ++pool_rows_equal;
    }
    std::printf("%s: %d rows, largest logit difference %.3g, pool winners equal in %d of %d rows\n", run.c_str(),
                row_count, static_cast<double>(largest_logit_error), pool_rows_equal, pool_rows_compared);
    CHECK(pool_rows_equal * 10 >= pool_rows_compared * 9);
}

}  // namespace

TEST_CASE(the_reference_design_matches_pytorch_on_the_cpu) {
    check_run("reference");
}

TEST_CASE(the_shared_bf16_head_design_matches_pytorch_on_the_cpu) {
    check_run("shared");
}

TEST_CASE(the_dot_product_sums_in_its_documented_order) {
    // 1e8 + 1 - 1e8 in float32 depends on the order: lanes 0 and 8 meet first, so 1e8 and -1e8 cancel there
    std::vector<float> a(17, 0.0f), b(17, 1.0f);
    a[0] = 1e8f;
    a[8] = -1e8f;
    a[16] = 1.0f;  // lane 0 again, after 1e8: absorbed
    CHECK_EQ(spc::cosim_dot_f32(a.data(), b.data(), 17), 0.0f);
    a[16] = 0.0f;
    a[1] = 1.0f;
    CHECK_EQ(spc::cosim_dot_f32(a.data(), b.data(), 17), 1.0f);
}

// A run trained with the CaRL reward (env.reward_mode carl; policy/policy.hpp "Value-head-only inputs") or with the
// reward at the human's pose (env.human_pose_reward): the shadow env's rows end in the value head's own columns
// (nine; seven, or one for `flag`), which the actor never reads and the value head adds as Wc times them before its
// ReLU, as a bias of that size would. The network: the shared golden run's weights, with a random Wc.
void check_the_value_head_adds_its_own_inputs(const spc::TrainerConfig &config, const spc::TrainerConfig &carl_config,
                                              int expected_inputs, int expected_pad) {
    const spc::ObservationLayout layout = shadow_layout(config);
    auto plain = spc::cosim_policy_load(config, layout, std::format("{}/run_shared/final_model.safetensors", kGoldenDir));
    REQUIRE(plain.has_value());
    const spc::ObservationLayout carl_layout = shadow_layout(carl_config);
    const int inputs = carl_layout.critic_feature_count;
    REQUIRE(inputs == expected_inputs);
    REQUIRE(carl_layout.row_float_count == layout.row_float_count + inputs);

    spc::CosimPolicy carl = *plain;
    carl.shape = spc::trainer_policy_shape(carl_config, carl_layout);
    carl.layout = spc::param_layout(carl.shape);
    const spc::NetworkParamOffsets &critic = carl.layout.networks[static_cast<int>(spc::Network::critic)];
    REQUIRE(critic.head_wc >= 0);
    REQUIRE(carl.shape.critic_input_column == layout.row_float_count);
    const int width = carl.shape.sizes.critic_head_width;
    const int pad = carl.shape.critic_input_pad;
    REQUIRE(pad == expected_pad);
    carl.params.assign(static_cast<size_t>(carl.layout.total_count), 0.0f);
    for (const spc::ParamTensor &tensor : carl.layout.tensors) {
        const auto same = std::ranges::find(plain->layout.tensors, tensor.name, &spc::ParamTensor::name);
        if (same == plain->layout.tensors.end()) continue;  // Wc
        REQUIRE(same->element_count == tensor.element_count);
        std::copy_n(plain->params.begin() + same->offset, tensor.element_count, carl.params.begin() + tensor.offset);
    }
    uint32_t state = 12345;
    auto uniform = [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / static_cast<float>(1u << 24);  // [0, 1)
    };

    auto rows = spc::safetensors_read(std::format("{}/policy_shared.safetensors", kGoldenDir));
    REQUIRE(rows.has_value());
    const auto obs_rows = golden_tensor<float>(*rows, "obs_rows", "F32");
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    for (size_t r = 0; r < 4; ++r) {
        const std::span<const float> row = obs_rows.subspan(r * row_floats, row_floats);
        std::vector<float> carl_row(row.begin(), row.end());
        for (int k = 0; k < inputs; ++k) carl_row.push_back(uniform());
        const std::span<const float> critic_inputs(carl_row.data() + row_floats, static_cast<size_t>(inputs));
        spc::CosimPolicyOutput expected, actual;

        // Wc zero: the run's network without the inputs, bit for bit
        for (int o = 0; o < width; ++o) {
            for (int k = 0; k < pad; ++k) carl.params[critic.head_wc + static_cast<int64_t>(o) * pad + k] = 0.0f;
        }
        spc::cosim_policy_forward(*plain, row, false, expected);
        spc::cosim_policy_forward(carl, carl_row, false, actual);
        CHECK(actual.logits == expected.logits);
        CHECK_EQ(actual.value, expected.value);

        // Wc random (its padding columns too: they meet no input): the value of a network whose first critic bias
        // holds Wc times the inputs; the logits keep their bits
        for (int o = 0; o < width; ++o) {
            for (int k = 0; k < pad; ++k) {
                carl.params[critic.head_wc + static_cast<int64_t>(o) * pad + k] = uniform() - 0.5f;
            }
        }
        spc::CosimPolicy shifted = *plain;
        const spc::NetworkParamOffsets &plain_critic = plain->layout.networks[static_cast<int>(spc::Network::critic)];
        for (int o = 0; o < width; ++o) {
            shifted.params[plain_critic.head_b1 + o] += spc::cosim_dot_f32(
                carl.params.data() + critic.head_wc + static_cast<int64_t>(o) * pad, critic_inputs.data(), inputs);
        }
        spc::cosim_policy_forward(shifted, row, false, expected);
        spc::cosim_policy_forward(carl, carl_row, false, actual);
        CHECK(actual.logits == expected.logits);
        CHECK(close(actual.value, expected.value, 1e-5f));
        spc::CosimPolicyOutput without_inputs;
        spc::cosim_policy_forward(*plain, row, false, without_inputs);
        CHECK(!close(actual.value, without_inputs.value, 1e-3f));  // the inputs count
    }
}

TEST_CASE(the_value_head_adds_its_own_inputs_and_the_actor_ignores_them) {
    const spc::TrainerConfig config = run_config("shared");
    spc::TrainerConfig carl = config;
    carl.env.reward_mode = SIM_REWARD_MODE_CARL;
    check_the_value_head_adds_its_own_inputs(config, carl, 9, 16);
    spc::TrainerConfig human_pose = config;
    human_pose.env.human_pose_reward = 0.0025;
    check_the_value_head_adds_its_own_inputs(config, human_pose, 7, 8);
    human_pose.env.human_pose_critic_inputs = SIM_HUMAN_POSE_CRITIC_INPUTS_FLAG;
    check_the_value_head_adds_its_own_inputs(config, human_pose, 1, 8);
}

// The co-simulations of a run that trained with parking goals have none: the last goal of a window counts at any speed, and the
// goal-speed column says so. Another run keeps the reference's rule.
TEST_CASE(a_run_with_parking_goals_drives_without_one_in_the_co_simulations) {
    spc::TrainerConfig run;
    const auto check = [&](bool parking) {
        spc::CosimCarlaSettings town;
        town.town_bin = "maps/carla/opendrive__Town01.bin";
        spc::CosimNuplanSettings scenario;
        scenario.city_bin = "city.bin", scenario.dt = 0.1, scenario.iterations = 150;
        spc::CosimAlpasimSettings scene;
        scene.scene_bin = "scene.bin";
        const auto carla = spc::cosim_carla_env_setup(run, town);
        const auto nuplan = spc::cosim_nuplan_env_setup(run, scenario);
        const auto alpasim = spc::cosim_alpasim_env_setup(run, scene);
        for (const auto *setup : {&carla, &nuplan, &alpasim}) {
            if (!setup->has_value()) test::note(setup->error());
            REQUIRE(setup->has_value());
            CHECK_EQ((*setup)->env.parking_goal_share.has_value, parking);
            CHECK_EQ((*setup)->env.parking_goal_share.value, 0.0);
            CHECK_EQ((*setup)->env.goal_speed, 3.0);
        }
    };
    check(false);
    run.env.parking_goal_share = SimOptionalDouble{true, 0.1};
    check(true);
}

TEST_CASE(a_run_with_continuous_actions_is_refused) {
    spc::TrainerConfig config = run_config("reference");
    config.policy.action_type = spc::ActionType::continuous;
    auto policy = spc::cosim_policy_load(config, shadow_layout(config),
                                         std::format("{}/run_reference/final_model.safetensors", kGoldenDir));
    REQUIRE(!policy.has_value());
    CHECK(policy.error().find("discrete") != std::string::npos);
}

TEST_CASE(a_model_file_of_another_design_is_refused) {
    spc::TrainerConfig config = run_config("reference");
    auto policy = spc::cosim_policy_load(config, shadow_layout(config),
                                         std::format("{}/run_shared/final_model.safetensors", kGoldenDir));
    CHECK(!policy.has_value());
}
