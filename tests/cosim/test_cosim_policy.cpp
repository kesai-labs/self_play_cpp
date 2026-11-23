// The co-sims' CPU policy (src/cosim/cosim_policy.hpp) against PyTorch's float32 CPU outputs of the same networks
// for the same observation rows (tests/golden/cosim/policy_<run>.safetensors, tools/export_cosim_goldens.py): the
// reference design and the second design with bf16 heads and one shared backbone, both small.
#include "cosim/cosim_env.hpp"
#include "cosim/cosim_policy.hpp"
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"

#include <cmath>
#include <string>

namespace {

constexpr const char *kGoldenDir = "tests/golden/cosim";

// The run's settings as the co-sim reads them.
spc::TrainerConfig run_config(const std::string &run) {
    spc::TrainerConfig config;
    auto loaded = spc::config_load_yaml_file(config, std::format("{}/run_{}/config_full.yaml", kGoldenDir, run));
    REQUIRE(loaded.has_value());
    return config;
}

// The shadow env's observation layout (the clean-eval profile keeps every lane and boundary slot; 40 partner slots).
spc::ObservationLayout shadow_layout(const spc::TrainerConfig &config) {
    auto setup = spc::cosim_carla_env_setup(
        config, {.town_bin = "eval/opengigaflow/resources/carla/opendrive__Town01.bin", .tick_dt = 0.05,
                 .max_speed_mps = 30.0, .obs_slots_partners_n = 40});
    REQUIRE(setup.has_value());
    return spc::observation_layout(setup->env);
}

template <class T>
std::span<const T> golden(const spc::SafetensorsFile &file, const std::string &name, const char *dtype) {
    const spc::TensorEntry *entry = file.find(name);
    REQUIRE(entry != nullptr);
    return spc::tensor_entry_as_span<T>(*entry, dtype);
}

bool close(float actual, float expected, float tolerance) {
    return std::fabs(actual - expected) <= tolerance * (1.0f + std::fabs(expected));
}

void check_run(const std::string &run) {
    const spc::TrainerConfig config = run_config(run);
    const spc::ObservationLayout layout = shadow_layout(config);
    auto policy = spc::cosim_policy_load(config, layout, std::format("{}/run_{}/final_model.safetensors", kGoldenDir, run));
    REQUIRE(policy.has_value());
    auto file = spc::safetensors_read(std::format("{}/policy_{}.safetensors", kGoldenDir, run));
    REQUIRE(file.has_value());
    const auto rows = golden<float>(*file, "obs_rows", "F32");
    const auto logits = golden<float>(*file, "logits", "F32");
    const auto value = golden<float>(*file, "value", "F32");
    const auto entropy = golden<float>(*file, "entropy", "F32");
    const auto probs = golden<float>(*file, "policy_probs", "F32");
    const auto actions = golden<float>(*file, "actions", "F32");
    const auto action_index = golden<int32_t>(*file, "action_index", "I32");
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
            const auto expected = golden<int16_t>(*file, pool.name, "I16");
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
