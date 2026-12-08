// One PPO update over a hand-made rollout: which transitions train and how many optimiser steps run, for every
// variant of the advantage filter and of the minibatch rules (rl.py _train_ppo_transition:574-693).
#include "base/float_formats.hpp"
#include "policy/policy_init.hpp"
#include "ppo/ppo_epoch.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

namespace {

using namespace spc;

struct Fixture {
    gpu::Device device;
    Comm comm;
    Policy policy;
    UpdateWorkspace workspace;
    EpochSelection selection;
    RolloutBuffer rollout;
    std::vector<float> initial_params;
    int horizon = 0, agents = 0;
};

// Per-transition values that replace the random ones of open_fixture (time-major: index = step * agents + agent).
struct ScriptedRollout {
    std::vector<float> rewards;
    std::vector<uint8_t> masks;
};

// A small policy and a rollout of `horizon` x `agents` random transitions; every `masked_every`-th transition is
// masked out (0 = none). With `scripted`, rewards and masks come from it, values are 0 and nothing terminates.
void open_fixture(Fixture &fixture, int horizon, int agents, int masked_every, uint32_t seed,
                  const ScriptedRollout *scripted = nullptr) {
    gpu::Device &device = fixture.device;
    gpu::device_open(device, 0);
    PolicySizes sizes;
    sizes.ego_width = sizes.partner_width = sizes.lane_width = sizes.boundary_width = 64;
    sizes.traffic_control_width = sizes.context_width = 64;
    sizes.hidden_width = 64;
    sizes.actor_head_width = sizes.critic_head_width = 64;
    PolicyShape shape = policy_shape(PolicyObservationLayout{}, sizes);
    policy_create(device, fixture.policy, shape);
    fixture.initial_params = policy_init_params(fixture.policy.layout, 5);
    policy_upload_params(device, fixture.policy, fixture.initial_params);

    const int64_t transitions = (int64_t) horizon * agents;
    fixture.horizon = horizon;
    fixture.agents = agents;
    update_workspace_create(device, fixture.workspace, fixture.policy, 256, transitions);
    epoch_selection_create(device, fixture.selection, transitions);

    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    const int row_floats = shape.observation.row_float_count;
    std::vector<uint16_t> observations((size_t) transitions * row_floats);
    for (uint16_t &value : observations) value = f32_to_f16_bits(uniform(rng));
    for (int64_t row = 0; row < transitions; ++row) {
        uint16_t *values = &observations[(size_t) row * row_floats];
        for (const EncoderShape &encoder : shape.encoders) {
            const SpcObsBlock &block = encoder.obs;
            if (block.count_column >= 0) values[block.count_column] = f32_to_f16_bits((float) (rng() % (uint32_t) (block.slot_count + 1)));
            if (block.one_hot_type_count == 0) continue;
            for (int slot = 0; slot < block.slot_count; ++slot) {
                uint16_t *slot_values = values + block.column_offset + slot * block.raw_feature_count;
                slot_values[block.raw_feature_count - 2] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_type_count));
                slot_values[block.raw_feature_count - 1] = f32_to_f16_bits((float) (rng() % (uint32_t) block.one_hot_state_count));
            }
        }
    }
    std::vector<int32_t> actions(transitions);
    std::vector<float> logprobs(transitions), rewards(transitions), values(transitions);
    std::vector<uint8_t> terminals(transitions), masks(transitions);
    for (int64_t index = 0; index < transitions; ++index) {
        actions[index] = (int32_t) (rng() % (uint32_t) shape.sizes.action_count);
        logprobs[index] = -2.48f + 0.05f * normal(rng);
        rewards[index] = 0.1f * normal(rng);
        values[index] = 0.5f * normal(rng);
        terminals[index] = rng() % 50 == 0;
        masks[index] = masked_every == 0 || index % masked_every != 0;
    }
    if (scripted != nullptr) {
        REQUIRE((int64_t) scripted->rewards.size() == transitions && (int64_t) scripted->masks.size() == transitions);
        rewards = scripted->rewards;
        masks = scripted->masks;
        std::fill(values.begin(), values.end(), 0.0f);
        std::fill(terminals.begin(), terminals.end(), uint8_t{0});
    }
    auto upload = [&]<class Element>(const std::vector<Element> &host, const char *name) {
        Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
        gpu::device_upload(device, pointer, host);
        return pointer;
    };
    RolloutBuffer &rollout = fixture.rollout;
    rollout.horizon = horizon;
    rollout.agent_count = agents;
    rollout.batch_agent_count = agents;
    rollout.row_float_count = row_floats;
    rollout.action_count = shape.sizes.action_count;
    rollout.observations = upload(observations, "observations");
    rollout.actions = upload(actions, "actions");
    rollout.logprobs = upload(logprobs, "logprobs");
    rollout.rewards = upload(rewards, "rewards");
    rollout.values = upload(values, "values");
    rollout.terminals = upload(terminals, "terminals");
    rollout.masks = upload(masks, "masks");
    rollout.advantages = gpu::device_alloc<float>(device, transitions, "advantages");
}

EpochSettings base_settings() {
    EpochSettings settings;
    settings.update_epochs = 3;
    settings.minibatch_size = 256;
    settings.accumulate_minibatches = 1;
    settings.learning_rate = 1e-4;
    settings.permutation_seed = 77;
    return settings;
}

EpochResult run_epoch(Fixture &fixture, const EpochSettings &settings, int64_t epoch, double &ema_max,
                      uint64_t &permutation_counter) {
    return ppo_update_epoch(fixture.device, fixture.comm, fixture.policy, fixture.workspace, fixture.selection,
                            fixture.rollout, settings, epoch, ema_max, permutation_counter);
}

// What EpochLosses::discounted_returns should be after an update: the mean of advantages + values over the
// rollout's valid transitions, read back from the rollout's buffers.
double valid_return_mean(Fixture &fixture) {
    const int64_t transitions = (int64_t) fixture.horizon * fixture.agents;
    std::vector<float> advantages = gpu::device_download(fixture.device, fixture.rollout.advantages, transitions);
    std::vector<float> values = gpu::device_download(fixture.device, fixture.rollout.values, transitions);
    std::vector<uint8_t> masks = gpu::device_download(fixture.device, fixture.rollout.masks, transitions);
    double return_sum = 0.0;
    int64_t valid_count = 0;
    for (int64_t index = 0; index < transitions; ++index) {
        if (masks[index] == 0) continue;
        return_sum += (double) advantages[index] + (double) values[index];
        valid_count += 1;
    }
    REQUIRE(valid_count > 0);
    return return_sum / (double) valid_count;
}

// What EpochLosses::value_mean should be: the mean of the rollout's values over its valid transitions.
double valid_value_mean(Fixture &fixture) {
    const int64_t transitions = (int64_t) fixture.horizon * fixture.agents;
    std::vector<float> values = gpu::device_download(fixture.device, fixture.rollout.values, transitions);
    std::vector<uint8_t> masks = gpu::device_download(fixture.device, fixture.rollout.masks, transitions);
    double value_sum = 0.0;
    int64_t valid_count = 0;
    for (int64_t index = 0; index < transitions; ++index) {
        if (masks[index] == 0) continue;
        value_sum += (double) values[index];
        valid_count += 1;
    }
    REQUIRE(valid_count > 0);
    return value_sum / (double) valid_count;
}

}  // namespace

TEST_CASE(unfiltered_update_trains_every_valid_transition_in_full_minibatches) {
    Fixture fixture;
    open_fixture(fixture, 16, 100, 7, 1);  // 1600 transitions, every 7th masked -> 1371 valid
    EpochSettings settings = base_settings();
    settings.adv_filter_enabled = false;
    double ema_max = 0.0;
    uint64_t permutation_counter = 0;
    EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
    const int64_t valid = 1600 - 229;
    CHECK_NEAR(result.losses.masked_fraction, 229.0 / 1600.0, 1e-12);
    CHECK(!result.losses.has_filter);
    // 1371 valid -> the partial sixth minibatch is discarded: 5 minibatches of 256 per epoch
    CHECK_EQ(result.trained_transition_count, (int64_t) 3 * 1280);
    CHECK_EQ(result.minibatch_count, (int64_t) 15);
    CHECK_EQ(result.optimizer_step_count, (int64_t) 15);
    CHECK_EQ(permutation_counter, (uint64_t) 3);
    CHECK(valid > 1280);
    CHECK(std::isfinite(result.losses.policy_loss) && std::isfinite(result.losses.value_loss));
    CHECK(result.losses.entropy > 2.0 && result.losses.entropy < std::log(12.0) + 1e-3);
    CHECK(result.losses.has_grad_norm && result.losses.actor_grad_norm > 0.0 && result.losses.critic_grad_norm > 0.0);
    CHECK(std::isfinite(result.losses.explained_variance));
    // the mean return and the mean value of the valid transitions; the masked ones (advantage 0, a random value)
    // stay out of both
    CHECK_NEAR(result.losses.discounted_returns, valid_return_mean(fixture), 1e-12);
    CHECK_NEAR(result.losses.value_mean, valid_value_mean(fixture), 1e-12);
    CHECK(result.losses.value_mean != result.losses.discounted_returns);

    // the parameters moved and the gradient buffer is left at zero
    std::vector<float> params = gpu::device_download(fixture.device, fixture.policy.params, fixture.policy.layout.total_count);
    CHECK(params != fixture.initial_params);
    std::vector<float> grads = gpu::device_download(fixture.device, fixture.policy.grads, fixture.policy.layout.total_count);
    CHECK(std::all_of(grads.begin(), grads.end(), [](float value) { return value == 0.0f; }));
    CHECK(std::all_of(params.begin(), params.end(), [](float value) { return std::isfinite(value); }));
    gpu::device_close(fixture.device);
}

TEST_CASE(partial_minibatch_is_kept_when_not_discarded_or_when_it_is_the_only_one) {
    {
        Fixture fixture;
        open_fixture(fixture, 16, 100, 7, 2);  // 1371 valid
        EpochSettings settings = base_settings();
        settings.adv_filter_enabled = false;
        settings.discard_partial_minibatch = false;
        double ema_max = 0.0;
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
        CHECK_EQ(result.trained_transition_count, (int64_t) 3 * 1371);
        CHECK_EQ(result.minibatch_count, (int64_t) 3 * 6);  // five full minibatches and one of 91
        gpu::device_close(fixture.device);
    }
    {
        Fixture fixture;
        open_fixture(fixture, 4, 50, 0, 3);  // 200 transitions: fewer than one minibatch
        EpochSettings settings = base_settings();
        settings.adv_filter_enabled = false;
        double ema_max = 0.0;
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
        CHECK_EQ(result.trained_transition_count, (int64_t) 3 * 200);
        CHECK_EQ(result.minibatch_count, (int64_t) 3);
        gpu::device_close(fixture.device);
    }
    {
        // 257 valid transitions: the lone trailing one sits out (no sample std for a minibatch of one)
        Fixture fixture;
        open_fixture(fixture, 1, 257, 0, 4);
        EpochSettings settings = base_settings();
        settings.adv_filter_enabled = false;
        settings.discard_partial_minibatch = false;
        double ema_max = 0.0;
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
        CHECK_EQ(result.trained_transition_count, (int64_t) 3 * 256);
        CHECK_EQ(result.minibatch_count, (int64_t) 3);
        gpu::device_close(fixture.device);
    }
}

TEST_CASE(threshold_filter_keeps_large_advantages_and_tracks_the_running_maximum) {
    Fixture fixture;
    open_fixture(fixture, 16, 100, 7, 5);
    EpochSettings settings = base_settings();
    settings.adv_filter_enabled = true;
    settings.adv_filter_threshold_scale = 0.3;  // large, so that a visible share is filtered out
    settings.discard_partial_minibatch = false;
    double ema_max = 123.0;  // ignored at epoch 0
    uint64_t permutation_counter = 0;
    EpochResult first = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
    REQUIRE(first.losses.has_filter && first.losses.has_ema_max);
    std::vector<float> advantages = gpu::device_download(fixture.device, fixture.rollout.advantages, 1600);
    std::vector<uint8_t> masks = gpu::device_download(fixture.device, fixture.rollout.masks, 1600);
    double max_abs = 0.0;
    for (size_t index = 0; index < advantages.size(); ++index) {
        if (masks[index]) max_abs = std::max(max_abs, (double) std::abs(advantages[index]));
        if (!masks[index]) CHECK_EQ(advantages[index], 0.0f);
    }
    CHECK_NEAR(first.losses.ema_max, max_abs, 1e-12);
    CHECK_NEAR(first.losses.filter_threshold, 0.3 * max_abs, 1e-12);
    int64_t expected_kept = 0;
    for (size_t index = 0; index < advantages.size(); ++index) {
        expected_kept += masks[index] && std::abs(advantages[index]) >= (float) (0.3 * max_abs);
    }
    CHECK_NEAR(first.losses.kept_fraction, (double) expected_kept / 1371.0, 1e-12);
    CHECK_NEAR(first.losses.filtered_fraction, 1.0 - first.losses.kept_fraction, 1e-12);
    CHECK(expected_kept > 100 && expected_kept < 1371);
    int64_t retained = expected_kept % 256 == 1 ? expected_kept - 1 : expected_kept;
    CHECK_EQ(first.trained_transition_count, 3 * retained);
    // the mean return and the mean value cover every valid transition, also those the filter leaves out
    CHECK_NEAR(first.losses.discounted_returns, valid_return_mean(fixture), 1e-12);
    CHECK_NEAR(first.losses.value_mean, valid_value_mean(fixture), 1e-12);

    // a later epoch blends the batch maximum into the running value: beta * max + (1 - beta) * previous
    double previous = ema_max;
    EpochResult second = run_epoch(fixture, settings, 1, ema_max, permutation_counter);
    std::vector<float> new_advantages = gpu::device_download(fixture.device, fixture.rollout.advantages, 1600);
    CHECK(new_advantages == advantages);  // advantages depend on the rollout only, not on the updated policy
    CHECK_NEAR(second.losses.ema_max, 0.25 * max_abs + 0.75 * previous, 1e-12);
    gpu::device_close(fixture.device);
}

// extensions.adv_filter_quantile below 1: the threshold follows a quantile of |advantage|, so that one huge advantage, which
// with the maximum leaves nearly nothing to train on, changes nothing.
TEST_CASE(quantile_filter_is_not_moved_by_one_huge_advantage) {
    const auto epoch_with = [](double quantile, float added_reward) {
        Fixture fixture;
        open_fixture(fixture, 16, 100, 7, 5);
        std::vector<float> rewards = gpu::device_download(fixture.device, fixture.rollout.rewards, 1600);
        std::vector<uint8_t> masks = gpu::device_download(fixture.device, fixture.rollout.masks, 1600);
        size_t spiked = 0;  // a valid transition of the first step: no step before it inherits the advantage
        while (!masks[spiked]) ++spiked;
        REQUIRE(spiked < 100u);
        rewards[100 + spiked] += added_reward;  // a step's reward stands in the next step's row
        gpu::device_upload<float>(fixture.device, fixture.rollout.rewards, rewards);
        EpochSettings settings = base_settings();
        settings.adv_filter_enabled = true;
        settings.adv_filter_threshold_scale = 0.3;
        settings.adv_filter_quantile = quantile;
        settings.discard_partial_minibatch = false;
        double ema_max = 0.0;
        uint64_t permutation_counter = 0;
        const EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
        std::vector<float> advantages = gpu::device_download(fixture.device, fixture.rollout.advantages, 1600);
        std::vector<double> sorted;
        for (size_t index = 0; index < advantages.size(); ++index) {
            if (masks[index]) sorted.push_back(std::abs(advantages[index]));
        }
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        // 1,371 valid transitions: the quantile 0.99 is the one that 13 others exceed
        const double expected = quantile == 1.0 ? sorted[0] : sorted[13];
        CHECK_EQ(sorted.size(), 1371u);
        CHECK_NEAR(result.losses.ema_max, expected, 1e-12);
        CHECK_NEAR(result.losses.filter_threshold, 0.3 * expected, 1e-12);
        gpu::device_close(fixture.device);
        return result.losses;
    };
    const EpochLosses max_plain = epoch_with(1.0, 0.0f), max_spiked = epoch_with(1.0, 1000.0f);
    CHECK(max_spiked.kept_fraction < 0.01 && max_plain.kept_fraction > 0.1);
    const EpochLosses plain = epoch_with(0.99, 0.0f), spiked = epoch_with(0.99, 1000.0f);
    CHECK(plain.kept_fraction > max_plain.kept_fraction);  // the same scale on a smaller value
    CHECK(std::abs(spiked.kept_fraction - plain.kept_fraction) < 0.02);
}

TEST_CASE(fixed_count_filter_keeps_the_top_transitions_for_whole_optimiser_batches) {
    Fixture fixture;
    open_fixture(fixture, 16, 100, 7, 6);
    EpochSettings settings = base_settings();
    settings.adv_filter_enabled = true;
    settings.adv_filter_fixed_minibatch_count = 2;
    settings.accumulate_minibatches = 2;  // an optimiser batch is two minibatches of 256
    double ema_max = 0.0;
    uint64_t permutation_counter = 0;
    EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
    // 2 optimiser batches of 512 = 1024 kept; 3 epochs x 4 minibatches, one step per two minibatches
    CHECK_EQ(result.trained_transition_count, (int64_t) 3 * 1024);
    CHECK_EQ(result.minibatch_count, (int64_t) 12);
    CHECK_EQ(result.optimizer_step_count, (int64_t) 6);
    CHECK(!result.losses.has_ema_max);
    CHECK_NEAR(result.losses.kept_fraction, 1024.0 / 1371.0, 1e-12);
    // the threshold is the smallest kept |advantage|: exactly 1024 valid transitions are at or above it
    std::vector<float> advantages = gpu::device_download(fixture.device, fixture.rollout.advantages, 1600);
    std::vector<uint8_t> masks = gpu::device_download(fixture.device, fixture.rollout.masks, 1600);
    int64_t at_or_above = 0;
    for (size_t index = 0; index < advantages.size(); ++index) {
        at_or_above += masks[index] && std::abs(advantages[index]) >= (float) result.losses.filter_threshold;
    }
    CHECK_EQ(at_or_above, (int64_t) 1024);
    gpu::device_close(fixture.device);
}

// ---- The parameter tables of the reference's tests/unit_tests/test_ppo_accumulation.py
//
// The reference mocks the advantages of a toy policy. Here the real update computes them, so the rollout is built
// to give the wanted advantages: two steps per agent, values 0, no terminals, and the same reward at both steps,
// which makes the advantage of a step-0 transition equal to that reward; all step-1 transitions are masked out.

struct ScriptedCase {
    Fixture fixture;
    std::vector<float> wanted_advantages;  // per agent, of its step-0 transition
    std::vector<uint8_t> valid;            // per agent: its step-0 transition trains
};

void open_scripted_case(ScriptedCase &test_case, uint32_t seed) {
    const int agents = (int) test_case.wanted_advantages.size();
    ScriptedRollout scripted;
    scripted.rewards.resize((size_t) 2 * agents);
    scripted.masks.assign((size_t) 2 * agents, uint8_t{0});
    for (int agent = 0; agent < agents; ++agent) {
        scripted.rewards[(size_t) agent] = scripted.rewards[(size_t) (agents + agent)] = test_case.wanted_advantages[(size_t) agent];
        scripted.masks[(size_t) agent] = test_case.valid[(size_t) agent];
    }
    open_fixture(test_case.fixture, 2, agents, 0, seed, &scripted);
}

// The update computed the advantages the case was built for.
void check_scripted_advantages(ScriptedCase &test_case) {
    const size_t agents = test_case.wanted_advantages.size();
    std::vector<float> advantages = gpu::device_download(test_case.fixture.device, test_case.fixture.rollout.advantages, agents);
    for (size_t agent = 0; agent < agents; ++agent) {
        CHECK_EQ(advantages[agent], test_case.valid[agent] ? test_case.wanted_advantages[agent] : 0.0f);
    }
}

// test_filtered_ppo_accumulation_matches_optimizer_batches: how many transitions train per PPO epoch and how many
// optimiser steps run, with the threshold filter, gradient accumulation and the partial-minibatch rule.
TEST_CASE(threshold_filter_trains_the_reference_counts_for_every_accumulation_case) {
    struct Case {
        int retained_count, minibatch_size, accumulation_count;
        bool discard_partial_minibatch;
        int trained_count_per_epoch;
    };
    const Case cases[] = {
        {6, 8, 4, false, 6},  {6, 4, 2, false, 6},  {10, 4, 2, false, 10}, {8, 4, 2, false, 8}, {10, 4, 1, false, 10},
        {0, 4, 2, false, 0},  {10, 4, 1, true, 8},  {10, 4, 2, true, 8},   {20, 4, 2, true, 16}, {8, 4, 2, true, 8},
        {6, 4, 2, true, 6},   {3, 4, 1, true, 3},   {0, 4, 2, true, 0},
    };
    uint32_t seed = 20;
    for (const Case &reference_case : cases) {
        // retained transitions with advantage 1, four below the filter (advantage 0), two masked ones that would
        // pass the filter
        ScriptedCase test_case;
        const int agents = reference_case.retained_count + 6;
        test_case.wanted_advantages.assign((size_t) agents, 0.0f);
        test_case.valid.assign((size_t) agents, uint8_t{1});
        for (int agent = 0; agent < reference_case.retained_count; ++agent) test_case.wanted_advantages[(size_t) agent] = 1.0f;
        for (int agent = agents - 2; agent < agents; ++agent) {
            test_case.wanted_advantages[(size_t) agent] = 1.0f;
            test_case.valid[(size_t) agent] = 0;
        }
        open_scripted_case(test_case, seed++);
        EpochSettings settings = base_settings();
        settings.minibatch_size = reference_case.minibatch_size;
        settings.accumulate_minibatches = reference_case.accumulation_count;
        settings.discard_partial_minibatch = reference_case.discard_partial_minibatch;
        settings.adv_filter_enabled = true;
        double ema_max = 1.0;  // the reference test's trainer.ema_max, at epoch 1
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(test_case.fixture, settings, 1, ema_max, permutation_counter);
        check_scripted_advantages(test_case);
        const int64_t optimizer_batch = (int64_t) reference_case.minibatch_size * reference_case.accumulation_count;
        const int64_t trained = reference_case.trained_count_per_epoch;
        test::note(std::format("retained {}, minibatch {} x {}, discard {}: trained {}, {} optimiser steps",
                               reference_case.retained_count, reference_case.minibatch_size,
                               reference_case.accumulation_count, reference_case.discard_partial_minibatch,
                               result.trained_transition_count, result.optimizer_step_count));
        CHECK_EQ(result.trained_transition_count, 3 * trained);
        CHECK_EQ(result.optimizer_step_count, 3 * ((trained + optimizer_batch - 1) / optimizer_batch));
        if (reference_case.retained_count > 0) {
            CHECK_NEAR(result.losses.kept_fraction, (double) reference_case.retained_count / (reference_case.retained_count + 4), 1e-12);
        }
        std::vector<float> params = gpu::device_download(test_case.fixture.device, test_case.fixture.policy.params,
                                                         test_case.fixture.policy.layout.total_count);
        CHECK(std::all_of(params.begin(), params.end(), [](float value) { return std::isfinite(value); }));
        if (trained == 0) CHECK(params == test_case.fixture.initial_params);  // nothing trained, nothing moved
        gpu::device_close(test_case.fixture.device);
    }
}

// test_fixed_minibatch_count_filter_keeps_top_advantages: which transitions the fixed-count filter keeps.
TEST_CASE(fixed_count_filter_keeps_the_reference_counts_and_threshold) {
    struct Case {
        int valid_count, minibatch_size, accumulation_count, fixed_minibatch_count;
        bool discard_partial_minibatch;
        int kept_count, trained_count_per_epoch;
    };
    const Case cases[] = {
        {20, 4, 1, 3, false, 12, 12}, {40, 4, 2, 3, false, 24, 24}, {12, 4, 1, 3, false, 12, 12},
        {10, 4, 1, 3, false, 10, 10}, {20, 4, 1, 3, true, 12, 12},  {40, 4, 2, 3, true, 24, 24},
        {10, 4, 1, 3, true, 10, 8},   {20, 4, 2, 3, true, 20, 16},  {3, 4, 1, 3, true, 3, 3},
    };
    uint32_t seed = 60;
    for (const Case &reference_case : cases) {
        // advantages +1, -2, +3, ...; the two largest are masked out and must not be selected
        ScriptedCase test_case;
        const int agents = reference_case.valid_count + 2;
        test_case.valid.assign((size_t) agents, uint8_t{1});
        for (int agent = 0; agent < agents; ++agent) {
            test_case.wanted_advantages.push_back((float) (agent + 1) * (agent % 2 == 0 ? 1.0f : -1.0f));
        }
        test_case.valid[(size_t) agents - 2] = test_case.valid[(size_t) agents - 1] = 0;
        open_scripted_case(test_case, seed++);
        EpochSettings settings = base_settings();
        settings.minibatch_size = reference_case.minibatch_size;
        settings.accumulate_minibatches = reference_case.accumulation_count;
        settings.discard_partial_minibatch = reference_case.discard_partial_minibatch;
        settings.adv_filter_enabled = true;
        settings.adv_filter_fixed_minibatch_count = reference_case.fixed_minibatch_count;
        double ema_max = 1.0;
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(test_case.fixture, settings, 1, ema_max, permutation_counter);
        check_scripted_advantages(test_case);
        const int64_t optimizer_batch = (int64_t) reference_case.minibatch_size * reference_case.accumulation_count;
        const int64_t trained = reference_case.trained_count_per_epoch;
        test::note(std::format("valid {}, minibatch {} x {}, discard {}: trained {}, {} optimiser steps, kept fraction "
                               "{:.4f}, threshold {}",
                               reference_case.valid_count, reference_case.minibatch_size,
                               reference_case.accumulation_count, reference_case.discard_partial_minibatch,
                               result.trained_transition_count, result.optimizer_step_count,
                               result.losses.kept_fraction, result.losses.filter_threshold));
        CHECK_EQ(result.trained_transition_count, 3 * trained);
        CHECK_EQ(result.optimizer_step_count, 3 * ((trained + optimizer_batch - 1) / optimizer_batch));
        CHECK_EQ(result.losses.kept_fraction, (double) reference_case.kept_count / reference_case.valid_count);
        // the smallest kept |advantage|: valid magnitudes are 1 .. valid_count
        CHECK_EQ(result.losses.filter_threshold, (double) (reference_case.valid_count - reference_case.kept_count + 1));
        CHECK_EQ(ema_max, 1.0);  // the fixed-count filter leaves the running maximum alone
        gpu::device_close(test_case.fixture.device);
    }
}

TEST_CASE(update_is_reproducible_bit_for_bit) {
    std::vector<float> params[2];
    double policy_loss[2] = {0.0, 0.0};
    for (int run = 0; run < 2; ++run) {
        Fixture fixture;
        open_fixture(fixture, 16, 100, 7, 9);
        EpochSettings settings = base_settings();
        double ema_max = 0.0;
        uint64_t permutation_counter = 0;
        EpochResult result = run_epoch(fixture, settings, 0, ema_max, permutation_counter);
        policy_loss[run] = result.losses.policy_loss;
        params[run] = gpu::device_download(fixture.device, fixture.policy.params, fixture.policy.layout.total_count);
        gpu::device_close(fixture.device);
    }
    CHECK_EQ(policy_loss[0], policy_loss[1]);
    CHECK_ARRAY_EQ(params[0], params[1]);
}
