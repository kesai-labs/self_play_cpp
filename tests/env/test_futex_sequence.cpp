// futex_sequence: the env pool's mailbox protocol (post a command, wait for the other half-batch to finish) with many
// tiny round trips. A lost wakeup hangs this test (CTest timeout); with std::atomic::wait of GCC 16.2 the same
// protocol hung in 2 of 3 runs of 200k rounds.
#include "env/futex_sequence.hpp"
#include "tests/harness/test_harness.hpp"

#include <memory>
#include <thread>
#include <vector>

namespace {

struct alignas(64) Mailbox {
    std::atomic<uint32_t> command_sequence{0};
    std::atomic<uint32_t> done_sequence{0};
    uint32_t posted = 0;
    uint64_t work_seen = 0;  // written by the worker before done; read by the driver after
    std::thread thread;
};

constexpr uint32_t kExit = 0xFFFFFFFFu;

void wait_done(Mailbox &mailbox) {
    uint32_t done = mailbox.done_sequence.load(std::memory_order_acquire);
    while (done != mailbox.posted) done = spc::futex_sequence_wait_change(mailbox.done_sequence, done);
}

}  // namespace

TEST_CASE(half_batch_round_trips_never_lose_a_wakeup) {
    constexpr int kWorkers = 8;
    constexpr int kRounds = 300000;
    std::vector<std::unique_ptr<Mailbox>> mailboxes;
    for (int worker = 0; worker < kWorkers; ++worker) mailboxes.push_back(std::make_unique<Mailbox>());
    for (std::unique_ptr<Mailbox> &owned : mailboxes) {
        Mailbox *mailbox = owned.get();
        mailbox->thread = std::thread([mailbox] {
            uint32_t seen = 0;
            while (true) {
                seen = spc::futex_sequence_wait_change(mailbox->command_sequence, seen);
                if (seen == kExit) return;
                mailbox->work_seen += seen;
                spc::futex_sequence_publish(mailbox->done_sequence, seen);
            }
        });
    }
    for (int round = 0; round < kRounds; ++round) {
        int posted_first = (round % 2) * (kWorkers / 2);
        for (int worker = posted_first; worker < posted_first + kWorkers / 2; ++worker) {
            Mailbox &mailbox = *mailboxes[static_cast<size_t>(worker)];
            spc::futex_sequence_publish(mailbox.command_sequence, ++mailbox.posted);
        }
        int waited_first = posted_first == 0 ? kWorkers / 2 : 0;
        for (int worker = waited_first; worker < waited_first + kWorkers / 2; ++worker) {
            wait_done(*mailboxes[static_cast<size_t>(worker)]);
        }
    }
    for (std::unique_ptr<Mailbox> &mailbox : mailboxes) {
        wait_done(*mailbox);
        uint64_t expected = static_cast<uint64_t>(mailbox->posted) * (mailbox->posted + 1) / 2;
        CHECK_EQ(mailbox->work_seen, expected);  // every command was seen exactly once
        spc::futex_sequence_publish(mailbox->command_sequence, kExit);
        mailbox->thread.join();
    }
}
