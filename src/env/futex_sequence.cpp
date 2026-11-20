#include "env/futex_sequence.hpp"

#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace spc {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && std::atomic<uint32_t>::is_always_lock_free,
              "the futex word is the atomic itself");

namespace {

uint32_t *futex_word(std::atomic<uint32_t> &sequence) {
    return reinterpret_cast<uint32_t *>(&sequence);
}

}  // namespace

void futex_sequence_publish(std::atomic<uint32_t> &sequence, uint32_t value) {
    sequence.store(value, std::memory_order_release);
    syscall(SYS_futex, futex_word(sequence), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

uint32_t futex_sequence_wait_change(std::atomic<uint32_t> &sequence, uint32_t old_value) {
    uint32_t value = sequence.load(std::memory_order_acquire);
    while (value == old_value) {
        // Returns at once (EAGAIN) if the word no longer holds old_value; spurious wakeups loop.
        syscall(SYS_futex, futex_word(sequence), FUTEX_WAIT_PRIVATE, old_value, nullptr, nullptr, 0);
        value = sequence.load(std::memory_order_acquire);
    }
    return value;
}

}  // namespace spc
