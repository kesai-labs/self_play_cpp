// A sequence number that one thread publishes and another thread sleeps on: the env pool's wake/sleep mechanism.
//
// std::atomic<uint32_t> plus raw Linux futex calls. Deliberately not std::atomic::wait / notify_one: the rewritten
// implementation in GCC 16.2's libstdc++ loses wakeups (measured 2026-11-20: the env pool's half-batch protocol
// hung in 2 of 3 runs of 200k round trips; the same protocol on raw futexes never did). tests/env/
// test_futex_sequence.cpp stresses exactly that protocol.
//
// Ordering: futex_sequence_publish stores with release semantics; futex_sequence_wait_change returns a value read
// with acquire semantics, so everything written before the publish is visible after the wait.
#pragma once

#include <atomic>
#include <cstdint>

namespace spc {

// Stores value and wakes every thread sleeping on sequence.
void futex_sequence_publish(std::atomic<uint32_t> &sequence, uint32_t value);
// Blocks while sequence == old_value, then returns the new value. Never loses a publish: the kernel compares the
// value and goes to sleep atomically.
uint32_t futex_sequence_wait_change(std::atomic<uint32_t> &sequence, uint32_t old_value);

}  // namespace spc
