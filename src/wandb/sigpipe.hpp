// Writing into a pipe whose reader has gone raises SIGPIPE, which ends the process unless the signal is ignored.
// The wandb code writes to child processes that can end at any time (curl, the follower), and it must not depend on
// what the program around it did with the signal.
#pragma once

#include <csignal>

#include <pthread.h>
#include <time.h>

namespace spc {

// For the lifetime of this object SIGPIPE is blocked in the calling thread; a write to a closed pipe then fails
// with EPIPE instead. A SIGPIPE that such a write raised is taken off the thread's pending set before the old
// mask comes back, so it is not delivered late either.
struct SigpipeBlocked {
    sigset_t previous_mask;
    bool was_blocked_before = false;

    SigpipeBlocked() {
        sigset_t only_sigpipe;
        sigemptyset(&only_sigpipe);
        sigaddset(&only_sigpipe, SIGPIPE);
        ::pthread_sigmask(SIG_BLOCK, &only_sigpipe, &previous_mask);
        was_blocked_before = sigismember(&previous_mask, SIGPIPE) == 1;
    }
    SigpipeBlocked(const SigpipeBlocked &) = delete;
    SigpipeBlocked &operator=(const SigpipeBlocked &) = delete;
    ~SigpipeBlocked() {
        if (was_blocked_before) return;
        sigset_t only_sigpipe;
        sigemptyset(&only_sigpipe);
        sigaddset(&only_sigpipe, SIGPIPE);
        timespec no_wait{};
        while (::sigtimedwait(&only_sigpipe, nullptr, &no_wait) > 0) {
        }
        ::pthread_sigmask(SIG_SETMASK, &previous_mask, nullptr);
    }
};

}  // namespace spc
