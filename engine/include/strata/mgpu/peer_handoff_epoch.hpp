// CPU-side submission handshake for a single producer and consumer.
// The flags publish *queued* CUDA event records, not GPU completion.
// CUDA stream waits protect the actual buffers. No busy-spinning or host-mapped
// activation traffic, and a failed submission wakes the other worker.
#pragma once
#include <chrono>
#include <condition_variable>
#include <mutex>

namespace strata::mgpu {
class PeerHandoffEpoch {
    std::mutex mu_;
    std::condition_variable cv_;
    bool failed_ = false, ready_valid_ = false, consumed_valid_ = false;
    unsigned ready_ = 0, consumed_ = 0;
    bool publish(unsigned seq, unsigned& slot, bool& valid) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (failed_) return false;
            slot = seq;
            valid = true;
        }
        cv_.notify_all();
        return true;
    }
    bool wait(unsigned seq, const unsigned& slot, const bool& valid,
              std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [&] { return failed_ || (valid && slot == seq); })
            && !failed_;
    }
public:
    // Only while neither worker is active (all previous submissions joined).
    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        failed_ = ready_valid_ = consumed_valid_ = false;
    }
    void fail() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            failed_ = true;
        }
        cv_.notify_all();
    }
    bool ready(unsigned seq) { return publish(seq, ready_, ready_valid_); }
    bool consumed(unsigned seq) { return publish(seq, consumed_, consumed_valid_); }
    bool wait_ready(unsigned seq, std::chrono::milliseconds timeout = std::chrono::minutes(5)) {
        return wait(seq, ready_, ready_valid_, timeout);
    }
    bool wait_consumed(unsigned seq, std::chrono::milliseconds timeout = std::chrono::minutes(5)) {
        return wait(seq, consumed_, consumed_valid_, timeout);
    }
};
} // namespace strata::mgpu
