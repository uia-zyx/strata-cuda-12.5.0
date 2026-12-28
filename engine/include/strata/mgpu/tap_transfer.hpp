// Generic verifier tap landing: use a verified peer link when explicitly
// selected; stage through a bounded reusable portable pinned buffer otherwise.
// DFlash2 taps are contiguous on a stage and strided on the drafter's device.
#pragma once
#include "strata/mgpu/cuda_p2p.hpp"

#if STRATA_MGPU_CUDA_P2P_RUNTIME
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::mgpu {

// One lifetime / model of a verifier. Never probe a failed pair on each token.
// Keep the family's legacy topology decision for auto; explicitly disabling
// takes precedence even for a link enabled elsewhere.
class TapPeerRoutes {
public:
    bool direct(int from, int to, cuda_peer::Policy policy = cuda_peer::policy()) {
        if (from == to) return true;
        if (policy == cuda_peer::Policy::staged) return false;
        if (policy == cuda_peer::Policy::legacy)
            return core::p2p_topology_safe(from, to);
        // Keep a per-verifier cache, not a process-global context assumption.
        std::lock_guard<std::mutex> guard(mu_);
        const auto key = std::minmax(from, to);
        const auto pair = std::make_pair(key.first, key.second);
        auto it = verified_.find(pair);
        if (it != verified_.end()) return it->second;
        return verified_.emplace(pair, cuda_peer::enable_verified_pair(from, to, "strata verifier taps")).first->second;
    }
private:
    std::mutex mu_;
    std::map<std::pair<int,int>, bool> verified_;
};

class TapStageTransfer {
public:
    static constexpr size_t kMaxPinnedBytes = 16ull << 20;
    enum class Result { queued, unavailable, error };
    TapStageTransfer() = default;
    TapStageTransfer(const TapStageTransfer&) = delete;
    TapStageTransfer& operator=(const TapStageTransfer&) = delete;
    ~TapStageTransfer() { (void)reset(); }

    // Returns unavailable only before starting any transfer. The caller may use
    // its original synchronous pageable fallback. Once a transfer starts, an
    // error is fatal to that inference, never replay a partially submitted DMA.
    Result copy(int from, int to, const void* src, void* dst,
                size_t width, size_t rows, size_t dst_pitch,
                cudaStream_t producer, cudaStream_t download, cudaStream_t upload,
                cudaError_t& error) {
        error = cudaSuccess;
        if (rows == 0 || width == 0) return Result::queued;
        if (from == to || !producer || !download || !upload ||
            width > dst_pitch || rows > kMaxPinnedBytes / width)
            return Result::unavailable;
        // An optional acceleration should not consume required pin headroom.
        if (const char* e = std::getenv("STRATA_TEST_PAGEABLE"); e && e[0] == '1')
            return Result::unavailable;
        const size_t bytes = rows * width;
        int previous = -1;
        if ((error = cudaGetDevice(&previous)) != cudaSuccess) return Result::error;
        const auto restore = [&]() { const auto e = cudaSetDevice(previous); if (error == cudaSuccess) error = e; };
        if (from_ != from || to_ != to || cap_ < bytes) {
            if ((error = reset()) != cudaSuccess) { restore(); return Result::error; }
            from_ = from; to_ = to;
            if ((error = cudaSetDevice(from)) != cudaSuccess) { restore(); return Result::error; }
            // Round up modestly, avoid reallocating as the draft window varies.
            size_t cap = 4096;
            while (cap < bytes) cap *= 2;
            if (cudaHostAlloc(&stage_, cap, cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                stage_ = nullptr; (void)reset(); restore();
                return error == cudaSuccess ? Result::unavailable : Result::error;
            }
            cap_ = cap;
            if ((error = cudaEventCreateWithFlags(&produced_, cudaEventDisableTiming)) != cudaSuccess ||
                (error = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming)) != cudaSuccess ||
                (error = cudaSetDevice(to)) != cudaSuccess ||
                (error = cudaEventCreateWithFlags(&consumed_, cudaEventDisableTiming)) != cudaSuccess) {
                (void)reset(); restore(); return Result::error;
            }
        }
        // Source compute -> D2H -> destination H2D. Both source scratch and
        // staging buffer can be reused only after their respective DMA reader.
        // On repeated calls no host wait occurs: download waits for last H2D.
        const bool ok =
            (error = cudaSetDevice(from)) == cudaSuccess &&
            (error = cudaEventRecord(produced_, producer)) == cudaSuccess &&
            (error = cudaStreamWaitEvent(download, produced_, 0)) == cudaSuccess &&
            (!pending_ || (error = cudaStreamWaitEvent(download, consumed_, 0)) == cudaSuccess) &&
            (error = cudaMemcpyAsync(stage_, src, bytes, cudaMemcpyDeviceToHost, download)) == cudaSuccess &&
            (error = cudaEventRecord(ready_, download)) == cudaSuccess &&
            (error = cudaStreamWaitEvent(producer, ready_, 0)) == cudaSuccess &&
            (error = cudaSetDevice(to)) == cudaSuccess &&
            (error = cudaStreamWaitEvent(upload, ready_, 0)) == cudaSuccess &&
            (error = cudaMemcpy2DAsync(dst, dst_pitch, stage_, width, width, rows, cudaMemcpyHostToDevice, upload)) == cudaSuccess &&
            (error = cudaEventRecord(consumed_, upload)) == cudaSuccess;
        if (!ok) {
            // Even if a record or wait failed, work already submitted can still
            // reference the source, events or host staging. Drain both streams.
            if (cudaSetDevice(from) == cudaSuccess) (void)cudaStreamSynchronize(download);
            if (cudaSetDevice(to) == cudaSuccess) (void)cudaStreamSynchronize(upload);
            pending_ = false;
            restore(); return Result::error;
        }
        pending_ = true;
        restore();
        return error == cudaSuccess ? Result::queued : Result::error;
    }

    // Must run before the owner tears down streams/source buffers.
    cudaError_t reset() {
        int previous = -1;
        cudaError_t first = cudaSuccess;
        const auto note = [&](cudaError_t e) { if (first == cudaSuccess) first = e; };
        note(cudaGetDevice(&previous));
        if (to_ >= 0) {
            const auto e = cudaSetDevice(to_); note(e);
            if (e == cudaSuccess) {
                if (pending_ && consumed_) note(cudaEventSynchronize(consumed_));
                if (consumed_) note(cudaEventDestroy(consumed_));
            }
        }
        if (from_ >= 0) {
            const auto e = cudaSetDevice(from_); note(e);
            if (e == cudaSuccess) {
                if (produced_) note(cudaEventDestroy(produced_));
                if (ready_) note(cudaEventDestroy(ready_));
            }
        }
        if (stage_) note(cudaFreeHost(stage_));
        if (previous >= 0) note(cudaSetDevice(previous));
        stage_ = nullptr; cap_ = 0; from_ = to_ = -1;
        produced_ = ready_ = consumed_ = nullptr; pending_ = false;
        return first;
    }
private:
    int from_ = -1, to_ = -1;
    void* stage_ = nullptr;
    size_t cap_ = 0;
    cudaEvent_t produced_ = nullptr, ready_ = nullptr, consumed_ = nullptr;
    bool pending_ = false;
};

} // namespace strata::mgpu
#endif
