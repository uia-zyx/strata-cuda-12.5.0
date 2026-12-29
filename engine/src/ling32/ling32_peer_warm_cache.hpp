// Optional immutable mirror of part of Ling32's RAM expert tier. Only the
// receiving CUDA stream uses the mirror. No ownership or planner changes.
#pragma once
#include "strata/mgpu/cuda_p2p.hpp"

#if STRATA_MGPU_CUDA_P2P_RUNTIME
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::ling32 {
struct PeerWarmConfig {
    int device = -1;
    size_t bytes = 0;
    // Explicit, local CUDA ordinal and MiB: "1:8192". Reject malformed,
    // negative, overflowed and zero-size input rather than using a GPU silently.
    static PeerWarmConfig parse(const char* s) {
        if (!s || !*s) return {};
        auto number = [&](uint64_t limit, uint64_t& n) {
            if (*s < '0' || *s > '9') return false;
            while (*s >= '0' && *s <= '9') {
                const uint64_t d = static_cast<unsigned>(*s++ - '0');
                if (d > limit || n > (limit - d) / 10) return false;
                n = n * 10 + d;
            }
            return true;
        };
        uint64_t d = 0, m = 0;
        constexpr size_t mib = size_t{1} << 20;
        if (!number(std::numeric_limits<int>::max(), d) || *s != ':') return {};
        ++s;
        if (!number(std::numeric_limits<size_t>::max() / mib, m) || *s || !m) return {};
        return {static_cast<int>(d), static_cast<size_t>(m) * mib};
    }
};

class PeerWarmCache {
public:
    PeerWarmCache() = default;
    PeerWarmCache(const PeerWarmCache&) = delete;
    PeerWarmCache& operator=(const PeerWarmCache&) = delete;
    ~PeerWarmCache() { release(); }

    // Startup only, before adaptive slots change the original host layout.
    // The limit is a maximum, not a reservation on someone else's GPU.
    bool init(int primary, PeerWarmConfig config, const uint8_t* host,
              size_t warm_bytes, size_t reserve_bytes) {
        if (base_ || !host || !warm_bytes || !config.bytes ||
            config.device < 0 || config.device == primary ||
            mgpu::cuda_peer::policy() != mgpu::cuda_peer::Policy::verified) return false;
        int previous = -1, count = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            cudaGetDeviceCount(&count) != cudaSuccess ||
            primary < 0 || primary >= count || config.device >= count) {
            (void)cudaGetLastError();
            return false;
        }
        if (!mgpu::cuda_peer::enable_verified_pair(primary, config.device, "Ling32 warm cache"))
            return false;
        size_t free = 0, total = 0, n = 0;
        bool ok = cudaSetDevice(config.device) == cudaSuccess &&
                  cudaMemGetInfo(&free, &total) == cudaSuccess && free > reserve_bytes;
        void* p = nullptr;
        if (ok) {
            n = std::min({warm_bytes, config.bytes, free - reserve_bytes});
            ok = n && cudaMalloc(&p, n) == cudaSuccess;
        }
        // Split the startup upload, including pageable RAM fallback, and wait
        // once before sharing its immutable bytes with either primary stream.
        constexpr size_t chunk = size_t{32} << 20;
        for (size_t off = 0; ok && off < n;) {
            const size_t len = std::min(chunk, n - off);
            ok = cudaMemcpy(static_cast<uint8_t*>(p) + off, host + off, len,
                            cudaMemcpyHostToDevice) == cudaSuccess;
            off += len;
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) {
            if (p) { (void)cudaDeviceSynchronize(); (void)cudaFree(p); }
            (void)cudaGetLastError();
        } else {
            base_ = static_cast<uint8_t*>(p);
            bytes_ = n;
            primary_ = primary;
            peer_ = config.device;
        }
        if (cudaSetDevice(previous) != cudaSuccess) {
            release();
            (void)cudaGetLastError();
            return false;
        }
        return ok;
    }

    bool contains(uint64_t relative, uint64_t bytes) const {
        return base_ && bytes && relative <= bytes_ && bytes <= bytes_ - relative;
    }
    size_t bytes() const { return bytes_; }
    int device() const { return peer_; }
    cudaError_t copy(void* dst, uint64_t relative, uint64_t bytes, cudaStream_t receiver) const {
        // The destination stream belongs to primary_. All reads are from
        // immutable memory and independent across prefetch and compute streams.
        if (!contains(relative, bytes)) return cudaErrorInvalidValue;
        return cudaMemcpyPeerAsync(dst, primary_, base_ + relative, peer_,
                                   static_cast<size_t>(bytes), receiver);
    }

    // The caller stops the prefetch worker and drains primary device work
    // before destruction. (Startup failures never publish pending reads.)
    void release() {
        if (!base_) return;
        int saved = -1;
        if (cudaGetDevice(&saved) == cudaSuccess && cudaSetDevice(peer_) == cudaSuccess) {
            (void)cudaFree(base_);
            (void)cudaSetDevice(saved);
        }
        base_ = nullptr;
        bytes_ = 0;
        primary_ = peer_ = -1;
    }
private:
    uint8_t* base_ = nullptr;
    size_t bytes_ = 0;
    int primary_ = -1, peer_ = -1;
};
} // namespace strata::ling32
#endif
