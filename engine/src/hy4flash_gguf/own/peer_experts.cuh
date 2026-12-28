// Cleanroom multi-GPU peer VRAM expert pooling (--gpu-mode peer) and layer-split planning (--layer-split)
// for Hy4.1-Flash CUDA. The opt-in planar cache requires a verified direct link;
// otherwise the established RAM/file route remains available.
#pragma once

#include <cuda_runtime.h>
#include "strata/mgpu/cuda_p2p.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::hy4_flash::own {

enum class GpuMode : int {
    Single = 0,
    Peer = 1,
    LayerSplit = 2,
};

struct PeerGpu {
    int device = -1;
    bool p2p_enabled = false;
    bool explicit_stage = false;    // shared policy declined direct CUDA
    void* stage = nullptr;          // lazy, one expert; reused only after completion
    cudaStream_t stage_stream = nullptr;
    cudaStream_t peer_stream = nullptr; // verified planar cache uploads on the receiver
    cudaEvent_t source_ready = nullptr, peer_done = nullptr;
    void* pool = nullptr;
    std::size_t capacity_bytes = 0;
    std::size_t slot_bytes = 0;
    int num_slots = 0;
    int next_free = 0;
    int clock_hand = 0;
    std::vector<int> key_of;
    std::vector<uint8_t> used;
};

class PeerExpertPool {
public:
    PeerExpertPool() = default;
    ~PeerExpertPool() { release(); }
    PeerExpertPool(const PeerExpertPool&) = delete;
    PeerExpertPool& operator=(const PeerExpertPool&) = delete;

    bool init(int primary_dev, const std::vector<int>& peer_devs, std::size_t slot_bytes,
              std::size_t headroom_bytes, std::string& err, bool verified_cache = false) {
        release();
        primary_ = primary_dev;
        slot_bytes_ = slot_bytes;
        direct_cache_ = verified_cache;
        if (slot_bytes == 0 || peer_devs.empty()) return true;

        int saved_dev = primary_dev;
        cudaGetDevice(&saved_dev);

        for (int dev : peer_devs) {
            if (dev == primary_dev || dev < 0) continue;
            if (cudaSetDevice(dev) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            if (free_b <= headroom_bytes + slot_bytes * 16) continue;
            const std::size_t usable = free_b - headroom_bytes;
            const int slots = (int) std::min<std::size_t>(usable / slot_bytes, 65536u);
            if (slots < 16) continue;
            const std::size_t alloc_bytes = (std::size_t) slots * slot_bytes;
            bool p2p = false;
            bool shared_peer_policy = false;
#if STRATA_MGPU_CUDA_P2P_RUNTIME
            const auto peer_policy = strata::mgpu::cuda_peer::policy();
            shared_peer_policy = peer_policy != strata::mgpu::cuda_peer::Policy::legacy;
            if (peer_policy == strata::mgpu::cuda_peer::Policy::verified)
                p2p = strata::mgpu::cuda_peer::enable_verified_pair(primary_dev, dev, "hy4 expert cache");
#endif
            int can_access = 0;
            if (!shared_peer_policy && cudaDeviceCanAccessPeer(&can_access, primary_dev, dev) == cudaSuccess && can_access) {
                cudaSetDevice(primary_dev);
                const cudaError_t pe = cudaDeviceEnablePeerAccess(dev, 0);
                if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                    p2p = true;
                    cudaGetLastError();
                } else {
                    cudaGetLastError();
                }
            }
            // The new cache is only useful with a verified direct link.
            // If unavailable, keep the established RAM/file route and do
            // not consume the secondary card's free memory.
            if (verified_cache && !p2p) continue;
            if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); continue; }
            void* ptr = nullptr;
            if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) { cudaGetLastError(); continue; }
            PeerGpu pg;
            pg.device = dev;
            pg.p2p_enabled = p2p;
            pg.explicit_stage = shared_peer_policy && !p2p;
            pg.pool = ptr;
            pg.capacity_bytes = alloc_bytes;
            pg.slot_bytes = slot_bytes;
            pg.num_slots = slots;
            pg.key_of.assign((std::size_t) slots, -1);
            pg.used.assign((std::size_t) slots, 0);
            if (verified_cache) {
                bool ok = cudaStreamCreateWithFlags(&pg.peer_stream, cudaStreamNonBlocking) == cudaSuccess &&
                          cudaEventCreateWithFlags(&pg.peer_done, cudaEventDisableTiming) == cudaSuccess &&
                          cudaSetDevice(primary_) == cudaSuccess &&
                          cudaEventCreateWithFlags(&pg.source_ready, cudaEventDisableTiming) == cudaSuccess;
                if (!ok) {
                    cudaGetLastError();
                    destroy_peer(pg);
                    continue;
                }
            }
            peers_.push_back(std::move(pg));
            std::fprintf(stderr, "HY4_FLASH_PEER_POOL gpu=%d slots=%d (%.2f GiB, p2p=%d)\n",
                         dev, slots, (double) alloc_bytes / (double) (1ull << 30), (int) p2p);
        }

        cudaSetDevice(saved_dev);
        if (peers_.empty()) {
            err = "PeerExpertPool: no secondary GPU had sufficient free VRAM";
            return false;
        }
        return true;
    }

    void release() {
        int saved_dev = 0;
        const bool had = cudaGetDevice(&saved_dev) == cudaSuccess;
        // All published entries are ordered on this one primary stream.
        // Drain it before freeing any peer buffers, even after an enqueue error.
        if (ordered_stream_ && cudaSetDevice(primary_) == cudaSuccess)
            cudaStreamSynchronize(ordered_stream_);
        for (auto& pg : peers_) destroy_peer(pg);
        if (had) cudaSetDevice(saved_dev);
        peers_.clear();
        index_.clear();
        ordered_stream_ = nullptr;
        direct_cache_ = false;
        rr_ = 0;
        hits_ = 0;
        stores_ = 0;
    }

    bool active() const { return !peers_.empty(); }
    std::size_t total_slots() const {
        std::size_t s = 0;
        for (const auto& p : peers_) s += (std::size_t) p.num_slots;
        return s;
    }

    bool direct_cache() const { return direct_cache_ && !peers_.empty(); }
    enum class Result { miss, hit, error };

    // Model weights are immutable. The existing primary cache stores the
    // three planes separately, so copy from/to their actual addresses
    // without packing into an extra device buffer. The same layout is used
    // for a key at eviction and refill. Every call uses the primary's one
    // expert DMA stream, including when async decode is the caller.
    Result fetch_planes(int key, void* const dst[3], const size_t bytes[3], cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!direct_cache()) return Result::miss;
        if (!bind(stream) || !valid_planes(bytes)) return Result::error;
        const auto it = index_.find(key);
        if (it == index_.end()) return Result::miss;
        auto& pg = peers_[(size_t)(it->second >> 32)];
        const size_t slot = (uint32_t)it->second;
        const auto* src = static_cast<const uint8_t*>(pg.pool) + slot * pg.slot_bytes;
        size_t at = 0;
        for (int r = 0; r < 3; ++r) {
            if (cudaMemcpyPeerAsync(dst[r], primary_, src + at, pg.device, bytes[r], stream) != cudaSuccess)
                return Result::error;
            at += bytes[r];
        }
        pg.used[slot] = 1;
        ++hits_;
        return Result::hit;
    }

    Result store_planes(int key, void* const src[3], const size_t bytes[3], cudaStream_t stream,
                        int protect_key = -1) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!direct_cache()) return Result::miss;
        if (!bind(stream) || !valid_planes(bytes)) return Result::error;
        if (index_.find(key) != index_.end()) return Result::hit; // immutable copy already cached
        const size_t pi = rr_++ % peers_.size();
        auto& pg = peers_[pi];
        int slot;
        if (pg.next_free < pg.num_slots) slot = pg.next_free++;
        else {
            // Do not evict the expert we are about to refill from this peer.
            // Every pool has at least 16 slots, so CLOCK always has a victim.
            while ((protect_key >= 0 && pg.key_of[(size_t)pg.clock_hand] == protect_key) ||
                   pg.used[(size_t)pg.clock_hand]) {
                if (protect_key < 0 || pg.key_of[(size_t)pg.clock_hand] != protect_key)
                    pg.used[(size_t)pg.clock_hand] = 0;
                pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            }
            slot = pg.clock_hand;
            pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            if (pg.key_of[(size_t)slot] >= 0) index_.erase(pg.key_of[(size_t)slot]);
        }
        pg.key_of[(size_t)slot] = -1;
        pg.used[(size_t)slot] = 0;
        auto* dst = static_cast<uint8_t*>(pg.pool) + (size_t)slot * pg.slot_bytes;
        // Submit on the receiving device. Record the source before the peer
        // waits; wait for its copy before the primary overwrites the victim.
        if (cudaEventRecord(pg.source_ready, stream) != cudaSuccess) return Result::error;
        if (cudaSetDevice(pg.device) != cudaSuccess) return Result::error;
        bool ok = cudaStreamWaitEvent(pg.peer_stream, pg.source_ready, 0) == cudaSuccess;
        size_t at = 0;
        for (int r = 0; ok && r < 3; ++r) {
            ok = cudaMemcpyPeerAsync(dst + at, pg.device, src[r], primary_, bytes[r], pg.peer_stream) == cudaSuccess;
            at += bytes[r];
        }
        if (ok) ok = cudaEventRecord(pg.peer_done, pg.peer_stream) == cudaSuccess;
        // If a submission failed, drain any earlier submitted copies before
        // letting the caller reuse those primary addresses.
        if (!ok) cudaStreamSynchronize(pg.peer_stream);
        if (cudaSetDevice(primary_) != cudaSuccess) return Result::error;
        if (!ok) return Result::error;
        if (cudaStreamWaitEvent(stream, pg.peer_done, 0) != cudaSuccess) {
            if (cudaSetDevice(pg.device) == cudaSuccess) cudaStreamSynchronize(pg.peer_stream);
            cudaSetDevice(primary_);
            return Result::error;
        }
        pg.key_of[(size_t)slot] = key;
        pg.used[(size_t)slot] = 1;
        index_[key] = (uint64_t(pi) << 32) | (uint32_t)slot;
        ++stores_;
        return Result::hit;
    }

    /// Copy an expert blob from a peer GPU's VRAM pool directly to `dst_primary` on `primary_`.
    bool fetch_to_primary(int key, void* dst_primary, std::size_t bytes, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        const int pi = (int) (it->second >> 32);
        const int slot = (int) (it->second & 0xffffffffu);
        PeerGpu& pg = peers_[(std::size_t) pi];
        pg.used[(std::size_t) slot] = 1;
        const void* src = static_cast<const uint8_t*>(pg.pool) + (std::size_t) slot * pg.slot_bytes;
        if (bytes > pg.slot_bytes) return false;
        const cudaError_t e = pg.explicit_stage
            ? staged_copy(pg, dst_primary, src, bytes, stream, false)
            : cudaMemcpyPeerAsync(dst_primary, primary_, src, pg.device, bytes, stream);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ++hits_;
        return true;
    }

    /// Admit an evicted primary-GPU expert into the peer VRAM pool (clock replacement).
    bool store_from_primary(int key, const void* src_primary, std::size_t bytes, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (peers_.empty() || bytes > slot_bytes_) return false;
        if (index_.find(key) != index_.end()) return true;
        const int pi = (int) (rr_++ % peers_.size());
        PeerGpu& pg = peers_[(std::size_t) pi];
        int slot = -1;
        if (pg.next_free < pg.num_slots) {
            slot = pg.next_free++;
        } else {
            while (pg.used[(std::size_t) pg.clock_hand]) {
                pg.used[(std::size_t) pg.clock_hand] = 0;
                pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            }
            slot = pg.clock_hand;
            pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            const int old = pg.key_of[(std::size_t) slot];
            if (old >= 0) index_.erase(old);
        }
        void* dst = static_cast<uint8_t*>(pg.pool) + (std::size_t) slot * pg.slot_bytes;
        const cudaError_t e = pg.explicit_stage
            ? staged_copy(pg, dst, src_primary, bytes, stream, true)
            : cudaMemcpyPeerAsync(dst, pg.device, src_primary, primary_, bytes, stream);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        pg.key_of[(std::size_t) slot] = key;
        pg.used[(std::size_t) slot] = 1;
        index_[key] = (static_cast<uint64_t>(pi) << 32) | static_cast<uint32_t>(slot);
        ++stores_;
        return true;
    }

    uint64_t hits() const { return hits_; }
    uint64_t stores() const { return stores_; }

private:
    bool bind(cudaStream_t stream) {
        int d = -1;
        if (!stream || cudaGetDevice(&d) != cudaSuccess || d != primary_) return false;
        if (!ordered_stream_) ordered_stream_ = stream;
        return ordered_stream_ == stream;
    }
    bool valid_planes(const size_t bytes[3]) const {
        size_t n = 0;
        for (int r = 0; r < 3; ++r) {
            if (!bytes[r] || bytes[r] > slot_bytes_ - n) return false;
            n += bytes[r];
        }
        return true;
    }
    void destroy_peer(PeerGpu& pg) {
        if (pg.device < 0 || cudaSetDevice(pg.device) != cudaSuccess) return;
        if (pg.peer_stream) cudaStreamSynchronize(pg.peer_stream);
        if (pg.peer_done) cudaEventDestroy(pg.peer_done);
        if (pg.peer_stream) cudaStreamDestroy(pg.peer_stream);
        if (pg.stage_stream) { cudaStreamSynchronize(pg.stage_stream); cudaStreamDestroy(pg.stage_stream); }
        if (pg.stage) cudaFreeHost(pg.stage);
        if (pg.pool) cudaFree(pg.pool);
        pg.pool = nullptr;
        if (pg.source_ready && cudaSetDevice(primary_) == cudaSuccess) cudaEventDestroy(pg.source_ready);
    }
    // The passed stream belongs to the primary. Keep its ordering and the
    // staging buffer alive across both copies. Only this compatibility path
    // waits on the host; a verified link retains the original async peer DMA.
    cudaError_t staged_copy(PeerGpu& pg, void* dst, const void* src, size_t n,
                            cudaStream_t stream, bool to_peer) {
        int saved = primary_;
        cudaError_t e = cudaGetDevice(&saved);
        if (e != cudaSuccess) return e;
        auto restore = [&]() {
            const cudaError_t r = cudaSetDevice(saved);
            return e == cudaSuccess ? r : e;
        };
        if ((e = cudaSetDevice(pg.device)) != cudaSuccess) return restore();
        if (!pg.stage && (e = cudaHostAlloc(&pg.stage, pg.slot_bytes, cudaHostAllocPortable)) != cudaSuccess)
            return restore();
        if (!pg.stage_stream && (e = cudaStreamCreateWithFlags(&pg.stage_stream, cudaStreamNonBlocking)) != cudaSuccess)
            return restore();
        if ((e = cudaSetDevice(primary_)) != cudaSuccess) return restore();
        if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return restore();
        const int from = to_peer ? primary_ : pg.device;
        const int to = to_peer ? pg.device : primary_;
        const cudaStream_t in = to_peer ? stream : pg.stage_stream;
        const cudaStream_t out = to_peer ? pg.stage_stream : stream;
        if ((e = cudaSetDevice(from)) != cudaSuccess ||
            (e = cudaMemcpyAsync(pg.stage, src, n, cudaMemcpyDeviceToHost, in)) != cudaSuccess ||
            (e = cudaStreamSynchronize(in)) != cudaSuccess ||
            (e = cudaSetDevice(to)) != cudaSuccess ||
            (e = cudaMemcpyAsync(dst, pg.stage, n, cudaMemcpyHostToDevice, out)) != cudaSuccess ||
            (e = cudaStreamSynchronize(out)) != cudaSuccess) return restore();
        return restore();
    }
    int primary_ = 0;
    bool direct_cache_ = false;
    cudaStream_t ordered_stream_ = nullptr;
    std::size_t slot_bytes_ = 0;
    std::vector<PeerGpu> peers_;
    std::unordered_map<int, uint64_t> index_;
    std::size_t rr_ = 0;
    uint64_t hits_ = 0, stores_ = 0;
    mutable std::mutex mu_;
};

/// Multi-GPU layer-split assignment plan (auto proportional to free VRAM or explicit "21,21" counts).
struct LayerSplitPlan {
    std::vector<int> devices;
    std::vector<int> block_device;  // [n_blocks]

    bool build(int n_blocks, const std::string& spec, std::string& err) {
        devices.clear();
        block_device.clear();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
            cudaGetLastError();
            err = "layer-split: no CUDA devices visible";
            return false;
        }
        std::vector<int> counts;
        if (spec.empty() || spec == "auto") {
            std::vector<double> free_gib((std::size_t) count, 0.0);
            double sum = 0.0;
            int saved = 0;
            cudaGetDevice(&saved);
            for (int d = 0; d < count; ++d) {
                cudaSetDevice(d);
                std::size_t f = 0, t = 0;
                if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
                    free_gib[(std::size_t) d] = (double) f / (double) (1ull << 30);
                    sum += free_gib[(std::size_t) d];
                } else {
                    cudaGetLastError();
                }
            }
            cudaSetDevice(saved);
            if (sum <= 0.0) {
                err = "layer-split: could not query free VRAM";
                return false;
            }
            counts.resize((std::size_t) count, 0);
            int assigned = 0;
            for (int d = 0; d < count; ++d) {
                counts[(std::size_t) d] = (d == count - 1)
                    ? (n_blocks - assigned)
                    : std::max(0, (int) ((free_gib[(std::size_t) d] / sum) * n_blocks));
                assigned += counts[(std::size_t) d];
            }
        } else {
            std::stringstream ss(spec);
            std::string tok;
            int total = 0;
            while (std::getline(ss, tok, ',')) {
                const int v = std::atoi(tok.c_str());
                if (v < 0) {
                    err = "layer-split: negative block count in '" + spec + "'";
                    return false;
                }
                counts.push_back(v);
                total += v;
            }
            if ((int) counts.size() > count) {
                err = "layer-split: spec names " + std::to_string(counts.size()) +
                      " GPUs but only " + std::to_string(count) + " are visible";
                return false;
            }
            if (total != n_blocks) {
                err = "layer-split: counts sum to " + std::to_string(total) +
                      " but model has " + std::to_string(n_blocks) + " blocks";
                return false;
            }
        }
        block_device.reserve((std::size_t) n_blocks);
        for (int d = 0; d < (int) counts.size(); ++d) {
            if (counts[(std::size_t) d] > 0) devices.push_back(d);
            for (int k = 0; k < counts[(std::size_t) d]; ++k) block_device.push_back(d);
        }
        return (int) block_device.size() == n_blocks;
    }

    int device_for_block(int il) const {
        if (il < 0 || (std::size_t) il >= block_device.size()) return 0;
        return block_device[(std::size_t) il];
    }
};

}  // namespace strata::hy4_flash::own
