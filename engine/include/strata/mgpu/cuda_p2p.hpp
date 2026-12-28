// Common opt-in policy for direct CUDA transfers. A model's memory planner is
// independent of this choice; a failed check always leaves its staged route.
#pragma once
#include <cstdlib>
#include <cstring>

namespace strata::mgpu::cuda_peer {
enum class Policy { legacy, staged, verified };
inline Policy parse_policy(const char* v) {
    if (v && std::strcmp(v, "0") == 0) return Policy::staged;
    if (v && std::strcmp(v, "1") == 0) return Policy::verified;
    return Policy::legacy; // unset, auto, or unknown: retain the family's default
}
inline Policy policy() { return parse_policy(std::getenv("STRATA_CUDA_P2P")); }
inline bool wants(Policy p, bool legacy) {
    return p == Policy::verified || (p == Policy::legacy && legacy);
}
} // namespace strata::mgpu::cuda_peer

// Shared source files also compile against HIP, SYCL and Metal shims. The
// CUDA-only opt-in must not change those backends or depend on their shims.
#if !defined(STRATA_CUDA_P2P_POLICY_ONLY) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_METAL) && !defined(STRATA_USE_SYCL)
#define STRATA_MGPU_CUDA_P2P_RUNTIME 1
#include <cuda_runtime.h>
#include <cstdint>
#include "../core/p2p_safe.hpp"
#include <array>
#include <cstdio>

namespace strata::mgpu::cuda_peer {
// Startup-only probe. The CUDA capability bit alone is not proof: on certain
// root complexes a successful copy returned zeroes. Test different nonzero
// patterns BOTH ways, on the receiver's actual stream, and restore the caller's
// device. Roll back only access that this probe enabled. Do not retry on a hot
// inference path. The existing topology/IOMMU gate is checked before any DMA.
inline bool enable_verified_pair(int a, int b, const char* family) {
    if (a == b || a < 0 || b < 0) return false;
    int previous = 0;
    if (cudaGetDevice(&previous) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const int dev[2] = {a, b};
    bool enabled[2] = {false, false};
    void* buffers[2] = {nullptr, nullptr};
    cudaStream_t streams[2] = {nullptr, nullptr};
    const char* reason = "topology or IOMMU policy";
    bool ok = strata::core::p2p_topology_safe(a, b) && strata::core::p2p_topology_safe(b, a);
    if (ok) {
        reason = "no bidirectional CUDA peer access";
        for (int k = 0; k < 2 && ok; ++k) {
            int can = 0;
            ok = cudaDeviceCanAccessPeer(&can, dev[k], dev[1-k]) == cudaSuccess && can != 0;
        }
    }
    if (ok) {
        reason = "cannot enable peer access";
        for (int k = 0; k < 2 && ok; ++k) {
            if (cudaSetDevice(dev[k]) != cudaSuccess) { ok = false; break; }
            const cudaError_t e = cudaDeviceEnablePeerAccess(dev[1-k], 0);
            enabled[k] = e == cudaSuccess;
            ok = enabled[k] || e == cudaErrorPeerAccessAlreadyEnabled;
            if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
        }
    }
    constexpr size_t count = 4096; // 16 KiB, released before model placement
    std::array<uint32_t, count> expected{}, actual{};
    if (ok) {
        reason = "probe buffer or stream allocation failed";
        for (int k = 0; k < 2 && ok; ++k) {
            ok = cudaSetDevice(dev[k]) == cudaSuccess &&
                 cudaMalloc(&buffers[k], sizeof(expected)) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking) == cudaSuccess;
        }
    }
    for (int from = 0; from < 2 && ok; ++from) {
        const int to = 1-from;
        for (size_t j = 0; j < count; ++j) expected[j] = 0x9e3779b9u * (uint32_t)(j+1) ^ (from ? 0x7f4a7c15u : 0x12345678u);
        reason = "probe transfer failed or returned incorrect bytes";
        ok = cudaSetDevice(dev[from]) == cudaSuccess &&
             cudaMemcpy(buffers[from], expected.data(), sizeof(expected), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess &&
             cudaSetDevice(dev[to]) == cudaSuccess &&
             cudaMemsetAsync(buffers[to], 0, sizeof(expected), streams[to]) == cudaSuccess &&
             cudaMemcpyPeerAsync(buffers[to], dev[to], buffers[from], dev[from], sizeof(expected), streams[to]) == cudaSuccess &&
             cudaStreamSynchronize(streams[to]) == cudaSuccess &&
             cudaMemcpy(actual.data(), buffers[to], sizeof(actual), cudaMemcpyDeviceToHost) == cudaSuccess &&
             actual == expected;
    }
    // Drain both streams before freeing either peer buffer, including the case
    // of an error after a copy was queued. Never disable someone else's link.
    for (int k = 0; k < 2; ++k) {
        if (streams[k] && cudaSetDevice(dev[k]) == cudaSuccess)
            if (cudaStreamSynchronize(streams[k]) != cudaSuccess) ok = false;
    }
    for (int k = 0; k < 2; ++k) {
        if (cudaSetDevice(dev[k]) != cudaSuccess) { ok = false; continue; }
        if (streams[k]) (void)cudaStreamDestroy(streams[k]);
        if (buffers[k]) (void)cudaFree(buffers[k]);
    }
    if (!ok) {
        for (int k = 0; k < 2; ++k)
            if (enabled[k] && cudaSetDevice(dev[k]) == cudaSuccess)
                (void)cudaDeviceDisablePeerAccess(dev[1-k]);
        (void)cudaGetLastError();
    }
    if (cudaSetDevice(previous) != cudaSuccess) {
        (void)cudaGetLastError();
        ok = false;
        reason = "cannot restore the CUDA device";
    }
    std::fprintf(stderr, "%s: CUDA%d <-> CUDA%d: %s%s%s%s\n", family, a, b,
                 ok ? "verified direct P2P" : "host staging", ok ? "" : " (", ok ? "" : reason, ok ? "" : ")");
    // Keep diagnostic on one line and avoid a misleading claim of measured speed.
    return ok;
}
} // namespace strata::mgpu::cuda_peer
#else
#define STRATA_MGPU_CUDA_P2P_RUNTIME 0
#endif
