// Real CUDA byte comparison on two receiver streams; no model download.
#include "ling32_peer_warm_cache.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using strata::ling32::PeerWarmCache;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s at %d\n", #x, __LINE__); return 1; } } while (0)
int main() {
#ifdef _WIN32
    _putenv_s("STRATA_CUDA_P2P", "1");
#else
    setenv("STRATA_CUDA_P2P", "1", 1);
#endif
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return 77;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    std::array<uint8_t, 32768> host{};
    for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<uint8_t>((i * 193u) ^ (i >> 7));
    const auto original = host;
    PeerWarmCache cache;
    if (!cache.init(0, {1, host.size()}, host.data(), host.size(), size_t{64} << 20)) return 77;
    CHECK(cache.bytes() == host.size());
    host.fill(0);
    void* dst[2] = {};
    cudaStream_t streams[2] = {};
    std::array<uint8_t, 8192> actual{};
    for (int k = 0; k < 2; ++k) {
        CHECK(cudaMalloc(&dst[k], actual.size()) == cudaSuccess);
        CHECK(cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking) == cudaSuccess);
    }
    for (int repeat = 0; repeat < 64; ++repeat) {
        size_t off[2] = {static_cast<size_t>(repeat) * 13, 16000u + static_cast<size_t>(repeat) * 17};
        for (int k = 0; k < 2; ++k)
            CHECK(cache.copy(dst[k], off[k], actual.size(), streams[k]) == cudaSuccess);
        for (int k = 0; k < 2; ++k) {
            CHECK(cudaStreamSynchronize(streams[k]) == cudaSuccess);
            CHECK(cudaMemcpy(actual.data(), dst[k], actual.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(actual.data(), original.data() + off[k], actual.size()) == 0);
        }
    }
    for (int k = 0; k < 2; ++k) {
        CHECK(cudaStreamDestroy(streams[k]) == cudaSuccess);
        CHECK(cudaFree(dst[k]) == cudaSuccess);
    }
    cache.release();
    std::puts("Ling32 CUDA peer warm cache: OK");
}
