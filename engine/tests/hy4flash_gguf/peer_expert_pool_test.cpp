// CPU-only actual expert pool test using the isolated CUDA mock.
#include "own/peer_experts.cuh"
#include <array>
#include <cstdio>
#include <cstdlib>

using strata::hy4_flash::own::PeerExpertPool;
using Result = PeerExpertPool::Result;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s at %d\n", #x, __LINE__); return 1; } } while (0)
static void verified() {
#ifdef _WIN32
    _putenv_s("STRATA_CUDA_P2P", "1");
    _putenv_s("STRATA_PEER_NO_P2P", "");
#else
    setenv("STRATA_CUDA_P2P", "1", 1);
    unsetenv("STRATA_PEER_NO_P2P");
#endif
}
int main() {
    verified();
    mock_cuda::reset();
    mock_cuda::free_bytes = 17 * 64;
    PeerExpertPool cache;
    std::string err;
    CHECK(cache.init(0, {1}, 64, 0, err, true));
    CHECK(cache.direct_cache() && cache.total_slots() == 17);
    cudaStream_t stream = nullptr, other = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) == cudaSuccess);
    const size_t bytes[3] = {13, 19, 32};
    void* src[3]{}, *dst[3]{};
    for (int r = 0; r < 3; ++r) {
        CHECK(cudaMalloc(&src[r], bytes[r]) == cudaSuccess);
        CHECK(cudaMalloc(&dst[r], bytes[r]) == cudaSuccess);
    }
    auto fill = [&](int k) {
        for (int r = 0; r < 3; ++r) std::memset(src[r], k + r, bytes[r]);
    };
    auto matches = [&](int k) {
        for (int r = 0; r < 3; ++r)
            for (size_t j = 0; j < bytes[r]; ++j)
                if (static_cast<const unsigned char*>(dst[r])[j] != (unsigned char)(k + r)) return false;
        return true;
    };
    CHECK(cache.fetch_planes(0, dst, bytes, stream) == Result::miss);
    for (int k = 0; k < 17; ++k) {
        fill(k);
        CHECK(cache.store_planes(k, src, bytes, stream) == Result::hit);
    }
    CHECK(cache.fetch_planes(5, dst, bytes, stream) == Result::hit && matches(5));
    CHECK(cache.fetch_planes(5, dst, bytes, other) == Result::error); // a different stream cannot race the slot
    fill(17);
    CHECK(cache.store_planes(17, src, bytes, stream, 0) == Result::hit);
    CHECK(cache.fetch_planes(0, dst, bytes, stream) == Result::hit && matches(0)); // protected refill
    CHECK(cache.fetch_planes(1, dst, bytes, stream) == Result::miss); // CLOCK skips incoming
    CHECK(cache.fetch_planes(17, dst, bytes, stream) == Result::hit && matches(17));
    const size_t invalid[3] = {64, 1, 1};
    CHECK(cache.fetch_planes(17, dst, invalid, stream) == Result::error);
    // A copy failure cannot publish a partially written expert.
    mock_cuda::fail_copy_at = mock_cuda::calls + 1;
    fill(99);
    CHECK(cache.store_planes(99, src, bytes, stream) == Result::error);
    CHECK(cache.fetch_planes(99, dst, bytes, stream) == Result::miss);
    CHECK(mock_cuda::current == 0);
    cache.release();
    for (int r=0; r<3; ++r) { CHECK(cudaFree(src[r]) == cudaSuccess); CHECK(cudaFree(dst[r]) == cudaSuccess); }
    CHECK(cudaStreamDestroy(stream) == cudaSuccess && cudaStreamDestroy(other) == cudaSuccess);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams == 0 && mock_cuda::events == 0);
    // A topology refusal must allocate no unused secondary cache.
    mock_cuda::reset();
    mock_cuda::capable[1][0] = false;
    CHECK(!cache.init(0, {1}, 64, 0, err, true));
    CHECK(!cache.direct_cache() && mock_cuda::allocations.empty() && mock_cuda::events == 0);
    std::puts("peer_expert_pool: OK");
}
