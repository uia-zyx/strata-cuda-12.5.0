// CPU-only topology, capacity, bounds and payload checks with the CUDA mock.
#include "ling32_peer_warm_cache.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace strata::ling32;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s at %d\n", #x, __LINE__); return 1; } } while (0)
static void policy(const char* v) {
#ifdef _WIN32
    _putenv_s("STRATA_CUDA_P2P", v);
#else
    setenv("STRATA_CUDA_P2P", v, 1);
#endif
}
int main() {
    CHECK(PeerWarmConfig::parse("1:8192").device == 1);
    CHECK(PeerWarmConfig::parse("1:8192").bytes == (size_t{8192} << 20));
    for (auto v : {"", "1", "1:", "1:0", "-1:8", "1:-8", "1:8junk", "1: 8",
                   "2147483648:8", "1:18446744073709551615", " 1:8"})
        CHECK(PeerWarmConfig::parse(v).bytes == 0);
    mock_cuda::reset();
    PeerWarmCache cache;
    std::array<uint8_t, 128> host{};
    for (size_t i = 0; i < host.size(); ++i) host[i] = static_cast<uint8_t>(i + 1);
    auto original = host;
    policy("0");
    CHECK(!cache.init(0, {1, 96}, host.data(), host.size(), 0));
    CHECK(mock_cuda::allocations.empty());
    policy("1");
    mock_cuda::capable[1][0] = false;
    CHECK(!cache.init(0, {1, 96}, host.data(), host.size(), 0));
    CHECK(mock_cuda::allocations.empty());
    mock_cuda::capable[1][0] = true;
    CHECK(!cache.init(0, {0, 96}, host.data(), host.size(), 0));
    CHECK(!cache.init(0, {2, 96}, host.data(), host.size(), 0));
    mock_cuda::free_bytes = (1 << 20);
    CHECK(!cache.init(0, {1, 96}, host.data(), host.size(), mock_cuda::free_bytes));
    CHECK(mock_cuda::allocations.empty());
    CHECK(mock_cuda::current == 0);
    CHECK(cache.init(0, {1, 96}, host.data(), host.size(), mock_cuda::free_bytes - 72));
    CHECK(cache.bytes() == 72 && cache.device() == 1 && mock_cuda::current == 0);
    CHECK(cache.contains(55, 17) && !cache.contains(55, 18));
    CHECK(!cache.contains(0, 0) && !cache.contains(UINT64_MAX, 1));
    CHECK(!cache.contains(0, UINT64_MAX));
    host.fill(0); // adaptive RAM has been reused: mirror still has original bytes.
    void* a = nullptr; void* b = nullptr;
    cudaStream_t demand = nullptr, pf = nullptr;
    CHECK(cudaMalloc(&a, 17) == cudaSuccess && cudaMalloc(&b, 19) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&demand, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&pf, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cache.copy(a, 55, 17, demand) == cudaSuccess);
    CHECK(cache.copy(b, 5, 19, pf) == cudaSuccess);
    CHECK(cudaStreamSynchronize(demand) == cudaSuccess && cudaStreamSynchronize(pf) == cudaSuccess);
    CHECK(std::memcmp(a, original.data() + 55, 17) == 0);
    CHECK(std::memcmp(b, original.data() + 5, 19) == 0);
    CHECK(cache.copy(a, 55, 18, demand) != cudaSuccess);
    mock_cuda::fail_copy_at = mock_cuda::calls;
    CHECK(cache.copy(a, 55, 17, demand) != cudaSuccess);
    cache.release();
    CHECK(mock_cuda::current == 0 && !cache.contains(0, 1));
    CHECK(cudaStreamDestroy(demand) == cudaSuccess && cudaStreamDestroy(pf) == cudaSuccess);
    CHECK(cudaFree(a) == cudaSuccess && cudaFree(b) == cudaSuccess);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams == 0);
    std::puts("Ling32 peer warm cache: OK");
}
