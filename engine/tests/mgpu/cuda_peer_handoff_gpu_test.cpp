// Hardware-only test of event record publication, peer DMA and scratch reuse.
// It returns CTest's skip code when the host cannot safely run direct P2P.
#include "strata/mgpu/cuda_p2p.hpp"
#include "strata/mgpu/peer_handoff_epoch.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
namespace {
constexpr int kBytes = 1 << 20;
struct Device {
    int id;
    void* data = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    explicit Device(int gpu) : id(gpu) {}
    bool setup() {
        return cudaSetDevice(id) == cudaSuccess &&
               cudaMalloc(&data, kBytes) == cudaSuccess &&
               cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
               cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess;
    }
    ~Device() {
        if (cudaSetDevice(id) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
        if (data) cudaFree(data);
    }
};
bool exercise(int from, int to) {
    Device a(from), b(to);
    if (!a.setup() || !b.setup()) {
        std::fprintf(stderr, "cannot allocate peer hand-off test resources\n");
        return false;
    }
    strata::mgpu::PeerHandoffEpoch epoch;
    std::atomic<bool> failed{false};
    auto fail = [&] {
        failed.store(true);
        epoch.fail();
    };
    auto ck = [&](cudaError_t e) {
        if (e == cudaSuccess) return true;
        std::fprintf(stderr, "CUDA peer hand-off: %s\n", cudaGetErrorString(e));
        fail();
        return false;
    };
    std::thread consumer([&] {
        if (!ck(cudaSetDevice(b.id))) return;
        std::vector<unsigned char> host(kBytes);
        for (unsigned seq = 0; seq < 256; ++seq) {
            if (!epoch.wait_ready(seq, 10s) ||
                !ck(cudaStreamWaitEvent(b.stream, a.event, 0)) ||
                !ck(cudaMemcpyPeerAsync(b.data, b.id, a.data, a.id, kBytes, b.stream)) ||
                !ck(cudaEventRecord(b.event, b.stream)) ||
                !epoch.consumed(seq) ||
                !ck(cudaMemcpyAsync(host.data(), b.data, kBytes, cudaMemcpyDeviceToHost, b.stream)) ||
                !ck(cudaStreamSynchronize(b.stream))) { fail(); return; }
            const unsigned char expected = (unsigned char)(seq + 1);
            if (!std::all_of(host.begin(), host.end(), [&](unsigned char v) { return v == expected; })) {
                std::fprintf(stderr, "peer data mismatch at sequence %u\n", seq);
                fail();
                return;
            }
        }
    });
    if (ck(cudaSetDevice(a.id))) {
        for (unsigned seq = 0; seq < 256 && !failed.load(); ++seq) {
            if (!ck(cudaMemsetAsync(a.data, (int)(seq + 1), kBytes, a.stream)) ||
                !ck(cudaEventRecord(a.event, a.stream)) ||
                !epoch.ready(seq) ||
                !epoch.wait_consumed(seq, 10s) ||
                !ck(cudaStreamWaitEvent(a.stream, b.event, 0))) { fail(); break; }
        }
    }
    consumer.join();
    // Complete both streams before either device's test buffers are destroyed.
    if (ck(cudaSetDevice(a.id))) ck(cudaStreamSynchronize(a.stream));
    if (ck(cudaSetDevice(b.id))) ck(cudaStreamSynchronize(b.stream));
    return !failed.load();
}
} // namespace
int main() {
    int devices = 0;
    const cudaError_t e = cudaGetDeviceCount(&devices);
    if (e != cudaSuccess || devices < 2) {
        std::puts("SKIP: two CUDA devices required");
        return 77;
    }
    if (!strata::mgpu::cuda_peer::enable_verified_pair(0, 1, "peer hand-off test")) {
        std::puts("SKIP: no verified peer link; keep host staging");
        return 77;
    }
    if (!exercise(0, 1) || !exercise(1, 0)) return 1;
    std::puts("CUDA peer hand-off: both directions OK");
    return 0;
}
