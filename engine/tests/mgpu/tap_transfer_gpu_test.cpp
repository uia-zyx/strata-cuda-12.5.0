// Physical two-CUDA-device test: unlike a peer-only test this also runs when
// PCIe P2P is not available. No model or driver modification.
#include "strata/mgpu/tap_transfer.hpp"
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdint>

namespace {
constexpr size_t W=1024, R=16, P=1536, B=8;
bool check(cudaError_t e, const char* what) {
    if(e == cudaSuccess) return true;
    std::fprintf(stderr,"%s: %s\n",what,cudaGetErrorString(e)); return false;
}
struct Resources {
    int from,to;
    void* src=nullptr;
    void* dst=nullptr;
    cudaStream_t prod=nullptr, down=nullptr, up=nullptr;
    bool setup() {
        return cudaSetDevice(from)==cudaSuccess &&
            cudaMalloc(&src,W*R)==cudaSuccess &&
            cudaStreamCreateWithFlags(&prod,cudaStreamNonBlocking)==cudaSuccess &&
            cudaStreamCreateWithFlags(&down,cudaStreamNonBlocking)==cudaSuccess &&
            cudaSetDevice(to)==cudaSuccess &&
            cudaMalloc(&dst,B*P*R)==cudaSuccess &&
            cudaStreamCreateWithFlags(&up,cudaStreamNonBlocking)==cudaSuccess &&
            cudaMemsetAsync(dst,0,B*P*R,up)==cudaSuccess;
    }
    ~Resources() {
        if(cudaSetDevice(from)==cudaSuccess) {
            if(prod) { cudaStreamSynchronize(prod); cudaStreamDestroy(prod); }
            if(down) { cudaStreamSynchronize(down); cudaStreamDestroy(down); }
            if(src) cudaFree(src);
        }
        if(cudaSetDevice(to)==cudaSuccess) {
            if(up) { cudaStreamSynchronize(up); cudaStreamDestroy(up); }
            if(dst) cudaFree(dst);
        }
    }
};
bool exercise(int from,int to) {
    Resources r{from,to};
    if(!r.setup()) return false;
    strata::mgpu::TapStageTransfer stage;
    for(size_t n=0;n<B;++n) {
        if(!check(cudaSetDevice(from),"sender") ||
           !check(cudaMemsetAsync(r.src,int(n+1),W*R,r.prod),"producer pattern")) return false;
        cudaError_t e{};
        if(stage.copy(from,to,r.src,static_cast<uint8_t*>(r.dst)+n*P*R+8,W,R,P,r.prod,r.down,r.up,e)
          != strata::mgpu::TapStageTransfer::Result::queued) {
            std::fprintf(stderr,"pinned staging unavailable or failed: %s\n",cudaGetErrorString(e));
            return false;
        }
    }
    // Drain via the stage-owned completion record before reading or releasing.
    if(!check(stage.reset(),"receiver completion") || !check(cudaSetDevice(to),"receiver")) return false;
    std::vector<uint8_t> actual(B*P*R);
    if(!check(cudaMemcpy(actual.data(),r.dst,actual.size(),cudaMemcpyDeviceToHost),"test readback")) return false;
    for(size_t n=0;n<B;++n) for(size_t row=0;row<R;++row) for(size_t j=0;j<P;++j) {
        const auto expected = j>=8 && j<8+W ? uint8_t(n+1) : uint8_t(0);
        if(actual[(n*R+row)*P+j]!=expected) {
            std::fprintf(stderr,"tap mismatch batch %zu row %zu byte %zu\n",n,row,j); return false;
        }
    }
    return true;
}
}
int main() {
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count<2) {
        std::puts("SKIP: two physical CUDA devices required"); return 77;
    }
    strata::mgpu::TapPeerRoutes route;
    const bool direct=route.direct(0,1,strata::mgpu::cuda_peer::Policy::verified);
    if(route.direct(0,1,strata::mgpu::cuda_peer::Policy::staged)) return 1;
    std::printf("Verified P2P: %s; exercising pinned fallback both ways regardless\n",direct?"yes":"no");
    if(!exercise(0,1)||!exercise(1,0)) return 1;
    std::puts("CUDA staged tap DMA: byte exact in both directions"); return 0;
}
