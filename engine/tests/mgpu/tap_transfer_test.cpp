#include "strata/mgpu/tap_transfer.hpp"
#include <array>
#include <cstdio>
#include <cstring>

using strata::mgpu::TapStageTransfer;
using strata::mgpu::TapPeerRoutes;
using strata::mgpu::cuda_peer::Policy;
#define CHECK(x) do { if(!(x)) { std::fprintf(stderr,"failed: %s line %d\n",#x,__LINE__); return 1; } } while(0)

int main() {
    // The true route is verified once; disabled policy can never take P2P.
    mock_cuda::reset();
    {
        TapPeerRoutes r;
        CHECK(!r.direct(0,1,Policy::staged));
        CHECK(mock_cuda::calls==0);
        CHECK(r.direct(0,1,Policy::verified));
        CHECK(r.direct(1,0,Policy::verified));
        CHECK(mock_cuda::calls==2);
        CHECK(!r.direct(0,1,Policy::staged));
    }
    mock_cuda::reset(); mock_cuda::corrupt_from=1;
    {
        TapPeerRoutes r;
        CHECK(!r.direct(0,1,Policy::verified));
        mock_cuda::corrupt_from=-1;
        CHECK(!r.direct(1,0,Policy::verified));
        CHECK(mock_cuda::calls==2); // a failed probe is not repeated
    }

    // Deferred-queue model: check actual data, not merely that the APIs were
    // called. The producer's next write and the next D2H must not race the
    // source consumer or previous H2D. No host synchronization before return.
    mock_cuda::reset(); mock_cuda::deferred=true;
    constexpr size_t width=8, rows=3, pitch=16;
    std::array<uint8_t,width*rows> a{}, b{};
    for(size_t i=0;i<a.size();++i) { a[i]=uint8_t(i+1); b[i]=uint8_t(i+33); }
    std::array<uint8_t,pitch*rows*2> zero{}, actual{};
    void* src=nullptr; void* dst=nullptr;
    cudaStream_t prod{},down{},up{};
    CHECK(cudaMalloc(&src,a.size())==cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&prod,0)==cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&down,0)==cudaSuccess);
    CHECK(cudaSetDevice(1)==cudaSuccess && cudaMalloc(&dst,actual.size())==cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&up,0)==cudaSuccess);
    CHECK(cudaMemcpy(dst,zero.data(),zero.size(),cudaMemcpyHostToDevice)==cudaSuccess);
    CHECK(cudaSetDevice(0)==cudaSuccess);
    {
        TapStageTransfer t;
        cudaError_t error{};
        CHECK(cudaMemcpyAsync(src,a.data(),a.size(),cudaMemcpyHostToDevice,prod)==cudaSuccess);
        CHECK(t.copy(0,1,src,dst,width,rows,pitch,prod,down,up,error)==TapStageTransfer::Result::queued);
        CHECK(mock_cuda::current==0 && mock_cuda::stream_syncs==0);
        CHECK(cudaMemcpyAsync(src,b.data(),b.size(),cudaMemcpyHostToDevice,prod)==cudaSuccess);
        auto* second=static_cast<uint8_t*>(dst)+pitch*rows+4;
        CHECK(t.copy(0,1,src,second,width,rows,pitch,prod,down,up,error)==TapStageTransfer::Result::queued);
        CHECK(mock_cuda::current==0 && mock_cuda::stream_syncs==0);
        CHECK(mock_cuda::alloc_host_count==1 && mock_cuda::two_d_calls==2);
        // Draining compute and receiver independently provokes cross-stream
        // ordering. The old landing remains byte exact despite buffer reuse.
        CHECK(cudaStreamSynchronize(prod)==cudaSuccess);
        CHECK(cudaSetDevice(1)==cudaSuccess);
        CHECK(cudaStreamSynchronize(up)==cudaSuccess);
        CHECK(cudaMemcpy(actual.data(),dst,actual.size(),cudaMemcpyDeviceToHost)==cudaSuccess);
        for(size_t r=0;r<rows;++r) {
            CHECK(std::memcmp(actual.data()+r*pitch,a.data()+r*width,width)==0);
            CHECK(std::memcmp(actual.data()+pitch*rows+4+r*pitch,b.data()+r*width,width)==0);
            for(size_t j=width;j<pitch;++j) CHECK(actual[r*pitch+j]==0);
        }
        // Destruction while a transfer is outstanding waits for the recorded
        // receiver completion; no pinned buffer or event may leak.
        CHECK(cudaSetDevice(0)==cudaSuccess);
        CHECK(cudaMemcpyAsync(src,a.data(),a.size(),cudaMemcpyHostToDevice,prod)==cudaSuccess);
        CHECK(t.copy(0,1,src,dst,width,rows,pitch,prod,down,up,error)==TapStageTransfer::Result::queued);
        CHECK(t.reset()==cudaSuccess);
        CHECK(mock_cuda::current==0 && mock_cuda::host_allocations.empty() && mock_cuda::events==0);
    }
    CHECK(cudaStreamDestroy(prod)==cudaSuccess && cudaStreamDestroy(down)==cudaSuccess);
    CHECK(cudaFree(src)==cudaSuccess);
    CHECK(cudaSetDevice(1)==cudaSuccess && cudaStreamDestroy(up)==cudaSuccess && cudaFree(dst)==cudaSuccess);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams==0);

    // Refusal to pin or above-budget input: no DMA submitted, caller can run
    // its original synchronous fallback. Do not retry a half-submitted DMA.
    mock_cuda::reset(); mock_cuda::fail_host_alloc=true;
    CHECK(cudaMalloc(&src,a.size())==cudaSuccess && cudaStreamCreateWithFlags(&prod,0)==cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&down,0)==cudaSuccess);
    CHECK(cudaSetDevice(1)==cudaSuccess && cudaMalloc(&dst,actual.size())==cudaSuccess && cudaStreamCreateWithFlags(&up,0)==cudaSuccess);
    CHECK(cudaSetDevice(0)==cudaSuccess);
    {
        TapStageTransfer t; cudaError_t e{};
        CHECK(t.copy(0,1,src,dst,width,rows,pitch,prod,down,up,e)==TapStageTransfer::Result::unavailable);
        CHECK(t.copy(0,1,src,dst,width,TapStageTransfer::kMaxPinnedBytes/width+1,pitch,prod,down,up,e)==TapStageTransfer::Result::unavailable);
        CHECK(mock_cuda::two_d_calls==0 && mock_cuda::alloc_host_count==0 && mock_cuda::events==0);
        mock_cuda::fail_host_alloc=false; mock_cuda::fail_2d=true;
        CHECK(t.copy(0,1,src,dst,width,rows,pitch,prod,down,up,e)==TapStageTransfer::Result::error);
        CHECK(e!=cudaSuccess && mock_cuda::stream_syncs==2 && mock_cuda::current==0);
    }
    CHECK(mock_cuda::host_allocations.empty() && mock_cuda::events==0);
    CHECK(cudaStreamDestroy(prod)==cudaSuccess && cudaStreamDestroy(down)==cudaSuccess && cudaFree(src)==cudaSuccess);
    CHECK(cudaSetDevice(1)==cudaSuccess && cudaStreamDestroy(up)==cudaSuccess && cudaFree(dst)==cudaSuccess);
    std::puts("tap_transfer: OK");
}
