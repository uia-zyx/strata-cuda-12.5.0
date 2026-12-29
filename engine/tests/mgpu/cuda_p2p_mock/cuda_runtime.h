// Test-only CUDA API mock. Never included by an engine target.
#pragma once
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <functional>
#include <vector>
enum cudaError_t { cudaSuccess, cudaErrorPeerAccessAlreadyEnabled, cudaErrorUnknown, cudaErrorInvalidValue };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaDeviceP2PAttr { cudaDevP2PAttrNativeAtomicSupported };
struct MockStream {
    int dev;
    std::vector<std::function<cudaError_t()>> queue;
    size_t cursor = 0;
    bool running = false;
};
using cudaStream_t = MockStream*;
struct MockEvent { int dev; bool recorded = false; MockStream* stream = nullptr; size_t sequence = 0; };
using cudaEvent_t = MockEvent*;
inline constexpr unsigned cudaEventDisableTiming = 2, cudaHostAllocPortable = 1;
inline constexpr unsigned cudaStreamNonBlocking = 1;
namespace mock_cuda {
inline int current = 0, calls = 0, fail_enable = -1, corrupt_from = -1, fail_stream = -1;
inline bool capable[2][2] = {{false, true}, {true, false}};
inline bool on[2][2] = {};
inline std::unordered_map<void*, int> allocations;
inline int streams = 0, events = 0;
inline bool deferred = false, fail_host_alloc = false, fail_2d = false;
inline size_t alloc_host_count = 0, two_d_calls = 0, stream_syncs = 0;
inline std::unordered_map<void*,size_t> host_allocations;
inline cudaError_t drain(MockStream* s,size_t sequence) {
    if (!s || sequence > s->queue.size()) return cudaErrorUnknown;
    if (s->cursor >= sequence) return cudaSuccess;
    if (s->running) return cudaErrorUnknown;
    const int previous=current;
    current=s->dev; s->running=true;
    cudaError_t result=cudaSuccess;
    while (s->cursor<sequence) {
        result=s->queue[s->cursor]();
        if (result != cudaSuccess) break;
        ++s->cursor;
    }
    s->running=false; current=previous; return result;
}
inline size_t free_bytes = 1 << 20;
inline std::unordered_map<void*, size_t> sizes;
inline int fail_copy_at = -1;
inline int owner(const void* ptr, size_t n) {
    const auto at = reinterpret_cast<uintptr_t>(ptr);
    for (const auto& entry : allocations) {
        const auto base = reinterpret_cast<uintptr_t>(entry.first);
        if (at >= base && at - base <= sizes.at(entry.first) && n <= sizes.at(entry.first) - (at - base))
            return entry.second;
    }
    return -1;
}
inline void reset() {
    current=0; calls=0; fail_enable=corrupt_from=fail_stream=fail_copy_at=-1;
    free_bytes=1<<20; deferred=fail_host_alloc=fail_2d=false; alloc_host_count=two_d_calls=stream_syncs=0;
    capable[0][1]=capable[1][0]=true;
    on[0][1]=on[1][0]=false;
}
}
inline cudaError_t cudaGetDeviceCount(int* n) { *n=2; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* f,size_t* t) { *f=mock_cuda::free_bytes; *t=*f; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d=mock_cuda::current; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) { if(d<0||d>1) return cudaErrorUnknown; mock_cuda::current=d; return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetP2PAttribute(int* v,cudaDeviceP2PAttr,int,int) { *v=1; return cudaSuccess; }
inline cudaError_t cudaDeviceGetPCIBusId(char*,int,int) { return cudaErrorUnknown; }
inline cudaError_t cudaDeviceCanAccessPeer(int* v,int a,int b) { *v=mock_cuda::capable[a][b]; return cudaSuccess; }
inline cudaError_t cudaDeviceEnablePeerAccess(int b,unsigned) {
    auto a=mock_cuda::current;
    if (a==mock_cuda::fail_enable) return cudaErrorUnknown;
    if(mock_cuda::on[a][b]) return cudaErrorPeerAccessAlreadyEnabled;
    mock_cuda::on[a][b]=true; return cudaSuccess;
}
inline cudaError_t cudaDeviceDisablePeerAccess(int b) { mock_cuda::on[mock_cuda::current][b]=false; return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p,size_t n) {
    *p=std::malloc(n); if(!*p) return cudaErrorUnknown;
    mock_cuda::allocations[*p]=mock_cuda::current; mock_cuda::sizes[*p]=n; return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    if(mock_cuda::allocations.at(p)!=mock_cuda::current) return cudaErrorUnknown;
    mock_cuda::allocations.erase(p); mock_cuda::sizes.erase(p); std::free(p); return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s,unsigned) {
    if(mock_cuda::current==mock_cuda::fail_stream) return cudaErrorUnknown;
    *s=new MockStream{mock_cuda::current}; ++mock_cuda::streams; return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    if (s->dev != mock_cuda::current) return cudaErrorUnknown;
    ++mock_cuda::stream_syncs;
    return mock_cuda::deferred ? mock_cuda::drain(s,s->queue.size()) : cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if(s->dev!=mock_cuda::current) return cudaErrorUnknown;
    if (mock_cuda::deferred && mock_cuda::drain(s,s->queue.size()) != cudaSuccess) return cudaErrorUnknown;
    delete s; --mock_cuda::streams; return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e,unsigned) {
    *e=new MockEvent{mock_cuda::current}; ++mock_cuda::events; return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e,cudaStream_t s) {
    if(e->dev!=mock_cuda::current || s->dev!=mock_cuda::current) return cudaErrorUnknown;
    e->recorded=true; e->stream=s; e->sequence=s->queue.size(); return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s,cudaEvent_t e,unsigned) {
    if (s->dev!=mock_cuda::current || !e->recorded) return cudaErrorUnknown;
    if (mock_cuda::deferred) {
        auto* source=e->stream; const auto sequence=e->sequence;
        s->queue.emplace_back([=]{ return mock_cuda::drain(source,sequence); });
    }
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (e->dev!=mock_cuda::current || !e->recorded) return cudaErrorUnknown;
    return mock_cuda::deferred ? mock_cuda::drain(e->stream,e->sequence) : cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    if(e->dev!=mock_cuda::current) return cudaErrorUnknown;
    delete e; --mock_cuda::events; return cudaSuccess;
}
inline cudaError_t cudaHostAlloc(void** p,size_t n,unsigned) {
    if (mock_cuda::fail_host_alloc) return cudaErrorUnknown;
    *p=std::malloc(n); if(!*p) return cudaErrorUnknown;
    ++mock_cuda::alloc_host_count; mock_cuda::host_allocations[*p]=n; return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) { mock_cuda::host_allocations.erase(p); std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d,const void* s,size_t n,cudaMemcpyKind k) {
    if(k==cudaMemcpyHostToDevice && mock_cuda::owner(d,n)!=mock_cuda::current) return cudaErrorUnknown;
    if(k==cudaMemcpyDeviceToHost && mock_cuda::owner(s,n)!=mock_cuda::current) return cudaErrorUnknown;
    std::memcpy(d,s,n); return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* d,int v,size_t n,cudaStream_t s) {
    if(s->dev!=mock_cuda::current||mock_cuda::owner(d,n)!=mock_cuda::current) return cudaErrorUnknown;
    std::memset(d,v,n); return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* d,const void* s,size_t n,cudaMemcpyKind k,cudaStream_t st) {
    if(st->dev!=mock_cuda::current) return cudaErrorUnknown;
    if (mock_cuda::deferred) {
        st->queue.emplace_back([=]{ return cudaMemcpy(d,s,n,k); });
        return cudaSuccess;
    }
    return cudaMemcpy(d,s,n,k);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst,size_t dp,const void* src,size_t sp,size_t width,size_t rows,cudaMemcpyKind k,cudaStream_t st) {
    if (st->dev!=mock_cuda::current || width>dp || width>sp) return cudaErrorUnknown;
    ++mock_cuda::two_d_calls;
    if (mock_cuda::fail_2d) return cudaErrorUnknown;
    auto op=[=] {
        for(size_t r=0;r<rows;++r) {
            auto e=cudaMemcpy(static_cast<uint8_t*>(dst)+r*dp,static_cast<const uint8_t*>(src)+r*sp,width,k);
            if(e!=cudaSuccess) return e;
        }
        return cudaSuccess;
    };
    if(mock_cuda::deferred) { st->queue.emplace_back(op); return cudaSuccess; }
    return op();
}
inline cudaError_t cudaMemcpyPeerAsync(void* d,int to,const void* s,int from,size_t n,cudaStream_t st) {
    if(mock_cuda::current!=to || st->dev!=to || mock_cuda::owner(d,n)!=to ||
       mock_cuda::owner(s,n)!=from || !mock_cuda::on[to][from] || !mock_cuda::on[from][to])
        return cudaErrorUnknown;
    if(mock_cuda::calls++==mock_cuda::fail_copy_at) return cudaErrorUnknown;
    if(from==mock_cuda::corrupt_from) std::memset(d,0,n); else std::memcpy(d,s,n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeer(void* d,int to,const void* s,int from,size_t n) {
    MockStream st{to}; return cudaMemcpyPeerAsync(d,to,s,from,n,&st);
}

