// Test-only CUDA API mock. Never included by an engine target.
#pragma once
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <unordered_map>
enum cudaError_t { cudaSuccess, cudaErrorPeerAccessAlreadyEnabled, cudaErrorUnknown };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaDeviceP2PAttr { cudaDevP2PAttrNativeAtomicSupported };
struct MockStream { int dev; };
using cudaStream_t = MockStream*;
inline constexpr unsigned cudaStreamNonBlocking = 1;
namespace mock_cuda {
inline int current = 0, calls = 0, fail_enable = -1, corrupt_from = -1, fail_stream = -1;
inline bool capable[2][2] = {{false, true}, {true, false}};
inline bool on[2][2] = {};
inline std::unordered_map<void*, int> allocations;
inline int streams = 0;
inline void reset() {
    current=0; calls=0; fail_enable=corrupt_from=fail_stream=-1;
    capable[0][1]=capable[1][0]=true;
    on[0][1]=on[1][0]=false;
}
}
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
    mock_cuda::allocations[*p]=mock_cuda::current; return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    if(mock_cuda::allocations.at(p)!=mock_cuda::current) return cudaErrorUnknown;
    mock_cuda::allocations.erase(p); std::free(p); return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s,unsigned) {
    if(mock_cuda::current==mock_cuda::fail_stream) return cudaErrorUnknown;
    *s=new MockStream{mock_cuda::current}; ++mock_cuda::streams; return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return s->dev==mock_cuda::current?cudaSuccess:cudaErrorUnknown; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if(s->dev!=mock_cuda::current) return cudaErrorUnknown;
    delete s; --mock_cuda::streams; return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d,const void* s,size_t n,cudaMemcpyKind k) {
    if(k==cudaMemcpyHostToDevice && mock_cuda::allocations.at(d)!=mock_cuda::current) return cudaErrorUnknown;
    if(k==cudaMemcpyDeviceToHost && mock_cuda::allocations.at(const_cast<void*>(s))!=mock_cuda::current) return cudaErrorUnknown;
    std::memcpy(d,s,n); return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* d,int v,size_t n,cudaStream_t s) {
    if(s->dev!=mock_cuda::current||mock_cuda::allocations.at(d)!=mock_cuda::current) return cudaErrorUnknown;
    std::memset(d,v,n); return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeerAsync(void* d,int to,const void* s,int from,size_t n,cudaStream_t st) {
    if(mock_cuda::current!=to || st->dev!=to || mock_cuda::allocations.at(d)!=to ||
       mock_cuda::allocations.at(const_cast<void*>(s))!=from || !mock_cuda::on[to][from] || !mock_cuda::on[from][to])
        return cudaErrorUnknown;
    ++mock_cuda::calls;
    if(from==mock_cuda::corrupt_from) std::memset(d,0,n); else std::memcpy(d,s,n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyPeer(void* d,int to,const void* s,int from,size_t n) {
    MockStream st{to}; return cudaMemcpyPeerAsync(d,to,s,from,n,&st);
}
