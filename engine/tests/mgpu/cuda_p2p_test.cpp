// CPU-only tests for the actual shared CUDA routing/probe code using a
// deliberately separate mock runtime; no physical GPUs required.
#include "strata/mgpu/cuda_p2p.hpp"
#include <cstdio>
#include <cstdlib>

using namespace strata::mgpu::cuda_peer;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s at %d\n", #x, __LINE__); return 1; } } while (0)
static void env(const char* key,const char* value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    if (*value) setenv(key,value,1); else unsetenv(key);
#endif
}
int main() {
    CHECK(parse_policy(nullptr)==Policy::legacy);
    CHECK(parse_policy("auto")==Policy::legacy);
    CHECK(parse_policy("garbage")==Policy::legacy);
    CHECK(parse_policy("0")==Policy::staged);
    CHECK(parse_policy("1")==Policy::verified);
    CHECK(wants(Policy::verified,false) && !wants(Policy::staged,true));
    CHECK(wants(Policy::legacy,true) && !wants(Policy::legacy,false));
    env("STRATA_PEER_NO_P2P","");
    // Byte-exact in both directions, device restored and temporary resources freed.
    mock_cuda::reset();
    CHECK(cudaSetDevice(1)==cudaSuccess);
    CHECK(enable_verified_pair(0,1,"mock good"));
    CHECK(mock_cuda::calls==2 && mock_cuda::current==1);
    CHECK(mock_cuda::on[0][1] && mock_cuda::on[1][0]);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams==0);
    // Capability in one direction only: no DMA or enabling.
    mock_cuda::reset(); mock_cuda::capable[1][0]=false;
    CHECK(!enable_verified_pair(0,1,"mock asymmetric"));
    CHECK(mock_cuda::calls==0 && !mock_cuda::on[0][1] && !mock_cuda::on[1][0]);
    // The second enable fails. Roll back the first; don't leak memory or streams.
    mock_cuda::reset(); mock_cuda::fail_enable=1;
    CHECK(!enable_verified_pair(0,1,"mock enable failure"));
    CHECK(!mock_cuda::on[0][1] && !mock_cuda::on[1][0] && mock_cuda::current==0);
    // Successful API return but incorrect bytes on reverse direction.
    mock_cuda::reset(); mock_cuda::corrupt_from=1;
    CHECK(!enable_verified_pair(0,1,"mock damaged reverse"));
    CHECK(mock_cuda::calls==2 && !mock_cuda::on[0][1] && !mock_cuda::on[1][0]);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams==0);
    // Preserve an access enabled by a different component even on failure.
    mock_cuda::reset(); mock_cuda::on[0][1]=true; mock_cuda::corrupt_from=0;
    CHECK(!enable_verified_pair(0,1,"mock existing access"));
    CHECK(mock_cuda::on[0][1] && !mock_cuda::on[1][0]);
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams==0);
    // Failure halfway through resource allocation releases both devices' buffers.
    mock_cuda::reset(); mock_cuda::fail_stream=1;
    CHECK(!enable_verified_pair(0,1,"mock allocation failure"));
    CHECK(mock_cuda::allocations.empty() && mock_cuda::streams==0);
    CHECK(!mock_cuda::on[0][1] && !mock_cuda::on[1][0]);
    // Topology gate explicit refusal must be honored before any peer DMA.
    mock_cuda::reset(); env("STRATA_PEER_NO_P2P","1");
    CHECK(!enable_verified_pair(0,1,"mock topology refusal"));
    CHECK(mock_cuda::calls==0 && !mock_cuda::on[0][1] && !mock_cuda::on[1][0]);
    env("STRATA_PEER_NO_P2P","");
    CHECK(!enable_verified_pair(0,0,"mock same device"));
    return 0;
}
