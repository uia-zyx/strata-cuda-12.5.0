// Exercise the exact submission ordering used by the CUDA collective.
#include "pf_peer_pair.hpp"
#include <array>
#include <cstdlib>
#include <iostream>

using fnx::PfPeerPhase;
static void check(bool ok) {
    if (!ok) { std::cerr << "invalid peer pair schedule\n"; std::abort(); }
}
static void run(bool own) {
    std::array<int, 2> packed{}, pulled{}, summed{}, gathered{}, output{};
    int steps = 0;
    fnx::pf_peer_pair_schedule(own, [&](int g, PfPeerPhase phase) {
        const int q = 1-g;
        ++steps;
        switch (phase) {
        case PfPeerPhase::pack: check(!packed[g]++); break;
        case PfPeerPhase::pull:
            check(packed[g] == 1 && packed[q] == 1 && !pulled[g]++); break;
        case PfPeerPhase::sum:
            check(pulled[g] == 1 && !summed[g]++); break;
        case PfPeerPhase::gather:
            check(!own && summed[g] == 1 && summed[q] == 1 && !gathered[g]++); break;
        case PfPeerPhase::output:
            check(pulled[q] == 1 && summed[g] == 1 && !output[g]++);
            check(own ? gathered[g] == 0 && gathered[q] == 0 : gathered[g] == 1 && gathered[q] == 1);
            break;
        }
    });
    check(steps == (own ? 8 : 10) && output[0] == 1 && output[1] == 1);
}
int main() {
    for (int i = 0; i < 2048; ++i) { run(false); run(true); }
    std::cout << "pf_peer_pair: OK\n";
}
