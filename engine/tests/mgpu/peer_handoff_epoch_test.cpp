#include "strata/mgpu/peer_handoff_epoch.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <thread>

using strata::mgpu::PeerHandoffEpoch;
using namespace std::chrono_literals;
static void check(bool ok) {
    if (!ok) { std::cerr << "peer hand-off assertion failed\n"; std::abort(); }
}

int main() {
    PeerHandoffEpoch epoch;
    // Force wraparound and many event-generation changes. Test in Release too:
    // no assert() side effects. The producer's buffer is never reused until ack.
    unsigned payload = 0;
    std::thread consumer([&] {
        for (unsigned i = 0; i < 2048; ++i) {
            unsigned seq = std::numeric_limits<unsigned>::max() - 3 + i;
            check(epoch.wait_ready(seq, 5s));
            check(payload == i);
            check(epoch.consumed(seq));
        }
    });
    for (unsigned i = 0; i < 2048; ++i) {
        unsigned seq = std::numeric_limits<unsigned>::max() - 3 + i;
        payload = i;
        check(epoch.ready(seq));
        check(epoch.wait_consumed(seq, 5s));
    }
    consumer.join();

    epoch.reset();
    check(!epoch.wait_ready(0, 1ms));
    check(!epoch.wait_consumed(0, 1ms));

    // Wake either side on submission failure, regardless of which thread
    // starts waiting first. Future publications must fail until reset.
    std::atomic<int> woke{0};
    std::thread r([&] { check(!epoch.wait_ready(7, 5s)); ++woke; });
    std::thread c([&] { check(!epoch.wait_consumed(7, 5s)); ++woke; });
    epoch.fail();
    r.join(); c.join();
    check(woke == 2 && !epoch.ready(7) && !epoch.consumed(7));
    epoch.reset();
    check(!epoch.wait_ready(7, 1ms) && !epoch.wait_consumed(7, 1ms));
    check(epoch.ready(7) && epoch.wait_ready(7, 1ms));
    check(epoch.consumed(7) && epoch.wait_consumed(7, 1ms));
    std::cout << "peer_handoff_epoch: OK\n";
}
