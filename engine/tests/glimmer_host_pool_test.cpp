#undef NDEBUG
#include "glimmer_host_pool.hpp"

#include <cassert>
#include <atomic>
#include <vector>

using namespace strata::glimmer;

int main() {
    using host_pool_detail::physical_cpu_representatives;
    // Sparse cpuset: first two logical ids are siblings, the next is a
    // different core, and identical core ids on another socket are distinct.
    assert((physical_cpu_representatives({{4, 0, 0}, {12, 0, 0}, {21, 0, 2}, {40, 1, 0}})
            == std::vector<int>{4, 21, 40}));
    assert((physical_cpu_representatives({{3, -1, -1}, {9, -1, -1}})
            == std::vector<int>{3, 9}));
    assert(physical_cpu_representatives({}).empty());
    const int workers = recommended_host_worker_count();
    assert(workers >= 1);
    assert(recommended_host_worker_count(1) == 1);
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        const auto ids = host_pool_detail::linux_physical_cpu_ids();
        assert(!ids.empty());
        for (int cpu : ids) assert(CPU_ISSET(cpu, &allowed));
        assert(workers <= static_cast<int>(ids.size()));
    }
#endif
    // Every worker participates; the dispatch barrier must work even when
    // the container permits only one physical core.
    HostFfnPool pool(std::min(workers, 4), true);
    std::atomic<int> calls{0};
    for (int i = 0; i < 10; ++i) {
        HostJobTag tag{};
        tag.epoch = pool.current_epoch();
        pool.dispatch(tag, [&](int, int) {
            calls.fetch_add(1, std::memory_order_relaxed);
            pool.barrier();
        });
    }
    assert(calls.load() == 10 * pool.num_workers());
    return 0;
}
