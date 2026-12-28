// Each phase records all the events the following phase can wait on.
#pragma once
namespace fnx {
enum class PfPeerPhase { pack, pull, sum, gather, output };
template<class Submit>
void pf_peer_pair_schedule(bool own_out, Submit&& submit) {
    for (int c = 0; c < 2; ++c) submit(c, PfPeerPhase::pack);
    for (int c = 0; c < 2; ++c) submit(c, PfPeerPhase::pull);
    for (int c = 0; c < 2; ++c) submit(c, PfPeerPhase::sum);
    if (!own_out)
        for (int c = 0; c < 2; ++c) submit(c, PfPeerPhase::gather);
    for (int c = 0; c < 2; ++c) submit(c, PfPeerPhase::output);
}
} // namespace fnx
