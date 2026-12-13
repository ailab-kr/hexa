// tests/models/qwen4exp/load/peer_deal_test.cpp - what a Qwen4-Exp peer is dealt from and each card's pick of the shared
// deal (src/models/qwen4exp/load/peer_deal.hpp with model::deal_experts): the experts the main card lacks lead, the copies
// of its experts follow coldest first and take only the room left, a card's copies are counted apart from the experts it
// adds, and a main card that holds every expert still gets copies dealt (the peer holds copies only).
#include "basalt/model/multi_gpu.hpp"
#include "models/qwen4exp/load/peer_deal.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {
using basalt::models::qwen4exp::engine_local::LayerExpert;
using basalt::models::qwen4exp::engine_local::PeerDealList;
using basalt::models::qwen4exp::engine_local::peer_deal_list;
using basalt::models::qwen4exp::engine_local::peer_pick;

int failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// two layers of four experts, hottest first: (0,0) (1,0) (0,1) (1,1) (0,2) (1,2) (0,3) (1,3)
std::vector<LayerExpert> profile() {
    std::vector<LayerExpert> p;
    for (int32_t e = 0; e < 4; ++e)
        for (int32_t l = 0; l < 2; ++l) p.push_back({l, e});
    return p;
}

// the main card holds the three hottest
bool main_holds(int32_t l, int32_t e) { return (l == 0 && e == 0) || (l == 1 && e == 0) || (l == 0 && e == 1); }

std::vector<uint64_t> unit_bytes(const PeerDealList& d, uint64_t each) { return std::vector<uint64_t>(d.experts.size(), each); }

void own_lead_and_copies_follow_coldest_first() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    CHECK(d.own == 5);
    const std::vector<LayerExpert> want = {{1, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3},   // lacks, hottest first
                                           {0, 1}, {1, 0}, {0, 0}};                   // copies, coldest first
    CHECK(d.experts == want);
}

void no_copies_when_exclusive() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, false);
    CHECK(d.own == 5);
    CHECK(d.experts.size() == 5);
}

void copies_alone_when_the_main_card_holds_every_expert() {
    const PeerDealList d = peer_deal_list(profile(), [](int32_t, int32_t) { return true; }, true);
    CHECK(d.own == 0);
    const std::vector<LayerExpert> want = {{1, 3}, {0, 3}, {1, 2}, {0, 2}, {1, 1}, {0, 1}, {1, 0}, {0, 0}};   // coldest first
    CHECK(d.experts == want);
    CHECK(peer_deal_list(profile(), [](int32_t, int32_t) { return true; }, false).experts.empty());   // exclusive: none

    // room for three: the three coldest copies, all of them copies; a card with no room holds nothing
    std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {30}, {1.0});
    auto pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 3 && pick.copies == 3);
    owner = basalt::model::deal_experts(unit_bytes(d, 10), {5}, {1.0});
    CHECK(peer_pick(d, owner, 0).experts.empty());
}

void copies_take_only_the_room_left() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    // room for seven experts: the five the main card lacks, then the two coldest copies
    std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {70}, {1.0});
    CHECK(owner.size() == d.experts.size());
    for (size_t j = 0; j < d.own; ++j) CHECK(owner[j] == 0);
    CHECK(owner[5] == 0 && owner[6] == 0 && owner[7] == -1);
    auto pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 7);
    CHECK(pick.copies == 2);
    CHECK((int64_t) pick.experts.size() - pick.copies == (int64_t) d.own);   // what the card adds to the GPUs' experts

    // room for three: the hottest the main card lacks, no copy before every one of those is dealt
    owner = basalt::model::deal_experts(unit_bytes(d, 10), {30}, {1.0});
    pick = peer_pick(d, owner, 0);
    CHECK(pick.experts.size() == 3);
    CHECK(pick.copies == 0);
    const std::vector<LayerExpert> hottest = {{1, 1}, {0, 2}, {1, 2}};
    CHECK(pick.experts == hottest);
}

// Full Qwen4-35B NVFP4 geometry. Model the two observed 16 GiB primary placements
// and a second card with room just below, exactly at and above full unique coverage.
void qwen4_35b_peer_boundary() {
    constexpr int layers = 40, experts = 256;
    constexpr uint64_t slot = (1769488ull + 255) / 256 * 256;
    std::vector<LayerExpert> all;
    for (int e = 0; e < experts; ++e)
        for (int l = 0; l < layers; ++l) all.emplace_back(l, e);
    for (int primary : {4992, 5952}) {
        const auto holds = [primary](int l, int e) { return e * layers + l < primary; };
        const auto d = peer_deal_list(all, holds, true);
        const size_t missing = all.size() - primary;
        CHECK(d.own == missing);
        const auto bytes = unit_bytes(d, slot);
        for (uint64_t room : {missing * slot - 1, missing * slot, (missing + 1) * slot}) {
            const auto owner = basalt::model::deal_experts(bytes, {room}, {1.0});
            const auto peer = peer_pick(d, owner, 0);
            CHECK(peer.experts.size() == room / slot);
            CHECK(peer.copies == (room / slot > missing ? 1 : 0));
            std::set<LayerExpert> covered(all.begin(), all.begin() + primary);
            covered.insert(peer.experts.begin(), peer.experts.end());
            CHECK(covered.size() == all.size() - (room < missing * slot ? 1 : 0));
            if (peer.copies == 1 && !peer.experts.empty()) CHECK(peer.experts.back() == all[primary - 1]);
        }
    }
}

void each_card_counts_its_own_copies() {
    const PeerDealList d = peer_deal_list(profile(), main_holds, true);
    const std::vector<int> owner = basalt::model::deal_experts(unit_bytes(d, 10), {40, 40}, {0.5, 0.5});
    auto a = peer_pick(d, owner, 0), b = peer_pick(d, owner, 1);
    CHECK(a.experts.size() + b.experts.size() == d.experts.size());   // every expert dealt once
    CHECK(a.copies + b.copies == (int64_t) (d.experts.size() - d.own));
    CHECK((int64_t) (a.experts.size() + b.experts.size()) - a.copies - b.copies == (int64_t) d.own);
    std::set<LayerExpert> seen(a.experts.begin(), a.experts.end());
    for (const auto& x : b.experts) CHECK(seen.insert(x).second);   // no expert on both peers
    CHECK(peer_pick(d, owner, 2).experts.empty());
}

}  // namespace

int main() {
    own_lead_and_copies_follow_coldest_first();
    no_copies_when_exclusive();
    copies_alone_when_the_main_card_holds_every_expert();
    copies_take_only_the_room_left();
    each_card_counts_its_own_copies();
    qwen4_35b_peer_boundary();
    if (failures) {
        std::fprintf(stderr, "peer_deal_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("peer_deal_test: ok\n");
    return 0;
}
