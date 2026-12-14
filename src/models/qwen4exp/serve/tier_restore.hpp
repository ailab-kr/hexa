// Plan a return to the exact GPU slots and RAM membership at request admission.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::models::qwen4exp::serve {

struct TierRestore {
    struct Exchange {
        int save, release;   // expert ids to add to and remove from RAM
        int slot;
        int destination;   // no upload when negative
    };
    struct Move { int from, to; };   // a negative slot is the one temporary device buffer
    struct Fill { int id, slot; };
    std::vector<Exchange> exchanges;
    std::vector<Move> moves;
    std::vector<Fill> fills;
    std::vector<int> drops;   // additional RAM copies, released only after all reads complete

    // Equal-sized, fully populated slots. RAM can hold duplicates of GPU experts.
    // No device writes until both tables and the entire permutation check out.
    bool plan(int slots, std::span<const int32_t> before, std::span<const uint8_t> before_ram,
              std::span<const int32_t> after, std::span<const uint8_t> after_ram, size_t retained = 0) {
        exchanges.clear();
        moves.clear();
        fills.clear();
        drops.clear();
        const size_t n = before.size();
        if (slots < 0 || (size_t) slots > n || after.size() != n || after_ram.size() != n || before_ram.size() != n)
            return false;
        std::vector<int> goal(slots, -1), owner(slots, -1), pos(after.begin(), after.end());
        std::vector<int> save, release, index(n, -1);
        for (size_t i = 0; i < n; ++i) {
            const int a = before[i], b = after[i];
            if (a >= slots || b >= slots || (a < 0 && !before_ram[i]) || (b < 0 && !after_ram[i])) return false;
            if ((a >= 0 && goal[a] >= 0) || (b >= 0 && owner[b] >= 0)) return false;
            if (a >= 0) goal[a] = (int) i;
            if (b >= 0) owner[b] = (int) i;
            if (before_ram[i] && !after_ram[i]) save.push_back((int) i);
            if (!before_ram[i] && after_ram[i]) {
                index[i] = (int) release.size();
                release.push_back((int) i);
            }
        }
        if (save.size() > release.size() || release.size() - save.size() != retained ||
            std::find(goal.begin(), goal.end(), -1) != goal.end() ||
            std::find(owner.begin(), owner.end(), -1) != owner.end()) return false;

        // Pair each copy out with a RAM place we can release. Prefer uploading the
        // expert directly to its original slot, and skip uploads of resident experts.
        for (size_t k = 0; k < save.size(); ++k) {
            const int wanted = goal[pos[save[k]]];
            const int j = index[wanted];
            if (j < 0 || pos[wanted] >= 0) continue;
            std::swap(release[k], release[j]);
            index[wanted] = (int) k;
            index[release[j]] = j;
        }
        drops.assign(release.begin() + save.size(), release.end());
        // A departing expert with a RAM copy already has a reusable slot. Use it
        // instead of overwriting an expert that would have to be uploaded again.
        std::vector<int> free;
        for (int s = 0; s < slots; ++s)
            if (before[owner[s]] < 0 && after_ram[owner[s]]) free.push_back(s);
        for (size_t k = 0; k < save.size(); ++k) {
            const int a = save[k], b = release[k], slot = pos[a];
            int dst = pos[b] < 0 ? slot : -1;
            if (dst >= 0 && before[a] >= 0 && !free.empty()) {
                dst = free.back();
                free.pop_back();
            }
            exchanges.push_back({a, b, slot, dst});
            if (dst < 0) continue;
            pos[owner[dst]] = -1;
            pos[b] = dst;
            owner[dst] = b;
        }

        // Follow the hole left by each departing expert. Each move opens the
        // next destination. Only closed cycles need a temporary slot.
        auto drain = [&](int hole) {
            pos[owner[hole]] = -1;
            owner[hole] = -1;
            while (pos[goal[hole]] >= 0) {
                const int src = pos[goal[hole]];
                moves.push_back({src, hole});
                pos[goal[hole]] = hole;
                owner[hole] = goal[hole];
                owner[src] = -1;
                hole = src;
            }
            return hole;
        };
        for (int s = 0; s < slots; ++s)
            if (owner[s] >= 0 && before[owner[s]] < 0) drain(s);
        for (int s = 0; s < slots; ++s) {
            const int id = owner[s];
            if (id < 0 || id == goal[s]) continue;
            moves.push_back({s, -1});
            const int end = drain(s);
            if (goal[end] != id) return false;
            moves.push_back({-1, end});
            owner[end] = id;
            pos[id] = end;
        }
        for (int s = 0; s < slots; ++s) {
            if (owner[s] == goal[s]) continue;
            const int id = goal[s];
            const bool held = index[id] >= 0 && (size_t) index[id] >= save.size();
            if (owner[s] >= 0 || (!before_ram[id] && !held)) return false;
            fills.push_back({goal[s], s});
        }
        return true;
    }
};

}  // namespace basalt::models::qwen4exp::serve
