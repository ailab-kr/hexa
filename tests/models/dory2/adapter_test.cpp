// tests/models/dory2/adapter_test.cpp - what the Dory 2 adapter answers, its flag checks and the geometry's (CPU only).
#include "models/dory2/model.hpp"

#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;
namespace d2 = basalt::models::dory2;

namespace basalt::models::dory2 { std::unique_ptr<model::ModelAdapter> make_adapter(); }

namespace {
int g_failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}
std::vector<std::string> pieces(const model::ModelAdapter& a, const std::string& s) {
    std::vector<size_t> ends;
    a.pretokenizer().split(s.data(), s.size(), ends);
    std::vector<std::string> v;
    size_t at = 0;
    for (const size_t e : ends) v.push_back(s.substr(at, e - at)), at = e;
    return v;
}
}  // namespace

int main() {
    const auto a = d2::make_adapter();
    check(a && std::strcmp(a->arch(), "dory2") == 0, "the adapter answers for dory2");
    check(a->pretokenizer().ignore_merges, "ignore_merges as the release's tokenizer.json sets it");
    check(pieces(*a, "It's 2026, OK") == std::vector<std::string>{"It", "'s", " ", "2", "0", "2", "6", ",", " OK"}, "a digit a piece, no contractions");
    check(a->kv_formats().size() == 2 && std::strcmp(a->kv_formats()[0].name, "int8") == 0, "an int8 cache by default");
    check(a->token_names().eos[0] == "<|im_end|>", "a reply ends on <|im_end|>");
    check(a->token_names().reply_role == "ass" && a->token_names().turn_note.size() == 7, "the reply header's first token and the short thinking's note");
    check(a->tool_form().calls_end == std::string(1, 10), "a newline may end the last call");
    for (const auto& [loops, spec] : std::vector<std::pair<int, int>>{{1, 0}, {2, 3}, {3, 4}, {4, 4}}) {
        program::CommonOptions o;
        o.loops = loops;
        check(!a->finish_flags(o) && o.spec == spec, "the window follows the loops");
    }
    check(d2::default_spec(1, true) == d2::kBlockSpec && d2::default_spec(2, true) == d2::kBlockSpec, "a pack's drafter fills the window at any loops");
    for (const int bad : {0, 5}) {
        program::CommonOptions o;
        o.loops = bad;
        check(a->finish_flags(o).has_value(), "a loop count the model was not trained for is refused");
    }
    program::CommonOptions wide;
    wide.spec = d2::kRows + 1, wide.spec_given = true;
    check(a->finish_flags(wide).has_value(), "a window past the kept states is refused");

    d2::Geometry g;
    g.n_in = 2, g.n_loop = 2, g.n_out = 1, g.pattern = "M-*-M", g.context_length = 4096;
    check(d2::check_geometry(g).empty(), "a geometry that adds up");
    const uint64_t one = d2::session_bytes(g, 1, 4096, true), two = d2::session_bytes(g, 2, 4096, true);
    check(two - one == 2ull * 4096 * d2::kKvHeads * d2::kHeadDim * 33 / 32, "a loop more adds its attention layer's cells");
    g.pattern = "M-*M";
    check(!d2::check_geometry(g).empty(), "a pattern shorter than the blocks is refused");
    if (g_failures == 0) std::printf("dory2_adapter_test: ok\n");
    return g_failures ? 1 : 0;
}
