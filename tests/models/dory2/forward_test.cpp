// tests/models/dory2/forward_test.cpp - a Dory 2 pack end to end: plain greedy decoding's tokens again with drafts, after a
// checkpoint and from a prompt read in two parts. Needs a pack (argument or BASALT_DORY2_PACK) and a GPU; 77 without either.
#include "models/dory2/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace d2 = basalt::models::dory2;
namespace basalt::models::dory2 { std::unique_ptr<model::ModelAdapter> make_adapter(); }

namespace {
int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
void need(const model::Result& r, const char* what) {
    if (r.ok()) return;
    std::printf("FAIL %s: %s\n", what, r.message.c_str());
    std::exit(1);
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_DORY2_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const auto adapter = d2::make_adapter();
    for (const int loops : {1, 2, 4}) {
        program::CommonOptions flags;
        flags.model = pack, flags.loops = loops;
        model::LoadRequest req;
        req.paths = {pack}, req.loops = loops, req.spec = std::max(2, adapter->planned_spec(flags)), req.max_context = 4096;
        model::Started started;
        need(adapter->start(req, started), "the start");
        model::ModelSession& s = *started.sessions.at(0);
        std::vector<int32_t> prompt;
        for (int i = 0; i < 700; ++i) prompt.push_back(1000 + (i * 7919) % 90000);
        const int n = (int) prompt.size(), want = 48;
        const auto read = [&](int from, int to) {
            model::PrefillRequest r;
            r.tokens = prompt.data() + from, r.n_tokens = to - from, r.pos = from;
            need(s.prefill_chunk(r), "a prompt");
        };
        const auto plain = [&](int32_t t, int64_t pos, int count) {
            std::vector<int32_t> out;
            for (int i = 0; i < count; ++i) {
                model::DecodeRequest r;
                r.tokens = &t, r.n_tokens = 1, r.pos = pos + i, r.next_token = &t;
                const int32_t in = t;
                r.tokens = &in;
                need(s.decode_window(r), "a window");
                out.push_back(t);
            }
            return out;
        };
        const std::string k = std::to_string(loops) + " loops: ";
        read(0, n - 1);
        const auto ref = plain(prompt.back(), n - 1, want);
        read(0, 300), read(300, n - 1);
        check(plain(prompt.back(), n - 1, want) == ref, k + "a prompt read in two parts");

        // the same reply with drafts in the windows
        read(0, n - 1);
        std::vector<int32_t> out = plain(prompt.back(), n - 1, 1);
        int windows = 0, offered = 0, kept = 0;
        const int d = req.spec - 1;
        while ((int) out.size() < want) {
            const int64_t pos = n - 1 + (int64_t) out.size();
            int32_t w[d2::kRows], picks[d2::kRows];
            float chance[d2::kRows];
            int got = 0;
            w[0] = out.back();
            need(s.draft_begin(w[0], pos, d), "drafts");
            need(s.draft_end(w + 1, chance, d, got, {}), "drafts");
            model::DecodeRequest r;
            r.tokens = w, r.n_tokens = got + 1, r.pos = pos, r.row_tokens = picks;
            need(s.decode_window(r), "a drafted window");
            int m = 0;
            while (m < got && w[m + 1] == picks[m]) ++m;
            out.insert(out.end(), picks, picks + m + 1);
            ++windows, offered += got, kept += m;
        }
        out.resize((size_t) want);
        check(out == ref, k + "drafted windows, " + std::to_string(kept) + " of " + std::to_string(offered) + " drafts kept");

        // a checkpoint before the reply, taken back after it
        read(0, n - 1);
        core::RunningState st;
        need(s.running_state(n - 1, true, st), "a checkpoint");
        std::vector<std::vector<uint8_t>> held;
        size_t bytes = 0;
        for (const auto& r : st.regions) {
            held.emplace_back(r.bytes);
            bytes += r.bytes;
            cudaMemcpy(held.back().data(), r.dev, r.bytes, cudaMemcpyDeviceToHost);
        }
        check(bytes == s.running_bytes(), k + "a checkpoint's size");
        plain(prompt.back(), n - 1, 20);
        for (size_t i = 0; i < held.size(); ++i) cudaMemcpy(st.regions[i].dev, held[i].data(), held[i].size(), cudaMemcpyHostToDevice);
        need(s.running_restored(n - 1, nullptr), "the checkpoint back");
        check(plain(prompt.back(), n - 1, want) == ref, k + "the reply again from its checkpoint");
    }
    return g_failures ? 1 : 0;
}
