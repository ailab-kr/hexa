// tests/models/dory2/draft_test.cpp - the block drafter against its trainer: a sample's rows and tokens in, its greedy drafts out.
// Needs a pack with a drafter (BASALT_DORY2_PACK), the drafter's sample.bin (BASALT_DORY2_DRAFTS) and a GPU; 77 without them.
#include "models/dory2/drafter.hpp"

#include "basalt/core/loader.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace d2 = basalt::models::dory2;
namespace basalt::models::dory2 { std::unique_ptr<model::ModelAdapter> make_adapter(); }

int main(int argc, char** argv) {
    const char *pack = std::getenv("BASALT_DORY2_PACK"), *sample = std::getenv("BASALT_DORY2_DRAFTS");
    if (argc > 2) pack = argv[1], sample = argv[2];
    int devices = 0;
    if (!pack || !sample || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    model::LoadRequest req;
    req.paths = {pack}, req.loops = 2, req.spec = d2::kBlockSpec, req.max_context = 4096;
    model::Started started;
    const auto adapter = d2::make_adapter();
    if (const model::Result r = adapter->start(req, started); !r.ok()) return std::printf("FAIL the start: %s\n", r.message.c_str()), 1;
    auto* m = dynamic_cast<d2::Dory2Model*>(started.model.get());
    if (!m || !m->drafter()) return 77;
    std::vector<void*> own;
    const auto device = [&](size_t n) {
        void* p = nullptr;
        if (cudaMalloc(&p, n) == cudaSuccess) own.push_back(p);
        return p;
    };
    d2::Drafter d(*m->drafter(), m->embd(), m->draft_scratch(), m->stream());
    if (!d.init(device)) return std::printf("FAIL out of memory\n"), 1;
    uint16_t* act = static_cast<uint16_t*>(device((size_t) d2::kChunk * d2::kEmbd * 2));
    int32_t* where = static_cast<int32_t*>(device(16));
    std::ifstream f(sample, std::ios::binary);
    const auto ints = [&](int n) {
        std::vector<int32_t> v((size_t) n);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) n * 4);
        return v;
    };
    int blocks = 0, first = 0, tokens = 0, same = 0;
    double kept = 0, trainer = 0;
    int walk[2] = {}, walked[2] = {};
    for (int left = ints(1)[0]; left > 0; --left) {
        const auto size = ints(2);
        const auto tok = ints(size[0]);
        std::vector<uint16_t> rows((size_t) size[0] * d2::kEmbd);
        f.read(reinterpret_cast<char*>(rows.data()), (std::streamsize) rows.size() * 2);
        const auto at = ints(size[1]), want = ints(size[1] * d2::kBlock);
        if (!f) return std::printf("FAIL the sample ends early\n"), 1;
        int64_t pos = 0;
        for (int a = 0; a < size[1]; ++a) {
            while (pos <= at[(size_t) a]) {   // the target's rows up to the anchor's, as its passes would leave them
                const int T = (int) std::min<int64_t>(d2::kChunk, at[(size_t) a] + 1 - pos);
                const int32_t p = (int32_t) pos;
                cudaMemcpy(act, rows.data() + (size_t) pos * d2::kEmbd, (size_t) T * d2::kEmbd * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(where, &p, 4, cudaMemcpyHostToDevice);
                d.keep_rows(act, where, T);
                d.note(tok.data() + pos, pos, T);
                pos += T;
            }
            int n = d2::kMaxDrafts;
            kernels::SamplerParams sp;
            sp.greedy = true, sp.temperature = 0.0f;
            std::string err;
            if (!d.draft(tok[(size_t) pos], pos, n, sp, err) || n != d2::kMaxDrafts) return std::printf("FAIL a draft: %s\n", err.c_str()), 1;
            int32_t got[d2::kRows];
            cudaStreamSynchronize(m->stream());
            cudaMemcpy(got, d.tokens(), sizeof got, cudaMemcpyDeviceToHost);
            const int32_t* w = want.data() + (size_t) a * d2::kBlock;
            bool ours = true, theirs = true, alike = true;
            for (int i = 0; i < n; ++i) {
                const int32_t text = tok[(size_t) pos + 1 + (size_t) i];
                kept += (ours = ours && got[i + 1] == text), trainer += (theirs = theirs && w[i] == text);
                if (alike) ++tokens, same += got[i + 1] == w[i];   // past a difference the steps read other tokens
                alike = alike && got[i + 1] == w[i];
            }
            ++blocks, first += got[1] == w[0];
        }
        // the same text as a reply is written: a window after a window, each ending at the first wrong draft
        for (int step : {1, 2}) {   // 2: the rows arrive one at a time, so the short passes must give what the long ones do
            const int start = at.front();
            d.restart(0);
            const auto rows_to = [&](int64_t from, int64_t to, int most) {
                for (int64_t p0 = from; p0 < to;) {
                    const int T = (int) std::min<int64_t>(most, to - p0);
                    const int32_t p = (int32_t) p0;
                    cudaMemcpy(act, rows.data() + (size_t) p0 * d2::kEmbd, (size_t) T * d2::kEmbd * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(where, &p, 4, cudaMemcpyHostToDevice);
                    d.keep_rows(act, where, T);
                    d.note(tok.data() + p0, p0, T);
                    cudaStreamSynchronize(m->stream());
                    p0 += T;
                }
            };
            rows_to(0, start, d2::kChunk);
            for (int64_t p = start; p + d2::kRows + 1 < size[0];) {
                int n = d2::kMaxDrafts;
                kernels::SamplerParams sp;
                sp.greedy = true, sp.temperature = 0.0f;
                std::string err;
                if (!d.draft(tok[(size_t) p], p, n, sp, err)) return std::printf("FAIL a draft: %s\n", err.c_str()), 1;
                int32_t got[d2::kRows];
                cudaStreamSynchronize(m->stream());
                cudaMemcpy(got, d.tokens(), sizeof got, cudaMemcpyDeviceToHost);
                int k = 0;
                while (k < n && got[k + 1] == tok[(size_t) p + 1 + (size_t) k]) ++k;
                rows_to(p, p + k + 1, step == 1 ? d2::kChunk : 1);
                p += k + 1;
                ++walk[step - 1], walked[step - 1] += k + 1;
            }
        }
    }
    std::printf("%d blocks: the first draft alike %d, drafts alike %d of %d; tokens a window %.3f here, %.3f by the trainer\n", blocks, first, same, tokens,
                1 + kept / blocks, 1 + trainer / blocks);
    std::printf("window after window: %.3f tokens each, %.3f with the rows one by one\n", (double) walked[0] / walk[0], (double) walked[1] / walk[1]);
    int n = d2::kMaxDrafts;   // the time of a draft after one more row
    std::string err;
    kernels::SamplerParams sp;
    sp.greedy = true, sp.temperature = 0.0f;
    const int32_t t = 1000;
    d.restart(0);
    std::vector<int32_t> many(1200, t);
    d.note(many.data(), 0, 1200);
    double ms = 0;
    for (int i = 0; i < 220; ++i) {
        cudaStreamSynchronize(m->stream());
        const auto t0 = std::chrono::steady_clock::now();
        if (!d.draft(t, 1200 + i, n, sp, err)) return std::printf("FAIL a draft: %s\n", err.c_str()), 1;
        cudaStreamSynchronize(m->stream());
        if (i >= 20) ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        d.note(&t, 1200 + i, 1);
    }
    std::printf("a block of %d drafts: %.2f ms\n", n, ms / 200);
    // the pack's 4-bit rounding turns some drafts; what a window keeps must not suffer for it
    const bool ok = first >= blocks * 0.8 && same >= tokens * 0.8 && kept + blocks >= 0.95 * (trainer + blocks);
    std::printf("%s\n", ok ? "ok" : "FAIL the drafts differ from the trainer's");
    for (void* p : own) cudaFree(p);
    return ok ? 0 : 1;
}
