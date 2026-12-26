// src/models/dory2/model.hpp - Dory 2: a dense decoder whose middle block of layers runs K times for each token. The input
// block's rows enter every loop again; each loop has conditions of its own (gains, shifts and gates, tables in the pack for
// every K). Two layers in five mix by a gated delta product (a recurrent state), a few by attention without rotary
// positions, the others are squared-ReLU MLPs.
//
// Drafting: the same weights run one loop. A draft reads the caches of the target's last loop and writes its own rows there;
// the target writes each of those rows again when it checks the window, so the drafts keep no memory of their own. A pack with
// a block drafter (drafter.hpp) drafts with that instead.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/dory2/kernels.hpp"

#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::models::dory2 {

namespace wg = basalt::kernels::wgemm;

constexpr const char* kArch = "dory2";
constexpr int kMaxLoops = 4, kDefaultLoops = 2;
constexpr int kRows = kStates - 1;     ///< a decode window's rows: each one's state stays, and the one before them
constexpr int kChunk = 256;            ///< a prompt chunk's rows

constexpr int kBlockSpec = kRows;      ///< a window's rows with a block drafter, at any loops: a wider window costs little
/// The rows a window takes by default, the anchor included: without a block drafter 0 at one loop, which has nothing to
/// draft with.
constexpr int default_spec(int loops, bool block) { return block ? kBlockSpec : loops < 2 ? 0 : loops < 3 ? 3 : 4; }

struct Geometry {
    int n_in = 0, n_loop = 0, n_out = 0;   ///< the input, looped and output blocks' layers
    std::string pattern;                   ///< a letter a layer: M delta product, * attention, - MLP
    int64_t context_length = 0;
    int layers() const { return n_in + n_loop + n_out; }
};

struct TensorRef {
    int type = 0;
    std::vector<uint64_t> shape;   ///< innermost first
    uint64_t offset = 0, bytes = 0;
};

/// The `draft` section's settings; layers 0: the pack has no drafter.
struct DraftGeometry {
    int layers = 0, width = 0, block = 0, window = 0, head_dim = 0, words = 0;
    float embd_scale = 1.0f, eps = 0.0f, rope_theta = 0.0f;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    DraftGeometry draft;
    std::map<std::string, TensorRef> tensors;
};
bool open_pack(const std::string& path, Pack& p, std::string& err);
/// The geometry's own checks, apart from the file.
std::string check_geometry(const Geometry& g);
std::string check_draft(const DraftGeometry& d);

struct Mat {
    wg::Format fmt = wg::Format::F8;
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    const float* scale = nullptr;   ///< NVFP4: the matrix's
    const float* rs = nullptr;      ///< FP8: a scale a row
};
struct Layer {
    char kind = 0;
    const float *norm = nullptr, *dt = nullptr, *a = nullptr, *gamma = nullptr, *conv = nullptr;
    Mat q, k, v, z, o, coef, up, ad, au;
};
/// A layer's conditions in loop k of K: the normed row's gain and shift, the output gate and the adapter's gate folded into
/// their FP8 row scales (an NVFP4 output matrix takes its gate as a step of its own).
struct Cond { const float *g = nullptr, *b = nullptr, *o_rs = nullptr, *ad_rs = nullptr, *gate = nullptr; };
struct Seam { const float *g = nullptr, *b = nullptr, *mix = nullptr, *exit = nullptr; };

/// What the sessions share: one runs at a time.
struct Scratch {
    float *raw = nullptr, *gate = nullptr, *coef = nullptr, *up = nullptr, *y = nullptr, *y2 = nullptr, *xn = nullptr, *x = nullptr;
    float *s = nullptr, *li = nullptr, *p = nullptr, *attn = nullptr, *attn_scr = nullptr, *hin = nullptr, *dlogits = nullptr;
    uint16_t *act = nullptr, *act2 = nullptr;
    int32_t *tok = nullptr, *pos = nullptr;
    const void* hin_of = nullptr; // the session whose input rows `hin` holds
    wg::Workspace ws;
};

struct DraftWeights;
struct DraftScratch;

class Dory2Model final : public model::LoadedModel {
public:
    Dory2Model();
    ~Dory2Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Geometry& geo() const { return pack_.geo; }
    int loops() const { return loops_; }
    int spec() const { return spec_; }
    bool int8() const { return int8_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t host_bytes() const { return host_bytes_; }
    cudaStream_t stream() const { return stream_; }
    Scratch& scratch() { return x_; }
    /// The pack's block drafter, null without one or with drafts off.
    const DraftWeights* drafter() const { return draft_.get(); }
    DraftScratch& draft_scratch() { return *draft_x_; }
    const Layer& layer(int l) const { return layers_[(size_t) l]; }
    const Cond& cond(int K, int k, int l) const { return cond_.at({K, k, l}); }
    const Seam& seam(int K, int k) const { return seam_.at({K, k}); }
    const uint16_t* embd() const { return embd_; }
    const Mat& head() const { return head_; }
    const Mat& loop_p() const { return loop_p_; }
    const float *out_norm = nullptr, *loop_norm = nullptr, *alpha = nullptr, *pb = nullptr;

private:
    void* device_buf(size_t bytes);
    bool vec(const std::string& name, int64_t n, core::LoadPlan& reads, const float*& out, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mat& m, std::string& err);
    bool load_drafter(core::LoadPlan& reads, std::string& err);
    const float* folded(const float* a, const float* b, int n);

    model::ModelDesc desc_;
    Pack pack_;
    int64_t ctx_ = 0;
    int loops_ = kDefaultLoops, spec_ = 0, device_ = 0, fd_ = -1, file_ = 0;
    bool int8_ = true;
    uint64_t weight_bytes_ = 0, host_bytes_ = 0;
    std::vector<void*> dev_, pinned_;
    std::vector<Layer> layers_;
    std::map<std::tuple<int, int, int>, Cond> cond_;
    std::map<std::pair<int, int>, Seam> seam_;
    std::map<std::tuple<int, int, int>, std::pair<const float*, const float*>> gates_;   // the output's and the adapter's, until folded
    uint16_t* embd_ = nullptr;
    Mat head_, loop_p_;
    cudaStream_t stream_ = nullptr;
    Scratch x_;
    std::unique_ptr<DraftWeights> draft_;
    std::unique_ptr<DraftScratch> draft_x_;
};

/// The device bytes a session of `context` cells holds, and what the sessions share.
uint64_t session_bytes(const Geometry& g, int loops, int64_t context, bool int8);
std::unique_ptr<model::ModelSession> make_session(Dory2Model& m, std::string& err);

}  // namespace basalt::models::dory2
