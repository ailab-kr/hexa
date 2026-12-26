// src/models/dory2/adapter.cpp - the Dory 2 adapter: the architecture, the file's checks, its tokens and flags.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/dory2/model.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::dory2 {
namespace {

// The release's tokenizer.json: the cased split without contractions, a digit a piece, ignore_merges set
void pretok_dory2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {.contractions = false, .digits = 1});
}

// "{reasoning effort: efficient}", which the template adds to the last user turn for the short thinking
const std::vector<std::string> kShortThinkingNote = {"{", "reason", "ing", "\u0120effort", ":", "\u0120efficient", "}"};

uint64_t key_u(const GgufFile& g, const char* k) {
    const MetaValue* v = g.get(std::string(kArch) + "." + k);
    return v ? v->u : 0;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override {
        const MetaValue* a = g.get("general.architecture");
        if (!a || a->s != kArch) return std::string("this adapter requires architecture '") + kArch + "'";
        for (const char* k : {"block_count", "embedding_length", "input_layers", "loop_layers", "output_layers"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
        return {};
    }
    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = kArch;
        d.n_layers = (int64_t) key_u(g, "block_count"), d.n_embd = (int64_t) key_u(g, "embedding_length");
        d.context_length = (int64_t) key_u(g, "context_length"), d.n_vocab = (int64_t) key_u(g, "vocab_size");
        return d;
    }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Dory2Model>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "dory2"}; }
    // the Qwen form, a newline after the last call
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f = program::qwen_tool_form();
        f.calls_end = "\n";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"dory2", pretok_dory2, true}; }
    // the vocabulary writes "assistant" in two tokens: the first one tells the reply's header from the other roles
    model::TokenNames token_names() const override { return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "ass", "system", kShortThinkingNote}; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    // a slot holds the caches of its whole context, so slots are asked for, never the default
    int max_slots() const override { return 8; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    model::KvFormats kv_formats() const override { return {{"int8"}, {"fp16"}}; }
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id != model::Flag::loops) return false;
        o.loops = (int) value.number;
        return true;
    }
    int planned_spec(const program::CommonOptions& o) const override { return o.spec_given ? o.spec : default_spec(o.loops, has_drafter(o.model)); }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt dory2")) return code;
        if (o.loops < 1 || o.loops > kMaxLoops) {
            basalt::log::error("basalt dory2", "--loops %d: 1 to %d", o.loops, kMaxLoops);
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > kRows)) {
            basalt::log::error("basalt dory2", "--spec %d: 0 (off) to %d", o.spec, kRows);
            return 2;
        }
        o.spec = planned_spec(o);
        return std::nullopt;
    }

private:
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        return !path.empty() && file.open(path, err) && file.load_meta(err) && file.meta().get("draft") != nullptr;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::dory2
