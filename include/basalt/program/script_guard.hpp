// include/basalt/program/script_guard.hpp - prompt-aware Unicode script leakage guard for --serve.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "basalt/program/options.hpp"

namespace basalt::program {

namespace grammar {
class Vocab;
}

enum ScriptMask : uint16_t {
    kScriptCJK        = 1u << 0,  // CJK Unified Ideographs + Ext + Compat + CJK Punctuation + Fullwidth
    kScriptHangul     = 1u << 1,  // Hangul Syllables + Jamo
    kScriptKana       = 1u << 2,  // Hiragana + Katakana
    kScriptCyrillic   = 1u << 3,  // Cyrillic + Supplement
    kScriptThai       = 1u << 4,  // Thai
    kScriptArabic     = 1u << 5,  // Arabic
    kScriptHebrew     = 1u << 6,  // Hebrew
    kScriptDevanagari = 1u << 7,  // Devanagari
    kScriptGreek      = 1u << 8,  // Greek + Coptic + Extended
    kScriptLatin      = 1u << 9,  // ASCII letters, Latin-1 letters, Latin Extended-A/B
};

inline constexpr int kNumGuardedScripts = 10;
inline constexpr uint16_t kAllGuardedScripts =
    kScriptCJK | kScriptHangul | kScriptKana | kScriptCyrillic | kScriptThai | kScriptArabic |
    kScriptHebrew | kScriptDevanagari;   // kScriptGreek excluded from default auto-ban to avoid math/formula
                                         // false positives; kScriptLatin is guarded alone by ban-latin

/// Request-level auto+script overrides. Only explicitly selected scripts are unlocked.
bool parse_script_filter(std::string_view value, CommonOptions::ScriptFilter& mode, uint16_t& extra);

/// Returns the ScriptMask bits present in UTF-8 `text`.
uint16_t classify_utf8_scripts(std::string_view text);

/// Per-vocabulary script bitmask + bounded, thread-safe bias vector cache (shared across slots).
class ScriptVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids,
               int32_t think_close = -1);
    void build(const grammar::Vocab& vocab, int32_t think_close = -1);

    bool empty() const { return scripts_.empty(); }
    size_t size() const { return scripts_.size(); }

    /// Bit 0: the token carries a code fence (```), bit 1: it carries a single backtick. The ban-latin
    /// mode keeps its code-span state from these, so Latin inside code is not penalised.
    enum TokenMark : uint8_t { kMarkFence = 1u << 0, kMarkTick = 1u << 1 };

    uint8_t token_marks(int32_t id) const {
        return (id >= 0 && (size_t) id < marks_.size()) ? marks_[(size_t) id] : 0;
    }

    uint16_t token_script(int32_t id) const { return token_bits(id) & ~kTags; }

    /// Scripts of the prompt, including characters split across token boundaries.
    uint16_t prompt_scripts(const int64_t* ids, size_t n) const;

    /// Cached bias vector. Hard bans use -inf, soft script hits -10, Latin prose hits -5, other tokens 0.
    std::shared_ptr<const std::vector<float>> bias(uint16_t banned_mask, bool hard_ban) const;

    /// Combines `req_bias` (if non-empty) with `bias(banned_mask, hard_ban)` into `out`.
    void combined_bias(const std::vector<float>& req_bias, uint16_t banned_mask, bool hard_ban,
                       std::vector<float>& out) const;

private:
    friend struct ScriptGuard;
    uint16_t token_bits(int32_t id) const {
        return (id >= 0 && (size_t) id < scripts_.size()) ? scripts_[(size_t) id] : 0;
    }

    // Separate from Unicode script masks (bits 0 to 9). These bits never grant prompt permissions.
    static constexpr uint16_t kLatinWord = 1u << 10;
    static constexpr uint16_t kLatinChar = 1u << 11;
    static constexpr uint16_t kMarkup = 1u << 12;
    static constexpr uint16_t kTags = kLatinWord | kLatinChar | kMarkup;
    int32_t think_close_ = -1;
    static constexpr size_t kMaxCachedBiases = 64;
    void reset(size_t size);
    void add_token(size_t id, std::string_view bytes);
    void omit_end(int32_t id);

    std::vector<uint16_t> scripts_;  // generation keeps its original two-byte lookup
    // Complete tokens store a script mask. Only boundary tokens need their bytes during prompt scanning.
    static constexpr uint32_t kFragment = 1u << 31;
    std::vector<uint32_t> prompt_codes_;
    std::vector<std::string> fragments_;
    std::vector<uint8_t> marks_;
    mutable std::mutex mu_;
    mutable std::unordered_map<uint32_t, std::shared_ptr<const std::vector<float>>> bias_cache_;
};

/// Per-request script leakage state; 2-byte check per emitted token on the hot path, resample_row only on a hit.
struct ScriptGuard {
    static constexpr int kUnlockWindowTokens = 16;

    enum class Prose : uint8_t { off, thinking, start, hangul };
    Prose prose = Prose::off;
    bool on = false;
    bool hard_ban = false;
    bool strict = false;       ///< only-ko: a Korean turn's answer takes no other script and no Latin letter, whatever the model insists on
    bool latin_mode = false;   ///< ban-latin: Latin inside inline code and fences is allowed
    bool fence_open = false;
    bool inline_open = false;
    uint16_t banned_mask = 0;
    int emitted_pos = 0;
    std::array<int, kNumGuardedScripts> last_hit_pos{};

    void begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt,
               uint16_t extra_allowed = 0);

    /// `only`: only-ko's answer, which holds to Korean, in place of auto-ko's penalties.
    void korean_turn(const ScriptVocab& sv, const int64_t* ids, size_t n, bool only = false);

    /// A new engine pass may start after the thinking closer or inside the answer.
    /// Rebuild only the prose state. Committed tokens cannot be redrawn.
    void resume_prose(const ScriptVocab& sv, const int64_t* reply, size_t n) {
        for (size_t i = 0; i < n && prose != Prose::off; ++i) {
            if ((uint64_t) reply[i] >= sv.size()) continue;
            const auto tok = (int32_t) reply[i];
            observe_prose(sv, tok, sv.token_bits(tok));
        }
    }

    /// Call once the window's picks are final, after the grammar's redraws too. Rebuilds the prose state from
    /// `out[first .. last]`, the picks the window emits: a redrawn pick counts and a dropped one does not.
    void settle_prose(const ScriptVocab& sv, const int32_t* out, int first, int last) {
        if (!on || window_prose_ == Prose::off) return;
        set_prose(window_prose_);
        for (int i = first; i <= last; ++i) observe_prose(sv, out[i], sv.token_bits(out[i]));
    }

private:
    Prose window_prose_ = Prose::off;   // the prose state before the window check_window saw last
    uint16_t soft_mask_ = 0;            // only-ko: what is discouraged outside the Korean answer

    void set_prose(Prose p) {
        prose = p;
        if (strict) {
            hard_ban = p == Prose::start || p == Prose::hangul;
            banned_mask = hard_ban ? (uint16_t) ((kAllGuardedScripts & ~kScriptHangul) | ScriptVocab::kLatinChar) : soft_mask_;
        } else if (p == Prose::hangul) {
            banned_mask |= ScriptVocab::kLatinWord;
        } else {
            banned_mask &= (uint16_t) ~ScriptVocab::kLatinWord;
        }
    }

    void observe_prose(const ScriptVocab& sv, int32_t tok, uint16_t bits) {
        if (prose != Prose::off) {
            if (prose == Prose::thinking) {
                if (tok == sv.think_close_) set_prose(Prose::start);
            } else if ((bits & ScriptVocab::kMarkup) ||
                       (!strict && prose == Prose::start && (bits & ScriptVocab::kLatinChar))) {
                set_prose(Prose::off);
            } else if (prose == Prose::start && (bits & kScriptHangul)) {
                set_prose(Prose::hangul);
            }
        }
    }

public:
    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any id in `eos_ids`). If a banned script token is
    /// found at `miss`, in soft (`auto`) mode unlocks that script if the model's original pick already hit the same
    /// script within `kUnlockWindowTokens` (continuing to scan remaining tokens in the window); otherwise invokes
    /// `resample(miss, bias_vec, new_tok)`, writes `out[miss] = new_tok`, and truncates `emit_a = a = miss`.
    template<typename ResampleFn>
    bool check_window(const ScriptVocab* sv, int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, const std::vector<float>& req_bias,
                      ResampleFn&& resample) {
        window_prose_ = prose;
        if (!on || banned_mask == 0 || sv == nullptr || sv->empty()) return true;
        const int limit = std::min(emit_a, max_emit - 1);
        int miss = -1;
        for (int i = first; i <= limit; ++i) {
            const int32_t tok = out[i];
            const uint16_t bits = sv->token_bits(tok);
            observe_prose(*sv, tok, bits);
            bool in_code = false;
            if (latin_mode) {
                const uint8_t mk = sv->token_marks(tok);
                if ((mk & ScriptVocab::kMarkFence) != 0) {
                    fence_open = !fence_open;
                    in_code = true;   // the info string after ``` is code too
                } else if ((mk & ScriptVocab::kMarkTick) != 0) {
                    inline_open = !inline_open;
                    in_code = true;
                } else {
                    in_code = fence_open || inline_open;
                }
            }
            const uint16_t orig_bits = in_code ? 0 : (uint16_t) (bits & banned_mask);
            if (orig_bits != 0) {
                const int hit_pos = emitted_pos;
                if (!hard_ban) {
                    bool unlocked_here = false;
                    for (int b = 0; b < kNumGuardedScripts; ++b) {
                        const uint16_t bit = (uint16_t) (1u << b);
                        if ((orig_bits & bit) == 0) continue;
                        if (last_hit_pos[(size_t) b] >= 0 && (hit_pos - last_hit_pos[(size_t) b]) <= kUnlockWindowTokens) {
                            banned_mask &= (uint16_t) ~bit;
                            last_hit_pos[(size_t) b] = -1;
                            unlocked_here = true;
                        } else {
                            last_hit_pos[(size_t) b] = hit_pos;
                        }
                    }
                    if (banned_mask == 0) on = false;
                    if (unlocked_here && (orig_bits & banned_mask) == 0) {
                        ++emitted_pos;
                        continue;
                    }
                }
                miss = i;
                break;
            }
            ++emitted_pos;
            if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok) != eos_ids.end()) break;
        }
        if (miss < 0) return true;

        int32_t new_tok = out[miss];
        if (req_bias.empty()) {
            const auto sb = sv->bias(banned_mask, hard_ban);
            if (!resample(miss, *sb, new_tok)) return false;
        } else {
            std::vector<float> comb;
            sv->combined_bias(req_bias, banned_mask, hard_ban, comb);
            if (!resample(miss, comb, new_tok)) return false;
        }
        out[miss] = new_tok;
        ++emitted_pos;
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
