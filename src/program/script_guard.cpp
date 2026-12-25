// src/program/script_guard.cpp - Unicode script classification and leakage guard for --serve.
#include "basalt/program/script_guard.hpp"

#include <limits>

#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/json_scan.hpp"

namespace basalt::program {

namespace {

struct ScriptRange {
    uint32_t lo;
    uint32_t hi;
    uint16_t mask;
};

constexpr ScriptRange kScriptRanges[] = {
    {0x0041u, 0x005Au, kScriptLatin},       // A-Z
    {0x0061u, 0x007Au, kScriptLatin},       // a-z
    {0x00AAu, 0x00AAu, kScriptLatin},       // feminine ordinal
    {0x00BAu, 0x00BAu, kScriptLatin},       // masculine ordinal
    {0x00C0u, 0x00D6u, kScriptLatin},       // Latin-1 letters
    {0x00D8u, 0x00F6u, kScriptLatin},       // Latin-1 letters, around the multiplication sign
    {0x00F8u, 0x024Fu, kScriptLatin},       // Latin-1 remainder, Extended-A and -B
    {0x0370u, 0x03FFu, kScriptGreek},       // Greek and Coptic
    {0x1F00u, 0x1FFFu, kScriptGreek},       // Greek Extended
    {0x0400u, 0x052Fu, kScriptCyrillic},    // Cyrillic + Supplement
    {0x0590u, 0x05FFu, kScriptHebrew},      // Hebrew
    {0xFB1Du, 0xFB4Fu, kScriptHebrew},      // Hebrew Presentation Forms
    {0x0600u, 0x06FFu, kScriptArabic},      // Arabic
    {0x0750u, 0x077Fu, kScriptArabic},      // Arabic Supplement
    {0x08A0u, 0x08FFu, kScriptArabic},      // Arabic Extended-A
    {0x0900u, 0x097Fu, kScriptDevanagari},  // Devanagari
    {0xA8E0u, 0xA8FFu, kScriptDevanagari},  // Devanagari Extended
    {0x0E00u, 0x0E7Fu, kScriptThai},        // Thai
    {0x1100u, 0x11FFu, kScriptHangul},      // Hangul Jamo
    {0x3130u, 0x318Fu, kScriptHangul},      // Hangul Compatibility Jamo
    {0xAC00u, 0xD7AFu, kScriptHangul},      // Hangul Syllables
    {0x3040u, 0x30FFu, kScriptKana},        // Hiragana + Katakana
    {0xFF65u, 0xFF9Fu, kScriptKana},        // Halfwidth Katakana
    {0x3000u, 0x303Fu, kScriptCJK},         // CJK Symbols and Punctuation
    {0x3400u, 0x4DBFu, kScriptCJK},         // CJK Extension A
    {0x4E00u, 0x9FFFu, kScriptCJK},         // CJK Unified Ideographs
    {0xF900u, 0xFAFFu, kScriptCJK},         // CJK Compatibility Ideographs
    {0xFF01u, 0xFF60u, kScriptCJK},         // Fullwidth ASCII / Punctuation
    {0x20000u, 0x2EBEFu, kScriptCJK},       // CJK Extensions B-F
};

uint16_t script_of(uint32_t cp) {
    for (const ScriptRange& r : kScriptRanges) {
        if (cp >= r.lo && cp <= r.hi) return r.mask;
    }
    return 0;
}

int utf8_width(uint8_t lead) {
    return lead < 0x80 ? 1 : lead < 0xC2 ? 0 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : lead <= 0xF4 ? 4 : 0;
}

bool continuation(uint8_t b) { return (b & 0xC0u) == 0x80u; }

bool fragment(std::string_view bytes) {
    if (continuation((uint8_t) bytes.front())) return true;
    size_t i = bytes.size() - 1;
    while (i > 0 && continuation((uint8_t) bytes[i])) --i;
    return (size_t) utf8_width((uint8_t) bytes[i]) > bytes.size() - i;
}

// A prompt may begin or end partway through a character. Never carry a prefix across a turn boundary.
struct PromptDecoder {
    uint32_t cp = 0;
    uint32_t minimum = 0;
    int remaining = 0;

    uint16_t scan(std::string_view bytes) {
        uint16_t mask = 0;
        for (unsigned char b : bytes) {
            if (continuation(b)) {
                if (remaining == 0) continue;
                cp = (cp << 6) | (b & 0x3Fu);
                if (--remaining == 0 && cp >= minimum) mask |= script_of(cp);
            } else {
                const int width = utf8_width(b);
                if (b < 0x80u) mask |= script_of(b);
                remaining = width > 1 ? width - 1 : 0;
                cp = b & (0x7Fu >> width);
                minimum = width == 2 ? 0x80u : width == 3 ? 0x800u : 0x10000u;
            }
        }
        return mask;
    }
};

constexpr float kAutoPenalty = -10.0f;
constexpr float kProsePenalty = -5.0f;

void mark_token(std::string_view b, uint8_t& mark) {
    if (b.find("```") != b.npos) mark |= ScriptVocab::kMarkFence;
    else if (b.find('`') != b.npos) mark |= ScriptVocab::kMarkTick;
}

}  // namespace

uint16_t classify_utf8_scripts(std::string_view text) {
    uint16_t mask = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint8_t lead = (uint8_t) text[start];
        const uint32_t cp = json::next_cp(text, i);
        // Incomplete UTF-8 3-byte lead byte split across BPE tokens: 0xE4..0xE9 is strictly U+4000..U+9FFF (CJK).
        // Avoid guessing 0xEA..0xED since that range also covers Yi (U+A000..U+A4CF) unless second byte >= 0xB0.
        if (lead >= 0xE4u && lead <= 0xE9u && (i - start) < 3) {
            mask |= kScriptCJK;
            continue;
        }
        if (lead == 0xEAu && (i - start) < 3 && (start + 1) < text.size() && (uint8_t) text[start + 1] >= 0xB0u) {
            mask |= kScriptHangul;
            continue;
        }
        if (lead >= 0xEBu && lead <= 0xECu && (i - start) < 3) {
            mask |= kScriptHangul;
            continue;
        }
        mask |= script_of(cp);
    }
    return mask;
}

void ScriptVocab::reset(size_t size) {
    scripts_.assign(size, 0);
    marks_.assign(size, 0);
    prompt_codes_.assign(size, 0);
    fragments_.clear();
    bias_cache_.clear();
}

void ScriptVocab::add_token(size_t id, std::string_view bytes) {
    if (bytes.empty()) return;
    scripts_[id] = classify_utf8_scripts(bytes);
    mark_token(bytes, marks_[id]);
    if (fragment(bytes)) {
        prompt_codes_[id] = kFragment | (uint32_t) fragments_.size();
        fragments_.emplace_back(bytes);
    } else {
        prompt_codes_[id] = scripts_[id];
    }
    if (bytes.find_first_of("<>`") != bytes.npos) {
        scripts_[id] |= kMarkup;
        return;
    }
    // Keep acronyms and isolated ASCII letters available. Accented Latin
    // letters can themselves form a word piece.
    int lower = 0;
    for (size_t i = 0; i < bytes.size();) {
        const size_t at = i;
        const uint32_t cp = json::next_cp(bytes, i);
        // Part of a character has no code point of its own: E3 85, the start of a Hangul letter, would read as U+00C5.
        if (const int width = utf8_width((uint8_t) bytes[at]); width == 0 || i - at < (size_t) width) {
            lower = 0;
            continue;
        }
        if ((cp >= 0xc0u && cp <= 0x24fu && cp != 0xd7u && cp != 0xf7u) ||
            (cp >= 0x1e00u && cp <= 0x1effu)) scripts_[id] |= kLatinChar | kLatinWord;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) scripts_[id] |= kLatinChar;
        lower = cp >= 'a' && cp <= 'z' ? lower + 1 : 0;
        if (lower >= 2) scripts_[id] |= kLatinWord;
    }
}

void ScriptVocab::omit_end(int32_t id) {
    if (id < 0 || (size_t) id >= scripts_.size()) return;
    scripts_[(size_t) id] = 0;
    prompt_codes_[(size_t) id] = 0;
}

void ScriptVocab::build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids,
                        int32_t think_close) {
    reset(token_bytes.size());
    think_close_ = think_close;
    for (size_t i = 0; i < token_bytes.size(); ++i) add_token(i, token_bytes[i]);
    for (int32_t e : end_ids) omit_end(e);
}

void ScriptVocab::build(const grammar::Vocab& vocab, int32_t think_close) {
    reset(vocab.size());
    think_close_ = think_close;
    for (size_t i = 0; i < vocab.size(); ++i) add_token(i, vocab.bytes((int32_t) i));
    for (int32_t e : vocab.end_ids()) omit_end(e);
}

uint16_t ScriptVocab::prompt_scripts(const int64_t* ids, size_t n) const {
    if (ids == nullptr || prompt_codes_.empty()) return 0;
    uint16_t mask = 0;
    PromptDecoder decoder;
    for (size_t i = 0; i < n; ++i) {
        const auto id = (uint64_t) ids[i];
        const uint32_t code = id < prompt_codes_.size() ? prompt_codes_[(size_t) id] : 0;
        if (code & kFragment) {
            mask |= decoder.scan(fragments_[code & ~kFragment]);
        } else {
            decoder.remaining = 0;
            mask |= (uint16_t) code;
        }
    }
    return mask;
}

std::shared_ptr<const std::vector<float>> ScriptVocab::bias(uint16_t banned_mask, bool hard_ban) const {
    const uint32_t key = (uint32_t) banned_mask | (hard_ban ? 0x10000u : 0u);
    std::lock_guard<std::mutex> lock(mu_);
    auto it = bias_cache_.find(key);
    if (it != bias_cache_.end()) return it->second;
    if (bias_cache_.size() >= kMaxCachedBiases) bias_cache_.clear();
    auto dst = std::make_shared<std::vector<float>>(scripts_.size(), 0.0f);
    const float val = hard_ban ? -std::numeric_limits<float>::infinity() : kAutoPenalty;
    for (size_t i = 0; i < scripts_.size(); ++i) {
        const uint16_t hit = scripts_[i] & banned_mask;
        if (hit) (*dst)[i] = !hard_ban && hit == kLatinWord ? kProsePenalty : val;
    }
    bias_cache_.emplace(key, dst);
    return dst;
}

void ScriptVocab::combined_bias(const std::vector<float>& req_bias, uint16_t banned_mask, bool hard_ban,
                                std::vector<float>& out) const {
    const auto sb = bias(banned_mask, hard_ban);
    out = req_bias;
    if (out.size() < sb->size()) out.resize(sb->size(), 0.0f);
    for (size_t i = 0; i < sb->size(); ++i) {
        if ((*sb)[i] != 0.0f) out[i] += (*sb)[i];
    }
}

bool parse_script_filter(std::string_view value, CommonOptions::ScriptFilter& mode, uint16_t& extra) {
    using Filter = CommonOptions::ScriptFilter;
    extra = 0;
    if (value == "auto-ko") {
        mode = Filter::auto_ko;
        return true;
    }
    if (value == "only-ko") {
        mode = Filter::only_ko;
        return true;
    }
    if (value == "ban-latin") {
        mode = Filter::ban_latin;
        return true;
    }
    if (value == "off" || value == "ban-cjk") {
        mode = value == "off" ? Filter::off : Filter::ban_cjk;
        return true;
    }
    if (value.substr(0, 4) != "auto") return false;
    mode = Filter::auto_mode;
    value.remove_prefix(4);
    while (!value.empty()) {
        if (value.front() != '+') return false;
        value.remove_prefix(1);
        const auto name = value.substr(0, value.find('+'));
        uint16_t bit = 0;
        if (name == "cjk") bit = kScriptCJK;
        else if (name == "hangul") bit = kScriptHangul;
        else if (name == "kana") bit = kScriptKana;
        else if (name == "cyrillic") bit = kScriptCyrillic;
        else if (name == "thai") bit = kScriptThai;
        else if (name == "arabic") bit = kScriptArabic;
        else if (name == "hebrew") bit = kScriptHebrew;
        else if (name == "devanagari") bit = kScriptDevanagari;
        else return false;
        if (extra & bit) return false;
        extra |= bit;
        value.remove_prefix(name.size());
    }
    return true;
}

void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt,
                        uint16_t extra_allowed) {
    prose = Prose::off;
    on = false;
    hard_ban = false;
    strict = false;
    latin_mode = false;
    fence_open = false;
    inline_open = false;
    banned_mask = 0;
    emitted_pos = 0;
    last_hit_pos.fill(-1);
    if (mode == CommonOptions::ScriptFilter::off || sv == nullptr || sv->empty()) return;
    if (mode == CommonOptions::ScriptFilter::ban_cjk) {
        on = true;
        hard_ban = true;
        banned_mask = kScriptCJK | kScriptHangul;
        return;
    }
    if (mode == CommonOptions::ScriptFilter::ban_latin) {
        // Latin is not in kAllGuardedScripts: auto must never punish it. This mode bans it alone, and
        // only when the last user turn has no Latin to keep (an English system turn does not count).
        if ((sv->prompt_scripts(prompt, n_prompt) & kScriptLatin) != 0) return;
        on = true;
        hard_ban = false;
        latin_mode = true;
        banned_mask = kScriptLatin;
        return;
    }
    const uint16_t pmask = (uint16_t) (sv->prompt_scripts(prompt, n_prompt) | extra_allowed);
    uint16_t allowed = pmask & kAllGuardedScripts;
    if ((pmask & kScriptKana) != 0) allowed |= kScriptCJK;  // Japanese uses Kanji alongside Kana
    banned_mask = (uint16_t) (kAllGuardedScripts & ~allowed);
    on = banned_mask != 0;
}

void ScriptGuard::korean_turn(const ScriptVocab& sv, const int64_t* ids, size_t n, bool only) {
    if (!on || hard_ban || sv.think_close_ < 0 || sv.prompt_scripts(ids, n) != kScriptHangul) return;
    for (size_t i = 0; i < n; ++i) {
        if ((uint64_t) ids[i] >= sv.size() || (sv.token_bits((int32_t) ids[i]) & ScriptVocab::kTags)) return;
    }
    strict = only;
    soft_mask_ = banned_mask;
    prose = Prose::thinking;
}

}  // namespace basalt::program
