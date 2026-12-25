// tests/program/script_guard_test.cpp - unit tests for Unicode script classification and ScriptGuard.
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/program/script_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

using namespace basalt::program;

void test_defaults() {
    CommonOptions o;
    check(o.script_filter == CommonOptions::ScriptFilter::off, "script_filter defaults to off (exact)");
}

void test_classify() {
    check(classify_utf8_scripts("hello world 123") == kScriptLatin, "ASCII letters are Latin");
    check(classify_utf8_scripts("Füllung Straße őűáé — “quote”") == kScriptLatin,
          "German/Hungarian letters are Latin; em-dash and quotes are not letters");
    check(classify_utf8_scripts("ÄÖÜ ß æøå Āā Čč") == kScriptLatin, "Latin-1 and Extended-A letters are Latin");
    check(classify_utf8_scripts("123 !? () × ÷ —") == 0, "digits, punctuation and symbols are not a script");
    check((classify_utf8_scripts("Привет мир") & kScriptCyrillic) != 0, "Cyrillic detected");
    check((classify_utf8_scripts("สวัสดี") & kScriptThai) != 0, "Thai detected");
    check((classify_utf8_scripts("مرحبا") & kScriptArabic) != 0, "Arabic detected");
    check((classify_utf8_scripts("填充") & kScriptCJK) != 0, "CJK Unified Ideographs detected");
    check((classify_utf8_scripts("abc中def") & (kScriptCJK | kScriptLatin)) == (kScriptCJK | kScriptLatin),
          "mixed Latin+CJK detected");
    check((classify_utf8_scripts("㐀") & kScriptCJK) != 0, "CJK Ext A detected");
    check((classify_utf8_scripts("，。") & kScriptCJK) != 0, "CJK/fullwidth punctuation detected");
    check((classify_utf8_scripts("（テスト）") & (kScriptCJK | kScriptKana)) == (kScriptCJK | kScriptKana),
          "fullwidth parens + Katakana detected");
    check((classify_utf8_scripts("처리") & kScriptHangul) != 0, "Hangul detected");
    check((classify_utf8_scripts("あいうカタカナ") & kScriptKana) != 0, "Kana detected");
    check((classify_utf8_scripts("שלום") & kScriptHebrew) != 0, "Hebrew detected");
    check((classify_utf8_scripts("नमस्ते") & kScriptDevanagari) != 0, "Devanagari detected");
    check((classify_utf8_scripts("Ελληνικά") & kScriptGreek) != 0, "Greek detected");

    // Incomplete UTF-8 3-byte lead bytes split across BPE tokens
    const std::string split_cjk = "\xE4\xB8";     // first 2 bytes of 中 (E4 B8 AD)
    const std::string split_hangul = "\xEC\xB2";  // first 2 bytes of 처 (EC B2 98)
    const std::string split_yi = "\xEA\x80";      // first 2 bytes of ꀀ (U+A000 Yi): must NOT be flagged as Hangul
    const std::string split_emdash = "\xE2\x80";  // first 2 bytes of — (E2 80 94): must NOT be flagged
    check((classify_utf8_scripts(split_cjk) & kScriptCJK) != 0, "split UTF-8 CJK lead bytes detected");
    check((classify_utf8_scripts(split_hangul) & kScriptHangul) != 0, "split UTF-8 Hangul lead bytes detected");
    check(classify_utf8_scripts(split_yi) == 0, "split UTF-8 Yi lead bytes NOT flagged as Hangul");
    check(classify_utf8_scripts(split_emdash) == 0, "split UTF-8 em-dash lead bytes NOT flagged");
}

void test_byte_fallback() {
    std::vector<std::string> bytes;
    for (int i = 0; i < 256; ++i) bytes.emplace_back(1, (char) i);
    ScriptVocab sv;
    sv.build(bytes, {});
    std::string text;
    for (uint32_t cp = 0; cp <= 0x10FFFFu; ++cp) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) continue;
        text.clear();
        json::put_utf8(text, cp);
        int64_t ids[4];
        for (size_t i = 0; i < text.size(); ++i) ids[i] = (uint8_t) text[i];
        if (sv.prompt_scripts(ids, text.size()) != classify_utf8_scripts(text)) {
            std::fprintf(stderr, "FAIL: byte fallback differs at U+%04X\n", (unsigned) cp);
            ++g_fail;
            return;
        }
    }
}

void test_split_prompt() {
    // Exercise every nonempty partition, including one token per UTF-8 byte.
    for (const std::string text : {"한", "ア", "א", "ع", "Я", "ऋ", "ก", "中", "𠀀", "━", "😀"}) {
        const auto expected = classify_utf8_scripts(text);
        for (unsigned cuts = 0; cuts < (1u << (text.size() - 1)); ++cuts) {
            std::vector<std::string> pieces;
            std::vector<int64_t> ids;
            size_t start = 0;
            for (size_t i = 1; i <= text.size(); ++i) {
                if (i == text.size() || (cuts & (1u << (i - 1)))) {
                    ids.push_back((int64_t) pieces.size());
                    pieces.push_back(text.substr(start, i - start));
                    start = i;
                }
            }
            ScriptVocab sv;
            sv.build(pieces, {});
            check(sv.prompt_scripts(ids.data(), ids.size()) == expected, "split prompt matches intact text");
        }
    }
    ScriptVocab sv;
    sv.build({"a\xED", "\x95\x9CЯ\xE3", "\x82\xA2!", "x", ""}, {4});
    const int64_t mix[] = {0, 1, 2};
    check(sv.prompt_scripts(mix, 3) == (kScriptHangul | kScriptCyrillic | kScriptKana | kScriptLatin), "mixed boundaries");
    ScriptGuard g;
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, mix, 3);
    check((g.banned_mask & (kScriptHangul | kScriptCyrillic | kScriptKana | kScriptCJK)) == 0,
          "auto permits split prompt scripts and Kanji for Japanese");
    check((g.banned_mask & kScriptArabic) != 0, "auto still guards absent scripts");
    for (int64_t gap : {-1, 3, 4, 100}) {
        const int64_t ids[] = {0, gap, 1};
        check(sv.prompt_scripts(ids, 3) == (kScriptCyrillic | kScriptLatin), "do not join across text, end or invalid ids");
    }
    const int64_t cut[] = {0};   // an ASCII letter beside a split character still counts as Latin
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, cut, 1);
    check(!g.on, "ban-latin sees Latin in a token that ends partway through a character");
    // Rebuilding from the grammar vocabulary must drop cached penalties and end-token fragments.
    auto old = sv.bias(kScriptCyrillic, false);
    check((*old)[1] < 0, "original vocabulary penalty");
    sv.build(grammar::Vocab({"\xD0", "\xAF", "\xD0"}, {2}));
    check(sv.prompt_scripts(mix, 2) == kScriptCyrillic, "grammar vocabulary split pair");
    const int64_t end[] = {2, 1};
    check(sv.prompt_scripts(end, 2) == 0, "end token cannot start a character");
    const auto fresh = sv.bias(kScriptCyrillic, false);
    check(fresh->size() == 3 && (*fresh)[1] == 0 && (*old)[1] < 0, "rebuilt vocabulary has a fresh bias cache");
}

void test_decode_pack_bytes() {
    const std::string vj = R"({"hello":0,"填充":1,"<|end|>":2})";
    const std::string tj = "[1,1,3]";
    std::vector<std::string> bytes;
    grammar::PackVocab markers;
    std::string err;
    check(grammar::decode_pack_bytes(vj, tj, 3, {2}, bytes, markers, err), "decode_pack_bytes succeeds");
    ScriptVocab sv;
    sv.build(bytes, {2});
    check(sv.token_script(0) == kScriptLatin && (sv.token_script(1) & kScriptCJK) != 0 && sv.token_script(2) == 0,
          "decode_pack_bytes -> ScriptVocab classifies tokens and ignores control/EOS");
}

void test_vocab_and_guard() {
    // 0: "hello", 1: "Füllung", 2: "填充" (CJK), 3: "처리" (Hangul), 4: "あ" (Kana),
    // 5: "Привет" (Cyrillic), 6: "中あ" (CJK|Kana), 7: "填充" (EOS)
    std::vector<std::string> bytes = {"hello", "Füllung", "填充", "처리", "あ", "Привет", "中あ", "填充"};
    std::vector<int32_t> ends = {7};
    ScriptVocab sv;
    sv.build(bytes, ends);
    check(!sv.empty() && sv.size() == 8, "ScriptVocab size");

    const int64_t de_prompt[] = {0, 1};
    const int64_t zh_prompt[] = {0, 2};
    const int64_t ko_prompt[] = {0, 3};
    const int64_t ja_prompt[] = {0, 4};
    const int64_t ru_prompt[] = {0, 5};

    // Soft, hard, and combined_bias
    const auto soft = sv.bias(kAllGuardedScripts, false);
    const auto hard = sv.bias(kScriptCJK | kScriptHangul, true);
    check((*soft)[0] == 0.0f && (*soft)[2] == -10.0f && (*soft)[3] == -10.0f && (*soft)[5] == -10.0f, "soft bias");
    check((*hard)[0] == 0.0f && std::isinf((*hard)[2]) && (*hard)[2] < 0.0f && (*hard)[5] == 0.0f, "hard bias");

    std::vector<float> req_bias(8, 0.0f);
    req_bias[1] = 2.5f;
    req_bias[2] = 1.0f;
    std::vector<float> comb;
    sv.combined_bias(req_bias, kScriptCJK, false, comb);
    check(comb[1] == 2.5f && comb[2] == -9.0f && comb[3] == 0.0f, "combined_bias preserves req_bias and adds penalty");

    // Per-script prompt tracking
    ScriptGuard g;
    g.begin(CommonOptions::ScriptFilter::off, &sv, de_prompt, 2);
    check(!g.on, "off disables guard");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    check(g.on && !g.hard_ban && g.banned_mask == kAllGuardedScripts, "Latin prompt guards all non-Latin scripts");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ko_prompt, 2);
    check(g.on && (g.banned_mask & kScriptHangul) == 0 && (g.banned_mask & kScriptCJK) != 0,
          "Korean prompt allows Hangul while still guarding CJK");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ja_prompt, 2);
    check(g.on && (g.banned_mask & (kScriptKana | kScriptCJK)) == 0 && (g.banned_mask & kScriptHangul) != 0,
          "Japanese prompt allows Kana+CJK while guarding Hangul");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, zh_prompt, 2);
    check(g.on && (g.banned_mask & kScriptCJK) == 0 && (g.banned_mask & kScriptHangul) != 0,
          "Chinese prompt allows CJK while guarding Hangul");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ru_prompt, 2);
    check(g.on && (g.banned_mask & kScriptCyrillic) == 0 && (g.banned_mask & kScriptCJK) != 0,
          "Russian prompt allows Cyrillic while guarding CJK");

    g.begin(CommonOptions::ScriptFilter::ban_cjk, &sv, zh_prompt, 2);
    check(g.on && g.hard_ban && g.banned_mask == (kScriptCJK | kScriptHangul), "ban-cjk stays on even with CJK prompt");

    // EOS before trailing banned token: must NOT resample
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_eos[] = {0, 7, 2};
    int emit_a = 2, a = 2, calls = 0;
    const std::vector<int64_t> eos = {7};
    const std::vector<float> no_bias;
    check(g.check_window(&sv, out_eos, 0, emit_a, a, 3, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "EOS stops scan before trailing leak");
    check(calls == 0 && emit_a == 2, "no resample after EOS");

    // max_emit boundary: token at index >= max_emit is ignored
    int32_t out_max[] = {0, 2};
    emit_a = 1; a = 1;
    check(g.check_window(&sv, out_max, 0, emit_a, a, 1, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "max_emit=1 ignores index 1");
    check(calls == 0, "no resample past max_emit");

    // Realistic masked resampler: returns a non-banned token (tok = 0, Latin).
    // Isolated single-token leak: suppressed and does NOT unlock.
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_l1[] = {2};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_l1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && out_l1[0] == 0 && g.last_hit_pos[0] == 0 && (g.banned_mask & kScriptCJK) != 0,
          "1st leak is resampled to Latin, records original hit pos, does NOT unlock");

    // A second leak far later (> kUnlockWindowTokens) must NOT unlock.
    int32_t out_far[20] = {};
    out_far[18] = 2;
    emit_a = 18; a = 18;
    g.check_window(&sv, out_far, 0, emit_a, a, 19, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && (g.banned_mask & kScriptCJK) != 0, "distant leak resets window and stays guarded");

    // A 2nd original-token hit within kUnlockWindowTokens (even with Latin/space tokens between) unlocks and keeps tok!
    int32_t out_trans[] = {0, 0, 2};
    emit_a = 2; a = 2;
    g.check_window(&sv, out_trans, 0, emit_a, a, 3, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && out_trans[2] == 2 && (g.banned_mask & kScriptCJK) == 0,
          "2nd original CJK hit within window unlocks CJK without resampling");

    // Multi-script token (CJK|Kana) within window unlocks remaining script (Kana) cleanly
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_m1[] = {6};  // CJK | Kana
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_m1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && g.last_hit_pos[0] == 0 && g.last_hit_pos[2] == 0,
          "multi-script token records both CJK and Kana hits");

    int32_t out_m2[] = {2};  // CJK only
    emit_a = 0; a = 0;
    g.check_window(&sv, out_m2, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && (g.banned_mask & kScriptCJK) == 0 && (g.banned_mask & kScriptKana) != 0,
          "2nd CJK hit unlocks CJK while keeping Kana guarded");

    // Hard ban (ban-cjk) NEVER unlocks even on repeated hits
    g.begin(CommonOptions::ScriptFilter::ban_cjk, &sv, zh_prompt, 2);
    int32_t out_h1[] = {2};
    int32_t out_h2[] = {2};
    emit_a = 0; a = 0;
    g.check_window(&sv, out_h1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 0; return true; });
    emit_a = 0; a = 0;
    g.check_window(&sv, out_h2, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 0; return true; });
    check(g.on && (g.banned_mask & kScriptCJK) != 0, "ban-cjk stays locked on repeated hits");

    // Multi-token window: token 0 unlocks Cyrillic, token 1 (CJK leak) must still be caught and resampled!
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_ru1[] = {5};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_ru1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    int32_t out_mix[] = {5, 2};  // 5 unlocks Cyrillic, 2 is still-banned CJK in same window
    emit_a = 1; a = 1;
    g.check_window(&sv, out_mix, 0, emit_a, a, 2, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && out_mix[0] == 5 && out_mix[1] == 0 && emit_a == 1 && (g.banned_mask & kScriptCyrillic) == 0 &&
              (g.banned_mask & kScriptCJK) != 0,
          "unlocking one script in a multi-token window continues scanning remaining tokens");

    CommonOptions::ScriptFilter mode{};
    uint16_t extra = 0;
    check(parse_script_filter("auto+hangul+cjk", mode, extra), "explicit output scripts");
    g.begin(mode, &sv, de_prompt, 2, extra);
    check((g.banned_mask & (kScriptCJK | kScriptHangul)) == 0 && (g.banned_mask & kScriptKana),
          "only requested scripts unlocked");
    check(parse_script_filter("auto+kana", mode, extra), "kana allowed");
    g.begin(mode, &sv, de_prompt, 2, extra);
    check((g.banned_mask & (kScriptCJK | kScriptKana)) == 0 && (g.banned_mask & kScriptHangul),
          "kana includes kanji without leaking previous allow list");
    check(parse_script_filter("auto", mode, extra) && extra == 0, "request reset");
    for (auto bad : {"auto+", "auto++kana", "off+cjk", "ban-cjk+cjk", "auto+cjk+cjk", "auto+other"})
        check(!parse_script_filter(bad, mode, extra), "invalid script selection");

    // extra_allowed (e.g. system turn) unlocks that script; Greek math is not in kAllGuardedScripts
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2, kScriptCyrillic);
    check((g.banned_mask & kScriptCyrillic) == 0 && (g.banned_mask & kScriptGreek) == 0,
          "extra_allowed allows system-turn script and Greek is excluded from default auto-ban");
}

void test_only_korean() {
    ScriptVocab sv;
    const std::vector<std::string> pieces = {"한국어", " word", "TV", "일상", "", "中", "<tool_call>", "か"};
    sv.build(pieces, {}, 4);
    ScriptGuard g;
    const auto run = [&](std::vector<int64_t> user, std::vector<int32_t> picks) {   // the picks after redraws, a miss a window
        g.begin(CommonOptions::ScriptFilter::only_ko, &sv, user.data(), user.size());
        g.korean_turn(sv, user.data(), user.size(), true);
        for (size_t at = 0; at < picks.size();) {
            int a = (int) (picks.size() - at) - 1, emit = a;
            check(g.check_window(&sv, picks.data() + at, 0, emit, a, 32, {}, {},
                  [&](int, const std::vector<float>& bias, int32_t& token) {
                      if (std::isinf(bias[1])) token = 3;
                      return true;
                  }), "scan");
            g.settle_prose(sv, picks.data() + at, 0, emit);
            at += (size_t) emit + 1;
        }
        return picks;
    };
    using V = std::vector<int32_t>;
    check(run({0}, {1, 1, 4, 1, 5, 7, 0, 1, 1, 2}) == V{1, 1, 4, 3, 3, 3, 0, 3, 3, 3}, "every foreign pick after thinking, from the first, however often");
    check(run({0}, {4, 0, 6, 1, 1}) == V{4, 0, 6, 1, 1}, "a call's own words stay");
    check(run({0, 1}, {4, 0, 1, 1}) == V{4, 0, 1, 1}, "a turn with Latin words is answered freely");
}

void test_korean_prose() {
    using Filter = CommonOptions::ScriptFilter;
    Filter mode{};
    uint16_t extra = 0;
    check(parse_script_filter("auto-ko", mode, extra) && mode == Filter::auto_ko && !extra,
          "Korean prose is opt-in");
    check(!parse_script_filter("auto-ko+cjk", mode, extra), "invalid Korean mode suffix");
    check(parse_script_filter("only-ko", mode, extra) && mode == Filter::only_ko && !extra, "Korean alone is a mode of its own");
    ScriptVocab sv;
    const std::vector<std::string> pieces = {"한국어", " word", "TV", "일상", "", "中", "é", "x", "<tool_call>", "`", "."};
    sv.build(pieces, {}, 4);
    ScriptGuard g;
    auto start = [&](std::vector<int64_t> user) {
        g.begin(Filter::auto_ko, &sv, user.data(), user.size());
        g.korean_turn(sv, user.data(), user.size());
    };
    auto scan = [&](std::vector<int32_t> picks, int expected, int cap = 32) {
        int a = (int) picks.size() - 1, emit = a, seen = -1;
        check(g.check_window(&sv, picks.data(), 0, emit, a, cap, {}, {},
              [&](int i, const std::vector<float>& bias, int32_t& token) {
                  seen = i;
                  check(bias[1] == -5 && bias[6] == -5 && bias[5] == -10, "combine word and script penalties");
                  check(bias[0] == 0 && bias[2] == 0 && bias[7] == 0, "keep Hangul, acronyms and single letters");
                  token = 3;
                  return true;
              }), "scan Korean window");
        check(seen == expected, "redraw only after thinking and Korean text");
        if (expected >= 0) check(emit == seen && a == seen && picks[seen] == 3, "truncate verified suffix");
    };
    start({0});
    scan({1, 3, 1, 4, 0, 1, 8}, 5);
    scan({2, 7, 6}, 2);
    scan({8, 1}, -1);
    start({0});
    scan({4, 1, 0, 1}, -1);   // the answer starts in English
    start({0, 7});
    scan({4, 0, 1}, -1);
    start({0, 5});
    scan({4, 0, 1}, -1);
    start({0});
    scan({4, 0, 9, 1}, -1);
    start({0});
    scan({0, 4}, -1, 1);      // unseen closing token
    scan({0, 1}, -1);
    const int64_t ko[] = {0};
    g.begin(Filter::auto_mode, &sv, ko, 1);
    scan({4, 0, 1}, -1);
    const int64_t reply[] = {1, 4, 0, 8};
    start({0});
    g.resume_prose(sv, reply, 1);    // still thinking
    scan({1}, -1);
    start({0});
    g.resume_prose(sv, reply, 2);    // budget closer appended by the server
    scan({0, 1}, 1);
    start({0});
    g.resume_prose(sv, reply, 3);    // resumed after Korean text
    scan({1}, 0);
    start({0});
    g.resume_prose(sv, reply, 4);    // entered tool markup
    scan({0, 1}, -1);
    start({0, 1});
    g.resume_prose(sv, reply, 3);
    scan({1}, -1);
    // Thinking disabled: the reply header in the prompt already holds the closed empty block.
    const int64_t header[] = {8, 10, 4, 10};
    start({0});
    g.resume_prose(sv, header, 4);
    scan({0, 1}, 1);
    start({0});
    g.resume_prose(sv, header, 2);   // header without a closer keeps thinking
    scan({0, 1}, -1);
    // Redraws: the prose state follows the picks the window emits.
    const auto window = [&](std::vector<int32_t> picks, int32_t redrawn, int last = -1) {
        int a = (int) picks.size() - 1, emit = a, seen = -1;
        check(g.check_window(&sv, picks.data(), 0, emit, a, 32, {}, {},
              [&](int i, const std::vector<float>&, int32_t& token) { seen = i; token = redrawn; return true; }),
              "check a window");
        g.settle_prose(sv, picks.data(), 0, last < 0 ? emit : last);   // `last`: the grammar ended the window earlier
        return seen;
    };
    start({0});
    check(window({4, 0, 1}, 9) == 2, "a Latin word is drawn again");
    check(window({1}, 3) == -1, "a redrawn backtick starts code");
    start({0});
    check(window({4, 5}, 0) == 1, "a Han pick is drawn again before any prose");
    check(window({1}, 3) == 0, "a redrawn Hangul pick starts the prose");
    start({0});
    check(window({4, 0, 9}, 3, 1) == -1 && window({1}, 3) == 0, "a backtick the grammar dropped does not start code");
    start({0});
    check(window({4, 0}, 3, 0) == -1 && window({1}, 3) == -1, "Hangul the grammar dropped does not start the prose");
    start({0});
    check(window({4, 0, 9}, 3) == -1 && window({3}, 3) == -1 && window({1}, 3) == -1, "code stays code in later windows");
    sv.build(pieces, {});
    start({0});
    scan({4, 0, 1}, -1);

    // Part of a character is no Latin letter. E3 85 | 82 is a Hangul letter split over two tokens.
    sv.build({"한국어", "\xe3\x85", "\x82", "\xc3", "\xa9", "é", " word", "", "é\xe3\x85"}, {}, 7);
    start({0});
    g.resume_prose(sv, std::array<int64_t, 2>{7, 0}.data(), 2);
    const auto b = sv.bias(g.banned_mask, false);
    check((*b)[1] == 0 && (*b)[2] == 0 && (*b)[3] == 0 && (*b)[4] == 0, "partial characters carry no Latin penalty");
    check((*b)[5] == -5 && (*b)[6] == -5 && (*b)[8] == -5, "whole Latin letters keep theirs");
}

void test_ban_latin() {
    // 0: "hello" (Latin), 1: "Привет" (Cyrillic), 2: "`", 3: "```", 4: "```json", 5: "мир" (EOS)
    std::vector<std::string> bytes = {"hello", "Привет", "`", "```", "```json", "мир"};
    std::vector<int32_t> ends = {5};
    ScriptVocab sv;
    sv.build(bytes, ends);
    check(sv.token_script(0) == kScriptLatin && (sv.token_marks(0) & ScriptVocab::kMarkTick) == 0,
          "Latin token has no code mark");
    check((sv.token_marks(2) & ScriptVocab::kMarkTick) != 0 && (sv.token_marks(3) & ScriptVocab::kMarkFence) != 0 &&
              (sv.token_marks(4) & ScriptVocab::kMarkFence) != 0,
          "backtick and fence tokens carry their marks");

    const std::vector<int64_t> eos = {5};
    const std::vector<float> no_bias;
    const int64_t ru_prompt[] = {1};
    const int64_t en_prompt[] = {0};
    int emit_a = 0, a = 0, calls = 0;

    ScriptGuard g;
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    check(g.on && !g.hard_ban && g.banned_mask == kScriptLatin, "ban-latin guards Latin only when the user turn is Cyrillic");

    // auto never guards Latin
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ru_prompt, 1);
    check((g.banned_mask & kScriptLatin) == 0, "auto leaves Latin out of the guarded set");

    // A plain Latin word is resampled to a non-Latin token.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out1[] = {0};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out1[0] == 1, "plain Latin word is resampled");

    // Fenced code: Latin inside the fence is kept; Latin after the closing fence is resampled.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out2[] = {4, 0, 3, 0};  // ```json, hello, ```, hello
    emit_a = 3; a = 3; calls = 0;
    g.check_window(&sv, out2, 0, emit_a, a, 4, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out2[1] == 0 && out2[3] == 1, "Latin inside a fence is kept; after the fence it is resampled");

    // Inline code span: the same with one backtick each way.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out3[] = {2, 0, 2, 0};  // `, hello, `, hello
    emit_a = 3; a = 3; calls = 0;
    g.check_window(&sv, out3, 0, emit_a, a, 4, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out3[1] == 0 && out3[3] == 1, "Latin inside inline code is kept; outside it is resampled");

    // A last user turn with Latin turns the mode off; Latin only in the system turn does not.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, en_prompt, 1);
    check(!g.on, "ban-latin is off when the last user turn has Latin");
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1, kScriptLatin);
    check(g.on, "Latin in the system turn does not turn ban-latin off");
}

}  // namespace

int main() {
    test_defaults();
    test_only_korean();
    test_korean_prose();
    test_classify();
    test_byte_fallback();
    test_split_prompt();
    test_decode_pack_bytes();
    test_vocab_and_guard();
    test_ban_latin();
    if (g_fail == 0) std::printf("script_guard_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
