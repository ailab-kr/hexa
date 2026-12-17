# Korean chat delivery and DFlash2 verification

The 220 visible tokens/s target remains open. The [adaptive Korean policy](qwen4-adaptive-ko.md)
and the existing drafting defaults stay unchanged. The new counters separate a change
in proposal quality from a change in the number of proposals.

## Full check

This local QuantumAI backend used Codex over WebSocket and one RTX 5070 Ti
16 GB with 32 GB host RAM under WSL2. We used Qwen4-35B-A3B NVFP4 with
INT8 KV, a 393,216-token context, DFlash2, spec 8, 6,566 expert slots,
20 workers, temperature 0, seed 97, auto-ko and the adaptive policy above.
The baseline used `request_tiers=1,cum_scale=1.10,kv_replay_mib=640`.
The candidate added `gu_rows2=1`, the two-row gate/up option for eligible
small NVFP4 windows. We measured the configuration. There is no per-kernel
dispatch trace. All runs used the same native executable (SHA-256
`5fd6e83b188bfeda3d2a5571963861803f38c426aba0d3b5ade09e96ebcce54c`)
and app backend (`39bdb048a0ef`). This tests the local integration.
Browser rendering, remote network latency and model startup are outside the clock.

Each fresh start ran a separate uncached retrieval check with 392,679
input tokens, a warm control, the 44 chats, 78 further exact controls and
one story. Delivery divides all visible answer tokens by the sum of the
44 turn times. First text is the median. Profiling was enabled on both
sides. The sequential pairs share prompts and order, so these are repeated
observations on a tuning set.

| Run | Two rows | Delivery tok/s | First text ms | Total s | Verify ms per decoded token | Retrieval s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| U0 | Off | 197.93 | 231.4 | 85.98 | 3.6174 | 27.80 |
| U1 | On | 197.97 | 230.9 | 85.96 | 3.6184 | 27.84 |
| U2 | Off | 197.82 | 227.9 | 86.02 | 3.6229 | 27.71 |
| U3 | On | 197.63 | 230.9 | 86.10 | 3.6262 | 27.65 |

Pooled delivery was 197.87 tokens/s with the baseline and 197.80 with the candidate
(-0.04%). This does not establish a speedup. Each run matched P4 on all
124 output hashes, passed 76 of 79 exact controls and returned all retrieval values.

The [run totals](qwen4-draft-cost.tsv) include the shorter screens below.
The [per-turn records](qwen4-draft-turns.tsv) flag hash matches against P4.
We checked normalized inputs separately. U3 overlapped CPU tests only
after its timed chats, during the remaining quality checks.
The same three exact controls (103, 150, 156) failed with an extra Korean
syllable. Equality on these prompts cannot establish general accuracy.
The story contains 4,409 reported output tokens and 2,056 visible tokens.
The near-limit probe tests one retrieval task, separately from story generation.

## Which change helped

The following single screens use the first 12 chats after the warm control
without the long retrieval. They serve to reject weak candidates.
The first 12 of T0 also appear in its 44-chat row. Do not pool the two rows.
A changed answer needs independent grading. A change alone does not establish
a regression.

| Run | Change | Neural acceptance | Tokens/window | Verify ms/token | Delivery tok/s | Changed / 12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T0 | Baseline | 46.74% | 1.533 | 3.643 | 198.60 | 0 |
| T1 | cum_scale 1.35 | 50.83% | 1.493 | 3.703 | 195.31 | 12 |
| T2 | cum_scale 0.90 | 37.42% | 1.566 | 3.718 | 195.67 | 12 |
| T3 | spec 6 requested | 46.74% | 1.533 | 3.623 | 199.40 | 0 |
| T4 | Reduced vocabulary | 45.12% | 1.501 | 3.698 | 197.79 | 9 |
| T5 | gu_rows2 1 | 46.74% | 1.533 | 3.615 | 199.97 | 0 |
| T6 | hc_pf_next 1, head_pf 16 | 46.74% | 1.533 | 3.655 | 197.89 | 0 |
| T7 | Repeat baseline | 46.74% | 1.533 | 3.637 | 198.78 | 0 |
| T8 | commit_early 1 | 46.74% | 1.533 | 3.639 | 198.62 | 0 |
| T9 | mid_rec_flags 1 | 46.74% | 1.533 | 3.640 | 198.71 | 0 |
| TA | gu_rows2 1, commit_early 1 | 46.74% | 1.533 | 3.643 | 198.37 | 0 |

The narrower list kept 15,181 of 47,039 entries, including Hangul, low
token IDs, byte fragments and the vocabulary tail. It cut mean post-verify
time from 0.969 to 0.903 ms, but also reduced tokens per window.
The stricter confidence threshold raised neural acceptance and slowed delivery.
The looser threshold increased tokens per window at a higher cost per decoded
token. T3 requested spec 6 but the native draft log still reported S=8.
We draw no conclusion about a six-row kernel from that run.

## Where the remaining time goes

On U2, 6,242 of 13,271 neural proposals were accepted (47.03%).
Including 95 lookup or grammar windows gives 6,353 of 13,654 (46.53%).
All 11,554 windows emitted 17,907 engine tokens. The service added
462 tokens across 42 reasoning closures. This explains why the
reported 232.71 tokens/s becomes 226.86 engine tokens/s when the
inserted tokens are excluded, before accounting for reasoning and
end-to-end overhead.

Of 11,088 eligible answer windows, 4,308 offered nothing and 3,310
rejected the first proposal. Together they emitted one token each in
68.7% of windows. Only 1,251 windows accepted at least two proposals.
These counts include lookup and grammar. The [width breakdown](qwen4-draft-width.tsv)
excludes each pass's initial and terminal windows and any that straddle
the reasoning boundary. Width includes one mandatory token.

At 17,017 visible tokens, 220 tokens/s allows 77.35 seconds. U2 needed
about 8.67 seconds less. Holding every other cost and all outputs fixed
would require a 13.4% reduction in the 64.88 seconds of timed verification.
Alternatively, at unchanged mean window cost and fixed overhead, the
required yield is about 1.75 decoded tokens per window, up from 1.55.
These are budget estimates. Wider windows also cost more. Verification
uses a host timer around the call including waits. It cannot isolate GPU
kernel execution time.

To choose the next experiment, measure the first two draft candidates
on a separate set, including currently skipped positions. Compare their
matches against fixed target tokens and charge the measured cost of each
width. The current trace cannot tell whether a skipped candidate would
have matched.

## Counter checks

Use the [serial draft log procedure](fast-replay.md) on a dedicated server.
U2 and U3 use the new pass counters and the corrected admission count.
A resumed answer at item 1011 used 96 and 583 decoded tokens. The first
server counted 480 windows. The native trace recorded 481, including the
first token emitted before the slot took over. The fix carries that
admission window into the request total.

For the earlier runs we explicitly reconstructed that one count from
decoded tokens minus accepted drafts and checked the native rows.
For T0 through T9 we also reconstructed pass boundaries from known caps
and exact token gaps. TA, U0 and U1 reported the two pass lengths directly.
The shipped analyzer rejects inconsistent counts. It never applies the
retrospective correction. Wall-clock delivery and answer hashes do not
depend on the reconstructed counters.
