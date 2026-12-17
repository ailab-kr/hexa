# First-conditioned second proposals and a rank-eight selector update

Keep the existing Qwen4 draft weights and selection policy. The experimental
variants changed outputs on the live replay. The change to the evaluator
separates neural second-position opportunities from rejections. No experimental
kernel or learned weights are installed by this change.

## What changed in the lab

We used the [previous Korean split](qwen4-ko-ffn.md) and cached draft
activations. There were 7,863 training positions across 30 questions, 2,151
development positions across ten and 3,790 historical comparison positions
across 15. These overlapping positions are not independent. The comparison
questions have been used in earlier experiments.

- **Base** picks the first proposal and scores the next 16 raw candidates
  against that pick.
- **Cond** uses the predicted first token to score a larger pool before
  pruning the second position. The CUDA head has 48,128 mapped entries.
  It leaves 16 candidates for each of 12 groups in scratch. A lab kernel
  rescored these 192 entries using the selector's predecessor and successor
  embeddings and the projected hidden state. It retained the best 16 by
  conditional score and passed their original head logits to a second walk,
  applying the transition term once in that walk. This adds work even when
  verification later skips the second position.
- **Rank8** trains the internal 256 by 2,048 hidden projection of the
  DFlash2 candidate selector. We trained two factors with 18,432 parameters
  on GPU and folded their product into the BF16 matrix for inference.
  All other tensors in both models stayed fixed. The shared projection
  affects the first position too.
- **Both** uses the trained projection and the larger conditional pool.

Training used the original predicted first token, with second-token
cross entropy on correct first predictions whose successor was in the
pool. We penalized KL divergence from the original distributions on the
expanded second pool (weight 0.8) and original first list (weight 2).
We used AdamW, learning rates 0.00045 and 0.0004, weight decay 0.05,
batches of 256 and seed 1217. We ranked epochs 1, 2, 4, 8 and 12 by
first hits plus pair hits less 0.05 per changed first pick on development
questions. Epoch one won among trained candidates. The original baseline
had 306 pair hits on development and Both had 303.

## Fixed-position diagnostics

We recomputed the first pick for each variant. A pair counts only if
both predictions match the corresponding emitted targets. Coverage counts
positions with a correct first pick and the second target in the final
shortlist. It does not require the target to win or be sent to verification.

| Variant | First hits | Coverage | Pair hits | Gained | Lost | Paired 95% interval for change, percentage points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1,362 | 809 | 529 | – | – | – |
| Cond | 1,362 | 865 | 532 | 23 | 20 | −0.31 to +0.48 |
| Rank8 | 1,356 | 806 | 527 | 5 | 7 | −0.17 to +0.08 |
| Both | 1,356 | 860 | 533 | 27 | 23 | −0.30 to +0.53 |

All 23 Cond gains had the second target outside the original shortlist.
Twenty old successes were lost. The intervals resample whole questions
in pairs, pooling positions on each of 20,000 draws with seed 1217.
They all include zero. They do not estimate deployment throughput.

Only 968 positions originally offered at least two drafts. On those fixed
positions Base had 395 pair hits and Cond had 400. The other positions
are useful for studying missed opportunities, but do not count as real
accepted pairs. A different policy can change the positions reached.

## Checking the conditional shortlist

We ran the same CUDA shortlist kernel separately on the recorded hidden
states. With each projection, both the winning second candidate and the
unordered set of 16 retained IDs matched a tensor reference at all 3,790
positions. This checks the shortlist computation on supplied pools, not
the surrounding CUDA graph or the correctness of generated text.

With the original projection, the second winner stayed the same at 3,027
positions. Even there, 2,365 confidence values fell by more than one
percentage point. Across all positions the mean maximum softmax share
went from 60.27% to 52.95%. Replacing weak alternatives with stronger
ones can lower that share even when the best score stays fixed. This is a
reason to calibrate the scheduling signal separately from candidate rank.


## Local QuantumAI replay

The first eight [measurement records](qwen4-ko-projection.tsv) cover
the first 12 Korean chats from the earlier suite, after a warm control,
on each of eight fresh starts in forward then reverse order. This is
a short rejection screen on one RTX 5070 Ti (16 GB, 300 W limit) under
WSL2 with 32 GB host RAM. Qwen4-35B-A3B NVFP4 used 393,216 maximum
context, INT8 KV, 6,566 expert slots, DFlash2 width 8, temperature zero,
seed 97 and the [adaptive Korean policy](qwen4-adaptive-ko.md).
The service at 781202d58 used the local QuantumAI WebSocket backend
(39bdb048a0ef). The native test executable used be53273fa plus the
first-proposal probe and isolated research changes. We checked normalized
inputs, GPU weight readback, mode and logged counts per pass. No model
startup time, browser rendering or remote network delay is included.

The two extra **Fixed** runs (LR8 and LR9) were added after seeing the
initial results. They applied Cond with the original second confidence
restored after selection, even when the predicted token changed. This
isolates the scheduling signal imperfectly. It adds two device copies
and the restored score may describe another token. Keep this diagnostic
separate from the planned four-way comparison.

Each row pools two runs for rates. Counts and output matches are per
12-chat run. Checks count neural windows where the first draft was
accepted and a second was offered. Skips are first hits without a second
offer. Pairs count two or more consecutive acceptances. Pairs/s uses
the logged time of all eligible neural answer windows. Delivery divides
visible tokens by total turn time in seconds.

| Variant | Checks | Skips | Pairs | Pairs/check | Pairs/s | Delivery tok/s | Matching outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 514 | 410 | 317 | 61.67% | 15.55 | 195.21 | 12/12 |
| Cond | 496 | 516 | 327 | 65.93% | 14.95 | 194.93 | 1/12 |
| Rank8 | 478 | 436 | 296 | 61.92% | 14.45 | 191.37 | 1/12 |
| Both | 456 | 526 | 305 | 66.89% | 13.95 | 192.34 | 1/12 |
| Fixed | 529 | 433 | 312 | 58.98% | 14.74 | 193.18 | 4/12 |

The combined variant raised the conditional rate but accepted fewer pairs in more
logged time. The live model also changed answer length and subsequent
inputs to the drafter. We cannot attribute differences in wall time to
the kernel alone. All five settings reproduced their own outputs. Each
trained or expanded setting failed to reproduce the baseline. Sample
changes included wording and content. This is not evidence that every
changed answer is incorrect.

Restoring the old confidence increased second checks from 496 to 529
per run, but rejections rose from 169 to 217. Net pairs fell from 327
to 312. A follow-up should learn when a replacement beats the original
pick and estimate the incremental cost of verifying it.

No variant qualified for the 44-chat rate test, 79 exact controls, long
story and near-limit uncached retrieval. The existing model remains in
place.

## Lab fingerprints

SHA-256 of the primary and follow-up executables, BF16 matrices and rank-eight factors
stored locally, in that order.

```text
0980270a737e32b21155d069b0a0e5abfee8703290ee9846b52f9c8ace02c617  first/project/basalt
47d282eab2d4307dbc6a652b7498d56539e3e8f9dfc5877fc02f8fc4e16f3e00  first/fixed/basalt
0ce08f3fb49f87dc6278c9a6b1140299df11192714677896bf9f9eae82a787e6  orig.bf16
19897a14d0be2857ce7f7f46e24c4b4a3db5eac08b69165e376b3fd18bcb8178  lora.bf16
83bca6a1dd9f93f5b0ee07e2b8a2b2349eb29feb5aa2373f46a49efda8329b4c  rank8.pt
```
