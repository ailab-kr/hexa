# Korean DFlash2 scheduling with a separate acceptance predictor

Keep the current policy. The new predictor improved probability estimates on
historical continuations. Neither scheduling variant cleared the live screen
for baseline text equality and a 3% delivery gain. The shipped change is
measurement only. See [run totals](qwen4-ko-policy.tsv) and the
[evaluator](evaluation.md).

## Prediction experiment

We used the same private Korean draft traces as the [projection study](qwen4-ko-projection.md).
Each position starts with seven proposed IDs and scores in a final-pass answer.
We excluded lookup, forced and grammar windows, truncated tails and an empty
response. Four of 13,627 positions disagreed with the recorded accepted
count after clipping the matching prefix to the number of actual offers.
We excluded those four. A matching future continuation is a proxy for untested
drafts. Changing verification width can change later model outputs.

Training, epoch selection and historical comparison used disjoint questions
(30/10/15) and 7,761/2,120/3,742 windows. The last 15 have appeared in earlier
studies. The separate network saw only seven draft scores and candidate
features available before verification. For each score p we used p − 0.5,
a quarter of its logit after clipping to [0.001, 0.999], and five tokenizer
flags (Hangul, leading space, multiple trimmed characters, initial
punctuation or symbol, replacement character).

The 49 → 16 tanh → 7 network adds 0.85 times each clipped input logit to
its output. Each binary loss is active only if all earlier candidates matched.
We normalized by the active count per batch. Multiplying successive sigmoid
probabilities gives the predicted probability of each prefix. We used CPU
AdamW (seed 820, learning rate 0.008, weight decay 0.03, batches of 256) and
selected epoch 19 of 32 by development Brier score. Both language models
stayed frozen.

| Historical comparison | DFlash2 bin products | Learned | Observed |
|---|---:|---:|---:|
| First match | 53.32% | 35.91% | 35.65% |
| First two match | 28.80% | 13.27% | 13.82% |
| First Brier ↓ | 0.199100 | 0.157179 | |
| First two Brier ↓ | 0.108671 | 0.075181 | |
| Mean Brier across seven prefixes ↓ | 0.061672 | 0.045245 | |

All 15 questions improved on mean squared probability error. The 95%
interval for the pooled change was −0.01829 to −0.01470 over 20,000
question-level bootstrap draws (seed 820). Overlapping windows are dependent.
Calibration on these positions cannot establish future speed or accuracy.

## Width selection

- **release** uses the existing adaptive cumulative policy.
- **calib** keeps each prefix with learned probability at least 0.35.
  This replaces the adaptive threshold too.
- **cost** maximizes (1 + sum of prefix probabilities offered) divided by
  estimated window milliseconds, favoring shorter ties. Width includes
  one mandatory token. The cost table adds 1.003 ms median non-verification
  time from a separate instrumented X0 app run to each training-width median
  verification time. This avoids using activation capture overhead. The
  resulting widths 1 through 8 cost 5.911, 6.501, 7.0205, 7.0665, 7.678,
  8.452, 8.952 and 9.287 ms. Training counts were 3,279, 2,613, 954,
  452, 215, 131, 68 and 49. The table is hardware and workload specific.
  Timing covers host waits. Width selection and expert placement can bias it.

The isolated C++ rule agreed with Python for both variants on all 13,623
input rows at cap eight. Applying the new costs to the original positions
projected just 1.26% higher throughput for cost. That calculation holds
positions fixed and omits application delays. It is not a live benchmark.

## Local QuantumAI screen

One RTX 5070 Ti 16 GB under WSL2 with 32 GB host RAM, Qwen4-35B-A3B NVFP4,
INT8 KV, 393,216 configured context, 6,566 expert slots, DFlash2 width eight,
seed 97, greedy, [adaptive budgets](qwen4-adaptive-ko.md) and auto-ko.
We used the local QuantumAI WebSocket backend 39bdb048a0ef, service 561f01bab
and native be53273fa with the first-candidate probe. The two lab builds
inserted a host rule on ordinary seven-draft single-slot windows before
grammar refinement. The existing bounds, refinement and target checks stayed
in place. The rule applied during reasoning too, although trained on answers.

We ran 12 chats after a warm control on each fresh start in forward and
reverse order. Two extra preflight runs between AC0 and BC1 were excluded.
Their guard check disabled scheduling. We confirmed active decisions in the
replacement builds, reconciled every pass, checked normalized inputs and
recomputed the new neural width metrics independently from the window logs.

Width, emitted tokens per window, windows accepting at least two drafts per
run and verification ms per emitted token use eligible neural answer windows.
Delivery pools visible retokenized answers over request time including the
initial wait, excluding model startup, remote networking and browser rendering.
First text is the median across questions after averaging both runs per
question. Match is exact answer equality to the reference. Repeat compares
two runs of the same variant.

| Variant | Width | Tokens/window | Pairs/run | Verify ms/token | Delivery tok/s | First ms | Match | Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| release | 2.097 | 1.503 | 317 | 3.740 | 195.81 | 239.3 | 24/24 | 12/12 |
| calib | 1.576 | 1.375 | 231 | 3.897 | 187.52 | 252.7 | 0/24 | 12/12 |
| cost | 2.541 | 1.520 | 300 | 3.822 | 192.07 | 238.7 | 0/24 | 12/12 |

Calib offered too few second drafts. Cost recovered opportunities but
accepted fewer pairs than release. Its higher yield per window failed to
cover the extra verification work per emitted token. These are associations
on different output trajectories. Two repeats measure short-run consistency
and cannot establish a ranking at small speed differences.

No new policy advanced to the 44 chats, 79 literal controls, story or near-limit
retrieval. A text mismatch does not establish a factual error. The previous
[full validation](qwen4-adaptive-ko.md) applies to the retained policy.
Revisit scheduling if a better draft generator or a cheaper verifier materially
changes the cost and yield tradeoff.

## Local build fingerprints

SHA-256 of the three executables and the predictor header, including the
cost table and vocabulary flags.

```text
543791be063352650e40a137773349279587d216a34be2014f16b6d9124d04e0  first/release/basalt
20758fed14c2b87907f78c38bad1a3782c437591958610f34512d30055350ecf  first/calibB/basalt
9bb3cc5eb41e69306c4bfd682385d8e82b418ff6b002f112610aa436cbc2247f  first/costB/basalt
38d7de16df3d3647f0cc227b458d295c193d071498d21bfad596b8b95ee9eb16  policy/params.h
```
