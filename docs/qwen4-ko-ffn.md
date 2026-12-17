# Korean two-token training on the final DFlash2 block

## Experiment

We updated the last block's feed-forward residual convolution in an
isolated research build. Its two 2,048-element taps weight the current
and previous projected rows. All other parameters, including the target
model, were fixed. The local loader installed the 4,096 trained values
at startup and read them back from device memory for byte comparison.
No experimental loader, checkpoints, private text or token IDs ship here.

We collected activations on the native decoder from 56 Korean prompts
whose normalized texts were distinct from the app questions. One comparison
request reported completion without a text answer. We excluded it before
training and did not count it as a success. The split was 30 training
prompts (7,863 positions), ten development prompts (2,151) and 15 historical
comparison prompts (3,790). We used ordinary body positions in the final
pass with room for two targets before its last token. Consecutive positions
can overlap. This is a diagnostic on previously used prompts.

We reconstructed changes to the residual before RMS normalization using
the cached projection rows. We rounded the weights and normalized hidden
states to BF16 in the forward pass with straight-through gradients. We
replayed the original top 16 candidates at each position with the original
transition scores, selecting the second candidate given the predicted first.
The baseline reproduced all recorded first and second picks. A correct pair
means both match the next two target IDs on that trace, including positions
where scheduling did not offer two proposals. Live verification can change
the shortlist, selector state and subsequent windows.

- **First** used first-position cross entropy on available targets.
- **Pair** added second-position cross entropy conditioned on the true first
  token and 0.8 times one minus the joint probability for available pairs.
  Both fixed-list recipes used AdamW with learning rate 0.003, batch size
  384, seed 1217 and a mean squared displacement penalty of 0.8. We selected
  the highest sum of first and pair hits on the development split among
  epochs 1, 2, 4, 8 and 12. The unchanged baseline was kept separately.

| Fixed-list replay | Epoch | Development first | Development pair | Comparison first | Comparison pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 747 | 306 | 1,362 | 529 |
| First | 8 | 746 | 305 | 1,359 | 526 |
| Pair | 1 | 743 | 305 | 1,362 | 526 |
| Wide | 1 | 743 | 303 | 1,362 | 528 |

**Wide** used all mapped draft rows per request for training, with
a cached first-position transition score and raw second logits at weight
0.6 when both targets were present in the map. It used batch size 256
and learning rate 0.002. The same fixed-list development score chose
one of six epochs. Recomputing top 16 from the changed hidden states
with the original first transition scores gave 1,361 first hits. These
offline approximations do not replace a native run.

## Where pairs fail

Both true tokens were available in the draft vocabulary at 3,738 of
3,790 comparison positions. Both reached the raw top 16 at 1,230
positions, unchanged with Wide. The number of positions with the first
token in the top 16 increased from 2,342 to 2,346. The extra coverage
did not yield more consecutive hits.

| Original predictions | First token | Second given a correct first |
| --- | ---: | ---: |
| Positions | 3,790 | 1,362 |
| Correct | 1,362 | 529 |
| Target outside the top 16 | 1,448 | 553 |
| Target in the top 16, wrong selection | 980 | 280 |

Of the 833 second-position failures after a correct first, 553 (66.4%)
were missing from the second shortlist. Reordering that shortlist alone
cannot recover them. Investigate conditioning the second hidden state on
the predicted first token before pruning, then measure the extra cost.
These shares describe specific saved windows. Changing the draft also
changes which windows the model encounters.

## QuantumAI screening protocol

The [app setup](qwen4-first-probe.md) used Qwen4-35B-A3B NVFP4,
DFlash2 width 8, INT8 KV, 393,216 maximum context, adaptive Korean
reasoning and 6,566 expert slots on one RTX 5070 Ti (300 W limit).
Python service revision e124d44af used the same native binary for all
variants, based on be53273fa with the first-candidate probe and a local
weight loader. Local WebSocket backend SHA-256 starts with 39bdb048a0ef.
The test replayed the first 12 chats after a warm control, starting a
fresh server for each run with temperature 0 and seed 97. We checked
normalized inputs and original output hashes. The [run records](qwen4-ko-ffn.tsv)
give the order and totals. For delivery divide total visible tokens by
total turn seconds. This includes waiting for text and excludes model
loading, remote networking and browser rendering. For the two neural
rates use [eligible answer windows](evaluation.md) and logged window time.

| Weights | Matching per run | Delivery tok/s | Two or more per logged second | Draft tokens accepted per logged second |
| --- | ---: | ---: | ---: | ---: |
| Base | 12/12 and 12/12 | 196.57 | 15.66 | 76.50 |
| First | 1/12 and 1/12 | 191.50 | 13.68 | 69.79 |
| Pair | 3/12 and 3/12 | 193.28 | 14.62 | 72.74 |
| Wide | 2/12 and 2/12 | 194.00 | 14.90 | 72.75 |

Each variant repeated its own 12 outputs exactly. We verified all eight
sets of neural counts and logged times with a separate per-pass tally.
All three trained variants changed the answers and failed the 12-chat
replay screen. We inspected changed examples and saw changes to wording
and content. A changed hash alone does not establish a wrong answer.
No variant advanced to the 44-chat performance, 79-answer correctness,
long story and near-limit retrieval checks. We retained the existing weights.
This fixed-order screening experiment cannot resolve small speed differences.

As a cross-check, reanalyzing the two archived 44-chat baseline logs
[X0 and X1](qwen4-first-probe.md) found 1,230 windows accepting at
least two neural drafts among 10,996 eligible non-lookup, non-grammar
answer windows per run. That is 16.88 and 16.94 such windows per logged
second. The 1,230 count here is unrelated to the fixed-list coverage
count above.

## SHA-256 fingerprints

The filenames denote local arrays of 4,096 little-endian FP32 values
rounded to BF16 precision. The arrays and lab binary remain local.

```text
efddf568712ce2b806a93ba243ad78c3ffdfbe246f3ac8afc556596f82928d45  basalt
c245516d47495ddb9eb23be6e50913f497e6eb2eb07252d40bae70613fcec55c  base.bin
7fd884475de9003fa3b14ba13c86d5899891060cc6d099e99a5126d938045115  first.bin
d49ae5e77cef8f542692a1e4404ea0b38e64a09db7055a19d6b2b8738a91eb22  pair.bin
a8e1b923b7f412d3570e1994bb89dcd76a4817b521bc3cfe08933b59608bdeac  wide.bin
```
