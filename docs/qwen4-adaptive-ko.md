# Adaptive Korean reasoning on Qwen4

For low-effort Korean chat, the optional policy tries to save time before
the first visible text. It leaves both existing fixed caps unchanged
unless explicitly enabled. The test used these model-entry options:

```json
{
  "short-ko-budget-tokens": 96,
  "two-sentence-ko-budget-tokens": 16,
  "adaptive-ko-budget": true
}
```

The last two settings enable this experiment. The single-sentence cap
is independent. See the [matching rules](configuration/sampling.md#short-korean-chat).
The full 16-token allowance covers 21 chats with cues for explanations,
quantities, comparisons, planning or negative constraints. Another 21
receive eight tokens. One chat retains the single-sentence limit of 96
and one bypasses both. The closing text can add tokens. Qwen4 uses a
Korean close on eligible adaptive turns if it fits the usual reservation.
The rule uses keyword cues. It can misclassify requests and stays off by
default. Use explicit budgets for workloads requiring more thought.

## Local QuantumAI results

We used the [same model, binary, fixture and measurement definitions](qwen4-two-sentence.md)
as the earlier fixed-cap measurements. One RTX 5070 Ti 16 GB, 32 GB RAM,
WSL2, Qwen4-35B-A3B NVFP4, INT8 KV, DFlash2 spec 8, 393,216 context,
6,566 expert slots, 20 workers, temperature zero, seed 97, auto-ko and
request tier replay. No browser, remote network or model startup time
is included. Backend and normalized model inputs match. The service
changed during the experiment. P2 used the candidate on 91dd0d25b, P3 and P4
ported the same policy to the new continuation handler on 4eb7a62eb.
The native executable stayed fixed throughout. This comparison cannot
measure the speed of a newly compiled native engine.

The [numeric records](qwen4-adaptive-ko.tsv) use items 1000–1043 for
chat speed. Delivery divides all visible tokens by total turn seconds.
First text is the median per run. The last column counts the same Han,
kana and Cyrillic code points as the earlier study.

| Run | Policy | Delivery tok/s | First text ms | 44 turns s | Visible tokens | Characters flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C1 | Fixed 96 | 179.33 | 457.5 | 98.81 | 17720 | 9 |
| C2 | Fixed 96 | 181.57 | 456.6 | 97.59 | 17720 | 9 |
| K1 | Fixed 48 | 193.79 | 334.1 | 103.23 | 20005 | 2 |
| J1 | Fixed 16 | 203.52 | 241.3 | 99.43 | 20236 | 3 |
| J3 | Fixed 16, Korean close | 198.90 | 239.7 | 84.50 | 16807 | 3 |
| N3 | Adaptive, initial cues | 201.40 | 216.3 | 91.37 | 18402 | 2 |
| P1 | Added duration and quantity cues | 198.66 | 217.9 | 86.37 | 17158 | 0 |
| P2 | Added negative constraints | 197.39 | 230.2 | 86.21 | 17017 | 0 |
| P3 | Same policy on updated service | 198.02 | 230.0 | 85.94 | 17017 | 0 |
| P4 | Updated service repeat | 198.08 | 230.3 | 85.91 | 17017 | 0 |

J1 and J3 covered the first control and 44 chats only. J1 generated more
text and took longer than the fixed 96 baseline. N3 mixed Chinese into
a recipe and added a meal outside the requested scope. P1 still mixed
English into Korean prose despite passing the script check. P2 and P3
had eight Latin runs of two or more letters per round, all placeholders,
units or abbreviations on inspection. The detector misses other scripts
and cannot evaluate meaning. No output was filtered after generation.

The rules were refined on these same chats. The results describe this
workload and are not a held-out estimate. The delivery target of 200
tokens/s was missed by the final policy. Shorter waits came mainly from
less reasoning. The native decode rate did not improve.

## Verification

Pooling P3 and P4 gives **198.05 delivered tokens/s** (+9.76%
against C1 and C2). Generated speed was 233.31 vs 241.80 tokens/s.
First visible text, taking the median of the two-run mean for each
question, moved from 455.2 to 231.2 ms. Average total time for 44
chats fell from 98.20 to 85.92 seconds. In P3, 20 chats reached
200 tokens/s and 43 met the 400 ms target. P4 counts were 18 and 43.
The TSV records selected caps before closing tokens. A zero cap in
the table means no Korean override. Compare answer groups within each
question only. Latin counts are ASCII letter sequences of length ≥2.

All 124 answers match across P2, P3 and P4. All 79 control answers and
the 4,409-token story (including reasoning) match the fixed baseline.
The same controls failed (103, 150, 156), giving 76/79. All three
uncached retrievals were correct at 392,679 input tokens. These controls
do not exercise the shorter budget. Nor do the 80 public strict prompts,
which the adaptive rule skips.

## Additional factual checks

The [12 extra prompts](qwen4-adaptive-facts.tsv) were written separately
from the 44 chat questions. H1 used 96, H2 used the adaptive policy,
and H3 repeated the check after protecting notices and invitations.
All initial user requests matched. H1 item 2000 involved an extra model
call. Score only final text here. Exclude this suite from speed results.

Strip whitespace. Each required group separated by a plus sign must have
at least one matching alternative separated by a vertical bar. The forbidden
phrase must be absent. The literal test flags winter even when the answer
contrasts winter with spring in item 2001. It misses an unsupported calendar
date in H2 item 2000. The added calendar check flags an explicit numeric
year or month and day. It was added after inspecting H2.
The literal score was 11/12 in all three runs. Only H2 added a numeric date. H3 removed the unsupported date on item 2000 but used three model calls, including unnecessary tool use. This remains a quality and latency risk. H3 measured the final exclusion. We checked the unchanged main-set routing offline.
The last exclusion does not change routing for any of the 124 main
requests. H3 is a regression check after inspecting H2, not a new blind
quality estimate. These checks cannot certify factuality or full compliance.
