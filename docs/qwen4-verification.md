# Qwen4 verification and visible delivery

The December 18 study kept the existing inference path. On eight fresh
Korean prompts, the candidate saved an average of **18.17 ms per request**.
It missed the 10% delivery target. Short controls took slightly longer.
[Per-run measurements](qwen4-verification.tsv) include both effects.

## Which work gets faster?

Repeated document lookup and fresh generation exercise different paths.

- **Shared input (H1).** Moving a restore point inside a long text turn let
  later questions reuse an exact sequence of tokens. One cold question and
  seven follow-ups on the same technical document took 3.876 s on average
  with the original path and 1.817 s with the experiment. Each run returned
  all eight requested values. A separate free-form summary changed. This
  small test cannot predict the benefit on unrelated prompts.
- **Drafting and verification (H2–H8).** Graph scheduling, expert kernels,
  adaptive draft length and training the draft's last block gave mixed
  results. Changing the verification width could change continuations even
  when the number of accepted tokens matched. The study therefore compared
  visible answers, reasoning, token counts and stop reasons before timing
  a candidate as equivalent.
- **Narrow verification (H9–H20).** The study varied host waits, head tiling,
  recurrent state restoration and expert selection and placement. An early
  build omitted a file-specific math option and changed routing weights
  despite matching expert IDs. The final comparison excludes these runs and
  uses the original executable as the reference.

## What cancelled the gains?

Each traced suite used eight general requests per run. The table gives the
mean change in cumulative milliseconds per run, candidate minus original.
Positive means slower. The post-verification column covers all widths and
includes draft handling and waits.

| Suite | One row | Two rows | More rows | After verification |
| --- | ---: | ---: | ---: | ---: |
| Original questions | −66.79 | +71.19 | +18.34 | −91.80 |
| Cross-check questions | −51.28 | +52.14 | −12.49 | −92.77 |

In all eight matched pairs across these suites, one row got faster and two
rows got slower. Adding fused expert selection to the preceding candidate
increased two-row time in six of eight pairs. The earlier candidate already
had a two-row deficit on average. The evidence does not isolate one cause.
A small kernel saving can overlap work on another stream.

## Fresh requests after selection

The candidate was fixed before the last eight general prompts. Draft tracing
was off. Each pair used the same questions and there were eight pairs.

| Metric | Original | Candidate |
| --- | ---: | ---: |
| Engine generation, tokens/s | 284.07 | 285.76 |
| Visible delivery, tokens/s | 169.90 | 170.79 |
| Elapsed seconds per eight questions | 27.746 | 27.601 |
| Mean time to first chunk, ms | 138.88 | 140.40 |
| Mean time to first visible answer, ms | 1,402.26 | 1,393.66 |

The 0.53% delivery gain was positive in every pair. Leaving out one question
at a time gave gains from 0.45% to 0.59%. Eight repeats do not provide
64 independent prompts. The first chunk can contain reasoning. The mean
delay to that chunk grew by 1.52 ms, then the remaining time fell by
19.69 ms. On the four short controls, the corresponding changes were
+1.80 and −1.05 ms. Both paths passed three of four controls in each run.
Both added Markdown emphasis to one code-only answer.

Two separate checks covered 48 evidence questions and 12 synthetic document
lookups. Both paths passed every item twice. These are narrow correctness
checks. Matching the reference on open-ended responses cannot establish
factual accuracy or quality on other workloads.

## Reading the data

The [TSV](qwen4-verification.tsv) lists runs in execution order within each
study. Each run starts a fresh server. Timing excludes server startup and
warm-up. A local streaming client submits one request at a time. There is
no browser or remote network in the timing. Paired runs share a numeric suffix.

| Study | Run letters | Rows to compare |
| --- | --- | --- |
| reuse | E original, F experimental restore point | lookup includes the first request |
| jointmain, jointcross | A original, B research build with changes off, C tiling, waits and placement, D adds fused selection | test for general requests, short for controls |
| blindtest | A original, B frozen candidate D | test and short separately |
| stateset, documents | A original, B frozen candidate D | short only |

Within a study, group and arm, divide total visible tokens by total elapsed
seconds. For generation divide total generated tokens including reasoning
by total estimated decode seconds. The latter sums each request's token
count divided by the rate logged to one decimal place. First-chunk and
first-body columns are means per request. Verification columns are sums
per run and apply to traced general requests only. A zero graded count
means the group was checked for output identity without an answer key.

These measurements describe a research build based on
`d69297770de3a45bf5a5c427d0599b222d1383ad`. No experimental runtime,
private prompts, model weights or new inference defaults ship with this report.
