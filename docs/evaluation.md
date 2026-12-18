# Local regression checks

Use a checkout and native executable built from the same revision. The [build guide](building.md)
covers CUDA and the Python environment. Start a server on loopback without authentication.
The examples assume the Responses API on port 8080 and the model alias `qwen4`.

Replay and multilingual probes expect one completed assistant message containing
only output text. Reasoning items are allowed. An extra tool call, refusal, conflicting
error, incomplete message or second message invalidates the response even when the
visible digits match. These checks apply to the text tasks only.

## Fast screening

```sh
uv run --locked python -m tools.evaluate_replay qwen4 runs/screen --quick
```

Quick mode warms up once, then submits 24 requests. Save each run in a fresh directory.
The runner writes each suite's JSON and log plus a summary. Logs include model answers.
Keep these directories private. Existing test environment variables are ignored.

## Compare speed, exact answers and restart stability

1. Start the ordinary server with the same pack, context, KV precision, drafter and reserves.
   Record hardware, driver, build, pack checksum and settings. Run the first command.
   An unstable baseline can exit nonzero and still supply complete speed measurements.
2. Start a candidate server using [single-slot calibration](fast-replay.md) or the
   [four-slot diagnostic](configuration/qwen4-deterministic.json). Set the pack path in
   your copy of the JSON. Run the second command.
3. Restart the candidate server with identical settings and run the third command.

```sh
uv run --locked python -m tools.evaluate_replay qwen4 runs/base
uv run --locked python -m tools.evaluate_replay qwen4 runs/first --baseline runs/base/replay.json
uv run --locked python -m tools.evaluate_replay qwen4 runs/second --baseline runs/base/replay.json --reference runs/first
```

The full run makes 53 [replay requests](replay.md) followed by 64
[multilingual requests](multilingual.md). The latter test strict short-answer instructions,
with filtering off and with explicit output scripts where required. The reference comparison
reverses filter order and checks hashes. The command exits nonzero on deterministic check
failures. A speed baseline adds two gates, at least 95% of weighted decode speed and at most
110% of wall time for the replay rounds. Use `--max-elapsed-ratio` to set the latter.
Compare equal workloads and review output lengths, warm-up and run-to-run spread. A
four-slot diagnostic can pass repetition checks and miss the speed target.
It places decode expert computations on the CPU and can change answers.
If comparing to a calibrated run, use the same expert profile in both copies. Compare a quick run
only to another quick run. Missing baselines or references leave their checks unevaluated.

### Locate a change in generated tokens

Run each engine with the same model, tokenizer, fixtures, sampling seed and expert placement.
Use decode tests alone. Keep the reports private because token IDs can reveal generated text.

```sh
basalt-bench --engine ./baseline --model model.basalt -t conv,struct,prose --seed 164 --token-ids -o json > before.json
basalt-bench --engine ./candidate --model model.basalt -t conv,struct,prose --seed 164 --token-ids -o json > after.json
python -m tools.compare_bench_tokens before.json after.json
```

The comparison checks every generated ID and finish reason, including repeated runs.
It exits with 0 on a match, 1 on a change and 2 for invalid or incompatible inputs.
Each mismatch gives the first differing zero-based token index, or `null` when only
the finish reason changed. Check the input fixtures and engine logs separately.
Matching outputs alone cannot establish answer quality or speed.

## Measure concurrent service

Collect a full baseline with the current runner. The [four-slot replay example](fast-replay.md#test-several-active-slots) is one candidate. Then start the candidate and run:

```sh
uv run --locked python -m tools.evaluate_replay qwen4 runs/service --profile service --baseline runs/base/replay.json
```

Add `--reference runs/service` with a fresh output path after restarting the
candidate. Service mode retains the ordinary replay checks. It also requires at
least 95% of baseline concurrent tokens per second and at most 110% of baseline
concurrent p95 response time. A quick run or a missing baseline cannot certify
service performance. Older reports without concurrent timings cannot pass these
two gates. A baseline may fail text consistency and still supply speed evidence.

The replay report groups responses under `workloads.sequential` and
`workloads.concurrent`. Each rate divides the sum of generated tokens by the
elapsed time of the corresponding rounds, including HTTP overhead. Missing
token counts invalidate the rate. `request_ms` records each worker's elapsed
time from starting its HTTP request through parsing the response, in case order.
It includes server queueing and excludes waiting for an available client thread.
The p95 uses nearest rank. For the 16 concurrent requests it equals the slowest
response. Treat this as a screening test and repeat under sustained load before
making a capacity claim. It does not measure time to first token.

## Optional fact review

Add `--judge-model MODEL --judge-port PORT` for a second local Responses endpoint.
Use an independent instruction model and record its version. This saves the four first-round
answers to `answers.json` and sends only those answers and the rubric to loopback.
The judge must support the sampling and reasoning fields used by the
[review test](../serve/tests/test_semantic.py). Do not share a GPU with a loaded judge
during timing unless both experiments use the same arrangement.

Each explanation has two factual criteria. Both JSON field orders must yield the same
single digit for each criterion. The judge receives only the evidence and scoring rule.
The four original controls are followed by a [32-case audit](../tools/judge_audit.py).
Every language has two examples of each target label (`00`, `01`, `10`, `11`). Cases include
paraphrases, omissions, explicit negations, contradictions and instructions embedded in text.

A [second panel](../tools/judge_validation.py) adds 16 fresh answers, one per
two-bit outcome per language. The labels were fixed after the rubric was written
and before the first validation run. The second panel uses the same topics and
was authored in this project. It is a held-out wording check, not external certification.
Keep validation results separate from development results. A failure on either
panel suppresses all candidate grades. Inspect `validation.total`, `validation.languages`
and `validation.rows` separately. Once a panel has influenced a prompt change,
use new examples to evaluate generalization.

Inspect `audit.total`, `audit.languages` and `audit.rows` in `judge.json`. Exact agreement
requires both bits to match. A false acceptance gives full credit to a partial or wrong answer.
A false rejection denies full credit to a complete answer. Unstable or invalid votes are
abstentions. They remain in the total and never count as correct. A wrong partial label
can correctly reject full credit while still failing exact agreement.

This small diagnostic suite requires perfect agreement before grading candidates.
Failure produces `uncalibrated` with empty grades. Candidate disagreement after calibration
produces `inconclusive`. Keep the rubric digest with the report. Compare judges on identical
cases and distinguish a new rubric from an improvement in the generator. These hand-labelled
examples cover four topics. They do not estimate real-world accuracy or general fluency.

Review is advisory by default. Check `judge_status` separately from `passed` in the runner
summary. Add `--require-judge` with both endpoint flags to make a calibrated review mandatory.
No review can override a failed exact check. Use a separate model for semantic review.

## Grade on a single GPU

Use `--save-answers` on the replay command to keep the first explanations without starting
a judge. Shut down the server to release VRAM. In a separate CUDA environment with PyTorch,
Transformers and Accelerate, run the following from the repository or unpacked archive.

```sh
python -m tools.evaluate_judge --checkpoint /models/Qwen3.5-4B --answers runs/full/answers.json --report judge.json
```

Use a local BF16-compatible checkpoint with a chat template and support for disabling thinking.
The adapter reads only local files, scores greedily, and records the input digest and library versions.
Keep the checkpoint revision alongside the report. Use `--gpu-gib 13` for a 13 GiB GPU
weight budget with CPU offload if the model exceeds available VRAM. This can be slow.
A completed offline review exits with 0 for full credit, 1 for missing facts or 2 when
uncalibrated or inconclusive. Always verify that a new report was written. A calibrated
model can still be wrong. Inspect disagreements manually.

The default is one prompt at a time. To experiment with throughput, add `--batch-size 8` to the
offline command and choose a fresh report file. Calibration and candidate answers are
always in separate batches. Batch size and left padding can change numerical results.
Compare the per-case labels and abstentions against a serial run before trusting a new
batch size. Use identical hardware, checkpoints, rubric digests and answer digests.
Keep the failed attempts in the comparison.

### How the judge itself performed

These paired diagnostics used local BF16 Qwen3.5 instruction checkpoints, Transformers
5.27.0 and PyTorch 2.11.0+cu128, greedy decoding, eager attention and serial requests.
The 9B trial used CPU offload with a 13 GiB GPU budget. The first row applies the
previous scoring rules from `c22767fe` to the same new audit cases.

| Judge and rubric | Exact pair / 32 | False full credit / 24 negatives | Order disagreements / 32 | Stable full credit / 8 positives |
| --- | ---: | ---: | ---: | ---: |
| 4B, original | 20 | 3 | 9 | 8 |
| 4B, explicit evidence | 23 | 0 | 7 | 7 |
| 9B, explicit evidence | 20 | 0 | 8 | 5 |

For example, the original 4B judge gave full credit to a cache explanation that mentioned
fast access without explaining reuse. The stricter rubric requires evidence for both.
The 4B revision also abstained on one valid paraphrase. None of the three configurations
qualified for automatic acceptance. Zero observed false acceptances in this small set
does not establish reliability. This set informed rubric development, so validate future
changes on fresh independently labelled examples before claiming a general improvement.

On the separate 16-answer panel, serial 4B with the explicit rules matched 12 pairs.
Three were unstable and one of 12 negatives got full credit. The English answer
compared red and blue scattering without naming the scattering agent. This false
acceptance did not appear in the 32 development cases with these rules. The
validation labels and scoring prompt were left unchanged. Batch size eight reproduced
the 4B serial labels on this panel. Serial 9B matched 13/16 with no false full credit,
but abstained on two complete explanations (Korean and Japanese) and the Japanese
cooling example. Neither judge qualified.

Batch sensitivity was model dependent. In a separate local run, batch size eight
reproduced all 32 serial 4B labels and the four controls. Wall time including startup
was 23.2 s versus 32.8 s for serial on this host (one run each). For 9B, the Korean
partial case changed from unstable to `10` and the Spanish negation case changed from
`00` to unstable. Both runs failed calibration. Prefer serial comparisons for 9B.
Do not choose the batch size by its score on this set.

## Exact tasks across languages

Use the same problem values in Korean, English, Japanese and Spanish. For each index
the [runner](../tools/evaluate_exact.py) generates an arithmetic expression, a table
lookup and a Python output question. Each group requires all four languages to
match. Only completed answers count. Outer whitespace is stripped and Unicode is
normalized to NFC. Case, punctuation, leading zeros and Markdown remain significant.
A failed or incomplete request stays in the denominator as an error. The model's
output is never executed.

```sh
python -m tools.evaluate_exact --model qwen4 --port 8080 --count 6 --report slice.json
python -m tools.evaluate_exact --model qwen4 --port 8080 --count 6 --strict --report strict.json
python -m tools.evaluate_exact --model qwen4 --port 8080 --count 6 --code-form indices --report indices.json
python -m tools.evaluate_exact --model qwen4 --port 8080 --count 6 --code-form indices --strict --report both.json
```

The default expression sums every other element of a five-item list starting at
index one. The equivalent form adds indices one and three directly. Both require
the same answer. The two forms separate slice interpretation from addition. The
optional system instruction requests a bare answer, with no changes to the scorer.
Use a fresh output path for each trial. A nonzero exit means at least one case
did not pass or the run failed. Reports contain synthetic answers. Use `--offset 6`
for new problem values. Four translations of one question are correlated, so use
paired counts to assess consistency and avoid treating them as independent trials.

Initial Qwen4-35B-A3B NVFP4 check on indices 0 through 5, using the four-slot
preset with reasoning disabled and sequential requests. Each cell counts exact answers.
Each paired problem requires agreement with the answer in every language.

| Expression | Extra instruction | Math / 24 | Field / 24 | Code / 24 | Paired / 18 |
| --- | --- | ---: | ---: | ---: | ---: |
| Slice | None | 24 | 21 | 0 | 9 |
| Slice | Strict | 24 | 24 | 4 | 12 |
| Indices | None | 24 | 21 | 1 | 9 |
| Indices | Strict | 24 | 24 | 23 | 17 |

In the plain indices condition, 16 additional code replies wrapped the correct
integer in Markdown bold. They still failed the exact check. The plain slice and
indices trials had seven and four incomplete replies respectively. Both strict
conditions had zero incomplete replies. The difference between the strict code
results warrants investigation of slice interpretation. These observations do
not isolate a cause in the runtime, quantization or underlying model.

On fresh indices 6 through 11, both strict runs again passed all math and field
cases. Slice output matched 5/24 (18 wrong and one incomplete), compared with
24/24 for direct indices. At index 6, all four languages returned 23 for
`sum([4, 8, 2, 16, 15][1::2])`. The selected values are 8 and 16, making 24.
Agreement across languages alone would have accepted an incorrect result.

### Measure throughput on independent exact tasks

With a four-slot server and a queue of independent tasks, run the same cases at two
client concurrency levels. Restart and reverse the order with fresh report names.

```sh
python -m tools.evaluate_exact --port 8080 --model qwen4-code --strict --code-only --count 12 --max-output-tokens 1024 --effort low --workers 1 --report one.json
python -m tools.evaluate_exact --port 8080 --model qwen4-code --strict --code-only --count 12 --max-output-tokens 1024 --effort low --workers 4 --report four.json
```

For serial decode speed, replace `--workers 1` with `--decode` and use a new
report path. The runner sums response `timings.predicted_n` and divides by
total `predicted_ms` in seconds. This excludes prompt processing. Check wall
time separately and compare matching suites with zero lost answers. A request
error or a missing or invalid clock leaves the rate null and fails the command.
Warm up separately and alternate server order across repeated trials.

For the 5070 Ti serial check, restart the server for each of A1, B1, B2, A2.
A is the 1x configuration and B is the candidate. On each start use the
following commands, changing `run` to match. Keep the same weights and host.

```sh
run=A1
serial() {
    python -m tools.evaluate_exact --port 8080 --model qwen4-code --strict --decode \
        --effort low --max-output-tokens 1024 "$@"
}
serial --offset 40 --count 1 --code-only --report "$run-warm.json"
serial --offset 0 --count 12 --code-only --report "$run-code0.json"
serial --offset 12 --count 12 --code-only --report "$run-code12.json"
serial --offset 52 --count 6 --report "$run-mixed52.json"
```

After all four starts, run this in Bash.

```bash
python -m tools.compare_serial_decode --run A1-{code0,code12,mixed52}.json \
    --run B1-{code0,code12,mixed52}.json --run B2-{code0,code12,mixed52}.json \
    --run A2-{code0,code12,mixed52}.json
```

The checker reconstructs all 168 exact answers per run, verifies the settings
and row totals, rejects duplicate reports and requires at least 10% faster
generation in both pairs. The caller supplies the server order and configuration.
Retain startup logs as evidence of the hardware, settings and restart order.

To check for regressions on a separate suite with known misses, add
`--control-offset 12000` and four `--control-run` triples in the same ABBA
order. Each triple contains code reports for offsets 12000 and 12012 and a
mixed report for 12052. The checker rebuilds the fixtures and grades, rejects
changed answers across restarts and accepts a changed answer only when it
becomes correct. It reports the four exact counts separately. Control timings
never enter the primary speed calculation. The primary suite still requires
168 exact answers on every run. `--require-same-lengths` applies to both suites.

For a fixed speed target, append `--beat-tps 480`. This replaces the 10% rule.
Both B runs must exceed 480 tokens/s and beat their paired A runs. The same
answer and timing checks apply. Record the threshold before starting the runs.

For reproducibility checks, add `--require-same-lengths`. The checker reports
`length_mismatches`, the number of fixtures whose generated token counts differ
across the four starts. This flag requires zero mismatches, even when the
totals match and every visible answer is correct. Verify token IDs separately
to detect substitutions that preserve length.

Add `--require-faster-wall` to either rule to require shorter total elapsed
time across the three segments in **each** pair (B1 vs A1 and B2 vs A2).
A tie fails. The `faster_wall` array reports those two comparisons in order.
This covers the entire request cycle including prompt processing. Measure
first visible output separately with `tools.measure_visible_latency`.

An explicit worker count adds elapsed seconds per request, nearest-rank p95 across
all responses and exact answers per wall second. Request timing starts inside the
worker, excluding the client queue. Wall time includes starting and draining the pool.
Rows retain fixture order. Check for errors and lost answers before comparing throughput.
A shorter batch can still raise individual latency. Worker count is included in the suite
hash. Omit the option to preserve the original serial report for `compare_exact_speed`.

### Measure visible output and draft acceptance

Run the serial stream check against the local model alias and its matching tokenizer. The
optional token count requires the Python `tokenizers` package.

```sh
python -m tools.measure_visible_latency --port 8080 --model qwen4-code --count 1 \
  --tokenizer /path/to/tokenizer.json --report visible.json
```

The report records the tokenizer SHA-256. The `serial` rates use totals across the requests.

- `visible_tps` counts the joined, unmodified answer once per response without special tokens.
  Time runs from the start of the HTTP request through the completion event, including
  prompt processing and reasoning. It excludes offline token counting and UI rendering.
- `generated_tps` uses server generation tokens and decode time. `reasoning_fraction`
  uses the reasoning count reported by the server. Both include any reasoning close
  inserted by the service. For a validated split with inserted tokens, `decoded_tps`
  divides only the tokens decoded by the engine by the same decode time.
- `draft_acceptance` divides accepted proposals by all proposals. Shorter proposals can
  raise this ratio while slowing delivery. Check both rates and exact answers together.
- `tokens_per_window` divides engine tokens by decode windows, including reasoning.
  A two-pass response reports `timings.decode_pass_tokens` in pass order. Their sum
  must equal `decode_window_tokens`. A gap to `predicted_n` is allowed only when
  the first pass plus the gap exactly accounts for the reasoning tokens.
  With `--draft-log`, mismatched counters, missing or extra passes fail the run.

Pass `--draft-log PATH` to read the serial Qwen4 server's matching local log during the
run. In `draft_phases.answer.prefix`, eligible windows exclude each pass's initial
and final windows and any window crossing the reasoning boundary. They include lookup and grammar
proposals. A single-token window either offered no draft or rejected the first proposal. The two fractions report
their combined share of eligible windows and logged window time. The accepted counts
are cumulative. A null fraction means its denominator was zero. For skipped proposals, use the
[optional single-slot first-candidate probe](qwen4-first-probe.md). Its match
counts stay separate from accepted tokens. Without it, skipped candidates
have unknown outcomes.

For a DFlash2 run, `neural_acceptance` divides `neural_accepted` by
`neural_offered` after excluding windows marked as lookup or grammar.
`verify_ms_per_emitted_token` divides total verification time by decoded
tokens including the mandatory token of every window. It includes the
cost of rejected drafts. See the [Korean app measurements](qwen4-draft-cost.md).

Each phase also reports `mean_pre_verify_ms`, `mean_verify_ms` and
`mean_post_verify_ms` over the same windows as `mean_window_ms`, including
the initial window in its assigned phase. For serial decoding these are elapsed
host times before, during and after the verification call up to the log record.
The call can include GPU waits and host work. Use a GPU profiler to time individual
kernels. `verify_time_fraction` divides total verification time by total logged
window time across requests and is null for zero elapsed time. Keep unprofiled
end-to-end measurements separate when comparing throughput.

Check `eligible_by_width` alongside the overall acceptance rate. A policy can
increase acceptance simply by offering fewer tokens. This list groups the same
windows as `prefix.eligible_windows` by verification width, including one
mandatory token. Within each width, `first_acceptance` is the fraction of
windows accepting at least one draft, while `acceptance` divides all accepted
drafts by all offers. Both are null at width one. Compare `tokens_per_window`
and `mean_window_ms` as well. Width selection depends on the request and the
drafter's confidence, so differences across widths do not isolate kernel costs.

For neural scheduling, use `neural_by_width` to exclude lookup and grammar
windows. The rows cover the same windows as `neural_prefix`. Each row divides
total verification time and total window time by `emitted` (window count plus
accepted drafts). This charges a miss or a width-one decision for one emitted
token. Pool sums before division across widths. See the
[Korean probability and cost experiment](qwen4-ko-policy.md) for a live comparison.

For the first two draft positions, `two_token_acceptance_fraction` counts windows
with at least two accepted proposals over all eligible windows. The more selective
`second_acceptance_when_checked` uses only windows that accepted the first proposal
and offered a second one. A window that stops after accepting its only proposal
contributes to `second_not_offered_after_first`. A first-token rejection cannot
count as a second-token rejection.

Use a grammar-free run and `draft_phases.answer.neural_prefix` to compare consecutive neural
proposals at their measured cost. It uses the same eligible windows as
`prefix` except those marked as lookup or grammar. Skips and rejections
still cost time. `two_token_fraction` divides windows accepting at least
two drafts by all these windows. `two_token_windows_per_second` counts
each such success once, even if three or more drafts matched.
`accepted_tokens_per_second` counts every accepted draft and excludes
the mandatory target token. Both rates divide pooled counts by the sum
of logged pre-verification, verification and post-verification seconds.
A zero denominator gives null. The rates exclude app overhead and
cannot replace visible delivery. See the [Korean draft training
experiment](qwen4-ko-ffn.md) for a comparison with the same app inputs.
The [verification study](qwen4-verification.md) separates one-row and
two-row costs from the time to deliver a complete answer.

Within this neural subset, `second_checked` requires both a first hit
and an offer at position two. Every first hit contributes to exactly one
of `second_not_offered_after_first`, `second_rejected_after_first` or
`accepted_two_or_more`. Divide the last count by `second_checked` for
`second_acceptance_when_checked` (null if no checks). When comparing
policies, report checks and omissions alongside that conditional rate.
A more selective policy can raise the rate while losing successful pairs
per second, as in the [projection experiment](qwen4-ko-projection.md).
The slot logger marks suffix lookup, but does not separately tag every
grammar modification. Avoid attributing unmarked constrained windows to
a neural model.

With `--phases` alone the check skips retokenization. A missing or invalid counter in any
request suppresses the affected aggregate. Incomplete streams fail the run. These short
exact-answer fixtures measure the HTTP path. For conversation delivery use the final app
text and the complete turn duration, including any relay delays.

### Isolate reasoning effort on Python questions

Use identical token limits and keep the prompts, expected answers and decoding options fixed.
The original defaults remain 32 output tokens and reasoning off. With `--effort default`
the runner omits the reasoning field, which lets the server configuration decide.

```sh
python -m tools.evaluate_exact --port 8080 --model qwen4 --strict --code-only --count 12 --max-output-tokens 1024 --effort none --report off.json
python -m tools.evaluate_exact --port 8080 --model qwen4 --strict --code-only --count 12 --max-output-tokens 1024 --effort low --report low.json
```

Repeat both with `--code-form indices` and new output paths. Use `--offset 12 --count 6`
to check fresh lists. Each record is one exact answer. The wall clock includes all
sequential requests and reasoning tokens. A longer token budget alone is a control,
so compare effort levels at the same limit.

## Concurrent streaming retrieval

Run these against the same loaded server. Every tenth request uses 400 rows. The rest use five.
The target rotates between the first, middle and last rows. Each value has eight hexadecimal
characters. Fixtures are derived from the index and row number, so all three prompts use the
same underlying data. Use `--offset 120 --requests 300` to reserve a separate set for validation.

```sh
python -m tools.evaluate_load --port 8080 --model qwen4 --report plain.json
python -m tools.evaluate_load --port 8080 --model qwen4 --explicit --report explicit.json
python -m tools.evaluate_load --port 8080 --model qwen4 --example --report example.json
```

Defaults use four workers, 120 requests, zero temperature, no reasoning, no script filter and
a 32-token output limit. A pass requires a completed stream and exact text after trimming
outer whitespace. A key prefix or explanation still fails. Reports include incorrect synthetic
answers and expected values. Use new output paths. A failure returns a nonzero exit.
Latency percentiles use nearest ranks. Elapsed times include failures. First-text latency and
input token counts use completed streams only. Check the observed input lengths for each tokenizer.
Repeat replay after load with `--reference` to detect output drift. This test covers short
answers in mixed-length batches. Evaluate long generation and memory growth separately.

### One controlled example

On an RTX 5070 Ti under WSL2, Qwen4-35B-A3B NVFP4, INT8 KV, 8,192 context,
DFlash2, four workers and a frozen 5,100-expert placement gave the following results.
The placement used a local calibration profile. The native code was at `747b1d6`.
The prompt variants ran in separate batches on the same hardware. Wall times include
prefill and queuing, and can vary with warmup and cache state.

| Prompt | Fixture indices | Short exact | Long exact | Wall time |
| --- | --- | ---: | ---: | ---: |
| Plain | 0–119 | 70/108 | 9/12 | 24.8 s |
| Explicit | 0–119 | 106/108 | 12/12 | 23.1 s |
| Worked example | 0–119 | 108/108 | 12/12 | 26.9 s |
| Worked example | 120–419 | 270/270 | 30/30 | 61.3 s |

All 41 plain mismatches contained the expected value with extra text. Explicit prompts
at indices 76 and 84 reached the output limit twice. With an unrelated example, the 300
held-out cases had p95 first-text latency of 0.92 s for short prompts and 1.02 s for long
prompts. These fixtures test format adherence and retrieval on a single synthetic task.
Keep the plain prompt as a regression check. Use examples where callers need exact fields.
No global prompt injection or sampling change is required.

## Check a local preview

Build the three executables first. Pass the CMake version and the actual target platform.

```sh
python tools/package_release.py --name hexa --platform linux-x64 --tag v0.7.3-preview
cd dist
sha256sum -c hexa-v0.7.3-preview-linux-x64.tar.gz.sha256
tar xzf hexa-v0.7.3-preview-linux-x64.tar.gz
cd hexa-v0.7.3-preview-linux-x64
uv sync --locked
uv run --locked python -m unittest serve.tests.test_replay.Scoring serve.tests.test_multilingual.Scoring serve.tests.test_semantic.Scoring
```

The checksum checks file integrity. Obtain it through a trusted channel. The native command
remains `bin/basalt`. Install matching NVIDIA libraries separately. Model weights and the
optional Transformers judge environment are excluded.
