# Local regression checks

Use a checkout and native executable built from the same revision. The [build guide](building.md)
covers CUDA and the Python environment. Start a server on loopback without authentication.
The examples assume the Responses API on port 8080 and the model alias `qwen4`.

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

Each answer has two factual criteria. The judge scores each separately with the JSON fields
in both orders. Four controls cover both facts, each partial answer and neither fact.
A wrong control, invalid digit or disagreement prevents a clean pass. A failed calibration
suppresses candidate scores. Inspect `judge.json` and `judge.log` manually. The review is
advisory and cannot override an exact failure. No claim about general fluency or factual
accuracy follows from these four examples. A model evaluating itself only exercises the
pipeline. Offline CI runs the grading tests and an end-to-end local stub without weights.
