# Replaying local inference requests

Use the [Qwen4 replay config](configuration/qwen4-replay.json) for small evaluations on one GPU with a Qwen4-35B-A3B pack that supports DFlash2. This is an opt-in experiment. It does not change the normal server settings.

See the [local regression runner](evaluation.md) for one-command checks and optional semantic review.

## Start a local evaluation

Copy the JSON file alongside your model. Set `model` to the pack's filename relative to that copy. Stop any previous server on port 8080. From a [built checkout](building.md), run the following command with the path to your copy.

```sh
bin/basalt serve --config /path/to/qwen4-replay.json
```

On Windows use `.\bin\basalt.exe`. Wait for the model to load, then run the test from the checkout in a second terminal.

```sh
HEXA_REPLAY_MODEL=qwen4 uv run --locked python -m unittest serve.tests.test_replay.Live
```

PowerShell:

```powershell
$env:HEXA_REPLAY_MODEL = "qwen4"
try {
    uv run --locked python -m unittest serve.tests.test_replay.Live
} finally {
    Remove-Item Env:HEXA_REPLAY_MODEL
}
```

Set `HEXA_TEST_PORT` if using another port. The test uses loopback without credentials. The full test makes one warm-up request, 40 measured requests and 12 additional exact checks outside the timed rounds. It will fail if any answer is missing, incomplete, wrong on the exact tasks or different on the repetition checks.

## Compare two servers or restarts

Use the same alias for the same pack across runs. A report stores metrics, failed case IDs and SHA-256 digests of the first free-text outputs. It excludes raw prompts and answers. Use a new report filename for each run. The report is written before the quality assertions, so a baseline with unstable answers can still measure speed.

| Variable | Effect |
| --- | --- |
| `HEXA_REPLAY_QUICK=1` | Two sequential rounds and one four-client round. Skips the 12 additional checks. Use for screening only. |
| `HEXA_REPLAY_REPORT` | Write a JSON report at this path. Existing files are protected. |
| `HEXA_REPLAY_BASELINE` | Compare weighted decode speed and elapsed time to this report. The test requires at least 95% of baseline decode speed. |
| `HEXA_REPLAY_REFERENCE` | Compare exact first-round free-text digests against a prior run of the same candidate after restarting the server. |

First set `HEXA_REPLAY_MODEL` and `HEXA_REPLAY_REPORT=baseline.json`. Run the live check. Restart with the candidate profile, set `HEXA_REPLAY_BASELINE=baseline.json` and change the report path to `candidate.json`. Repeat after restarting the candidate with `HEXA_REPLAY_REFERENCE=candidate.json` and a new report filename. Clear the variables when finished. Reports with different case lists, sampling settings, aliases or quick/full modes cannot be compared. Hardware, model checksums and launch settings must be matched separately.

For a workload-specific ranking, see [calibrated Qwen4 replay](fast-replay.md).

## Why one slot

With four model slots, a prompt may share a batch with different requests each time. CPU and GPU expert placement can also vary. The example serializes requests with `max-running: 1`, uses fixed cost decisions, disables adaptive expert swaps and sets the CPU share of streamed prompt experts to zero. GPU-resident experts remain available during decode. Clients can still submit concurrent requests, which wait in a queue. A long response can delay shorter ones.

Use the normal configuration for throughput comparisons. For a four-slot diagnostic, change `max-running` to 4 and set `diag-fixed-experts` to true. This forces verification expert work onto the CPU and may reduce generation speed substantially. These settings depend on the model architecture. Keep hardware, model, tokenizer, draft settings, KV format, context limit, available memory and engine build fixed when comparing profiles. Repeat after restarting the process to check sensitivity to initial placement.

## Read the score

The [test](../serve/tests/test_replay.py) uses temperature 0, seed 97, a 256-token output cap, no reasoning effort and the script filter off. It sends three sequential rounds followed by two rounds with four client threads.

| Field | Interpretation |
| --- | --- |
| `solo` | Which of four free-text prompts produced identical text in all three sequential rounds |
| `parallel` | Which of eight client-submitted replays matched their first sequential answer exactly |
| `wrong` | Incorrect completed short answers across 20 attempts checked against known values after trimming outer whitespace |
| `issues` | Empty, incomplete, malformed, failed, HTTP or transport errors, identified by case and round |
| `exact_passed` / `exact_total` | Correct short answers over all attempts, including failed requests in the denominator |
| `checks` | Twelve additional format, arithmetic and extraction tasks in full mode |
| `weighted_decode_tps` | Sum of generated tokens divided by sum of decode seconds for completed sequential free-text requests |
| `weighted_samples` / `expected_samples` | Timing coverage. Speed comparison requires full coverage. |
| `total_seconds` | Wall time across the timed rounds, including queuing and HTTP overhead |
| `comparison` | Candidate divided by baseline. Higher decode ratio and lower elapsed ratio are better. |
| `median_decode_tps` | Median engine decode tokens per second for the 12 sequential free-text samples with timings |
| `timed_samples` | Number of samples with a reported rate. Missing rates are excluded. |

Round indices start at zero. Repeated wording does not establish factual accuracy. The test compares requests within one running server and does not imply identical output across restarts, hardware or different models.

## Per-request measurement

When the engine supplies a clock, `POST /v1/responses` returns a `timings` object on the final response. For streaming, read `event.response.timings` on `response.completed` or `response.incomplete`. The field is omitted when the engine supplies no timings. Use `predicted_per_second` for decode speed and a client timer for total latency including queueing and prompt processing.
