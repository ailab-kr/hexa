# Faster Qwen4-35B Python output checks

Use this optional preset for short Python output questions on Qwen4-35B-A3B NVFP4.
Copy [qwen4-35b-code-fast.json](configuration/qwen4-35b-code-fast.json) beside the model in
`models/`. Keep [the ranking](configuration/qwen4-35b-code.prof) in `docs/configuration/`.
Start from the repository or unpacked archive root.

```sh
bin/basalt serve --config models/qwen4-35b-code-fast.json
```

Use model `qwen4-code` and leave reasoning unset to get low effort. Allow enough output
tokens for reasoning. Only the ranking differs from [the coding preset](configuration/qwen4-35b-code.json).
No weights, cache capacity limits, prompts or decoding rules change. For general use keep
[the general preset](configuration/qwen4-35b.json). Expert placement can affect rounding and
answers. Test your own workload before switching, particularly for long prompts and concurrent clients.

## Local results

One RTX 5070 Ti 16 GB under WSL2, four slots, serial requests, automatic expert cache.
Times include prompt processing, reasoning and response handling after warmup, excluding model load.

| Configuration | Slice exact per run | 48 requests, round 1 | Round 2 |
| --- | ---: | ---: | ---: |
| Original coding, none | 9/48 | 9.73 s | 9.78 s |
| Original coding, low | 48/48 | 15.21 s | 14.99 s |
| Fast coding, low | 48/48 | 8.02 s | 7.84 s |

With low effort, total wall time fell 47.5%. Mean request-level expert hit rate rose
from 53.6% to 95.4%. The two low configurations generated 2,588 and 2,587 tokens respectively
across both runs. On 72 separate math, field and Python checks both scored 72/72 each run.
The original took 20.59 and 20.07 seconds, fast took 12.02 and 11.96 seconds.
These small paired workloads share task templates. They do not establish general coding accuracy.

In a separate four-start comparison, we left reasoning unset for both presets.
The general preset (alias `qwen4`) took 15.82 and 15.67 seconds. Fast coding
(`qwen4-code`) took 7.91 and 7.80 seconds. Each scored 48/48 twice.
This 50.1% reduction includes a change in output length (1,517 versus 1,294 generated
tokens per run). Use the matched low runs above to isolate expert placement.
To repeat, use the same warmup and run order below with `--effort default` and
the corresponding alias, measuring just one slice pass per server.

## Reproduce the measurement

Run one server at a time. Copy the original coding configuration beside the model too.
Start the original, fast, fast and original configurations in that order, restarting
even between the two fast runs. Disconnect other clients. In a second shell define

```sh
measure() {
  uv run --locked python -m tools.evaluate_exact --model qwen4-code --port 8080 \
    --strict --code-only --count "$1" --offset "$2" --effort "$3" \
    --max-output-tokens 1024 --report "$4.json"
}
```

Use fresh report names. On each server run `measure 1 40 low warm-A1` first, replacing
`A1` with the current run ID. Then use these pairs of commands. The none runs can exit
with status 1 for wrong answers. Keep their complete reports and check for errors.

| Server | First | Second |
| --- | --- | --- |
| Original A1 | `measure 12 0 low A1-low` | `measure 12 0 none A1-none` |
| Fast B1 | `measure 12 0 low B1-low` | `measure 12 0 none B1-none` |
| Fast B2 | `measure 12 0 none B2-none` | `measure 12 0 low B2-low` |
| Original A2 | `measure 12 0 none A2-none` | `measure 12 0 low A2-low` |

```sh
uv run --locked python -m tools.compare_exact_speed \
  --round A1-low.json A1-none.json B1-low.json \
  --round A2-low.json A2-none.json B2-low.json
```

The checker regenerates all 12 slice problems in Korean, English, Japanese and Spanish.
Each round requires both low runs to score 48/48, fast to beat original low, and fast to
finish within 110% of original none. It checks submitted answers and report consistency.
Record server logs, profiles and run order separately. The reports alone cannot establish
which server produced them. For the mixed check after each pair, use `--offset 24 --count 6`
with low effort and omit `--code-only`.

## Calibration

The included ranking came from 12 other Python programs in four languages.
To collect a local ranking, follow [the calibration guide](fast-replay.md) with the coding
preset's model entry and the calibration preset's engine settings. Choose a fresh absolute
save path, set `expert-profile-save-every` to 0.1 and run

```sh
HEXA_CALIBRATE_MODEL=qwen4-code HEXA_CALIBRATE_GROUP=code \
  uv run --locked python -m unittest serve.tests.test_replay.Calibrate
```

Unload the model to save. The [code group](configuration/qwen4-calibration-prompts.json)
uses 48 sequential requests with low effort and a 192-token limit. Ranking order can vary
between calibration runs. Use the bundled ranking for comparisons.
