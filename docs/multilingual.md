# Multilingual accuracy checks

Start with one reported failure. Capture the smallest synthetic prompt, expected output, actual output, input and output languages, and any text that must survive exactly. [Open a field report](https://github.com/ailab-kr/hexa/issues/new?template=field-report.md) in any language. Leave out private logs, keys and customer data.

## Run a paired check

Start a real local model using the [quick start](../README.md). Use its exact ID from `GET /v1/models`. The test sends 30 requests to loopback and prints the case, filter setting, output and classification. It expects a local endpoint without authentication.

```sh
export HEXA_TEST_MODEL='your-model-id'
export HEXA_TEST_PORT=8080
uv run --locked python -m unittest serve.tests.test_multilingual.Live
```

In PowerShell, set `$env:HEXA_TEST_MODEL = 'your-model-id'` and `$env:HEXA_TEST_PORT = '8080'` before running the same Python command. To check order effects, restart the server and set `HEXA_TEST_REVERSE=1` for a second run. Unset the test variables afterward.

Each prompt runs with `script_filter` set to both `off` and `auto`, temperature 0, seed 97, reasoning effort `none` and a 32-token output limit. Keep weights, tokenizer, engine revision, hardware, KV format and draft settings fixed. Record all of these when sharing results. Compare settings per case and repeat unstable results.

## Read the results

- **exact** requires a completed response and an exact match after Unicode NFC normalization and trimming outer whitespace.
- **presentation** identifies differences limited to case folding or one pair of Markdown bold markers on a word. These still fail the exact check. The mixed-script ID always requires an exact match.
- **mismatch** needs inspection. Check the selected answer, extra prose, unwanted script changes and missing characters separately. A missing or incomplete response is an error.

The live test returns a failure for any non-exact answer. Offline CI tests the scorer and request handling. The 12 one-word choices, one mixed-script ID and two cross-script requests are diagnostics. They cannot estimate fluency or rank language quality. A script may be absent from the prompt and still be required in the answer. Keep the filter configurable.

## Check the native script filter

After building the CPU test target, run `ctest --test-dir <build-dir> -R "^script_guard_test$" --output-on-failure`.
The test compares every Unicode scalar encoded as individual byte tokens with the same scalar in intact UTF-8.
It also checks mixed token boundaries, end tokens and vocabulary replacement. This checks consistency within
the supported script ranges. It does not evaluate translation or infer a target language from instructions.

## From report to fix

Prioritize lost or corrupted output and reproducible regressions. Capture a failing case before changing one component. Check the affected language and a neighboring case that must remain unchanged. Include the smallest regression test and the before/after results in the pull request. For open-ended tasks, ask a fluent reviewer to document acceptable variants before scoring.
