# Multilingual accuracy checks

Start with one reported failure. Capture the smallest synthetic prompt, expected output, actual output, input and output languages, and any text that must survive exactly. [Open a field report](https://github.com/ailab-kr/hexa/issues/new?template=field-report.md) in any language. Leave out private logs, keys and customer data.

## Run a paired check

Start a real local model using the [quick start](../README.md). Use its exact ID from `GET /v1/models`. By default the test sends 30 requests to loopback and prints the case, filter setting, output and classification. It expects a local endpoint without authentication.

```sh
export HEXA_TEST_MODEL='your-model-id'
export HEXA_TEST_PORT=8080
uv run --locked python -m unittest serve.tests.test_multilingual.Live
```

In PowerShell, set `$env:HEXA_TEST_MODEL = 'your-model-id'` and `$env:HEXA_TEST_PORT = '8080'` before running the same Python command. To check order effects, restart the server and set `HEXA_TEST_REVERSE=1` for a second run. Unset the test variables afterward.

Each prompt runs with `script_filter` set to both `off` and `auto`, temperature 0, seed 97, reasoning effort `none` and a 32-token output limit. Keep weights, tokenizer, engine revision, hardware, KV format and draft settings fixed. Record all of these when sharing results. Compare settings per case and repeat unstable results.

## Separate prompt and filter effects

Choose a suite, then run it once with the original instructions and once with
`HEXA_TEST_STRICT=1`. This adds the same system instruction to every request to
preserve option case and follow the requested output format. It changes the input
and is intended for short answers only. The grading rules stay fixed.

For a short-answer application, try these fields on a single Responses request.
Check the result on your own inputs before adopting them. In particular, an
English prompt may explicitly require output in a script absent from the input.

```json
{
  "instructions": "Return only the requested answer, without explanation, punctuation or Markdown. When choosing between options, copy the correct option exactly, preserving case. Follow any explicit formatting or target language requirement.",
  "script_filter": "off"
}
```

| Setting | Requests per run |
| --- | --- |
| Default | 15 prompts × two filter modes |
| `HEXA_TEST_EXTENDED=1` | 24 prompts × two modes, including weekday translations, identifiers and number formats |
| `HEXA_TEST_TRANSFER=1` | Eight separate prompts × two modes. Takes precedence over extended mode. Keep these aside while tuning. |

Set `HEXA_TEST_REPORT` to a new JSON filename. The file stores normalized answer
hashes, grades, error categories and per-case filter outcomes. The terminal still
prints answers. Save a fresh report after a restart using `HEXA_TEST_REVERSE=1`
and `HEXA_TEST_REFERENCE` pointing to the first file. The comparison requires
opposite order, matching suite and request settings, and identical normalized
answers for every case and mode. Two missing answers never count as a match.
Keep separate references for each system instruction and suite.

Compare `off_only` and `auto_only` cases first. A pair with a failed request is
`unavailable`. Both modes can be wrong in the same way. Inspect `neither` cases
even when the hashes are stable. The optional `extra_scripts` field flags letter
groups absent from the expected answer using a limited set of Unicode name
prefixes. It cannot identify a language, distinguish Han characters used across
languages or detect every script. It never changes the grade.

## Read the results

- **exact** requires a completed response and an exact match after Unicode NFC normalization and trimming outer whitespace.
- **presentation** identifies differences limited to case folding or one pair of Markdown bold markers on a word. These still fail the exact check. Identifiers and numeric formatting tasks always require an exact match.
- **mismatch** needs inspection. Check the selected answer, extra prose, unwanted script changes and missing characters separately. A missing or incomplete response is an error.

The live test returns a failure for any non-exact answer. Offline CI tests the scorer and request handling. The 12 one-word choices, one mixed-script ID and two cross-script requests are diagnostics. They cannot estimate fluency or rank language quality. A script may be absent from the prompt and still be required in the answer. Keep the filter configurable.

## Allow an explicit output script

On a matching Hexa server and native build, send `"script_filter": "auto+hangul"`
for a Hangul response to an English prompt. Use `auto+cjk` for Han characters,
`auto+kana` for Japanese including kanji, or combine names such as `auto+hangul+cjk`.
The remaining supported names are `cyrillic`, `arabic`, `hebrew`, `thai` and `devanagari`.
These are per-request additions to the scripts already permitted by auto. They do not
force translation or infer the desired language. The server-wide modes are unchanged.
Only allow scripts requested by the caller. Older native builds reject the new syntax.

Set `HEXA_TEST_TARGETED=1` to compare off with this policy. In the report the auto
column keeps its name and each row records its actual `script_filter`. The probes
map explicit prompt requirements to scripts before inference. No generated answer
or reference string is consulted.

## Check the native script filter

After building the CPU test target, run `ctest --test-dir <build-dir> -R "^script_guard_test$" --output-on-failure`.
The test compares every Unicode scalar encoded as individual byte tokens with the same scalar in intact UTF-8.
It also checks mixed token boundaries, end tokens and vocabulary replacement. This checks consistency within
the supported script ranges. It does not evaluate translation or infer a target language from instructions.

## From report to fix

Prioritize lost or corrupted output and reproducible regressions. Capture a failing case before changing one component. Check the affected language and a neighboring case that must remain unchanged. Include the smallest regression test and the before/after results in the pull request. For open-ended tasks, ask a fluent reviewer to document acceptable variants before scoring.
