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

## Reduce stray Latin words in Korean prose

With a matching server and native build, select `--script-filter auto-ko`
or send `"script_filter": "auto-ko"` on one request. The default remains
`off`. This adds a soft penalty to the existing `auto` policy in serve mode.

The extra check needs a recognized turn boundary and a generated end-of-thinking
token. The latest user text must contain Hangul and no detected Latin letters,
other tracked scripts or code markers. After thinking, the first Hangul token
enables the check. Latin text before that point leaves it off. A backtick or
angle bracket disables it for the rest of the reply.

A token containing consecutive lowercase ASCII letters or an accented Latin
letter gets one redraw with a −5 logit adjustment. Uppercase acronyms and
single ASCII letters remain available. A word split across tokens can still
pass through. This heuristic can affect wanted terms, names or quotations.
Use `"script_filter": "auto"` for translation, code and mixed-language work.

## Check the native script filter

After building the CPU test target, run `ctest --test-dir <build-dir> -R "^script_guard_test$" --output-on-failure`.
The test compares every Unicode scalar encoded as individual byte tokens with the same scalar in intact UTF-8.
It also checks mixed token boundaries, end tokens and vocabulary replacement. This checks consistency within
the supported script ranges. It does not evaluate translation or infer a target language from instructions.

## From report to fix

Prioritize lost or corrupted output and reproducible regressions. Capture a failing case before changing one component. Check the affected language and a neighboring case that must remain unchanged. Include the smallest regression test and the before/after results in the pull request. For open-ended tasks, ask a fluent reviewer to document acceptable variants before scoring.

## Audit recorded answers offline

Use `tools.audit_answers` for final answers in Korean (`ko`), English (`en`),
Japanese (`ja`) or Chinese (`zh`). It reads two UTF-8 JSON Lines files. Prepare
the manifest before generating replies. Use unique opaque string IDs.

Example `cases.jsonl`

```json
{"id":"01","language":"ko","expected":"서울"}
{"id":"02","language":"ko","required":["회의실"],"allow":["Hexa"]}
```

Example `replies.jsonl`

```json
{"id":"02","status":"completed","answer":"Hexa 회의실에서 meet해요."}
{"id":"01","status":"completed","answer":"서울"}
```

```sh
python -m tools.audit_answers cases.jsonl replies.jsonl > report.json
```

The example has one exact match and one suggestion for review (`LATIN`).
Only the final answer belongs in `answer`. Keep reasoning, tool output and
credentials out of the files. The report includes IDs and SHA-256 hashes of
the original UTF-8 answers. Hashes of short answers can be easy to guess.

- A missing ID stays in the denominator. Empty replies, `failed`, `incomplete`
  and `cancelled` statuses, mismatches, missing literals and suspected loops set
  exit code 1. A malformed panel, duplicate ID or unexpected reply ID sets code 2.
- `expected` compares NFC text after trimming outer whitespace. `required`
  checks literal substrings. Neither grades meaning. Omit both for open-ended replies.
- The loop check looks for at least six repetitions spanning at least 48
  characters at the end, with a unit up to 96 characters containing a letter.
  Inspect positives for intentional repetition. Matching exact answers are exempt
  from the loop and script checks.
- `review_scripts` lists unexpected writing systems for the requested answer
  language. Suggestions alone do not fail a run. The check skips simple Markdown
  code spans, ASCII web URLs, common abbreviations and the case-specific `allow`
  list of literal terms. Names and unusual formatting can trigger false alarms.
  A switch between languages sharing a script can go undetected.

### Check the reviewer against independent labels

Hide model names, settings, timings and automatic flags. Ask reviewers to
label the original answers and bind each label to its unmodified answer hash.
Use `yes` for unintended mixing, `no` for acceptable text and `unsure` for
ambiguous cases. Use a fresh panel after tuning rules.

```json
{"id":"01","sha256":"<64 lowercase hexadecimal characters>","mixing":"no"}
```

Run `python -m tools.audit_answers cases.jsonl replies.jsonl --labels labels.jsonl`.
Provide one label per manifest ID. A missing label or a stale hash stops scoring.
The `validation` section reports false positives, misses and their denominators
by language. Each rate is null when its denominator is zero. Unusable and
uncertain cases have separate counts. Review both groups before comparing runs.
