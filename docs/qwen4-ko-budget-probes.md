# Korean thinking budget probes

[The 80 synthetic prompts](qwen4-ko-budget-cases.tsv) exercise two separate risks.
The first 64 are eight families of Korean word problems. They test the cost of
forcing a cap on tasks that should retain their reasoning budget. The last
16 test short, two-sentence recall with an exact answer. Score the two groups
separately. Neither measures free-form writing quality.

Run every item once per policy and repetition. Start a new conversation per
item. Save one JSON object per line with integer `item`, string `finish`
(the Chat Completions finish reason) and string `text` (visible text).
Do not include the hidden reasoning. Use a separate file per run.

```sh
python3 tools/score_ko_budget.py run.jsonl
python3 -m unittest tools.test_score_ko_budget
```

For problems the last nonempty line must contain just the number or weekday.
Thousands separators must be in the right places. For recall the entire answer
must match, ignoring spaces and an optional final period. A single pair of
Markdown bold markers is allowed. Truncated or blank answers fail even if the
expected string appears. The scorer rejects duplicate, missing and unknown IDs.

Compare wrong IDs as well as totals. Record newly wrong cases separately from
newly correct ones. An explicit request budget bypasses server routing. Test
the automatic policy with the budget field absent and verify eligibility
separately. Keep the original outputs so the same scorer can be applied to
all policies.
