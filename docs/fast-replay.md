# Calibrated Qwen4 replay

This optional example uses a fixed ranking of experts for a mixed GPU and system memory deployment. It targets one GPU and a Qwen4-35B-A3B NVFP4 pack with DFlash2. It preserves single-slot queueing. Calibration and scoring use separate prompts.

The normal server settings are unchanged. Start with [plain replay](replay.md) if the model fits entirely on the GPU or your build lacks the profile flags.

## Choose how to rank experts during calibration

By default the saved profile ranks GPU-resident experts first. This helps when resuming
the same work. For a calibration set of independent requests you can instead rank by
accumulated routing counts. In the calibration config set `engine.exp` to
`"profile_by_usage=1"`. If `exp` already contains switches, append
`,profile_by_usage=1` to the string. Keep adaptive swaps enabled and use a new
`expert-profile-save` path. An existing file can change the initial placement.

This experiment only affects the rank written when the Qwen4 engine saves a profile.
It uses the same file format and breaks usage ties by the starting rank and then by
expert index. Replay with `expert-profile` as usual. A different initial placement can
change greedy outputs. Check exact answers, repeatability, visible text and latency on
separate inputs before deploying a new ranking. Keep the old profile for rollback.

## Prepare two profiles

1. Copy [qwen4-calibrate.json](configuration/qwen4-calibrate.json) beside your model. Set the model filename. Set `expert-profile-save` to a new, writable **absolute** path ending in `general.prof`. Use forward slashes in JSON on Windows. An existing profile can affect initial placement. Use a fresh filename for each run.
2. Start a dedicated local server with `bin/basalt serve --config /path/to/qwen4-calibrate.json` or the Windows executable. Leave other clients disconnected. Wait for the server to load.
3. Run this command from the checkout in PowerShell. The [calibration inputs](configuration/qwen4-calibration-prompts.json) contain eight general prompts and sixteen office, language and coding prompts. This step uses the first group.

```powershell
$env:HEXA_CALIBRATE_MODEL = "qwen4"
$env:HEXA_CALIBRATE_GROUP = "general"
uv run --locked python -m unittest serve.tests.test_replay.Calibrate
```

4. Unload the model in the local console to save its profile. Confirm the file exists and stop the server. Forced termination may lose the profile.
5. Change the save path to a fresh `work.prof`, restart the server and repeat with `$env:HEXA_CALIBRATE_GROUP = "work"`. Unload again and stop the server. Clear both calibration variables. On Linux, use `export NAME=value` and `unset NAME` instead.

## Merge and replay

Combine the two profiles and the original ranking for the same architecture and pack. The example below assumes the two new files are in the current directory. Locate the original in the matching engine distribution.

```sh
python tools/merge_expert_profiles.py general.prof work.prof data/profiles/qwen4exp-40x256.prof -o combined.prof
```

The tool averages ranks with equal weights. Ties use layer and expert order. It validates the complete v1 ranking and inverse table and refuses to overwrite output. Matching dimensions alone cannot establish that two files came from the same model. Keep records of the model and all three input file hashes.

The default orders experts by mean rank. When the workloads favor different
experts, try reciprocal rank fusion to give more weight to high ranks in
either profile.

```sh
python tools/merge_expert_profiles.py general.prof work.prof --rrf-k 1023 -o fused.prof
```

Each input contributes `1 / (K + rank)` with ranks starting at 1. Larger
sums come first. Smaller nonnegative values of K give the highest ranks
more influence. Both methods break ties by layer and then expert. Measure
each workload separately on held-out prompts. A new placement can change
the output even with a fixed seed.

Copy [qwen4-replay-fast.json](configuration/qwen4-replay-fast.json) next to the pack, set the model name and replace `expert-profile` with the absolute path to `combined.prof`. Start the server with that config. The ranking is read at startup. No adaptive swaps or writes to the profile occur during replay.

## Check placement across restarts

A fixed ranking controls **which** experts fit first. With `expert-cache` set to
`auto`, the **number** of resident experts still depends on available GPU memory.
Check the startup log for the expert cache slot count, and check for runtime cuts
during prompt processing and KV growth. If replies drift after restart, test an
explicit integer `expert-cache` under `engine` with room below the smallest
observed capacity. The engine can refuse a count that does not fit. Keep the VRAM
reserve and repeat both correctness and timing checks after changing the count.
Use the [regression runner](evaluation.md) with a fresh reference for that count.

## Test several active slots

The [four-slot example](configuration/qwen4-replay-batch.json) uses the same merged
profile. Replace the model filename, profile path and expert count with values for
your machine. The sample count of 5,100 is an experiment on a 16 GB card with
Qwen4-35B-A3B NVFP4, DFlash2, int8 KV and 8,192 tokens per slot. There is no
universal count for a given VRAM size. Leave room for all active slots and their
KV growth. Compare to an ordinary server with the same slot count using
[service checks](evaluation.md#measure-concurrent-service).

On the single-GPU Qwen4 host-planned speculative path with elastic KV, combining
`reproducible` and `diag-tier-frozen` prepares additional CUDA graphs at startup.
This covers up to four overlapping draft windows, subject to the verifier's row
limit and available memory. It trades startup time and GPU memory for fewer
first-use graph allocations during concurrent requests. The CPU verification
diagnostic (`diag-fixed-experts`) keeps its existing path.

Inspect the startup row count and subsequent cache changes. Unprepared shapes
can still be captured on demand. KV allocation can still reduce residency. Test
both immediately after load and after restarting, since a repeat in an already
warm process can miss an initial change. Recheck a sustained workload before
deploying. This mode does not guarantee identical answers.

### Size the cache automatically

For a new device, try `"expert-cache": "auto"` under `engine` in the four-slot
example. This setting only chooses how many ranked experts to fit. It still
uses the profile you supplied. On single-GPU Qwen4 DFlash2 batch replay with
elastic KV, `reproducible` and `diag-tier-frozen` enabled, a partial cache leaves
room for these allocations before serving starts:

- Batch graphs beyond the space already set aside and graph headroom.
- Each slot's remaining KV and state mappings, including slots not yet used.
- Draft ring buffers for additional active slots.

The startup log reports the requested space and the old and new counts under
`frozen replay`. The planner rounds down in blocks of 64 slots where possible
to absorb small changes in available memory. It preserves the minimum cache
needed for prompt processing and gives up at most one eighth of the initial
slot count. Large contexts can exceed this allowance. Check the actual count
after load and during your longest concurrent workload. Memory pressure can
still shrink the cache. An explicit integer bypasses this adjustment, as does
the CPU diagnostic. The normal serving configuration is unchanged.

Repeat the service checks after a restart. Automatic sizing does not evaluate
answer quality. Retain a tested manual setting if a different placement causes
a regression on your workload.

## Compare before adopting

Use the [full replay check](replay.md) on the ordinary server first. Set the same model alias, context, KV format, drafter and memory reserves as the candidate. Record a baseline report. Run again with the calibrated configuration, then compare a fresh restart to the first calibrated report. Keep the number of slots in the report notes. Four clients submitting to a one-slot server queue behind one another.

Collect both weighted decode speed and wall time. A change in expert placement can change token selection, answer length and correctness. Inspect every failed case. Try additional unseen inputs from your workload before adopting a profile. Recalibrate after changes to the model, available memory or hardware. Keep learned profiles local unless you have reviewed them for publication.

## Measure draft acceptance during the answer

Run one local Qwen4 server with draft logging enabled. Give the client the same
file path. The client reads only records appended during this run.

```sh
python -m tools.measure_visible_latency --port 8080 --count 1 --draft-log /tmp/draft.log --report report.json
```

Use an idle server with no tools and at most one initial reasoning block.
A reply may span two engine passes if the server supplies the
[per-pass counts](evaluation.md#measure-visible-output-and-draft-acceptance). Keep the log open throughout the run. The client
checks per-request totals against server usage and rejects mismatches. The log
has no request IDs, so unrelated traffic with identical counts can go undetected.

In `draft_phases`, compare `answer` with `reasoning`. Acceptance is total
accepted drafts divided by total offered. A phase without proposals has a null
rate. Windows spanning the transition and final windows (which may contain
EOS) have separate buckets. The first window of each pass counts only the generated token
after any forced prompt rows. Mean window time sums the three native timing
fields per window. Use visible answer tokens and end-to-end time to measure
delivery speed. Window timing alone omits application overhead.

## Reproduce a startup memory budget

A long turn can grow the KV cache and evict different numbers of experts
across restarts. This can change later answers even at temperature zero.
On a single GPU with elastic KV and reproducible DFlash2 request tiers, look
for `reproducible elastic KV: ... MiB free in the startup budget` after
loading. Measure several starts. For example, if each has at least 672 MiB,
set `engine.exp` to `"request_tiers=1,kv_replay_mib=672"` and keep any
other experiment settings unchanged.

The experimental value fixes the free space in the initial plan **before**
the VRAM reserve is deducted. It does not allocate memory or change the
configured context length. Use a positive multiple of 32 MiB no larger
than the measured startup budget. Startup fails if the GPU cannot meet the
request. Omit the key or use zero for the original automatic budget.

Replay the same requests in order and compare output hashes and token counts.
A smaller budget can evict more experts or limit admission. The live memory
check still applies. Different histories, tools, output limits, model builds
or concurrent GPU allocations can change results. Confirm long inputs
separately before choosing a budget.
