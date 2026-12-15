# CPU worker count for Korean prose

On a Core Ultra 7 270K Plus with 24 logical CPUs available to WSL2, try
setting `engine.pool-workers` to 20 in a copy of
[384K Prose](configuration/qwen4-35b-5070ti-384k-prose.json). Restart
the server and compare with the shipped value of 12. Leave the default
in place on smaller or shared machines until you test it there. This
changes CPU expert processing within a single request. The single user
limit stays in place.

```sh
cp docs/configuration/qwen4-35b-5070ti-384k-prose.json models/prose-local.json
# Edit only engine.pool-workers for the second condition.
bin/basalt serve --config models/prose-local.json
```

## Local QuantumAI results

We used the same engine at Hexa `1314c2ae` for both settings. GPU and
pack were one RTX 5070 Ti 16 GB at 300 W and Qwen4-35B-A3B NVFP4 on
WSL2 ext4. CUDA was 13.3 and the driver was 621.12. Both used the preset's
6,694 initial expert slots, Korean expert profile and draft vocabulary,
640 MiB replay budget, 416 MiB reserve, INT8 KV, 393,216 context,
DFlash2 spec 8, low reasoning, reproducible mode, temperature 0 and seed 97.
Local overrides covered paths, port and alias. SHA-256 fingerprints follow.

- Hexa `85340f2032bfc4d0ceed525ec3f8526296780d231a1547d52b1e870d19f3caf6`
- QuantumAI backend `39bdb048a0ef97da3cab03aa83deca0db55c879ef98b797928e903c697791779`

Each fresh start sent 392,679 uncached tokens through the app relay.
Retrieval of three values passed on all four starts. Then the local
WebSocket client used a fresh read-only thread per task. The order was
one control, 12 development chats, 16 held-out chats, 78 more controls
and an eight-chapter story. Only the 12 development chats had been used
to tune worker count. The rates below describe short chats following
the retrieval test. The long document was a separate request.

| Start | Workers | Retrieval s | Held-out generated/s | Held-out delivered/s | Development generated/s | Development delivered/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 12 | 27.55 | 239.59 | 140.62 | 236.31 | 137.14 |
| B1 | 20 | 27.55 | 243.07 | 142.62 | 239.64 | 138.83 |
| B2 | 20 | 27.59 | 242.56 | 142.25 | 239.97 | 139.16 |
| A2 | 12 | 27.56 | 239.63 | 140.72 | 236.70 | 137.36 |

For the 16 held-out questions the pooled gain was 1.34% for generation
and 1.25% for delivery. Paired bootstrap 95% intervals were +1.17 to
+1.49% and +1.08 to +1.41% respectively. We resampled question IDs
10,000 times with both starts per setting kept together (seed 97).
These intervals describe question variation on this host. Host-to-host
variation and browser or remote network latency remain unmeasured.

All 108 answers per start matched, including generated, reasoning,
proposed and accepted counts. All stories had 2,331 generated tokens,
eight chapters in order, at least 323 characters per chapter and the
end marker. Literal control accuracy stayed at 76/79. The answers at
103, 150 and 156 appended a Korean particle to the expected location.
One chat contained four Han characters in every run. The B2 story
request trace was missing at shutdown. Its output and model-call log
were complete. All 107 shared requests matched after excluding message
IDs, cache keys and client metadata.

## Check the rates

In the [turn measurements](qwen4-appw.tsv) group by worker setting
and select `kind=held` or `kind=seen`. Divide 1,000 times the sum of
`n` by total decode milliseconds (`ms`) for generation. Divide 1,000
times the sum of `visible` by total `elapsed` milliseconds for delivery.
The model tokenizer counted the final answer without special tokens.
Elapsed time runs from turn submission through WebSocket completion.
`first` is time to first nonempty text in milliseconds. `prompt` is
model prompt time in milliseconds. `cjk` counts Han, kana and Cyrillic
characters as a screening heuristic. Exact scores use trimmed literal
equality. The table excludes prompts, private application context and
answer text. Repeating the measurements requires the same local fixtures.
