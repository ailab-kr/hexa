<h1 align="center"><img src="docs/brand/ailab-hexa.png" width="100%" alt="Hexa by ailab-kr"></h1>
<p align="center"><strong>Hexa · Adaptive Local Inference Engine</strong></p>
<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a> · <a href="docs/models/index.md">Models</a> · <a href="docs/configuration/index.md">Configuration</a> · <a href="CONTRIBUTING.md">Contributing</a> · Logo <a href="docs/brand/ailab-mark.svg">SVG</a> / <a href="docs/brand/ailab-mark.png">PNG</a></p>

**Hexa** is an open-source inference engine from [ailab-kr](https://github.com/ailab-kr) for NVIDIA Blackwell GPUs. Run models on your hardware and connect apps through OpenAI-compatible and Anthropic-compatible APIs.

**Our vision** is to deliver accurate answers sooner by adapting inference to the GPU, model, language and task. A short conversation and a difficult calculation need different amounts of reasoning. Our [six-stage roadmap](#roadmap) starts with measuring what reaches the user and checking that faster answers remain correct and reproducible.

**Korean conversation on one RTX 5070 Ti (16 GB)** · Use [384K Chat](docs/qwen4-5070ti.md#korean-chat-on-one-card) for Qwen4-35B-A3B NVFP4. It keeps the 393,216-token limit and low reasoning, adapts GPU expert placement and expands the Korean draft vocabulary. See the [QuantumAI checks](docs/qwen4-korean-replay.md#operating-decision) for accuracy, replay and delivery rates. The [fixed 384K preset](docs/qwen4-5070ti.md#long-documents-on-one-card) remains available.

For Korean writing, [384K Prose](docs/qwen4-korean-prose.md) reduces stray Latin words. Check the 640 MiB startup budget before using it.

[Korean inference measurements on one RTX 5070 Ti](docs/qwen4-ko-evidence/README.md) · Across 44 short chats with a 384K context limit, the local QuantumAI backend generated 251.19 tokens/s and delivered 148.12 visible tokens/s. The study also covers a separate 8K llama.cpp comparison, CUDA experiments and draft selection failures, with per-request data.

**Smaller cards** · [Dory 2.0 4B](docs/models/dory2.md) takes about 5 GiB with a 65,536-token context and handles tools, code and long documents. Its Korean writing is weak.

For short Korean questions, 384K Prose [caps thinking at 96 tokens](docs/qwen4-short-ko.md), which delivered visible text sooner in QuantumAI at slightly lower engine generation. Other presets leave the cap off.

**Project status · Early development.** Hexa is a fork of [Basalt](https://github.com/jesdga95/basalt), which builds on [Strata](https://github.com/Niko1221/Strata). The name comes from the hexagonal columns found in cooling basalt. The native executable is still called `basalt` and model files keep their `.basalt` extension. Build from this repository to get Hexa's changes.

## Start with the API

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12 or newer. The mock server runs a scripted reply, so you can check a client integration before downloading weights.

```sh
git clone https://github.com/ailab-kr/hexa.git
cd hexa
uv sync --locked
uv run --locked python -m serve.server --mock-engine --host 127.0.0.1 --port 8080
```

Open the [console](http://127.0.0.1:8080/) or the [request monitor](http://127.0.0.1:8080/api-monitor). Keep the server running and save the following as `hello.py` in another terminal. Run `uv run --locked python hello.py`.

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8080/v1"
with urlopen(f"{base}/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]

body = {"model": model, "input": "한국어로 짧게 인사해 주세요.", "max_output_tokens": 256}
request = Request(f"{base}/responses", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request, timeout=120) as response:
    result = json.load(response)

print(result["status"])
for item in result["output"]:
    for part in item.get("content") or []:
        if part["type"] == "output_text":
            print(part["text"])
```

A successful mock request prints `completed` and a canned response. With a real model loaded, the same request asks for a short greeting in Korean. If several models are registered, select the intended model ID instead of the first entry.

## Run a model on a GPU

| Component | What you need |
| --- | --- |
| Hardware | NVIDIA Blackwell GPU (sm_120) on Linux or Windows x64, or a supported [Arm64 system](docs/arm64.md) (sm_121) |
| Build | CMake 3.30+ for the release preset, CUDA toolkit, and a supported C++ compiler. Check [build requirements](docs/building.md) and [platforms](docs/platforms.md). |
| Model | A compatible [model pack](docs/models/index.md) with sufficient VRAM and system memory. Weights have their own licenses. |

**Qwen4-35B-A3B is Hexa’s first priority for optimization and regression testing.** Stop the mock server with Ctrl+C. Follow the [model guide](docs/models/qwen4-35b-a3b.md) to place `Qwen4-35B-A3B-NVFP4.basalt` in `models/`, then run these commands from the repository root.

```sh
cmake --workflow --preset release
bin/basalt doctor
bin/basalt serve --model ./models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8080
```

On Windows, use `.\bin\basalt.exe` for the last two commands. Check [health and startup](docs/running.md) if loading fails. The examples bind to the local machine.

### Qwen4-35B evaluation

For four independent requests at once, try the [5070 Ti batch preset](docs/qwen4-5070ti.md#optional-batch-preset-for-four-independent-requests).

See the [RTX 5070 Ti guide](docs/qwen4-5070ti.md) for single-card results and experimental dual-card configurations.

Stop the ordinary server first. Copy [qwen4-35b.json](docs/configuration/qwen4-35b.json) next to
the model in `models/`. Run from the repository root so the bundled expert ranking resolves.
The [four-slot preset](docs/models/qwen4-35b-a3b.md#hexa-evaluation) uses an 8,192-token context
and automatic expert placement. Run the second command in a separate terminal once loaded.

```sh
bin/basalt serve --config models/qwen4-35b.json
uv run --locked python -m tools.evaluate_replay qwen4 runs/first --save-answers
```

For Python output questions, try the [Qwen4 coding preset](docs/models/qwen4-35b-a3b.md#python-output-tasks). It enables low reasoning effort when the request leaves the effort unset. For repeated short Python prompts, the [fast coding preset](docs/qwen4-code-speed.md) keeps low effort and changes which experts stay on the GPU.

## Roadmap

[384K Chat in QuantumAI](docs/qwen4-korean-replay.md#validation-in-quantumai) · On one 300 W RTX 5070 Ti, the local app backend generated 226.0 tokens/s and delivered 126.6 visible tokens/s across two runs of 20 Korean chats. Each run followed a 392,679-token retrieval test. All 40 chats completed. The [earlier 100-chat experiment](docs/qwen4-korean-replay.md#what-the-client-received) shows how failures affect delivery.

**Current focus · Stage 1.** We are validating how we score Korean conversation on Qwen4-35B-A3B NVFP4 with one RTX 5070 Ti (16 GB). The [visible output measurements](docs/evaluation.md#measure-visible-output-and-draft-acceptance) and [usage-based expert ranking](docs/fast-replay.md#choose-how-to-rank-experts-during-calibration) are available for experiments. Automatic selection by language and task is a research goal.

| Stage | Work | How we decide to advance |
| --- | --- | --- |
| 1. Validate scoring | Check exact answers, unintended language switches, repetition and missing content. | Compare flags with independently reviewed examples. Publish false positives and misses for each language, including names and code. |
| 2. Test expert placement | Calibrate which experts stay on the GPU using separate Korean prompts. | Alternate baseline and candidate runs on held-out requests. Require faster answer delivery with accuracy and replay consistency preserved. |
| 3. Adapt reasoning | Reduce unnecessary reasoning in everyday conversation. Preserve verification for math, code and tool use. | Show fewer reasoning tokens on simple tasks and no accuracy loss on harder ones. |
| 4. Tune DFlash2 | Measure draft acceptance separately during reasoning and visible output. Adjust verification length by confidence. | Show faster visible output and verify that accepted drafts preserve the target model's answers. |
| 5. Prefetch experts | Keep shared experts resident and prefetch likely experts for each workload. | Show a net gain after transfers, eviction and restoration, including when the task changes. |
| 6. Validate in the app | Replay complete turns through QuantumAI, including long-context and restart checks. | Meet both milestone 1 speed targets together in repeated runs with the same settings. Pass the quality and reproducibility checks. |

### Performance goals

These are **targets** for one active request. The first two milestones retain a 393,216-token context limit. Report actual input lengths separately and test retrieval near the limit. The four-slot example above is a separate workload.

| Metric | Milestone 1 | Milestone 2 | Long-term research |
| --- | ---: | ---: | ---: |
| Generation, tokens/s | ≥250 | ≥350 | 1,000 |
| Visible answer delivery, tokens/s | ≥170 | ≥250 | 700 |
| Median time to first visible text | ≤400 ms | ≤250 ms | ≤100 ms |
| Reasoning share in everyday chat | ≤20% | ≤15% | Varies by task |
| DFlash2 draft acceptance | ≥60% | ≥70% | 85% |
| Identical replies on replay | 100/100 | 300/300 | 1,000/1,000 |
| Replies with unintended language mixing | <1% | <0.1% | 0 cases on the test set |

**Why two speed targets?** The engine counts internal reasoning in generation. For delivery, we tokenize only the final answer and divide by the full time from turn submission to completion. Both rates use totals across the same requests. Longer reasoning can raise generation speed while making the user wait longer.

We plan to screen changes on 10–30 cases, validate on 120–300 and reserve at least 1,000 unseen cases for release checks. Compare against the [BF16 reference](docs/precision/quality-suite.md) when numerical behavior changes. Publish failures alongside gains.

Beyond Korean, we plan to test English, Japanese and Chinese across coding, office work and tool use. CUDA kernels, memory transfers and KV cache efficiency are priorities where profiling shows a bottleneck. A native one-million-token context remains an open research question.

## What Hexa changes

Hexa adds request-level token bias to `POST /v1/responses`. This lets a client reuse its token table when switching from a Strata server. Both forms below apply the same adjustment to token ID 57.

| JSON field | Format |
| --- | --- |
| `"logit_bias": {"57": -3}` | Object keyed by token ID |
| `"logit_bias": [[57, -3]]` | Array of integer ID and numeric bias pairs |

Token IDs depend on the tokenizer. Biases must be finite numbers from −100 to 100. Invalid pairs, duplicate IDs in a pair list, and unsupported slot configurations return HTTP 400 before streaming. The mock engine can test request handling, but only a real model can demonstrate a change in token selection.

For Korean output, try `"script_filter": "auto"` in the request. The corresponding configuration key is `script-filter`. Avoid `ban-cjk` for Korean because it also suppresses Hangul. Measure language mixing and task correctness separately. See [sampling settings](docs/configuration/index.md) and [batching](docs/architecture/batching.md).

## Multilingual accuracy and field reports

[Report a workflow need or regression](https://github.com/ailab-kr/hexa/issues/new?template=field-report.md) in any language. Include one public example and the result you need. We prioritize reproducible failures and small fixes with regression tests.

[Run the multilingual checks](docs/multilingual.md) for 12 languages, mixed-script IDs and cross-language instructions. The default filter is `off`. Compare `auto` on your workload, especially when the answer requires a script missing from the prompt.

For Qwen4 evaluations, try the [single-slot replay configuration](docs/replay.md). It queues concurrent requests. The replay test reports text consistency, exact-answer failures and decode speed separately. [Calibrate expert placement](docs/fast-replay.md) and compare decode speed, total elapsed time and exact answers against a saved baseline.

The [regression runner](docs/evaluation.md) checks speed, multilingual answers and restart stability in one command. For cross-script requests, [explicit output scripts](docs/multilingual.md#allow-an-explicit-output-script) let a caller permit Hangul or kanji while retaining the other automatic filters.

## Test and contribute

Run the focused API and console checks without a GPU.

```sh
uv run --locked python -m unittest serve.tests.test_logit_bias serve.tests.test_responses serve.tests.test_live_usage.WebApp
```

For the server suite, run `uv sync --locked --group test` followed by `uv run --locked --group test python -m pytest serve/tests -q`. Native changes also need the checks in the [build guide](docs/building.md).

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Include a minimal example, expected and observed output, and a regression test. For performance changes, report the GPU, model, KV format, prompt length, output length, and sampling settings. Remove private prompts and credentials from shared examples.

## License and credits

Hexa is distributed under the [MIT License](LICENSE). See [Acknowledgments](ACKNOWLEDGMENTS.md) and [third-party notices](THIRD_PARTY_LICENSES) for upstream contributors, dependencies, and model sources.
