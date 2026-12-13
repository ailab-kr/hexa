<h1 align="center"><img src="docs/brand/ailab-hexa.png" width="100%" alt="Hexa by ailab-kr"></h1>
<p align="center"><strong>Local LLM inference on NVIDIA Blackwell GPUs</strong></p>
<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a> · <a href="docs/models/index.md">Models</a> · <a href="docs/configuration/index.md">Configuration</a> · <a href="CONTRIBUTING.md">Contributing</a> · Logo <a href="docs/brand/ailab-mark.svg">SVG</a> / <a href="docs/brand/ailab-mark.png">PNG</a></p>

**Hexa** is an open-source inference engine from [ailab-kr](https://github.com/ailab-kr). Run models on your hardware, connect apps through OpenAI-compatible and Anthropic-compatible APIs, and [rerun the multilingual checks](docs/multilingual.md) to see how sampling settings affect accuracy and formatting.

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
