<h1 align="center"><img src="docs/brand/ailab-hexa.png" width="100%" alt="Hexa by ailab-kr"></h1>
<p align="center"><strong>Hexa · 하드웨어와 작업에 맞춰 추론하는 로컬 AI 엔진</strong></p>
<p align="center"><a href="README.md">English</a> · <strong>한국어</strong> · <a href="docs/models/index.md">지원 모델</a> · <a href="docs/configuration/index.md">설정</a> · <a href="CONTRIBUTING.md">기여 안내</a> · 로고 <a href="docs/brand/ailab-mark.svg">SVG</a> / <a href="docs/brand/ailab-mark.png">PNG</a></p>

**Hexa(헥사)**는 [ailab-kr](https://github.com/ailab-kr)에서 NVIDIA Blackwell GPU용으로 개발하는 오픈소스 추론 엔진입니다. 내 장비에서 모델을 실행하고 OpenAI 및 Anthropic 호환 API로 앱을 연결할 수 있습니다.

**우리의 비전**은 GPU와 모델, 사용 언어와 작업에 맞춰 추론 방식을 조정해 정확한 답변을 더 빨리 전달하는 것입니다. 짧은 일상 대화와 복잡한 계산에는 필요한 추론량이 다릅니다. [6단계 로드맵](#로드맵)의 출발점은 사용자가 실제로 받는 본문의 속도를 측정하고, 속도를 높여도 정확도와 재현성이 유지되는지 검증하는 일입니다.

**RTX 5070 Ti 16GB 한 장에서 한국어 대화를 할 때** Qwen4-35B-A3B NVFP4의 [384K Chat 프리셋](docs/qwen4-5070ti.md#korean-chat-on-one-card)을 권장합니다. 문맥 한도 393,216토큰과 저강도 추론을 유지하면서 자주 쓰는 전문가를 GPU에 배치하고 한국어 초안 어휘를 확장합니다. [QuantumAI 검증 결과](docs/qwen4-korean-replay.md#operating-decision)에서 정확도, 장문 재현성, 본문 전달 속도를 확인할 수 있습니다. [기존 고정 배치 프리셋](docs/qwen4-5070ti.md#long-documents-on-one-card)도 계속 사용할 수 있습니다.

한국어 글쓰기에서 외국어 단어가 섞인다면 [384K Prose 프리셋](docs/qwen4-korean-prose.md)을 사용해 보세요. 시작 시 GPU 메모리 여유분이 640MiB 이상인지 먼저 확인하세요.

[RTX 5070 Ti 한 장에서 측정한 한국어 추론 성능](docs/qwen4-ko-evidence/README.ko.md) · 문맥 한도를 384K로 설정한 로컬 QuantumAI에서 짧은 대화 44건의 생성 속도는 초당 251.19토큰, 본문 전달 속도는 초당 148.12토큰이었습니다. 별도로 진행한 8K llama.cpp 비교와 CUDA 커널 및 초안 선택 실험도 요청별 측정값과 함께 공개합니다.

짧은 한국어 질문에는 [추론 예산 96토큰 옵션](docs/qwen4-short-ko.md)을 사용할 수 있습니다. QuantumAI에서 본문이 더 빨리 도착했지만 엔진 생성 속도는 낮아져 기본값은 꺼짐으로 유지했습니다.

**메모리가 적은 GPU** · [Dory 2.0 4B](docs/models/dory2.ko.md)는 문맥 65,536토큰에서 약 5GiB를 쓰며 도구 사용, 코드, 긴 문서 작업을 할 수 있습니다. 한국어 글쓰기에는 약합니다.

**현재 개발 초기 단계입니다.** [Strata](https://github.com/Niko1221/Strata)에서 출발한 [Basalt](https://github.com/jesdga95/basalt)를 포크했습니다. 이름은 현무암질 용암이 식으면서 생기는 육각형 주상절리에서 따왔습니다. 호환성을 위해 실행 파일 이름은 `basalt`, 모델 파일 확장자는 `.basalt`로 유지합니다. Hexa의 변경 사항을 사용하려면 이 저장소의 소스를 빌드하세요.

## GPU 없이 API부터 확인하기

[uv](https://docs.astral.sh/uv/)와 Python 3.12 이상을 사용합니다. 모의 서버는 미리 준비한 응답을 반환하므로 모델 파일을 내려받기 전에 앱 연동을 시험할 수 있습니다.

```sh
git clone https://github.com/ailab-kr/hexa.git
cd hexa
uv sync --locked
uv run --locked python -m serve.server --mock-engine --host 127.0.0.1 --port 8080
```

[콘솔](http://127.0.0.1:8080/)이나 [요청 모니터](http://127.0.0.1:8080/api-monitor)를 엽니다. 서버를 실행해 둔 채 다른 터미널에서 아래 예시를 `hello.py`로 저장하고 `uv run --locked python hello.py`를 실행하세요.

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

모의 서버가 정상적으로 응답하면 `completed`와 예시 문구가 출력됩니다. 실제 모델을 불러온 뒤 같은 요청을 보내면 한국어로 짧은 인사를 요청합니다. 모델이 여러 개라면 목록의 첫 항목 대신 사용할 모델 ID를 지정하세요.

## GPU에서 모델 실행하기

| 구분 | 필요 사항 |
| --- | --- |
| 하드웨어 | Linux 또는 Windows x64의 NVIDIA Blackwell GPU(sm_120), 또는 지원되는 [Arm64 장비](docs/arm64.md)(sm_121) |
| 빌드 | 릴리스 프리셋용 CMake 3.30 이상, CUDA 툴킷과 C++ 컴파일러. [빌드 요건](docs/building.md)과 [지원 플랫폼](docs/platforms.md) 참조 |
| 모델 | 호환되는 [모델 파일](docs/models/index.md)과 충분한 GPU 및 시스템 메모리. 모델 가중치에는 개별 라이선스 적용 |

**Hexa의 최우선 최적화·검증 대상은 Qwen4-35B-A3B입니다.** Ctrl+C로 모의 서버를 종료하세요. [모델 안내](docs/models/qwen4-35b-a3b.md)에 따라 `Qwen4-35B-A3B-NVFP4.basalt`를 `models/`에 저장한 뒤 저장소 최상위 폴더에서 실행합니다.

```sh
cmake --workflow --preset release
bin/basalt doctor
bin/basalt serve --model ./models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8080
```

Windows에서는 마지막 두 명령의 실행 파일을 `.\bin\basalt.exe`로 지정하세요. 모델을 불러오지 못하면 [서버 시작 및 상태 확인](docs/running.md)을 참고하세요. 예시에서는 로컬 컴퓨터에서만 접속할 수 있습니다.

### Qwen4-35B 우선 평가

[독립 작업 4건 동시 처리 설정](docs/qwen4-5070ti.md#optional-batch-preset-for-four-independent-requests)은 대화 상태를 재사용하지 않습니다.

[RTX 5070 Ti 구성 안내](docs/qwen4-5070ti.md)에서 한 장용 실측 결과와 두 장용 실험 설정을 확인하세요.

일반 서버를 종료하고 [qwen4-35b.json](docs/configuration/qwen4-35b.json)을 `models/`의 모델 파일 옆에 복사하세요.
전문가 순위 파일을 읽을 수 있도록 저장소 최상위 폴더에서 실행합니다.
[동시 요청 4개용 설정](docs/models/qwen4-35b-a3b.md#hexa-evaluation)은 슬롯당 8,192토큰을 지원하며
GPU 메모리에 맞게 전문가 수를 자동으로 정합니다. 모델이 로드되면 별도 터미널에서 두 번째 명령을 실행하세요.

```sh
bin/basalt serve --config models/qwen4-35b.json
uv run --locked python -m tools.evaluate_replay qwen4 runs/first --save-answers
```

Python 실행 결과를 묻는 작업에는 [Qwen4 코드 전용 설정](docs/models/qwen4-35b-a3b.md#python-output-tasks)을 사용할 수 있습니다. 요청에 추론 단계를 지정하지 않으면 `low`를 적용합니다. 짧은 Python 질문을 자주 처리한다면 [고속 코드 설정](docs/qwen4-code-speed.md)을 사용해 보세요. 추론 수준을 유지하면서 GPU에 상주시킬 전문가의 우선순위를 바꿉니다.

## 로드맵

[QuantumAI에서 검증한 384K Chat](docs/qwen4-korean-replay.md#validation-in-quantumai) · RTX 5070 Ti 한 장(300W)에서 로컬 앱 백엔드로 392,679토큰 문서 검색 후 한국어 대화 20건을 진행했습니다. 이 과정을 두 번 반복해 총 40건을 모두 완료했고, 초당 생성 226.0토큰, 본문 전달 126.6토큰을 기록했습니다. [이전 100문항 실험](docs/qwen4-korean-replay.md#what-the-client-received)에는 실패 시간이 본문 전달 속도에 미친 영향도 기록했습니다.

**현재 집중하는 일은 1단계 채점 검증입니다.** RTX 5070 Ti 16GB 한 장에서 Qwen4-35B-A3B NVFP4의 한국어 일반 대화를 우선 평가합니다. [본문 전달 속도 측정](docs/evaluation.md#measure-visible-output-and-draft-acceptance)과 [누적 사용량 기반 전문가 순위 저장](docs/fast-replay.md#choose-how-to-rank-experts-during-calibration)은 지금 실험할 수 있습니다. 언어와 작업에 따른 자동 선택은 앞으로 연구할 기능입니다.

| 단계 | 개발 과제 | 다음 단계로 넘어가는 기준 |
| --- | --- | --- |
| 1. 채점 검증 | 정답, 의도하지 않은 외국어 혼입, 반복과 내용 누락을 검사합니다. | 독립적으로 검토한 예시와 채점 결과를 대조합니다. 고유명사와 코드도 포함해 언어별 오탐과 미탐을 공개합니다. |
| 2. 전문가 배치 검증 | 별도 한국어 문항으로 GPU에 상주시킬 전문가를 선정합니다. | 배치 선정에 쓰지 않은 문항으로 기존 설정과 후보를 번갈아 실행합니다. 정확도와 반복 일치를 유지하면서 본문 전달이 빨라져야 합니다. |
| 3. 추론량 조절 | 일상 대화의 불필요한 추론을 줄이고 수학·코딩·도구 사용에 필요한 검증은 유지합니다. | 쉬운 작업에서 추론 토큰이 줄고 어려운 작업의 정확도가 유지돼야 합니다. |
| 4. DFlash2 최적화 | 내부 추론과 본문 생성 구간의 초안 채택률을 따로 측정하고 신뢰도에 따라 검증 길이를 조절합니다. | 본문 전달이 빨라지고 초안 채택 후에도 원래 모델의 답변이 유지되는지 확인합니다. |
| 5. 전문가 사전 전송 | 공통 전문가는 GPU에 유지하고 작업별로 필요할 전문가를 미리 불러옵니다. | 작업이 바뀌는 상황에서도 전송·교체·복구 시간을 포함한 전체 처리 시간이 줄어야 합니다. |
| 6. 실제 앱 검증 | QuantumAI에서 요청부터 답변 완료까지 재현하고 장문 처리와 재시작 후 동작을 확인합니다. | 같은 설정으로 반복 실행해 1차 생성·본문 속도 목표를 동시에 달성하고 품질·재현성 검사를 통과해야 합니다. |

### 성능 목표

아래 수치는 **단일 요청 기준의 도전 목표**입니다. 1차와 2차 모두 문맥 상한을 393,216토큰으로 유지합니다. 실제 입력 길이는 별도로 기록하고 상한에 가까운 문서에서 정보 복원도 검증합니다. 위의 동시 요청 4개 예시는 별도 평가입니다.

| 지표 | 1차 목표 | 2차 목표 | 장기 연구 목표 |
| --- | ---: | ---: | ---: |
| 생성 속도, 토큰/초 | ≥250 | ≥350 | 1,000 |
| 본문 전달 속도, 토큰/초 | ≥170 | ≥250 | 700 |
| 첫 글자 대기 시간 중앙값 | ≤400 ms | ≤250 ms | ≤100 ms |
| 일상 대화의 내부 추론 비중 | ≤20% | ≤15% | 작업별 조절 |
| DFlash2 초안 채택률 | ≥60% | ≥70% | 85% |
| 반복 실행 시 동일한 답변 | 100/100 | 300/300 | 1,000/1,000 |
| 의도하지 않은 외국어가 섞인 답변 비율 | <1% | <0.1% | 평가 세트에서 0건 |

**속도를 두 가지로 측정하는 이유**는 내부 추론이 길어지면 생성 속도가 높아져도 사용자가 더 오래 기다릴 수 있기 때문입니다. 생성 속도에는 내부 추론 토큰이 포함됩니다. 본문 전달 속도는 최종 답변만 다시 토큰으로 세어 요청부터 응답 완료까지 걸린 시간으로 나눕니다. 두 지표 모두 같은 요청 묶음의 토큰 수와 시간을 각각 합산해 계산합니다.

빠른 실험은 10–30문항, 개선 검증은 120–300문항으로 진행하고, 배포 검증에는 개발에 쓰지 않은 1,000문항 이상을 확보할 계획입니다. 수치 연산 방식이 바뀌면 [BF16 원본과 비교](docs/precision/quality-suite.md)합니다. 성과와 함께 실패 사례도 공개합니다.

한국어에 이어 영어·일본어·중국어로 코딩, 문서 작업, 도구 사용을 평가할 계획입니다. 실제 병목을 측정해 CUDA 커널, 메모리 전송, KV 캐시 효율을 개선합니다. 한 번에 100만 토큰을 처리하는 네이티브 문맥은 실현 가능성을 검증해야 하는 장기 연구 과제입니다.

## Hexa의 변경 사항

Hexa는 `POST /v1/responses`에서 요청마다 토큰 가중치를 지정하는 기능을 추가했습니다. Strata 서버에서 사용하던 토큰 목록을 재사용할 수 있습니다. 다음 두 표현은 토큰 ID 57에 같은 가중치를 적용합니다.

| JSON 필드 | 형식 |
| --- | --- |
| `"logit_bias": {"57": -3}` | 토큰 ID를 키로 사용하는 객체 |
| `"logit_bias": [[57, -3]]` | 정수 ID와 숫자 가중치를 쌍으로 나열한 배열 |

토큰 ID는 토크나이저에 따라 달라집니다. 가중치는 −100부터 100 사이의 유한한 숫자여야 합니다. 잘못된 쌍, 배열에서 중복된 ID, 지원하지 않는 슬롯 설정은 스트리밍 전에 HTTP 400으로 거절합니다. 모의 서버에서는 요청 처리 과정을 확인할 수 있습니다. 실제 토큰 선택이 어떻게 달라지는지 확인하려면 모델이 필요합니다.

한국어 응답에 다른 문자가 섞이면 요청에 `"script_filter": "auto"`를 추가해 보세요. 설정 파일에서는 `script-filter`를 사용합니다. `ban-cjk`는 한글도 억제하므로 한국어 작업에서는 피하세요. 문자 혼입과 과제 정답률은 각각 측정합니다. [샘플링 설정](docs/configuration/index.md)과 [배치 처리](docs/architecture/batching.md)에서 자세한 내용을 확인할 수 있습니다.

## 다국어 정확성과 현장 피드백

[현장 요구사항과 오류 제보](https://github.com/ailab-kr/hexa/issues/new?template=field-report.md)는 어떤 언어로든 작성할 수 있습니다. 공개 가능한 예시 한 건과 필요한 결과를 알려 주세요. 재현 가능한 문제를 우선하고, 수정할 때마다 같은 오류를 잡아낼 테스트를 추가합니다.

[다국어 검사](docs/multilingual.md)는 12개 언어의 단답형 질문, 여러 문자 체계가 섞인 식별자, 질문과 답변 언어가 다른 요청을 다룹니다. 기본 필터는 `off`입니다. 질문에 없는 문자가 답변에 필요할 때는 실제 업무 예시로 `auto`와 비교하세요.

Qwen4 반복 평가에는 [단일 슬롯 재현 설정](docs/replay.md)을 사용할 수 있습니다. 동시에 도착한 요청은 순서대로 처리합니다. 반복 출력의 일치 여부와 단답형 오답, 생성 속도를 따로 집계합니다. [GPU 전문가 배치 최적화](docs/fast-replay.md)를 적용한 뒤 저장한 기준 결과와 생성 속도, 총 소요 시간, 정답을 비교할 수 있습니다.

[회귀 평가 도구](docs/evaluation.md)로 속도와 다국어 정답, 서버 재시작 후 응답 일치 여부를 한 번에 검사할 수 있습니다. 영어로 질문하고 한글로 답을 받는 경우처럼 입력과 출력의 문자가 다를 때는 요청마다 [출력에 허용할 문자](docs/multilingual.md#allow-an-explicit-output-script)를 지정할 수 있습니다.

## 테스트와 기여

아래 명령으로 GPU 없이 API와 콘솔의 핵심 동작을 확인합니다.

```sh
uv run --locked python -m unittest serve.tests.test_logit_bias serve.tests.test_responses serve.tests.test_live_usage.WebApp
```

전체 서버 테스트는 `uv sync --locked --group test` 이후 `uv run --locked --group test python -m pytest serve/tests -q`로 실행합니다. 네이티브 엔진 변경에는 [빌드 안내](docs/building.md)의 추가 검사가 필요합니다.

풀 리퀘스트를 열기 전에 [기여 안내](CONTRIBUTING.md)를 읽고 최소 재현 예시, 기대 결과, 실제 결과, 회귀 테스트를 함께 제출하세요. 성능을 비교할 때는 GPU, 모델, KV 형식, 입력 길이, 출력 길이, 샘플링 설정을 기록하세요. 공유할 예시에서 비공개 입력과 인증 정보를 제거하세요.

## 라이선스와 기여자

Hexa는 [MIT 라이선스](LICENSE)로 배포합니다. 원본 프로젝트와 모델 출처는 [기여자 및 출처](ACKNOWLEDGMENTS.md), 외부 구성 요소의 라이선스는 [제3자 고지](THIRD_PARTY_LICENSES)에서 확인할 수 있습니다.
