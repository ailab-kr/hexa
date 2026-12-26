# Dory 2.0 4B

[English](dory2.md)

NVIDIA의 Nemotron-Labs Dory 2.0 4B입니다(OpenMDW-1.1, 텍스트 전용). 토큰마다 가운데 층을 여러 번 반복 계산하는 작은 모델로,
메모리를 적게 쓰면서 도구 사용, 코드, 긴 문서에서 값 찾기, 수학을 잘합니다. NVIDIA가 밝힌 지원 언어는 영어뿐입니다. 한국어 글을
맡기기 전에 [한국어](#한국어)를 읽어 주세요.

## 설치

1. Hexa를 빌드하고([빌드 안내](../building.md)) Python 환경을 만듭니다.

   ```sh
   git clone https://github.com/ailab-kr/hexa.git
   cd hexa
   cmake --workflow --preset release
   uv sync --locked
   ```

2. NVIDIA가 공개한 두 파일(3.5GB, 8.2GB)을 받아 모델 파일을 만듭니다. 계정은 필요 없습니다. 4비트 행렬은 첫 번째 파일에서 그대로
   가져오고, 8비트 행렬은 두 번째 파일에서 한 번만 반올림합니다. 변환이 끝나면 받은 파일은 지워도 됩니다.

   ```sh
   uvx --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 --local-dir dory2-nvfp4
   uvx --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --local-dir dory2-bf16
   mkdir -p models
   uv run --locked python tools/convert/convert.py --checkpoint dory2-nvfp4 --gguf dory2-bf16/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --out models/Dory-2.0-4B-NVFP4.basalt
   ```

3. 서버를 켭니다.

   ```sh
   bin/basalt serve --model models/Dory-2.0-4B-NVFP4.basalt --max-context 65536 --reasoning-effort low --script-filter only-ko --host 127.0.0.1 --port 8080
   ```

Windows에서는 `.\bin\basalt.exe`를 쓰고 `mkdir models`로 폴더를 만듭니다.

## 설정

| 설정 | 값 | 설명 |
| --- | --- | --- |
| `--loops` | 1~4, 기본 2 | 토큰마다 가운데 층을 반복하는 횟수입니다. NVIDIA는 2로 시작하기를 권합니다. |
| `--reasoning-effort` | `high`(기본), `low`, `none` | `low`는 짧게 생각합니다. `none`은 빠르지만 정확도가 크게 떨어집니다. |
| `--max-context` | 최대 262,144 | 시작할 때 전체를 할당합니다. |
| `--kv` | `int8`(기본), `fp16` | 대화 기억의 정밀도입니다. |
| `--spec` | 0~7. [블록 예측 모델](#블록-예측-모델)이 있으면 기본 7, 없으면 3(반복 3회 이상 4, 1회 0) | 예측 모델이 없으면 한 번 반복으로 초안을 쓰고 전체 반복으로 검증합니다. |
| `--max-running` | 1~8 | 동시에 받는 요청 수입니다. 요청마다 전체 문맥만큼 메모리를 쓰고, 번갈아 처리합니다. |

NVIDIA 권장값은 온도 1.0, top-p 0.95이며 모델 파일에 들어 있습니다. 도구 사용이나 값 찾기에는 요청에서 온도를 0으로 지정해도 됩니다.

## 메모리

반복 2회, int8 기준으로 첫 요청 뒤 GPU 전체 사용량입니다. 화면 등이 쓰는 0.3GiB가 포함되어 있습니다.

| `--max-context` | 사용량 |
| ---: | ---: |
| 16,384 | 4.0GiB |
| 65,536 | 4.9GiB |
| 262,144 | 8.3GiB |

65,536토큰에서 반복을 1회로 줄이면 0.5GiB 덜 씁니다. 16GB 카드에서 잰 값이며, 8GB 카드에서는 시험하지 않았습니다.

단어표(0.75GiB)는 메인 메모리에 둡니다.

## 측정 결과

RTX 5070 Ti 한 장(300W), 반복 2회, 문맥 65,536토큰, `low`, 온도 0, 요청을 하나씩 처리한 결과입니다.

| 작업 | 정답 | 건당 시간 |
| --- | ---: | ---: |
| 여러 단계의 한국어 도구 사용 | 24/24 | 3.3초 |
| 7,400~51,600토큰 한국어 문서 질문 | 24/24 | 4.2초 |
| HumanEval 100~163번 | 60/64 | 5.3초 |

초당 2,400~2,900토큰을 읽고 약 140~200토큰을 씁니다. 문맥이 길수록 느려집니다. 이식이 제대로 됐는지 보는 작은 시험이며 모델 순위를 매기는
자료가 아닙니다.

## 블록 예측 모델

모델 파일에 최대 6토큰을 한 번에 예측하는 작은 보조 모델(98MiB)을 넣을 수 있습니다. 들어 있으면 엔진이 자동으로 씁니다. 예측은 모두 본
모델이 검증하므로 온도 0의 답은 바뀌지 않습니다. 아직 공개한 보조 모델은 없습니다. 넣거나 다시 빼는 명령은 다음과 같습니다.

   ```sh
   uv run --locked python tools/convert/dory2_draft_attach.py --into models/Dory-2.0-4B-NVFP4.basalt --drafter DIR --undo-dir undo
   uv run --locked python tools/convert/dory2_draft_attach.py --into models/Dory-2.0-4B-NVFP4.basalt --undo undo
   ```

같은 RTX 5070 Ti, 반복 2회, `low`에서 짧은 질문 6개는 초당 215토큰에서 287토큰이 됐습니다. 도구, SQL, 버그 수정, 추출, 추론, 긴 문서
작업 206개는 온도 0에서 1.36배, 0.3에서 1.37배 빨리 끝났습니다. 두 온도 모두 답 206개가 글자까지 같았습니다(0.3은 같은 시드).
GPU 메모리는 약 0.2GiB 더 씁니다.

## 한국어

한국어 글에 영어, 한자, 일본어가 섞입니다. 압축하지 않은 BF16에서도 같으므로 정밀도 문제가 아닙니다. `--script-filter only-ko`
또는 요청의 `"script_filter": "only-ko"`를 쓰면, 한국어로만 쓴 질문의 답에서 다른 나라 글자와 로마자를 막습니다. 질문에 로마자가 있으면
제한하지 않습니다. 외국어를 묻는 용도에는 꺼 두세요. 표현이 어색할 수 있고 한국 관련 지식도 큰 모델보다 적으므로, 사람이 읽을 한국어
글에는 다른 모델을 권합니다.

## 지원하지 않는 것

GPU 한 장만 지원하며 이미지는 읽지 않습니다.
