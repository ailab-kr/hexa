# <img src="serve/web/mark.svg" width="38" alt=""> AIMAX Magma

**한국어 업무를 위한 로컬 AI 추론 엔진** · 개발 초기 단계

AIMAX Magma는 NVIDIA Blackwell GPU에서 언어 모델을 실행하고 OpenAI 호환 API로 업무 앱과 연결합니다.
한국어 답변의 문자 혼입을 줄이고, 앱이 보낸 생성 설정이 실제 추론에 반영되는지 검증하는 데 집중합니다.

## Strata → Basalt → AIMAX Magma

[Strata](https://github.com/Niko1221/Strata)에서 출발한 [Basalt](https://github.com/jesdga95/basalt)의 추론 엔진과 서버를 이어받았습니다.
AIMAX Magma의 첫 변경은 Strata가 지원하는 토큰 번호와 가중치 쌍을 Basalt 기반 서버의 Responses API에서도 처리하도록 한 것입니다.
기존 모델 파일과 빌드 도구의 호환성을 위해 `.basalt` 형식과 `bin/basalt` 실행 파일 이름을 유지합니다.

## 로컬에서 시작하기

Python 3.12 이상과 [uv](https://docs.astral.sh/uv/)가 있으면 GPU 없이 모의 응답으로 화면과 요청 경로를 확인할 수 있습니다.

```sh
git clone https://github.com/ailab-kr/aimax-magma.git
cd aimax-magma
uv sync --locked
uv run python -m serve.server --mock-engine --host 127.0.0.1 --port 8080
```

브라우저에서 [로컬 콘솔](http://127.0.0.1:8080)을 엽니다. 모의 서버는 실제 모델의 정확도나 속도를 측정하지 않습니다.
GPU 추론은 [플랫폼 요건](docs/platforms.md)을 확인한 뒤 [빌드 안내](docs/building.md)에 따라 이 저장소의 소스를 빌드합니다.

```sh
cmake --workflow --preset release
bin/basalt doctor
bin/basalt serve --model /path/to/model.basalt
```

## 첫 기능과 검증 범위

- `POST /v1/responses`의 `logit_bias`는 객체와 숫자 쌍 목록을 받습니다. 예를 들어 `{"57": -3}`과 `[[57, -3]]`은 같은 가중치를 지정합니다.
- 잘못된 토큰 번호, 중복 항목, 허용 범위 밖의 가중치와 지원하지 않는 슬롯 설정은 스트리밍 전에 HTTP 400으로 거절합니다.
- 지원 여부는 모델과 엔진이 보고한 기능에 따라 달라집니다. 모든 KV 캐시 모드에서 슬롯별 가중치를 지원하는 것은 아닙니다.
- 다음 실험에서는 요청 처리, 문자 혼입, 초안 생성 사용 여부를 각각 분리해 측정합니다. 통과율과 응답 시간을 별도 지표로 기록합니다.

```sh
uv run python -m unittest serve.tests.test_logit_bias serve.tests.test_responses serve.tests.test_live_usage.WebApp
```

[원본 프로젝트 문서](https://github.com/jesdga95/basalt/tree/72a73de27a9d03d0c7fff5829917c20afc5aef6e) · [라이선스](LICENSE) · [제3자 고지](THIRD_PARTY_LICENSES)

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
