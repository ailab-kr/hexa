"""A/B of the auto-ko fix on the real model. One engine at a time on GPU 0, same requests as the stage kit."""
import json, os, re, signal, subprocess as sp, sys, time, urllib.request
from pathlib import Path

HOME = Path.home()
MODEL = HOME / "bench/models/Qwen4-35B-A3B-NVFP4.basalt"
TOK = HOME / "bench/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat"
PY = HOME / "bench/venv-q4/bin/python"
KIT = Path("/mnt/c/Users/c/workspace/reports/HEXA-Stage")
OUT = HOME / "hexa-review-e2e"; OUT.mkdir(exist_ok=True)
PORT = 18771
URL = f"http://127.0.0.1:{PORT}"
TASKS = json.loads((KIT / "tasks.json").read_text(encoding="utf-8"))
EXTRA = [
    "머신러닝 모델을 학습할 때 과적합을 막는 방법 세 가지를 한국어로 설명해 주세요. 제목 없이 5문장 정도로 답하세요.",
    "웹 개발에서 프론트엔드와 백엔드가 각각 무슨 일을 하는지 한국어로 쉽게 설명해 주세요. 제목 없이 5문장 정도로 답하세요.",
]
PROMPTS = [t["prompt"] for t in TASKS] + EXTRA

VARIANTS = {
    "A_stage_bug": dict(src=HOME / "hexa-stage/engine", bin=HOME / "hexa-stage/engine/bin/basalt", tiers=True),
    "B_fixed": dict(src=HOME / "hexa-review-src", bin=HOME / "hexa-review-src/bin/basalt", tiers=True),
    "C_fixed_no_tiers": dict(src=HOME / "hexa-review-src", bin=HOME / "hexa-review-src/bin/basalt", tiers=False),
}

LATIN = re.compile(r"(?<![A-Za-z])[a-z][a-z]+(?![A-Za-z])")  # lowercase Latin words; acronyms are allowed by the filter


def request(prompt):
    body = dict(model="qwen4", messages=[dict(role="user", content=prompt)], temperature=0, seed=97, max_tokens=384,
                stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False},
                reasoning_budget=0)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; text = []; usage = {}; timing = {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            if not raw.startswith(b"data:"): continue
            d = raw[5:].strip()
            if d == b"[DONE]": break
            j = json.loads(d)
            usage = j.get("usage") or usage; timing = j.get("timings") or timing
            for c in j.get("choices", []):
                s = (c.get("delta") or {}).get("content") or ""
                if s:
                    if first is None and s.strip(): first = time.perf_counter() - t0
                    text.append(s)
    return dict(text="".join(text), first_ms=round((first or 0) * 1000, 1), end_ms=round((time.perf_counter() - t0) * 1000, 1),
                usage=usage, timing=timing)


def run(name, v):
    cfg = json.loads((KIT / "profile.json").read_text())
    cfg["models"][0]["model"] = str(MODEL)
    cfg["server"]["port"] = PORT
    for k in ["draft-vocab", "expert-profile"]:
        cfg["engine"][k] = str(v["src"] / cfg["engine"][k])
    if not v["tiers"]:
        cfg["engine"]["exp"] = ",".join(x for x in cfg["engine"]["exp"].split(",") if not x.startswith("request_tiers"))
        cfg["engine"]["adapt-swaps"] = 0
    f = OUT / f"{name}.json"; f.write_text(json.dumps(cfg, indent=1))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0",
               LD_LIBRARY_PATH=f"{HOME}/hexa-cuda-13/nvidia/cu13/lib:/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", ""))
    log = open(OUT / f"{name}.log", "w")
    p = sp.Popen([str(PY), "-u", "-m", "serve.server", "--config", str(f), "--engine-bin", str(v["bin"]), "--tokenizer", str(TOK)],
                 cwd=v["src"], env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError(f"{name} exited, see log")
            try:
                with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                    if r.status == 200: break
            except OSError: pass
            time.sleep(0.4)
        else: raise TimeoutError(name)
        request("안녕하세요. 한국의 수도 이름만 써 주세요.")
        rows = []
        for i, pr in enumerate(PROMPTS):
            x = request(pr)
            x.update(variant=name, task=i, latin=LATIN.findall(x["text"]))
            rows.append(x)
            u = x["usage"]; tm = x["timing"]
            print(name, i, "tok", u.get("completion_tokens"), "first", x["first_ms"], "end", x["end_ms"],
                  "tps", tm.get("predicted_per_second") or tm.get("decode_tps"), "latin", x["latin"], flush=True)
        (OUT / f"{name}.rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        os.killpg(p.pid, signal.SIGINT)
        try: p.wait(20)
        except sp.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name, VARIANTS[name])
