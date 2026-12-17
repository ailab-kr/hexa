"""Same chats on three engines, then a VRAM shrink and return and a model sleep and wake, then part of the chats again."""
import json, os, re, signal, statistics as st, subprocess as sp, sys, time
from pathlib import Path
HOME = Path.home(); OUT = HOME / "hexa-regress"; OUT.mkdir(exist_ok=True)
here = Path(__file__)
src = here.with_name("reason_run.py").read_text(encoding="utf-8")
ns = {"__file__": __file__, "__name__": "rr"}; exec(src[:src.rindex("\nmain()")].replace('"hexa-reason-eval"', '"hexa-regress"'), ns)
e2e, ask, post = ns["e2e"], ns["ask"], ns["post"]
BIN = {"base": (HOME / "hexa-pr-src", HOME / "hexa-pr-src/bin/basalt")}
for n in ("fix", "sync"):
    w = HOME / f"hexa-{n}-wt"; b = [p for p in (HOME / f"hexa-{n}-fullbuild/basalt", w / "bin/basalt") if p.exists()]
    assert b, n; BIN[n] = (w, b[0])
full = json.load(open(HOME / "hx-router/ko298/app/full.json")); CH = [full[str(i)].strip() for i in range(1000, 1044)]
WORDS = "강가의 마을에는 오래된 다리와 작은 시장이 있고 사람들은 저녁마다 등불을 켜고 이야기를 나눈다".split()
def prompt_read(k, n):   # an uncached read: the first words differ each time
    t = f"기록 {k}번. " + " ".join(WORDS[(i * 7 + k) % len(WORDS)] for i in range(n)) + "\n위 글을 한 문장으로 요약하세요."
    return ask(t, "none")["first"] * 1000
def call(path, body=None):
    t = time.perf_counter()
    with post(path, body or {}) as r: x = r.read().decode()[:200]
    return round(time.perf_counter() - t, 2), x
def ready():
    for _ in range(900):
        try:
            with e2e.urllib.request.urlopen(e2e.URL + "/health", timeout=2) as r:
                if r.status == 200: return
        except OSError: pass
        time.sleep(0.3)
    raise SystemExit("not ready")
rows = []
for run, tag in enumerate(sys.argv[1:] or ["base", "fix", "sync", "sync", "fix", "base"]):
    SRC, b = BIN[tag]
    cfg = json.loads((e2e.KIT / "profile.json").read_text(encoding="utf-8"))
    cfg["models"][0]["model"] = str(e2e.MODEL); cfg["server"]["port"] = e2e.PORT
    for k in ["draft-vocab", "expert-profile"]: cfg["engine"][k] = str(SRC / cfg["engine"][k])
    f = OUT / "config.json"; f.write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=f"{HOME}/hexa-cuda-13/nvidia/cu13/lib:/usr/lib/wsl/lib")
    log = OUT / f"{run}-{tag}.log"
    p = sp.Popen([str(e2e.PY), "-u", "-m", "serve.server", "--config", str(f), "--engine-bin", str(b), "--tokenizer", str(e2e.TOK)],
                 cwd=SRC, env=env, stdout=open(log, "w"), stderr=sp.STDOUT, start_new_session=True)
    r = dict(run=run, tag=tag)
    try:
        ready(); ask("안녕하세요.", "low")
        def chats(ids):
            x = [ask(CH[i], "low") for i in ids]; g = sum(a["gen"] for a in x)
            return [a["think"] + "\0" + a["text"] for a in x], dict(gen=g / sum(a["ms"] for a in x) * 1000, delivered=sum(a["visible"] for a in x) / sum(a["elapsed"] for a in x),
                first=1000 * st.median(a["first"] or 99 for a in x), accept=sum(a["da"] for a in x) / sum(a["dn"] for a in x), bad=sum(a["finish"] != "stop" for a in x))
        r["text"], r["chat"] = chats(range(44))
        r["read0"] = [prompt_read(k, 1200) for k in range(3)]
        for name, steps in (("vram", [("/v1/vram", {"reserve_mib": 5000}), None, ("/v1/vram", {"reserve_mib": None})]), ("sleep", [("/sleep", {}), ("/wake", {})])):
            r[name] = []
            for s in steps:
                if s is None: ask(CH[0], "low"); continue
                try: r[name].append(call(*s))
                except Exception as e: r[name].append(repr(e) + (e.read().decode()[:200] if hasattr(e, "read") else ""))
            ready(); r[name + "_read"] = [prompt_read(k + (10 if name == "vram" else 20), 1200) for k in range(3)]
            r[name + "_text"], r[name + "_chat"] = chats(range(12))
    except BaseException as e: r["error"] = repr(e); print("ERROR", tag, repr(e), flush=True)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try: p.wait(60)
            except sp.TimeoutExpired: print("server did not stop on SIGINT", p.pid); raise SystemExit(1)
    rows.append(r); (OUT / "rows.json").write_text(json.dumps(rows, ensure_ascii=False))
    print(run, tag, {k: v for k, v in r.items() if not k.endswith("text") and k not in ("run", "tag")}, flush=True)
ref = rows[0].get("text")
for r in rows:
    same = lambda a, b: sum(x == y for x, y in zip(a, b)) if a and b else None
    print(r["run"], r["tag"], "same as base", same(r.get("text"), ref), "/44; after vram", same(r.get("vram_text"), r.get("text")), "/12; after sleep", same(r.get("sleep_text"), r.get("text")), "/12")
