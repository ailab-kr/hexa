"""Reasoning cap sweep on one server: same model, seed and engine settings; only the request's thinking policy changes."""
import importlib.util, json, os, re, signal, subprocess as sp, sys, time, urllib.request
from pathlib import Path
HOME = Path.home(); SRC = HOME / "hexa-pr-src"; OUT = HOME / "hexa-reason-eval"; OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(Path(__file__).parent), str(SRC)]
from reason_items import items, CHATS, grade
from serve.service_core import short_korean_chat
s = importlib.util.spec_from_file_location("e2e", HOME / "hexa-review-e2e.py"); e2e = importlib.util.module_from_spec(s); s.loader.exec_module(e2e)
POL = {"low": {}, "cap96": {"reasoning_budget_tokens": 96}, "cap48": {"reasoning_budget_tokens": 48}, "none": {"reasoning_effort": "none"}}
LIMIT = 4096


def post(path, body, timeout=300):
    r = urllib.request.Request(e2e.URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)

def ntok(t):
    with post("/tokenize", {"content": t}) as r: return len(json.loads(r.read())["tokens"])

def ask(prompt, pol):
    body = dict(model="qwen4", messages=[dict(role="user", content=prompt)], temperature=0, seed=97, max_tokens=LIMIT,
                stream=True, stream_options={"include_usage": True}, **POL[pol])
    t0 = time.perf_counter(); first = None; txt = []; think = []; use = {}; tm = {}; fin = None
    with post("/v1/chat/completions", body) as r:
        for raw in r:
            if not raw.startswith(b"data:"): continue
            d = raw[5:].strip()
            if d == b"[DONE]": break
            j = json.loads(d); use = j.get("usage") or use; tm = j.get("timings") or tm
            for c in j.get("choices", []):
                de = c.get("delta") or {}; fin = c.get("finish_reason") or fin
                if de.get("reasoning_content"): think.append(de["reasoning_content"])
                if de.get("content"):
                    if first is None and de["content"].strip(): first = time.perf_counter() - t0
                    txt.append(de["content"])
    el = time.perf_counter() - t0; t = "".join(txt)
    return dict(text=t, think="".join(think), first=first, elapsed=el, finish=fin, gen=use.get("completion_tokens"),
                visible=ntok(t), ms=tm.get("predicted_ms"), dn=tm.get("draft_n"), da=tm.get("draft_n_accepted"))


def main():
    cfg = json.loads((e2e.KIT / "profile.json").read_text(encoding="utf-8"))
    cfg["models"][0]["model"] = str(e2e.MODEL); cfg["server"]["port"] = e2e.PORT
    for k in ["draft-vocab", "expert-profile"]: cfg["engine"][k] = str(SRC / cfg["engine"][k])
    f = OUT / "config.json"; f.write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=f"{HOME}/hexa-cuda-13/nvidia/cu13/lib:/usr/lib/wsl/lib")
    p = sp.Popen([str(e2e.PY), "-u", "-m", "serve.server", "--config", str(f), "--engine-bin", str(SRC / "bin/basalt"), "--tokenizer", str(e2e.TOK)],
                 cwd=SRC, env=env, stdout=open(OUT / "server.log", "w"), stderr=sp.STDOUT, start_new_session=True)
    out = open(OUT / "rows.jsonl", "w", encoding="utf-8")
    try:
        for _ in range(900):
            if p.poll() is not None: raise SystemExit("server exited at start")
            try:
                with urllib.request.urlopen(e2e.URL + "/health", timeout=2) as r:
                    if r.status == 200: break
            except OSError: pass
            time.sleep(0.4)
        ask("안녕하세요.", "low")
        def rec(kind, rep, pol, i, prompt, **k):
            x = ask(prompt, pol)
            x.update(kind=kind, rep=rep, pol=pol, item=i, eligible=short_korean_chat({"messages": [dict(role="user", content=prompt)]}, "low"), **k)
            if kind == "score": x["ok"] = x["finish"] == "stop" and bool(grade(items[i], x["text"]))
            out.write(json.dumps(x, ensure_ascii=False) + "\n"); out.flush()
        order = list(POL)
        for rep, ps in enumerate([order, order[::-1]]):
            for pol in ps:
                for i, c in enumerate(CHATS): rec("chat", rep, pol, i, c)
                print("chat", rep, pol, flush=True)
        for pol in order:
            for i, it in enumerate(items): rec("score", 0, pol, i, it["prompt"], fam=it["fam"])
            print("score", pol, flush=True)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try: p.wait(40)
            except sp.TimeoutExpired: print("server did not stop on SIGINT")

main()
