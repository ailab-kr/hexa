import json, re, statistics as st
from pathlib import Path
from collections import defaultdict
rows = [json.loads(l) for l in open(Path.home() / "hexa-multi-eval/rows.jsonl", encoding="utf-8")]
han = lambda t: re.findall(r"[㐀-鿿]+", t)
for pol in ("low", "cap96", "cap192"):
    s = [r for r in rows if r["pol"] == pol and r["kind"] == "score"]; c = [r for r in rows if r["pol"] == pol and r["kind"] == "chat"]
    fam = defaultdict(list); [fam[r["fam"]].append(r["ok"]) for r in s]
    print(pol, "score", sum(r["ok"] for r in s), "/", len(s), {k: sum(v) for k, v in fam.items()}, "unfinished", sum(r["finish"] != "stop" for r in s), "mean s", round(st.mean(r["elapsed"] for r in s), 2) if s else None)
    for rep in (0, 1):
        x = [r for r in c if r["rep"] == rep]
        if not x: continue
        g = sum(r["gen"] for r in x); v = sum(r["visible"] for r in x)
        print("  chat", rep, "delivered %.1f gen %.1f first %.0f ms mean %.2f s reasoning %.1f%% visible %d unfinished %d" % (v / sum(r["elapsed"] for r in x), g / sum(r["ms"] for r in x) * 1000,
              1000 * st.median(r["first"] or 99 for r in x), st.mean(r["elapsed"] for r in x), 100 * (1 - v / g), v, sum(r["finish"] != "stop" for r in x)), "han", [(r["item"], han(r["text"])) for r in x if han(r["text"])])
low = {r["item"]: r for r in rows if r["pol"] == "low" and r["kind"] == "score"}
for r in rows:
    if r["kind"] == "score" and r["pol"] != "low" and r["ok"] != low[r["item"]]["ok"]: print(r["pol"], r["item"], r["fam"], low[r["item"]]["ok"], "->", r["ok"], "|", r["text"][-80:].replace("\n", "/"))
for r in low.values():
    if not r["ok"]: print("low wrong", r["item"], r["fam"], r["text"][-80:].replace("\n", "/"))
