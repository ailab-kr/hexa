"""Thinking cap on short Korean questions of several sentences: 64 computed puzzles and the app's 44 chats."""
import json, os, random, re, signal, subprocess as sp, sys, time, urllib.request
from pathlib import Path
R = random.Random(1217)
NAT = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]; TEN = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
def nat(n): return "스무" if n == 20 else TEN[n // 10] + NAT[n % 10]
def sino(n):
    D = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]; o = ""
    if n >= 10000: o = ("" if n // 10000 == 1 else sino(n // 10000)) + "만 "; n %= 10000
    for p, u in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        d = n // p; n %= p
        if d: o += ("" if d == 1 and u else D[d]) + u
    return o.strip()
DAY = "월화수목금토일"; END = " 마지막 줄에는 답만 숫자로 써 주세요."; ENDW = " 마지막 줄에는 요일만 써 주세요."
items = []
def add(f, q, w): items.append(dict(fam=f, prompt=q, want=w)); assert len(q) <= 128 and re.fullmatch(r"[가-힣 ,.?]+", q), (len(q), q)
for _ in range(8):
    s, k = R.randint(5, 12), R.randint(3, 11)
    add("age", f"지금 아버지는 {nat(3*s+2*k)} 살이고 딸은 {nat(s)} 살입니다. 아버지 나이가 딸 나이의 세 배가 되는 때는 몇 년 뒤인가요?" + END, k)
    c, r = R.randint(6, 19), R.randint(5, 17)
    add("legs", f"마당에 닭과 토끼가 모두 {nat(c+r)} 마리 있습니다. 다리를 세어 보니 모두 {sino(2*c+4*r)} 개입니다. 토끼는 몇 마리인가요?" + END, r)
    a, b = [(3, 6), (4, 12), (6, 12), (2, 3), (4, 6), (10, 15), (5, 20), (6, 9)][_]
    add("work", f"같은 일을 형은 혼자서 {nat(a)} 시간, 동생은 혼자서 {nat(b)} 시간 만에 끝냅니다. 둘이 처음부터 함께 하면 몇 분이 걸리나요?" + END, round(60*a*b/(a+b)))
    p, d1, d2 = R.randint(8, 29) * 1000, R.choice([10, 30]), R.choice([20, 40])
    add("sale", f"정가가 {sino(p)} 원인 책을 두 권 샀습니다. 첫째 권은 {sino(d1)} 퍼센트, 둘째 권은 {sino(d2)} 퍼센트 할인받았습니다. 모두 몇 원을 냈나요?" + END, p*(200-d1-d2)//100)
    a, b, c = R.randint(7, 23), R.randint(6, 19), R.randint(2, 6)
    add("line", f"민수는 줄의 앞에서 {nat(a)} 번째이고 뒤에서 {nat(b)} 번째입니다. 민수 바로 뒤로 {nat(c)} 명이 끼어들었습니다. 이제 줄에는 모두 몇 명이 있나요?" + END, a+b-1+c)
    t, n, m = R.randrange(7), R.randint(40, 180), R.randint(3, 12)
    add("day", f"오늘은 {DAY[t]}요일입니다. 오늘부터 {sino(n)} 일 뒤에 시험을 보고, 시험 {sino(m)} 일 전에 예비 모임이 있습니다. 예비 모임은 무슨 요일인가요?" + ENDW, DAY[(t+n-m) % 7] + "요일")
    d, n = R.choice([4, 5, 6, 8]), R.randint(11, 27)
    add("tree", f"길이가 {sino(d*n)} 미터인 곧은 길이 있습니다. 길 양쪽에 {sino(d)} 미터 간격으로 처음부터 끝까지 나무를 심습니다. 나무는 모두 몇 그루 필요한가요?" + END, 2*(n+1))
    u, dn, h = *R.choice([(3, 1), (4, 2), (5, 2), (4, 1)]), R.randint(11, 23)
    x = day = 0
    while True:
        day += 1; x += u
        if x >= h: break
        x -= dn
    add("snail", f"달팽이가 깊이 {sino(h)} 미터인 우물 바닥에 있습니다. 낮에는 {sino(u)} 미터 오르고 밤에는 {sino(dn)} 미터 미끄러집니다. 며칠째 낮에 우물을 벗어나나요?" + END, day)
def grade(it, t):
    l = [x for x in t.strip().splitlines() if x.strip()]
    if not l: return False
    if it["fam"] == "day": return it["want"] in l[-1] and len(set(re.findall("[월화수목금토일]요일", l[-1]))) == 1
    n = re.findall(r"\d+", l[-1].replace(",", "")); return bool(n) and int(n[-1]) == it["want"]
if __name__ == "__main__":
    if "--show" in sys.argv:
        for i in items[:8]: print(len(i["prompt"]), i["want"], i["prompt"])
        assert all(grade(i, f"풀이\n**{i['want']}**") for i in items) and not grade(items[0], "풀이\n999"); print(len(items)); sys.exit()
    src = Path(__file__).with_name("reason_run.py").read_text(encoding="utf-8")
    ns = {"__file__": __file__, "__name__": "rr"}; exec(src[:src.rindex("\nmain()")].replace('"hexa-reason-eval"', '"hexa-multi-eval"'), ns)
    ns["POL"].clear(); ns["POL"].update({"low": {}, "cap96": {"reasoning_budget_tokens": 96}, "cap192": {"reasoning_budget_tokens": 192}})
    full = json.load(open(Path.home() / "hx-router/ko298/app/full.json"))
    ns["items"][:] = items; ns["CHATS"][:] = [full[str(i)].strip() for i in range(1000, 1044)]; ns["grade"] = grade
    ns["main"]()
