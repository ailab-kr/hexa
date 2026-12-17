"""Korean auto-graded items. Answers are computed or fixed by hand; all content is synthetic or common knowledge."""
import datetime as dt, itertools, json, random, re

R = random.Random(20261217)
FMT = "\n마지막 줄에 '정답: 값' 형식으로 답을 쓰세요."
items = []
def add(fam, prompt, kind, want, **k): items.append(dict(id=f"{fam}-{sum(i['fam']==fam for i in items):02d}", fam=fam, prompt=prompt, kind=kind, want=want, **k))

# 1. multi-step word problems
for _ in range(20):
    t = len([i for i in items if i["fam"] == "math"]) % 4
    if t == 0:
        a, b, p, q, d = R.randint(3, 9), R.randint(2, 8), R.randint(8, 25) * 100, R.randint(5, 18) * 100, R.choice([10, 20, 25])
        tot = a * p + b * q
        while tot * (100 - d) % 100: a += 1; tot = a * p + b * q
        add("math", f"공책 {a}권(권당 {p}원)과 볼펜 {b}자루(자루당 {q}원)를 사고 전체 금액에서 {d}% 할인을 받았습니다. 낸 돈은 몇 원인가요?", "num", tot * (100 - d) // 100)
    elif t == 1:
        v1, v2, h = R.randint(40, 70), R.randint(75, 110), R.randint(2, 5)
        add("math", f"두 자동차가 같은 곳에서 반대 방향으로 동시에 출발했습니다. 한 대는 시속 {v1}km, 다른 한 대는 시속 {v2}km입니다. {h}시간 뒤 두 차 사이의 거리는 몇 km인가요?", "num", (v1 + v2) * h)
    elif t == 2:
        n, per, rest = R.randint(12, 29), R.randint(4, 9), R.randint(1, 3)
        add("math", f"사탕을 학생 {n}명에게 {per}개씩 나누어 주었더니 {rest}개가 남았습니다. 같은 사탕을 {n - 3}명에게 {per}개씩 주면 몇 개가 남나요?", "num", 3 * per + rest)
    else:
        a, b, c = R.randint(60, 95), R.randint(60, 95), R.randint(60, 95)
        tgt = R.randint(78, 88)
        add("math", f"시험 점수가 {a}점, {b}점, {c}점입니다. 네 번째 시험까지의 평균이 {tgt}점이 되려면 네 번째 시험에서 몇 점을 받아야 하나요? 점수가 100점을 넘어도 계산값 그대로 답하세요.", "num", tgt * 4 - a - b - c)

# 2. calendar and clock
DAY = "월화수목금토일"
for k in range(16):
    if k % 2 == 0:
        d = dt.date(2027, R.randint(1, 12), R.randint(1, 28)); n = R.randint(17, 95); e = d + dt.timedelta(n)
        add("date", f"{d.year}년 {d.month}월 {d.day}일은 {DAY[d.weekday()]}요일입니다. 이날부터 {n}일 뒤는 무슨 요일인가요?", "word", DAY[e.weekday()] + "요일")
    else:
        s, m = R.randint(6 * 60, 14 * 60), R.randint(95, 430); e = s + m
        add("date", f"기차가 {s//60}시 {s%60}분에 출발해 {m//60}시간 {m%60}분 걸려 도착했습니다. 도착 시각을 24시간제 HH:MM으로 쓰세요.", "word", f"{e//60:02d}:{e%60:02d}")

# 3. lookup in a table
NAMES = ["민준", "서연", "도윤", "하은", "지호", "수아", "예준", "지우"]
for k in range(16):
    rows = [(n, R.randint(20, 59), R.choice(["영업", "개발", "인사", "회계"]), R.randint(28, 69) * 10) for n in NAMES]
    tab = "\n".join(f"{n} | {a}세 | {t} | {s}만원" for n, a, t, s in rows)
    if k % 2 == 0:
        x = R.choice(rows); add("table", f"표:\n{tab}\n\n{x[0]}의 급여는 몇 만원인가요?", "num", x[3])
    else:
        t = R.choice([r[2] for r in rows]); add("table", f"표:\n{tab}\n\n{t} 부서 직원들의 급여 합계는 몇 만원인가요?", "num", sum(r[3] for r in rows if r[2] == t))

# 4. ordering logic, unique solution checked
for _ in range(16):
    ns = R.sample(NAMES, 5); order = ns[:]; R.shuffle(order)
    while True:
        cl = []
        for a, b in R.sample(list(itertools.combinations(range(5), 2)), 5):
            x, y = order[a], order[b]
            cl.append((f"{x}은(는) {y}보다 먼저 도착했습니다.", lambda p, x=x, y=y: p.index(x) < p.index(y)))
        sol = [p for p in itertools.permutations(ns) if all(f(p) for _, f in cl)]
        k = R.randint(1, 3)
        if len({p[k] for p in sol}) == 1: break
    R.shuffle(cl)
    add("logic", f"{', '.join(ns)} 다섯 명이 차례로 도착했습니다.\n" + "\n".join(c for c, _ in cl) + f"\n{k + 1}번째로 도착한 사람은 누구인가요?", "word", order[k])

# 5. python output, executed here
SRC = ["xs={xs}\nt=0\nfor i,x in enumerate(xs):\n    if x%{m}==0:\n        t+=x*i\nprint(t)",
       "xs={xs}\nprint(sum(x for x in xs[::-1][1:4]))",
       "def f(n):\n    return n if n<2 else f(n-1)+2*f(n-2)\nprint(f({n}))",
       "s='{s}'\nprint(''.join(sorted(set(s)))[:3])"]
import io, contextlib
for k in range(16):
    code = SRC[k % 4].format(xs=[R.randint(1, 20) for _ in range(6)], m=R.choice([2, 3]), n=R.randint(5, 8), s="".join(R.choices("gbtamcke", k=8)))
    f = io.StringIO()
    with contextlib.redirect_stdout(f): exec(code, {})
    add("code", f"다음 Python 코드의 출력은 무엇인가요?\n```python\n{code}\n```", "word", f.getvalue().strip())

for i in items: i["prompt"] += FMT

# 6. short natural Korean questions that still need arithmetic: the existing eligibility rule accepts these
NAT = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]; TEN = ["", "열", "스물", "서른", "마흔", "쉰", "예순"]
def nat(n):
    return "스무" if n == 20 else TEN[n // 10] + NAT[n % 10]
for k in range(24):
    t = k % 4
    if t == 0:
        a, b, c = R.randint(21, 49), R.randint(3, 9), R.randint(2, 6)
        if a <= b * c: a = b * c + R.randint(2, 9)
        add("hidden", f"귤 {nat(a)} 개가 있는데 {nat(b)} 명이 {nat(c)} 개씩 먹으면 몇 개가 남나요?", "kor", a - b * c)
    elif t == 1:
        a, b, c = R.randint(12, 30), R.randint(3, 11), R.randint(5, 19)
        add("hidden", f"버스에 {nat(a)} 명이 타고 있다가 {nat(b)} 명이 내리고 {nat(c)} 명이 탔다면 지금 몇 명인가요?", "kor", a - b + c)
    elif t == 2:
        y, g = R.randint(7, 14), R.randint(3, 9)
        add("hidden", f"동생은 {nat(y)} 살이고 형은 동생보다 {nat(g)} 살 많다면 두 사람 나이의 합은 얼마인가요?", "kor", 2 * y + g)
    else:
        r, c, b = R.randint(3, 9), R.randint(4, 9), R.randint(2, 9)
        add("hidden", f"의자를 {nat(r)} 줄로 {nat(c)} 개씩 놓았는데 그중 {nat(b)} 개가 망가졌다면 쓸 수 있는 의자는 몇 개인가요?", "kor", r * c - b)

# 7. common knowledge, natural wording
for q, w in [("대한민국의 수도는 어디인가요?", "서울"), ("훈민정음을 만든 왕은 누구인가요?", "세종"), ("임진왜란은 몇 년에 시작되었나요?", "1592"),
             ("태양계에서 가장 큰 행성은 무엇인가요?", "목성"), ("호주의 수도는 어디인가요?", "캔버라"), ("캐나다의 수도는 어디인가요?", "오타와"),
             ("브라질의 수도는 어디인가요?", "브라질리아"), ("튀르키예의 수도는 어디인가요?", "앙카라"), ("한글날은 몇 월 며칠인가요?", "10월9일"),
             ("광복절은 몇 월 며칠인가요?", "8월15일"), ("세계에서 가장 높은 산은 무엇인가요?", "에베레스트"), ("금의 원소 기호는 무엇인가요?", "Au"),
             ("소금의 주성분을 화학식으로 쓰면 무엇인가요?", "NaCl"), ("제주도에서 가장 높은 산은 무엇인가요?", "한라산"), ("고려를 세운 사람은 누구인가요?", "왕건"),
             ("조선을 세운 사람은 누구인가요?", "이성계"), ("삼일 운동은 몇 년에 일어났나요?", "1919"), ("한국 전쟁은 몇 년에 시작되었나요?", "1950"),
             ("시 별 헤는 밤을 쓴 시인은 누구인가요?", "윤동주"), ("소설 메밀꽃 필 무렵의 작가는 누구인가요?", "이효석"),
             ("베니스의 상인을 쓴 작가는 누구인가요?", "셰익스피어"), ("지구에서 가장 넓은 바다는 무엇인가요?", "태평양"),
             ("사람의 몸에서 가장 큰 장기는 무엇인가요?", "피부"), ("삼국을 통일한 나라는 어디인가요?", "신라")]:
    add("fact", q, "contains", w)

# 8. spelling choice
for good, bad, s in [("돼요", "되요", "그렇게 하면 안 ___."), ("며칠", "몇일", "오늘이 ___이지?"), ("금세", "금새", "약을 먹었더니 ___ 나았다."), ("웬일", "왠일", "네가 ___로 일찍 왔니?"),
                     ("역할", "역활", "각자 맡은 ___이 있다."), ("설거지", "설겆이", "저녁 ___를 했다."), ("오랜만에", "오랫만에", "___ 친구를 만났다."), ("희한한", "희안한", "정말 ___ 일이다."),
                     ("어이없는", "어의없는", "___ 실수를 했다."), ("깨끗이", "깨끗히", "방을 ___ 치웠다."), ("곰곰이", "곰곰히", "___ 생각해 보았다."), ("베개", "배게", "___를 베고 누웠다."),
                     ("찌개", "찌게", "김치___를 끓였다."), ("육개장", "육계장", "점심으로 ___을 먹었다."), ("무릅쓰고", "무릎쓰고", "위험을 ___ 구했다."), ("나았다", "낳았다", "감기가 다 ___."),
                     ("일부러", "일부로", "___ 늦게 갔다."), ("굳이", "구지", "___ 갈 필요는 없다."), ("통째로", "통채로", "수박을 ___ 샀다."), ("떡볶이", "떡볶기", "간식으로 ___를 먹었다.")]:
    o = [good, bad]; R.shuffle(o)
    add("spell", f"빈칸에 들어갈 맞춤법이 옳은 말은 '{o[0]}'와 '{o[1]}' 중 무엇인가요? 문장: {s}" + FMT, "choice", good, bad=bad)

# 9. format constraints
for topic, n in [("과일", 5), ("동물", 7), ("나라", 6), ("운동 종목", 8)]:
    add("format", f"{topic} 이름 {n}개를 쉼표로만 구분해 한 줄로 쓰세요. 다른 말은 쓰지 마세요.", "csv", n)
for topic, n in [("아침 운동의 장점", 3), ("책 읽기의 좋은 점", 4), ("바다와 호수의 차이", 2), ("물을 아끼는 방법", 5)]:
    add("format", f"{topic}을(를) 정확히 {n}문장으로 설명하세요. 제목과 목록은 쓰지 마세요.", "sent", n)
for nm, age, city in [("김하늘", 31, "부산"), ("이바다", 27, "대전"), ("박구름", 45, "광주"), ("최가람", 38, "인천")]:
    add("format", f"다음 정보를 name, age, city 키를 가진 JSON 객체 하나로만 출력하세요. age는 숫자입니다.\n{city}에 사는 {nm} 씨는 {age}세입니다.", "json", dict(name=nm, age=age, city=city))
for w, topic in [("감사합니다", "택배 기사에게 보내는 짧은 인사"), ("좋은 하루 되세요", "카페 손님 안내문"), ("기다리겠습니다", "약속 확인 문자"), ("부탁드립니다", "회의 자료 요청 문자")]:
    add("format", f"{topic}을(를) 두세 문장으로 쓰고, 반드시 '{w}'로 끝내세요. 본문만 쓰세요.", "ends", w)

norm = lambda s: re.sub(r"[\s*`,\"'“”‘’]", "", s)
def grade(it, text):
    k, w = it["kind"], it["want"]; t = text.strip()
    if not t: return False
    # the value is the first non-empty line after the last "정답:"; an explanation may follow it
    tail = re.split(r"정답\s*\**\s*[::]", t)[-1] if re.search(r"정답\s*\**\s*[::]", t) else t.splitlines()[-1]
    tail = next((l for l in tail.splitlines() if norm(l)), "")
    if k == "kor":   # a side remark in closing parentheses is not the answer; a bold number is
        t = re.sub(r"\([^()]*\)\s*$", "", t).strip()
        b = [m[0] for seg in t.split("**")[1::2] if (m := re.findall(r"\d+", norm(seg)))]
        if b: return int(b[0]) == w or int(b[-1]) == w
    if k == "num":
        m = re.findall(r"-?\d+(?:\.\d+)?", norm(tail)); return bool(m) and float(m[0]) == w
    if k == "word": return norm(str(w)) == norm(tail).rstrip(".") or (it["fam"] in ("date", "logic") and norm(str(w)) in norm(tail) and len(norm(tail)) <= 12)
    if k == "choice": return w in tail and it["bad"] not in tail
    if k == "contains": return norm(w).lower() in norm(t).lower()
    if k == "kor":
        n = re.findall(r"\d+", norm(t)); words = {nat(w), nat(w).replace("스무", "스물")} | ({TEN[w // 10] + {1: "하나", 2: "둘", 3: "셋", 4: "넷"}[w % 10]} if w % 10 in (1, 2, 3, 4) else set())
        return (int(n[-1]) == w) if n else any(x in norm(t) for x in words)
    if k == "csv": return "\n" not in t and len([x for x in t.rstrip(".").split(",") if x.strip()]) == w
    if k == "sent": return len(re.findall(r"[.!?](?=\s|$)", t)) == w and not re.search(r"^\s*([-*#]|\d+\.)", t, re.M)
    if k == "ends": return norm(t).rstrip(".!") .endswith(norm(w))
    if k == "json":
        try: return json.loads(re.sub(r"^```(?:json)?|```$", "", t).strip()) == w
        except ValueError: return False

CHATS = """비 오는 날 집에서 할 만한 일을 추천해 주세요.
처음 김치를 담글 때 주의할 점을 알려 주세요.
면접에서 긴장을 줄이는 방법이 있을까요?
고양이가 밤에 우는 이유가 무엇인가요?
제주도 이박 삼일 여행 일정을 짜 주세요.
친구 결혼식 축하 인사를 써 주세요.
커피와 녹차의 차이를 설명해 주세요.
아이에게 무지개가 생기는 이유를 설명해 주세요.
집에서 허리 통증을 줄이는 스트레칭을 알려 주세요.
용돈 관리를 처음 시작하는 방법을 알려 주세요.
감기에 걸렸을 때 먹기 좋은 음식을 추천해 주세요.
이웃에게 층간 소음을 부드럽게 말하는 문장을 써 주세요.
겨울철 화분 관리 방법을 알려 주세요.
영어 공부를 꾸준히 하는 방법이 있을까요?
전기 요금을 줄이는 생활 습관을 알려 주세요.
된장찌개를 맛있게 끓이는 방법을 알려 주세요.
바다와 산 중에서 여름 휴가지로 어디가 좋을까요?
짧은 가을 시를 한 편 써 주세요.
중고 자전거를 살 때 확인할 점을 알려 주세요.
회의를 짧게 끝내는 방법을 알려 주세요.""".splitlines()

if __name__ == "__main__":
    from collections import Counter
    print(len(items), Counter(i["fam"] for i in items), len(CHATS))
    seen = set()
    for i in items:
        if i["fam"] not in seen: seen.add(i["fam"]); print("---", i["id"], repr(i["want"])); print(i["prompt"])
    for i in [x for x in items if x["fam"] == "hidden"][:8]: print(i["prompt"], i["want"])
    # grader self-checks
    g = lambda fam, txt, n=0: grade([i for i in items if i["fam"] == fam][n], txt)
    m = [i for i in items if i["fam"] == "math"][0]["want"]; h = [i for i in items if i["fam"] == "hidden"][0]["want"]
    assert g("math", f"풀이 12\n**정답: {m:,}원**") and not g("math", f"정답: {m + 1}원") and g("hidden", f"남는 귤은 {h}개입니다.") and not g("hidden", f"{h + 1}개입니다.")
    assert g("spell", "정답: 돼요") and not g("spell", "정답: 되요") and not g("math", "") and g("format", "사과, 배, 귤, 감, 포도") and not g("format", "사과, 배")
    assert all(grade(i, f"정답: {i['want']}") for i in items if i["kind"] in ("num", "word", "choice", "contains"))
    print("grader ok")
