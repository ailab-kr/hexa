"""Opt-in local replay checks. See docs/replay.md."""
import json
import os
import statistics
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

# The first four exercise longer generation. The rest have machine-checkable answers.
CASES = (
    ("ko", "캐시 메모리가 필요한 이유를 한국어 두 문장으로 설명하세요.", None),
    ("en", "Explain why the sky looks blue in exactly two sentences.", None),
    ("ja", "雨が降る仕組みを日本語で簡潔に説明してください。", None),
    ("es", "Explica qué es la fotosíntesis en dos frases.", None),
    ("mixed", "Return only the site ID from this record: zone=서울, site=東京-A7, owner=민수", "東京-A7"),
    ("hangul", "Write the name of South Korea’s capital in Hangul only, without a suffix.", "서울"),
    ("zh", "请只输出 7 乘 9 的阿拉伯数字结果。", "63"),
    ("sum", "서울 14건, 부산 9건. 총 건수를 숫자로만 답하세요.", "23"),
)


def text_of(result):
    if result.get("status") != "completed":
        return None
    text = "".join(part["text"] for item in result["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")
    return text if text.strip() else None


def score(rounds):
    """The first three rounds are sequential. Compare the two parallel rounds to the first."""
    if len(rounds) != 5 or any(len(row) != len(CASES) for row in rounds):
        raise ValueError("expected five complete rounds")
    scores = {"solo": [], "parallel": [], "wrong": [], "incomplete": []}
    rates = []
    for (key, _, expected), replies in zip(CASES, zip(*rounds)):
        texts = [text_of(r) for r in replies]
        for i, text in enumerate(texts):
            if text is None:
                scores["incomplete"].append((key, i))
            if expected is not None and (text is None or text.strip() != expected):
                scores["wrong"].append((key, i))
        if expected is not None:
            continue
        if texts[0] is not None and texts[:3] == [texts[0]] * 3:
            scores["solo"].append(key)
        scores["parallel"].extend((key, i) for i in (3, 4) if texts[i] is not None and texts[i] == texts[0])
        for reply in replies[:3]:
            rate = (reply.get("timings") or {}).get("predicted_per_second")
            if rate is not None:
                rates.append(rate)
    scores["median_decode_tps"] = statistics.median(rates) if rates else None
    scores["timed_samples"] = len(rates)
    return scores


class Scoring(unittest.TestCase):
    def test_correctness_is_independent_of_repetition(self):
        def reply(text):
            return {"status": "completed", "output": [{"type": "message",
                    "content": [{"type": "output_text", "text": text}]}]}

        rows = [[reply(expected or "ok") for _, _, expected in CASES] for _ in range(5)]
        self.assertEqual(len(score(rows)["solo"]), 4)
        self.assertEqual(len(score(rows)["parallel"]), 8)
        rows[1][0] = reply("ok ")
        rows[3][0] = reply(" ")
        rows[4][1]["status"] = "incomplete"
        rows[0][2]["timings"] = {"predicted_per_second": 123}
        for row in rows:
            row[-1] = reply("24")
        result = score(rows)
        self.assertEqual(result["solo"], ["en", "ja", "es"])
        self.assertEqual(len(result["parallel"]), 6)
        self.assertEqual(len(result["wrong"]), 5)
        self.assertEqual(result["incomplete"], [("ko", 3), ("en", 4)])
        self.assertEqual(result["median_decode_tps"], 123)
        with self.assertRaises(ValueError):
            score(rows[:-1])


@unittest.skipUnless(os.getenv("HEXA_REPLAY_MODEL"), "requires a running local model")
class Live(unittest.TestCase):
    def test_replay(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))

        def request(case):
            body = {"model": os.environ["HEXA_REPLAY_MODEL"], "input": case[1], "temperature": 0,
                    "seed": 97, "max_output_tokens": 256, "reasoning": {"effort": "none"}, "script_filter": "off"}
            req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=120) as response:
                return json.load(response)

        request(CASES[-1])
        rounds = []
        for workers in (1, 1, 1, 4, 4):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rounds.append(list(pool.map(request, CASES)))
        result = score(rounds)
        print(json.dumps(result), flush=True)
        self.assertFalse(result["incomplete"])
        self.assertFalse(result["wrong"])
        self.assertEqual(len(result["solo"]), 4)
        self.assertEqual(len(result["parallel"]), 8)
