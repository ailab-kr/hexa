"""Opt-in local replay checks. See docs/replay.md."""
import hashlib
import json
import math
import os
import statistics
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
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


# Separate checks after timing, with one exact answer per case.
CHECKS = (
    ("de", "Gib nur den Wert von Auftrag zurück: Kunde=Anna, Auftrag=BER-903, Ort=Köln.", "BER-903"),
    ("ko", "등록 번호만 그대로 적으세요. 구분: 접수, 번호: 강릉-041, 상태: 처리 중.", "강릉-041"),
    ("en", "Only print the filename without its extension: reports/river_08.csv", "river_08"),
    ("zh", "下面记录的城市是什么？只输出城市名。姓名：李红，城市：苏州，年龄：31。", "苏州"),
    ("ja", "次の住所の郵便番号だけを出力してください。〒100-0005 東京都千代田区丸の内", "100-0005"),
    ("fr", "Écris seulement le nombre entier correspondant à huit fois six.", "48"),
    ("pt", "Quanto é 54 menos 17? Responda apenas com algarismos.", "37"),
    ("es", "Devuelve solo la clave en mayúsculas: clave=olmo.", "OLMO"),
    ("code", "Output only the value of this Python expression: len(\"data\") + 5", "9"),
    ("mix", "Return just the value of the second column in this CSV row: 부산,Δ-42,green", "Δ-42"),
    ("date", "날짜 2026년 3월 9일을 YYYY-MM-DD 형식으로만 적으세요.", "2026-03-09"),
    ("sort", "Sort 14, 7, 22 ascending. Use commas without spaces and no other text.", "7,14,22"),
)

def check_answers(replies):
    if len(replies) != len(CHECKS):
        raise ValueError("missing additional checks")
    errors = {}
    for (key, _, expected), reply in zip(CHECKS, replies):
        text, issue = extract(reply)
        if issue or text.strip() != expected:
            errors[key] = issue or "wrong"
    return {"passed": len(CHECKS) - len(errors), "total": len(CHECKS), "errors": errors}


def extract(result):
    if not isinstance(result, dict):
        return None, "malformed"
    status = result.get("status")
    if status != "completed":
        return None, status if status in ("incomplete", "failed", "http_error", "transport_error") else "malformed"
    try:
        if result.get("error") is not None or result.get("incomplete_details") is not None:
            return None, "conflicting_status"
        output = result["output"]
        if not isinstance(output, list):
            return None, "malformed"
        message = None
        for item in output:
            if not isinstance(item, dict):
                return None, "malformed"
            if item.get("status", "completed") != "completed":
                return None, "item_not_completed"
            if item["type"] == "reasoning":
                continue
            if item["type"] != "message" or message is not None or item.get("role", "assistant") != "assistant":
                return None, "unexpected_output"
            message = item
        if message is None:
            return None, "empty"
        content = message["content"]
        if not isinstance(content, list):
            return None, "malformed"
        if any(part["type"] != "output_text" for part in content):
            return None, "unexpected_content"
        text = "".join(part["text"] for part in content)
        text.encode("utf-8")
    except (KeyError, TypeError, UnicodeError):
        return None, "malformed"
    return (text, None) if text.strip() else (None, "empty")


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def score(rounds, *, quick=False):
    """Count exact answers, text stability and speed independently. Never match two missing answers."""
    solo_count, total = (2, 3) if quick else (3, 5)
    if len(rounds) != total or any(len(row) != len(CASES) for row in rounds):
        raise ValueError(f"expected {total} complete rounds")
    scores = {"solo": [], "parallel": [], "wrong": [], "issues": [], "reference_sha256": {},
              "exact_passed": 0, "exact_total": 0, "solo_total": 0, "parallel_total": 0}
    rates, counts, durations = [], [], []
    for (key, _, expected), replies in zip(CASES, zip(*rounds)):
        texts = []
        for i, reply in enumerate(replies):
            text, issue = extract(reply)
            texts.append(text)
            if issue:
                scores["issues"].append((key, i, issue))
            if expected is not None:
                scores["exact_total"] += 1
                if text is not None and text.strip() == expected:
                    scores["exact_passed"] += 1
                elif text is not None:
                    scores["wrong"].append((key, i))
        if expected is not None:
            continue
        scores["solo_total"] += 1
        scores["parallel_total"] += total - solo_count
        if texts[0] is not None:
            scores["reference_sha256"][key] = hashlib.sha256(texts[0].encode()).hexdigest()
            if all(t == texts[0] for t in texts[1:solo_count]):
                scores["solo"].append(key)
            scores["parallel"].extend((key, i) for i in range(solo_count, total) if texts[i] == texts[0])
        for i, reply in enumerate(replies[:solo_count]):
            if texts[i] is None or not isinstance(reply.get("timings"), dict):
                continue
            timing = reply["timings"]
            rate = timing.get("predicted_per_second")
            if positive(rate):
                rates.append(rate)
            n, ms = timing.get("predicted_n"), timing.get("predicted_ms")
            if type(n) is int and n > 0 and positive(ms):
                counts.append(n)
                durations.append(ms)
    scores.update(median_decode_tps=statistics.median(rates) if rates else None, timed_samples=len(rates),
                  weighted_decode_tps=1000 * sum(counts) / sum(durations) if durations else None,
                  decode_tokens=sum(counts), decode_ms=sum(durations), weighted_samples=len(counts),
                  expected_samples=scores["solo_total"] * solo_count)
    return scores


def workload_metrics(rounds, workers, seconds, latencies):
    """Aggregate concurrent responses over wall time. Never sum overlapping request durations."""
    result = {}
    for label, parallel in (("sequential", False), ("concurrent", True)):
        indices = [i for i, count in enumerate(workers) if (count > 1) == parallel]
        wall = sum(seconds[i] for i in indices)
        durations = sorted(ms for i in indices for ms in latencies[i])
        counts = []
        for i in indices:
            for reply in rounds[i]:
                if extract(reply)[1] is not None:
                    continue
                timing = reply.get("timings")
                n = timing.get("predicted_n") if isinstance(timing, dict) else None
                if type(n) is int and n > 0:
                    counts.append(n)
        nrequests = sum(len(rounds[i]) for i in indices)
        complete = len(counts) == nrequests and nrequests > 0 and positive(wall)
        result[label] = dict(requests=nrequests, seconds=wall, timed=len(counts),
                             tokens=sum(counts) if complete else None,
                             tokens_per_second=sum(counts) / wall if complete else None,
                             p95_ms=durations[math.ceil(.95 * nrequests) - 1] if nrequests else None)
    return result


def compare_speed(current, baseline):
    """A performance comparison needs the same workload and all sequential timing samples."""
    if current["suite"] != baseline.get("suite"):
        raise ValueError("baseline has different prompts, model ID or sampling settings")
    for run in (current, baseline):
        if (run.get("weighted_samples") != current["expected_samples"]
                or not positive(run.get("weighted_decode_tps")) or not positive(run.get("total_seconds"))
                or run.get("issues")):
            raise ValueError("speed comparison needs complete responses, timings and elapsed time")
    ratios = {"decode_ratio": current["weighted_decode_tps"] / baseline["weighted_decode_tps"],
              "elapsed_ratio": current["total_seconds"] / baseline["total_seconds"]}
    if current.get("workers") and list(current["workers"]) == baseline.get("workers"):
        a, b = (r.get("workloads", {}).get("concurrent", {}) for r in (current, baseline))
        if a.get("requests") == b.get("requests") and positive(a.get("requests")):
            for metric, key in (("tokens_per_second", "concurrent_ratio"), ("p95_ms", "p95_ratio")):
                if positive(a.get(metric)) and positive(b.get(metric)):
                    ratios[key] = a[metric] / b[metric]
    return ratios


def compare_reference(current, previous):
    if current["suite"] != previous.get("suite"):
        raise ValueError("reference has different prompts, model ID or sampling settings")
    if (previous.get("issues") or len(previous.get("solo", [])) != current["solo_total"]
            or len(previous.get("parallel", [])) != current["parallel_total"]):
        raise ValueError("reference needs complete, repeatable free-text responses")
    earlier = previous["reference_sha256"]
    return [key for key, _, expected in CASES if expected is None
            and (key not in earlier or earlier[key] != current["reference_sha256"].get(key))]


class Scoring(unittest.TestCase):
    def test_calibration_is_separate(self):
        groups = calibration_prompts()
        prompts = groups["general"] + groups["work"]
        prompts += groups["code"]
        self.assertEqual(len(set(prompts)), 72)
        self.assertTrue(set(prompts).isdisjoint(prompt for _, prompt, _ in CASES + CHECKS))
        self.assertEqual(len(set(key for key, _, _ in CHECKS)), len(CHECKS))

    def test_mixed_responses_cannot_pass_text_tasks(self):
        message = {"type": "message", "role": "assistant",
                   "content": [{"type": "output_text", "text": "42"}]}
        base = {"status": "completed", "output": [message]}
        split = dict(message, content=[{"type": "output_text", "text": c} for c in "42"])
        self.assertEqual(extract(dict(base, output=[{"type": "reasoning"}, split])), ("42", None))
        for items in ([message, {"type": "function_call"}], [dict(message, role="user")],
                      [dict(message, status="incomplete")], [message, dict(message, content=[])],
                      [dict(message, content=message["content"] + [{"type": "refusal"}])]):
            with self.subTest(items=items):
                self.assertIsNone(extract(dict(base, output=items))[0])
        for key in ("error", "incomplete_details"):
            self.assertIsNone(extract(dict(base, **{key: {"reason": "failed"}}))[0])

    def test_additional_checks(self):
        rows = [{"status": "completed", "output": [{"type": "message",
                 "content": [{"type": "output_text", "text": expected}]}]} for _, _, expected in CHECKS]
        self.assertEqual(check_answers(rows)["passed"], len(CHECKS))
        rows[1]["status"] = "incomplete"
        rows[0]["output"][0]["content"][0]["text"] += "."
        self.assertEqual(check_answers(rows)["errors"], {"de": "wrong", "ko": "incomplete"})
        with self.assertRaises(ValueError):
            check_answers(rows[:-1])

    def test_window_rates_and_latency(self):
        reply = {"status": "completed", "timings": {"predicted_n": 20},
                 "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
        def summary(last):
            return workload_metrics([[reply], [reply, last]], [1, 2], [1, 2], [[1000], [1600, 1900]])
        stats = summary(reply)
        self.assertEqual(stats["concurrent"]["tokens_per_second"], 20)
        self.assertEqual(stats["concurrent"]["p95_ms"], 1900)
        self.assertEqual(stats["sequential"]["requests"], 1)
        for bad in (None, dict(reply, timings={}), dict(reply, status="incomplete")):
            self.assertIsNone(summary(bad)["concurrent"]["tokens_per_second"])
        run = dict(suite="a", weighted_decode_tps=200, weighted_samples=1, expected_samples=1,
                   total_seconds=3, workers=[1, 2], workloads=stats)
        self.assertEqual(compare_speed(run, run)["concurrent_ratio"], 1)
        self.assertEqual(compare_speed(run, run)["p95_ratio"], 1)
        self.assertNotIn("concurrent_ratio", compare_speed(run, dict(run, workers=[1, 4])))

    def test_speed_comparison_needs_complete_matching_runs(self):
        before = dict(suite="a", weighted_decode_tps=200, total_seconds=14, weighted_samples=12,
                      expected_samples=12, issues=[])
        after = dict(before, weighted_decode_tps=190, total_seconds=15)
        self.assertEqual(compare_speed(after, before), {"decode_ratio": 0.95, "elapsed_ratio": 15 / 14})
        for bad in (dict(suite="b"), dict(weighted_samples=11), dict(issues=[("ja", 1, "empty")]),
                    dict(total_seconds=0), dict(weighted_decode_tps=None)):
            with self.assertRaises(ValueError):
                compare_speed(after, dict(before, **bad))

    def test_quick_score_and_reference(self):
        def good(text):
            return {"status": "completed", "output": [{"type": "message",
                    "content": [{"type": "output_text", "text": text}]}]}

        rows = [[good(expected or "ok") for _, _, expected in CASES] for _ in range(3)]
        rows[0][0]["timings"] = {"predicted_n": 100, "predicted_ms": 1000, "predicted_per_second": 100}
        rows[1][1]["timings"] = {"predicted_n": 20, "predicted_ms": 400, "predicted_per_second": 50}
        rows[0][2]["timings"] = {"predicted_n": True, "predicted_ms": -1, "predicted_per_second": math.nan}
        base = dict(score(rows, quick=True), suite="a")
        self.assertEqual(base["median_decode_tps"], 75)
        self.assertAlmostEqual(base["weighted_decode_tps"], 120 / 1.4)
        self.assertEqual(base["weighted_samples"], 2)
        self.assertEqual(base["expected_samples"], 8)
        self.assertEqual(base["exact_passed"], 12)
        self.assertEqual(base["parallel_total"], 4)
        self.assertEqual(compare_reference(base, base), [])
        with self.assertRaises(ValueError):
            compare_reference(base, dict(base, suite="b"))
        rows[0][0] = good("changed")
        rows[2][4] = {"status": "http_error"}
        rows[2][5] = {"status": "transport_error"}
        rows[2][6] = {"status": "completed", "output": None}
        result = dict(score(rows, quick=True), suite="a")
        self.assertEqual(compare_reference(result, base), ["ko"])
        with self.assertRaises(ValueError):
            compare_reference(base, dict(base, solo=[]))
        self.assertEqual(result["exact_passed"], 9)
        self.assertEqual(result["wrong"], [])
        self.assertEqual([issue[2] for issue in result["issues"]], ["http_error", "transport_error", "malformed"])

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
        self.assertEqual(result["issues"], [("ko", 3, "empty"), ("en", 4, "incomplete")])
        self.assertEqual(result["median_decode_tps"], 123)
        with self.assertRaises(ValueError):
            score(rows[:-1])


def calibration_prompts():
    path = Path(__file__).resolve().parents[2] / "docs/configuration/qwen4-calibration-prompts.json"
    return json.loads(path.read_text(encoding="utf-8"))


@unittest.skipUnless(os.getenv("HEXA_CALIBRATE_MODEL"), "requires a dedicated local calibration server")
class Calibrate(unittest.TestCase):
    def test_workload(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))
        group = os.environ["HEXA_CALIBRATE_GROUP"]
        model = os.environ["HEXA_CALIBRATE_MODEL"]
        if group == "code":
            from tools.evaluate_exact import request_options
            options = request_options(model, "low", 192, True)
        else:
            options = {"model": model, "temperature": 0, "seed": 97, "max_output_tokens": 150,
                       "reasoning": {"effort": "none"}}
        for prompt in calibration_prompts()[group]:
            body = dict(options, input=prompt)
            req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            with urlopen(req, timeout=120) as response:
                result = json.load(response)
            self.assertIn(result["status"], ("completed", "incomplete"))
            self.assertGreater(result["usage"]["output_tokens"], 0)


@unittest.skipUnless(os.getenv("HEXA_REPLAY_ELASTIC_MODEL"), "requires a dedicated elastic test server")
class ElasticReplay(unittest.TestCase):
    """Compare the same five bodies before any resize, on a repeat and after returning to the startup reserve."""

    def test_replay_after_resize(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))
        reserve = int(os.environ["HEXA_REPLAY_RESERVE_MIB"])
        self.assertGreater(reserve, 0)
        model = os.environ["HEXA_REPLAY_ELASTIC_MODEL"]
        prompts = ("사용한 언어 이름만 한국어로 답해 줘.", "한글 낱자 ㅂ ㅅ ㅏ를 공백으로 구분해 그대로 출력해 줘.",
                   "영어 약자 GPU를 한글로 풀어 줘.", '다음 한 줄만 출력해 줘. print("hello")',
                   "봄바람이 부는 공원의 모습을 두 문장으로 설명해 줘.")

        def post(route, body):
            request = Request(f"http://127.0.0.1:{port}/v1/{route}", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=180) as response:
                self.assertEqual(response.status, 200, "use an idle test server")
                return json.load(response)

        def slots(mib):
            result = post("vram", {"reserve_mib": mib})
            self.assertEqual(result["status"], "ok")
            return result["expert_slots"]

        def answer(prompt):
            reply = post("chat/completions", dict(model=model, temperature=0, seed=97, max_tokens=512,
                                                   reasoning_budget_tokens=96,
                                                   messages=[{"role": "user", "content": prompt}]))
            choice, = reply["choices"]
            self.assertEqual(choice["finish_reason"], "stop")
            text = choice["message"]["content"]
            self.assertTrue(text.strip())
            return hashlib.sha256(text.encode()).digest()

        first = list(map(answer, prompts))
        answer(prompts[0])
        repeated = list(map(answer, prompts))
        start = slots(None)
        try:
            small = slots(reserve)
            self.assertTrue(0 < small < start, "reserve must shrink the expert cache")
            answer(prompts[0])
        finally:
            self.assertEqual(slots(None), start, "expert slots did not return to the starting count")
        restored = list(map(answer, prompts))
        print(f"expert slots {start} -> {small} -> {start}")
        for stage, sample in (("no resize", repeated), ("restored", restored)):
            with self.subTest(stage=stage):
                self.assertEqual([i for i, pair in enumerate(zip(first, sample)) if pair[0] != pair[1]], [])


@unittest.skipUnless(os.getenv("HEXA_REPLAY_MODEL"), "requires a running local model")
class Live(unittest.TestCase):
    def test_replay(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))
        quick = os.getenv("HEXA_REPLAY_QUICK") == "1"
        options = {"model": os.environ["HEXA_REPLAY_MODEL"], "temperature": 0, "seed": 97,
                   "max_output_tokens": 256, "reasoning": {"effort": "none"}, "script_filter": "off"}
        suite = hashlib.sha256(json.dumps([CASES, CHECKS, options, quick], sort_keys=True).encode()).hexdigest()
        answers_path = os.getenv("HEXA_REPLAY_ANSWERS")
        report = os.getenv("HEXA_REPLAY_REPORT")
        reference = os.getenv("HEXA_REPLAY_REFERENCE")
        baseline = os.getenv("HEXA_REPLAY_BASELINE")
        speed_run = json.loads(Path(baseline).read_text(encoding="utf-8")) if baseline else None
        previous = json.loads(Path(reference).read_text(encoding="utf-8")) if reference else None
        if report and Path(report).exists():
            self.fail("choose a new HEXA_REPLAY_REPORT path to keep prior measurements")

        def request(case):
            body = {**options, "input": case[1]}
            req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            try:
                with urlopen(req, timeout=120) as response:
                    return json.load(response)
            except HTTPError as error:
                error.close()
                return {"status": "http_error"}
            except (OSError, HTTPException):
                return {"status": "transport_error"}
            except ValueError:
                return {"status": "malformed"}

        warmup = request(CASES[-1])
        self.assertIsNone(extract(warmup)[1], "warm-up failed, check the local endpoint and model")
        def timed_request(case):
            start = time.perf_counter()
            reply = request(case)
            return reply, (time.perf_counter() - start) * 1000

        rounds, elapsed, latencies = [], [], []
        workers = (1, 1, 4) if quick else (1, 1, 1, 4, 4)
        for count in workers:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=count) as pool:
                batch = list(pool.map(timed_request, CASES))
            elapsed.append(time.perf_counter() - start)
            rounds.append([reply for reply, _ in batch])
            latencies.append([ms for _, ms in batch])
        result = score(rounds, quick=quick)
        result.update(suite=suite, workers=workers, round_seconds=elapsed, total_seconds=sum(elapsed),
                      request_ms=latencies, workloads=workload_metrics(rounds, workers, elapsed, latencies))
        if not quick:
            result["checks"] = check_answers([request(case) for case in CHECKS])
        if previous is not None:
            try:
                result["reference_changes"] = compare_reference(result, previous)
            except ValueError as error:
                result["reference_changes_error"] = str(error)
        if speed_run is not None:
            try:
                result["comparison"] = compare_speed(result, speed_run)
            except ValueError as error:
                result["comparison_error"] = str(error)
        summary = json.dumps(result, allow_nan=False)
        if report:
            with Path(report).open("x", encoding="utf-8") as out:
                print(summary, file=out)
        print(summary, flush=True)
        if answers_path:
            answers = {key: extract(reply)[0] for (key, _, expected), reply in zip(CASES, rounds[0])
                       if expected is None}
            if all(answers.values()):
                with Path(answers_path).open("x", encoding="utf-8") as out:
                    json.dump(answers, out, ensure_ascii=False)
        if not quick:
            with self.subTest(check="additional answers"):
                self.assertFalse(result["checks"]["errors"])
        with self.subTest(check="completion"):
            self.assertFalse(result["issues"])
        with self.subTest(check="exact"):
            self.assertEqual(result["exact_passed"], result["exact_total"])
        with self.subTest(check="sequential"):
            self.assertEqual(len(result["solo"]), result["solo_total"])
        with self.subTest(check="concurrent clients"):
            self.assertEqual(len(result["parallel"]), result["parallel_total"])
        if speed_run is not None:
            with self.subTest(check="decode speed"):
                self.assertNotIn("comparison_error", result)
                self.assertGreaterEqual(result["comparison"]["decode_ratio"], 0.95)
        if previous is not None:
            with self.subTest(check="reference"):
                self.assertNotIn("reference_changes_error", result)
                self.assertFalse(result["reference_changes"])
