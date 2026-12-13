"""Paired multilingual tasks with deterministic answers and no model-based grading."""
import argparse
import hashlib
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serve.tests.test_multilingual import probe


# Each translated instruction receives exactly the same problem data.
PROMPTS = {
    "ko": ("계산 결과를 정수 하나로만 답하세요.", "다음 표에서 {key}의 값만 그대로 출력하세요.",
           "이 Python 코드가 출력하는 정수 하나만 답하세요."),
    "en": ("Return only the integer result.", "Copy only the value of {key} in the following table.",
           "Return only the single integer printed by this Python code."),
    "ja": ("計算結果の整数だけを答えてください。", "次の表から {key} の値だけをそのまま出力してください。",
           "次の Python コードが出力する整数だけを答えてください。"),
    "es": ("Devuelve solo el resultado entero.", "Copia solo el valor de {key} en la tabla siguiente.",
           "Devuelve solo el entero que imprime este código de Python."),
}


KEYS = ("K001", "K010", "K100")


def problems(index, code_form="slice"):
    seed = hashlib.sha256(f"hexa-exact-v1/{index}".encode()).digest()
    a, b, c = 10 + seed[0] % 40, 2 + seed[1] % 8, 1 + seed[2] % 15
    yield "math", f"({a} + {b}) * {c}", str((a + b) * c)
    values = [f"Az-{j}{seed[3 + j]:03d}" for j in range(3)]
    yield "field", "\n".join(f"{k}={v}" for k, v in zip(KEYS, values, strict=True)), values[index % 3]
    nums = [x % 19 for x in seed[6:11]]
    expression = {"slice": "sum(xs[1::2])", "indices": "xs[1] + xs[3]"}[code_form]
    code = f"xs = {nums}\nprint({expression})"
    yield "code", code, str(nums[1] + nums[3])


def fixtures(offset, count, code_form="slice"):
    for i in range(offset, offset + count):
        key = KEYS[i % 3]
        for j, (family, data, expected) in enumerate(problems(i, code_form)):
            for language, prompts in PROMPTS.items():
                yield (i, family, language, prompts[j].format(key=key) + "\n" + data, expected)


def evaluate(cases, ask):
    rows = []
    groups = {}
    for i, family, language, prompt, expected in cases:
        answer, error = ask(prompt)
        status = "error" if error else "exact" if answer == expected else "wrong"
        rows.append(dict(index=i, family=family, language=language, expected=expected, actual=answer,
                         error=error, status=status))
        groups.setdefault((i, family), []).append(status)

    def counts(items):
        tally = Counter(r["status"] for r in items)
        return {key: tally[key] for key in ("exact", "wrong", "error")}

    paired = sum(len(group) == len(PROMPTS) and set(group) == {"exact"} for group in groups.values())
    return dict(total=counts(rows), paired_exact=paired, paired_total=len(groups),
                languages={lang: counts(r for r in rows if r["language"] == lang) for lang in PROMPTS},
                families={f: counts(r for r in rows if r["family"] == f) for f in ("math", "field", "code")},
                rows=rows)


def measure(cases, ask, workers=None):
    """Keep historical serial reports intact. Explicit worker counts include request timing."""
    if workers is None:
        start = time.perf_counter()
        report = evaluate(cases, ask)
        report["wall_seconds"] = time.perf_counter() - start
        return report
    if workers < 1 or not cases:
        raise ValueError("need a positive worker count and a nonempty suite")

    def timed(case):
        start = time.perf_counter()
        reply = ask(case[3])
        return reply, time.perf_counter() - start

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map yields in fixture order even when languages finish out of order.
        results = list(pool.map(timed, cases))
    elapsed = time.perf_counter() - start
    answers = iter(results)
    report = evaluate(cases, lambda _: next(answers)[0])
    for row, (_, latency) in zip(report["rows"], results, strict=True):
        row["request_seconds"] = latency
    ordered = sorted(latency for _, latency in results)
    report.update(workers=workers, wall_seconds=elapsed,
                  p95_seconds=ordered[math.ceil(0.95 * len(ordered)) - 1],
                  exact_per_second=report["total"]["exact"] / elapsed)
    return report


def measure_decode(cases, port, options):
    """Keep client round trips separate from serial engine generation time."""
    clocks = []

    def ask(prompt):
        clock = {}
        start = time.perf_counter()
        reply = probe(port, dict(options, input=prompt), timings=clock)
        clock["request_seconds"] = time.perf_counter() - start
        clocks.append(clock)
        return reply

    return add_decode_times(measure(cases, ask), clocks)


def add_decode_times(report, clocks):
    tokens, milliseconds = 0, 0.0
    missing = 0
    for row, clock in zip(report["rows"], clocks, strict=True):
        if "request_seconds" in clock:
            row["request_seconds"] = clock["request_seconds"]
        count, ms = clock.get("predicted_n"), clock.get("predicted_ms")
        if (row["error"] or type(count) is not int or count <= 0 or type(ms) not in (int, float)
                or not math.isfinite(ms) or ms <= 0):
            missing += 1
            continue
        row.update(predicted_n=count, predicted_ms=ms)
        tokens += count
        milliseconds += ms
    report["decode"] = dict(missing=missing, tokens=tokens, milliseconds=milliseconds,
                            tokens_per_second=1000 * tokens / milliseconds if milliseconds and not missing else None)
    return report


def request_options(model, effort, limit, strict):
    options = dict(model=model, temperature=0, seed=97, max_output_tokens=limit, script_filter="off")
    if effort != "default":
        options["reasoning"] = {"effort": effort}
    if strict:
        options["instructions"] = "Return only the requested value. Do not add a label, punctuation, Markdown or explanation."
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--decode", action="store_true", help="measure serial generation tokens per engine second and client round trips")
    timing.add_argument("--workers", type=int, help="measure requests in flight, e.g. 1 or 4")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--offset", default=0, type=int)
    parser.add_argument("--count", default=3, type=int)
    parser.add_argument("--code-form", choices=("slice", "indices"), default="slice")
    parser.add_argument("--effort", choices=("none", "low", "high", "default"), default="none",
                        help="default leaves reasoning to the model configuration")
    parser.add_argument("--max-output-tokens", type=int, default=32)
    parser.add_argument("--code-only", action="store_true", help="run just Python output questions")
    parser.add_argument("--strict", action="store_true", help="add an explicit formatting instruction")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.offset < 0 or args.count < 1 or not 1 <= args.port <= 65535 or args.report.exists():
        parser.error("use a nonnegative offset, positive count, valid port and fresh report file")
    if args.workers is not None and args.workers < 1:
        parser.error("use a positive worker count")
    if args.max_output_tokens < 1:
        parser.error("use a positive output limit")
    options = request_options(args.model, args.effort, args.max_output_tokens, args.strict)
    cases = list(fixtures(args.offset, args.count, args.code_form))
    if args.code_only:
        cases = [case for case in cases if case[1] == "code"]
    if args.decode:
        report = measure_decode(cases, args.port, options)
    else:
        report = measure(cases, lambda prompt: probe(args.port, dict(options, input=prompt)), args.workers)
    identity = [cases, options] if args.workers is None else [cases, options, args.workers]
    report.update(code_form=args.code_form, options=options, offset=args.offset, count=args.count,
                  suite=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
    with args.report.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    return int(report["total"]["exact"] != len(cases) or (args.decode and report["decode"]["tokens_per_second"] is None))


if __name__ == "__main__":
    raise SystemExit(main())
