"""Paired multilingual tasks with deterministic answers and no model-based grading."""
import argparse
import hashlib
import json
import time
from collections import Counter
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


def request_options(model, effort, limit, strict):
    options = dict(model=model, temperature=0, seed=97, max_output_tokens=limit, script_filter="off")
    if effort != "default":
        options["reasoning"] = {"effort": effort}
    if strict:
        options["instructions"] = "Return only the requested value. Do not add a label, punctuation, Markdown or explanation."
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    if args.max_output_tokens < 1:
        parser.error("use a positive output limit")
    options = request_options(args.model, args.effort, args.max_output_tokens, args.strict)
    cases = list(fixtures(args.offset, args.count, args.code_form))
    if args.code_only:
        cases = [case for case in cases if case[1] == "code"]
    start = time.perf_counter()
    report = evaluate(cases, lambda prompt: probe(args.port, dict(options, input=prompt)))
    report["wall_seconds"] = time.perf_counter() - start
    report.update(code_form=args.code_form, options=options, offset=args.offset, count=args.count,
                  suite=hashlib.sha256(json.dumps([cases, options], sort_keys=True).encode()).hexdigest())
    with args.report.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    return int(report["total"]["exact"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
