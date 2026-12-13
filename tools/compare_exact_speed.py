"""Check repeated Qwen4 code runs against both low-effort accuracy and no-reasoning latency."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.evaluate_exact import evaluate, fixtures, request_options


def validate(report, effort):
    options = request_options("qwen4-code", effort, 1024, True)
    cases = [c for c in fixtures(0, 12) if c[1] == "code"]
    digest = hashlib.sha256(json.dumps([cases, options], sort_keys=True).encode()).hexdigest()
    seconds = report["wall_seconds"]
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid wall time")
    rows = report["rows"]
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError("expected 48 code responses")
    answers = [row["actual"] for row in rows]
    if not all(isinstance(a, str) and a.strip() for a in answers):
        raise ValueError("missing answer")
    stream = iter(answers)
    expected = evaluate(cases, lambda _: (next(stream), None))
    expected.update(code_form="slice", options=options, offset=0, count=12, suite=digest, wall_seconds=seconds)
    if json.dumps(expected, sort_keys=True) != json.dumps(report, sort_keys=True):
        raise ValueError("report differs from the strict suite or recomputed scores")
    return seconds, expected["total"]["exact"]


def compare(rounds):
    if len(rounds) < 2:
        raise ValueError("run at least two rounds in opposite order")
    seen = set()
    results = []
    for old, reference, fast in rounds:
        for report in (old, reference, fast):
            key = json.dumps(report, sort_keys=True)
            if key in seen:
                raise ValueError("reused report")
            seen.add(key)
        baseline, before = validate(old, "low")
        target, control = validate(reference, "none")
        candidate, after = validate(fast, "low")
        results.append(dict(low_exact=before, none_exact=control, fast_exact=after,
                            low_seconds=baseline, none_seconds=target, fast_seconds=candidate,
                            passed=before == after == 48 and candidate < baseline and candidate <= target * 1.10))
    return dict(rounds=results, passed=all(r["passed"] for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", action="append", nargs=3, type=Path, required=True,
                        metavar=("LOW", "NONE", "FAST"))
    args = parser.parse_args()
    try:
        result = compare([[json.loads(p.read_text(encoding="utf8")) for p in group] for group in args.round])
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
