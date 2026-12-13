"""Validate a Qwen4 single-client ABBA experiment on the 168-question 5070 Ti suite."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from tools.evaluate_exact import add_decode_times, evaluate, fixtures, request_options


SEGMENTS = ((0, 12, True), (12, 12, True), (52, 6, False))


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def validate(report, offset, count, code_only):
    cases = [c for c in fixtures(offset, count) if not code_only or c[1] == "code"]
    options = request_options("qwen4-code", "low", 1024, True)
    suite = hashlib.sha256(canonical([cases, options]).encode()).hexdigest()
    answers = iter(c[4] for c in cases)
    expected = evaluate(cases, lambda _: (next(answers), None))
    wall = report["wall_seconds"]
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("invalid wall time")
    expected.update(code_form="slice", options=options, offset=offset, count=count, suite=suite, wall_seconds=wall)
    add_decode_times(expected, report["rows"])
    clock = expected["decode"]
    if clock["missing"] or clock["milliseconds"] > wall * 1000 + len(cases) * 0.05:
        raise ValueError("invalid serial timing")
    if canonical(expected) != canonical(report):
        raise ValueError("expected exact answers, matching settings and recomputed timings")
    return clock["tokens"], clock["milliseconds"], wall


def compare(runs):
    first, second, third, last = runs
    seen = set()
    totals = []
    for run in (first, second, third, last):
        parts = []
        for report, segment in zip(run, SEGMENTS, strict=True):
            key = canonical(report)
            if key in seen:
                raise ValueError("duplicate report")
            seen.add(key)
            parts.append(validate(report, *segment))
        tokens, ms, wall = map(sum, zip(*parts))
        totals.append(dict(tokens=tokens, milliseconds=ms, wall_seconds=wall, tokens_per_second=1000 * tokens / ms))
    gains = [totals[b]["tokens_per_second"] / totals[a]["tokens_per_second"] - 1 for a, b in ((0, 1), (3, 2))]
    return dict(abba=totals, gain_percent=[100 * g for g in gains], passed=all(g >= 0.10 for g in gains))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=3, type=Path, required=True,
                        metavar=("CODE0", "CODE12", "MIXED52"), help="repeat in A B B A order")
    args = parser.parse_args()
    try:
        result = compare([[json.loads(p.read_text(encoding="utf8")) for p in run] for run in args.run])
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
