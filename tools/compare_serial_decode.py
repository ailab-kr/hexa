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


def report_key(report):
    # Adding client times to an old report does not constitute another run.
    rows = [{k: v for k, v in row.items() if k != "request_seconds"} for row in report["rows"]]
    return canonical(dict(report, rows=rows))


def validate(report, offset, count, code_only, *, control=False):
    cases = [c for c in fixtures(offset, count) if not code_only or c[1] == "code"]
    options = request_options("qwen4-code", "low", 1024, True)
    suite = hashlib.sha256(canonical([cases, options]).encode()).hexdigest()
    if control:
        # Controls may contain known misses. Recompute their grades from the
        # response strings, never from the supplied status or aggregate score.
        rows = report["rows"]
        if len(rows) != len(cases) or any(not isinstance(r["actual"], str) for r in rows):
            raise ValueError("missing control response")
        answers = iter(r["actual"] for r in rows)
    else:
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
    # Legacy reports only recorded the segment clock. New ones time every serial request.
    rows = expected["rows"]
    if any("request_seconds" in row for row in rows):
        for row in rows:
            seconds = row.get("request_seconds")
            if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
                    or row["predicted_ms"] > seconds * 1000 + 0.05):
                raise ValueError("invalid request timing")
        if math.fsum(r["request_seconds"] for r in rows) > wall + 1e-9:
            raise ValueError("serial requests exceed wall time")
    if canonical(expected) != canonical(report):
        raise ValueError(f"unexpected answers, settings or timings at offset {offset}")
    return clock["tokens"], clock["milliseconds"], wall


def compare_controls(runs, offset, *, require_same_lengths=False):
    """Check an independent translated suite in ABBA order without pooling its timings."""
    if type(offset) is not int or offset < max(start + count for start, count, _ in SEGMENTS):
        raise ValueError("control offset must follow the primary suite")
    a1, b1, b2, a2 = runs
    seen = set()
    responses = []
    for run in (a1, b1, b2, a2):
        rows = []
        for report, (start, count, code_only) in zip(run, SEGMENTS, strict=True):
            key = report_key(report)
            if key in seen:
                raise ValueError("duplicate control report")
            seen.add(key)
            validate(report, offset + start, count, code_only, control=True)
            rows.extend(report["rows"])
        responses.append(rows)
    exact = [sum(row["status"] == "exact" for row in rows) for rows in responses]
    unstable = regressions = fixes = lengths = 0
    for a, b, c, d in zip(*responses, strict=True):
        lengths += len({row["predicted_n"] for row in (a, b, c, d)}) > 1
        if a["actual"] != d["actual"] or b["actual"] != c["actual"]:
            unstable += 1
        elif a["actual"] != b["actual"]:
            if b["status"] == "exact":
                fixes += 1
            else:
                # Also reject a changed wrong answer. Equal totals can mask drift.
                regressions += 1
    passed = not (unstable or regressions or (require_same_lengths and lengths))
    return dict(offset=offset, exact=exact, unstable=unstable, regressions=regressions, fixes=fixes,
                length_mismatches=lengths, passed=passed)


def compare(runs, beat_tps=None, *, require_faster_wall=False, require_same_lengths=False):
    if beat_tps is not None and (type(beat_tps) not in (float, int) or not math.isfinite(beat_tps) or beat_tps <= 0):
        raise ValueError("expected a finite positive tokens/s target")
    first, second, third, last = runs
    seen = set()
    totals = []
    lengths = []
    for run in (first, second, third, last):
        parts = []
        counts = []
        durations = []
        for report, segment in zip(run, SEGMENTS, strict=True):
            key = report_key(report)
            if key in seen:
                raise ValueError("duplicate report")
            seen.add(key)
            parts.append(validate(report, *segment))
            counts.extend(row["predicted_n"] for row in report["rows"])
            durations.extend(row["request_seconds"] for row in report["rows"] if "request_seconds" in row)
        lengths.append(counts)
        tokens, ms, wall = map(sum, zip(*parts))
        totals.append(dict(tokens=tokens, milliseconds=ms, wall_seconds=wall, tokens_per_second=1000 * tokens / ms))
        if durations:
            if len(durations) != len(counts):
                raise ValueError("incomplete request timings")
            durations.sort()
            totals[-1].update(request_p95_ms=1000 * durations[math.ceil(0.95 * len(durations)) - 1],
                              request_max_ms=1000 * durations[-1])
    pairs = ((0, 1), (3, 2))
    gains = [totals[b]["tokens_per_second"] / totals[a]["tokens_per_second"] - 1 for a, b in pairs]
    result = dict(abba=totals, gain_percent=[100 * g for g in gains], passed=all(g >= 0.10 for g in gains))
    if beat_tps is not None:
        result.update(beat_tps=beat_tps, passed=all(g > 0 and totals[b]["tokens_per_second"] > beat_tps
                                                    for g, b in zip(gains, (1, 2), strict=True)))
    if require_faster_wall:
        # Check unrounded wall times in both orders. Faster generation can still cost more per request.
        wins = [totals[b]["wall_seconds"] < totals[a]["wall_seconds"] for a, b in pairs]
        result.update(faster_wall=wins, passed=result["passed"] and all(wins))
    # Visible answers can match even when hidden reasoning changes. Compare every fixture, including
    # the two restarts of each engine. Equal run totals can hide changes in opposite directions.
    result["length_mismatches"] = sum(len(set(values)) > 1 for values in zip(*lengths, strict=True))
    if require_same_lengths and result["length_mismatches"]:
        result["passed"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs=3, type=Path, required=True,
                        metavar=("CODE0", "CODE12", "MIXED52"), help="repeat in A B B A order")
    parser.add_argument("--beat-tps", type=float, help="require both candidates to beat this rate and their controls "
                        "instead of requiring 10 percent relative gain")
    parser.add_argument("--require-faster-wall", action="store_true",
                        help="also require lower total wall time for all 168 requests in both pairs")
    parser.add_argument("--require-same-lengths", action="store_true",
                        help="require the same generated token count per fixture across all four starts")
    parser.add_argument("--control-offset", type=int, help="first fixture index of a separate 168-case control suite")
    parser.add_argument("--control-run", action="append", nargs=3, type=Path, metavar=("CODE", "CODE_PLUS12", "MIXED_PLUS52"),
                        help="repeat four times in the same ABBA order with --control-offset")
    args = parser.parse_args()
    if (args.control_run is None) != (args.control_offset is None):
        parser.error("supply both --control-offset and four --control-run triples")
    try:
        result = compare([[json.loads(p.read_text(encoding="utf8")) for p in run] for run in args.run],
                         args.beat_tps, require_faster_wall=args.require_faster_wall,
                         require_same_lengths=args.require_same_lengths)
        if args.control_run:
            controls = [[json.loads(p.read_text(encoding="utf8")) for p in run] for run in args.control_run]
            result["control"] = compare_controls(controls, args.control_offset,
                                                 require_same_lengths=args.require_same_lengths)
            result["passed"] = result["passed"] and result["control"]["passed"]
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
