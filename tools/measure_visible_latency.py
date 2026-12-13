"""Time the first visible answer and completion of serial Qwen4 Responses streams."""
import argparse
import json
import math
import unicodedata
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

from tools.evaluate_exact import fixtures, request_options


def read_stream(lines, start, phases=None):
    """Optionally record stream event times without retaining reasoning text. A delta can contain many tokens."""
    first = None
    text = []
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        kind = event["type"]
        delta_time = None
        if (phases is not None and "delta_ms" not in phases
                and kind in ("response.reasoning_text.delta", "response.output_text.delta") and event.get("delta")):
            delta_time = perf_counter() - start
            phases.update(delta_ms=delta_time * 1000, kind=kind)
        if kind == "response.output_text.delta":
            delta = event["delta"]
            if first is None and delta.strip():
                first = delta_time if delta_time is not None else perf_counter() - start
            text.append(delta)
        elif kind == "response.completed":
            if first is None or event["response"]["status"] != "completed":
                raise ValueError("no visible answer")
            answer = unicodedata.normalize("NFC", "".join(text).strip())
            done_ms = (perf_counter() - start) * 1000
            if phases is not None:
                timings = event["response"].get("timings") or {}
                keys = ("prompt_ms", "predicted_ms", "cache_n", "prompt_n", "predicted_n",
                        "decode_windows", "draft_n", "draft_n_accepted")
                phases["timings"] = {k: timings[k] for k in keys if k in timings}
            return answer, first * 1000, done_ms
        elif kind in ("error", "response.failed", "response.incomplete"):
            raise ValueError(kind)
    raise ValueError("missing response.completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--count", type=int, default=4, help="fixture indices starting at 3200 (12 requests each)")
    parser.add_argument("--phases", action="store_true",
                        help="record first nonempty reasoning or answer delta and available server timings per row")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    options = request_options("qwen4-code", "low", 1024, True)
    rows = []
    for index, family, language, prompt, expected in fixtures(3200, args.count):
        phases = {}
        body = dict(options, input=prompt, stream=True)
        req = Request(f"http://127.0.0.1:{args.port}/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = perf_counter()
        with urlopen(req, timeout=60) as response:
            actual, first, done = read_stream(response, start, phases if args.phases else None)
        rows.append(dict(index=index, family=family, language=language, expected=expected, actual=actual,
                         first_ms=first, done_ms=done, **phases))
    result = {"exact": sum(row["actual"] == row["expected"] for row in rows), "count": len(rows)}
    for key in ("first_ms", "done_ms"):
        times = sorted(row[key] for row in rows)
        result[key] = {"median": median(times), "p95": times[math.ceil(len(times) * 0.95) - 1]}
    args.report.write_text(json.dumps(dict(result, rows=rows, options=options), indent=2), encoding="utf8")
    print(json.dumps(result))
    return int(result["exact"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
