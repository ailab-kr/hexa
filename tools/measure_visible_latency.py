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


def read_stream(lines, start):
    first = None
    text = []
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[5:])
        kind = event["type"]
        if kind == "response.output_text.delta":
            delta = event["delta"]
            if first is None and delta.strip():
                first = perf_counter() - start
            text.append(delta)
        elif kind == "response.completed":
            if first is None or event["response"]["status"] != "completed":
                raise ValueError("no visible answer")
            return unicodedata.normalize("NFC", "".join(text).strip()), first * 1000, (perf_counter() - start) * 1000
        elif kind in ("error", "response.failed", "response.incomplete"):
            raise ValueError(kind)
    raise ValueError("missing response.completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    options = request_options("qwen4-code", "low", 1024, True)
    rows = []
    for index, family, language, prompt, expected in fixtures(3200, 4):
        body = dict(options, input=prompt, stream=True)
        req = Request(f"http://127.0.0.1:{args.port}/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = perf_counter()
        with urlopen(req, timeout=60) as response:
            actual, first, done = read_stream(response, start)
        rows.append(dict(index=index, family=family, language=language, expected=expected, actual=actual,
                         first_ms=first, done_ms=done))
    result = {"exact": sum(row["actual"] == row["expected"] for row in rows), "count": len(rows)}
    for key in ("first_ms", "done_ms"):
        times = sorted(row[key] for row in rows)
        result[key] = {"median": median(times), "p95": times[math.ceil(len(times) * 0.95) - 1]}
    args.report.write_text(json.dumps(dict(result, rows=rows, options=options), indent=2), encoding="utf8")
    print(json.dumps(result))
    return int(result["exact"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
