"""Check concurrent streaming retrieval on a loopback Hexa server."""
import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


def case(index, rows, explicit=False, example=False):
    position = (0, rows // 2, rows - 1)[index % 3]
    values = [hashlib.sha256(f"{index}/{i}".encode()).hexdigest()[:8] for i in range(rows)]
    if len(set(values)) != rows:
        raise ValueError("duplicate fixture value")
    records = "\n".join(f"R{i:04d}={v}" for i, v in enumerate(values))
    if example:
        return (f"Extract a field. Return only its value, exactly as written.\n"
                f"Example table:\nA=137fbac8\nB=6891adbc\nField: B\nValue: 6891adbc\n\n"
                f"Table:\n{records}\nField: R{position:04d}\nValue:"), values[position]
    if explicit:
        return (f"Look up R{position:04d} in this table.\n{records}\n"
                f"Return exactly the eight characters after '=' for R{position:04d}. "
                "Do not include the key, equals sign, quotes or explanation."), values[position]
    return f"{records}\nPrint only the value of R{position:04d}, with no formatting.", values[position]


class StreamError(ValueError):
    """A terminal response that cannot be counted as a successful answer."""


def read_stream(lines, start):
    parts = []
    first = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        kind = event["type"]
        if kind == "response.output_text.delta" and event["delta"]:
            if first is None:
                first = time.perf_counter() - start
            parts.append(event["delta"])
        elif kind in ("response.failed", "response.incomplete", "error"):
            raise StreamError(kind)
        elif kind == "response.completed":
            response = event["response"]
            if response["status"] == "incomplete":
                raise StreamError("response.incomplete")
            count = response["usage"]["input_tokens"]
            if response["status"] != "completed" or first is None or type(count) is not int or count < 1:
                raise StreamError("invalid completion")
            return "".join(parts).strip(), first, count
    raise StreamError("missing completion")


def run(args, i):
    long = i % 10 == 0
    prompt, expected = case(i, args.rows if long else 5, args.explicit, args.example)
    body = dict(model=args.model, input=prompt, temperature=0, seed=97, stream=True,
                max_output_tokens=32, reasoning={"effort": "none"}, script_filter="off")
    request = Request(f"http://127.0.0.1:{args.port}/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    result = dict(index=i, group="long" if long else "short", position=("first", "middle", "last")[i % 3])
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=180) as stream:
            actual, first, tokens = read_stream(stream, start)
        result.update(first_s=first, input_tokens=tokens, status="ok" if actual == expected else "wrong")
        if actual != expected:
            result.update(actual=actual, expected=expected, contains_expected=expected in actual)
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        result["status"] = str(exc) if isinstance(exc, StreamError) else type(exc).__name__
        if hasattr(exc, "close"):
            exc.close()
    result["elapsed_s"] = time.perf_counter() - start
    return result


def summarize(results):
    summary = {"total": len(results), "passed": sum(r["status"] == "ok" for r in results)}
    summary["status_counts"] = {status: sum(r["status"] == status for r in results)
                                for status in sorted({r["status"] for r in results})}
    summary["wrong_containing_value"] = sum(bool(r.get("contains_expected")) for r in results)
    for key in ("first_s", "elapsed_s", "input_tokens"):
        values = sorted(r[key] for r in results if key in r)
        if values:
            summary[key] = {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--offset", type=int, default=0, help="start at this fixture index")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--example", action="store_true", help="provide an unrelated worked example")
    prompts.add_argument("--explicit", action="store_true", help="use the more explicit extraction prompt")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.offset < 0 or min(args.requests, args.workers) < 1 or args.rows < 3 or not 1 <= args.port <= 65535:
        parser.error("use a nonnegative offset, positive counts, at least three rows and a valid port")
    if args.report.exists():
        parser.error("choose a new report file")
    start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda i: run(args, i), range(args.offset, args.offset + args.requests)))
    summary = {group: summarize([r for r in results if r["group"] == group]) for group in ("short", "long")}
    summary["wall_s"] = time.perf_counter() - start
    report = dict(summary=summary, explicit=args.explicit, example=args.example, offset=args.offset,
                  model=args.model, workers=args.workers, rows=args.rows, results=results)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary))
    return int(any(r["status"] != "ok" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
