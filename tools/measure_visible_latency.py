"""Time the first visible answer and completion of serial Qwen4 Responses streams."""
import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import Request, urlopen

from tools.draft_phases import decode_split, draft_phases
from tools.evaluate_exact import fixtures, request_options


def read_stream(lines, start, phases=None, tokenizer=None):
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
            done_ms = (perf_counter() - start) * 1000
            raw = "".join(text)
            answer = unicodedata.normalize("NFC", raw.strip())
            if phases is not None:
                timings = event["response"].get("timings") or {}
                keys = ("prompt_ms", "predicted_ms", "cache_n", "prompt_n", "predicted_n",
                        "decode_windows", "decode_window_tokens", "decode_pass_tokens", "draft_n", "draft_n_accepted")
                phases["timings"] = {k: timings[k] for k in keys if k in timings}
                usage = event["response"].get("usage") or {}
                details = usage.get("output_tokens_details") or {}
                if "reasoning_tokens" in details:
                    phases["reasoning_tokens"] = details["reasoning_tokens"]
                if tokenizer is not None:
                    # Count the actual answer once, before grading strips whitespace or normalizes Unicode.
                    phases["visible_tokens"] = len(tokenizer.encode(raw, add_special_tokens=False).ids)
            return answer, first * 1000, done_ms
        elif kind in ("error", "response.failed", "response.incomplete"):
            raise ValueError(kind)
    raise ValueError("missing response.completed")


def serial_metrics(rows):
    """Use totals over the same serial requests. Omit a metric if any required counter is absent."""
    if not rows:
        return {}
    result = {}
    timings = [row.get("timings", {}) for row in rows]

    def counts(values, key, minimum=0):
        return all(type(v.get(key)) is int and v[key] >= minimum for v in values)

    def times(values, key):
        return all(type(v.get(key)) in (float, int) and 0 < v[key] < math.inf for v in values)

    if counts(rows, "visible_tokens", 1) and times(rows, "done_ms"):
        result["visible_tps"] = 1000 * sum(r["visible_tokens"] for r in rows) / sum(r["done_ms"] for r in rows)
    if counts(timings, "predicted_n", 1):
        generated = sum(t["predicted_n"] for t in timings)
        if counts(timings, "decode_windows", 1) and counts(timings, "decode_window_tokens", 1):
            try:
                gaps = [decode_split(t, r.get("reasoning_tokens"))[1] for t, r in zip(timings, rows)]
            except ValueError:
                pass  # Invalid split metadata. Strict draft-log reconciliation reports the reason.
            else:
                if all(t["decode_windows"] <= t["decode_window_tokens"] == t["predicted_n"] - gap
                       for t, gap in zip(timings, gaps)):
                    decoded = generated - sum(gaps)
                    result["tokens_per_window"] = decoded / sum(t["decode_windows"] for t in timings)
                    if any(gaps) and times(timings, "predicted_ms"):
                        result["decoded_tps"] = 1000 * decoded / sum(t["predicted_ms"] for t in timings)
        if times(timings, "predicted_ms"):
            result["generated_tps"] = 1000 * generated / sum(t["predicted_ms"] for t in timings)
        if counts(rows, "reasoning_tokens") and all(
                r["reasoning_tokens"] <= t["predicted_n"] for r, t in zip(rows, timings)):
            result["reasoning_fraction"] = sum(r["reasoning_tokens"] for r in rows) / generated
    if counts(timings, "draft_n") and counts(timings, "draft_n_accepted"):
        proposed = sum(t["draft_n"] for t in timings)
        if proposed and all(t["draft_n_accepted"] <= t["draft_n"] for t in timings):
            result["draft_acceptance"] = sum(t["draft_n_accepted"] for t in timings) / proposed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--count", type=int, default=4, help="fixture indices starting at 3200 (12 requests each)")
    parser.add_argument("--phases", action="store_true",
                        help="record first nonempty reasoning or answer delta and available server timings per row")
    parser.add_argument("--model", default="qwen4-code", help="served model alias")
    parser.add_argument("--tokenizer", type=Path, help="matching tokenizer.json for answer throughput, implies --phases")
    parser.add_argument("--draft-log", type=Path, help="local, serial Qwen4 server's --draft-log file, implies --phases")
    args = parser.parse_args()
    if args.draft_log:
        if (args.draft_log.resolve() == args.report.resolve()
                or args.draft_log.exists() and args.report.exists() and args.draft_log.samefile(args.report)):
            parser.error("draft log and report must be different paths")
        offset = args.draft_log.stat().st_size if args.draft_log.exists() else 0
        args.phases = True
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        data = args.tokenizer.read_bytes()
        tokenizer = Tokenizer.from_buffer(data)
        args.phases = True
    if args.count < 1:
        parser.error("--count must be positive")
    options = request_options(args.model, "low", 1024, True)
    rows = []
    for index, family, language, prompt, expected in fixtures(3200, args.count):
        phases = {}
        body = dict(options, input=prompt, stream=True)
        req = Request(f"http://127.0.0.1:{args.port}/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        start = perf_counter()
        with urlopen(req, timeout=60) as response:
            actual, first, done = read_stream(response, start, phases if args.phases else None, tokenizer)
        rows.append(dict(index=index, family=family, language=language, expected=expected, actual=actual,
                         first_ms=first, done_ms=done, **phases))
    result = {"exact": sum(row["actual"] == row["expected"] for row in rows), "count": len(rows)}
    for key in ("first_ms", "done_ms"):
        times = sorted(row[key] for row in rows)
        result[key] = {"median": median(times), "p95": times[math.ceil(len(times) * 0.95) - 1]}
    if args.phases:
        result["serial"] = serial_metrics(rows)
    if args.draft_log:
        # The native server flushes the window log before sending DONE. Ignore prior requests.
        try:
            with args.draft_log.open("rb") as stream:
                stream.seek(offset)
                result["draft_phases"] = draft_phases(rows, (line.decode("ascii") for line in stream))
        except (OSError, ValueError) as exc:
            parser.error(f"cannot reconcile --draft-log with this run: {exc}")
    if tokenizer is not None:
        result["tokenizer_sha256"] = hashlib.sha256(data).hexdigest()
    args.report.write_text(json.dumps(dict(result, rows=rows, options=options), indent=2), encoding="utf8")
    print(json.dumps(result))
    return int(result["exact"] != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
