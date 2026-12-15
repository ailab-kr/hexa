"""Reconcile a serial Qwen4 draft log with the matching Responses usage counters."""
import math
from collections import Counter


def _blocks(lines):
    block = None
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "R":
            if block is not None:
                yield block
            block = []
        elif block is None or kind not in ("W", "K", "C"):
            raise ValueError("unexpected draft log record")
        elif kind == "W":
            if len(parts) < 7:
                raise ValueError("truncated draft window")
            width, accepted, other = map(int, parts[1:4])
            times = list(map(float, parts[4:7]))
            if (not 0 <= accepted < width or other not in (0, 1)
                    or any(v < 0 or not math.isfinite(v) for v in times) or not math.isfinite(sum(times))):
                raise ValueError("invalid draft window")
            block.append((width, accepted, other, sum(times)))
    if block is not None:
        yield block


def _stats(counts):
    windows = counts["windows"]
    offered = counts["offered"]
    return dict(windows=windows, emitted=counts["emitted"], offered=offered, accepted=counts["accepted"],
                acceptance=counts["accepted"] / offered if offered else None,
                tokens_per_window=counts["emitted"] / windows if windows else None,
                mean_window_ms=counts["ms"] / windows if windows else None,
                lookup_or_grammar_windows=counts["other"])


def draft_phases(rows, lines):
    """One initial reasoning block and one answer, no tools, one engine pass per row.

    A window is indivisible. Isolate the end (which may include EOS) and any
    window spanning the reasoning boundary. Never estimate a split from time.
    """
    totals = {name: Counter() for name in ("reasoning", "answer", "boundary", "terminal", "all")}
    if not rows:
        raise ValueError("no requests")
    for row, block in zip(rows, _blocks(lines), strict=True):
        t = row.get("timings") or {}
        r = row.get("reasoning_tokens")
        n, offered, accepted = (t.get(k) for k in ("predicted_n", "draft_n", "draft_n_accepted"))
        if (not block or any(type(v) is not int or v < 0 for v in (r, n, offered, accepted))
                or r >= n or accepted > offered):
            raise ValueError("incomplete or invalid usage for draft log")
        if "decode_windows" in t and len(block) != t["decode_windows"]:
            raise ValueError("window count mismatch")
        pos = drafts = hits = 0
        for j, (width, a, other, ms) in enumerate(block):
            if j == 0:
                # All first-window rows except the last are forced prompt rows.
                if a != width - 1:
                    raise ValueError("unexpected prompt rows")
                width, a = 1, 0
            end = pos + a + 1
            if j + 1 == len(block):
                name = "terminal"
            elif end <= r:
                name = "reasoning"
            elif pos >= r:
                name = "answer"
            else:
                name = "boundary"
            for bucket in (totals[name], totals["all"]):
                bucket.update(windows=1, emitted=end - pos, offered=width - 1, accepted=a, ms=ms, other=other)
            pos = end
            drafts += width - 1
            hits += a
        if (pos, drafts, hits) != (n, offered, accepted):
            raise ValueError("draft log and usage differ, check for extra requests, passes or truncated windows")
    return {k: _stats(v) for k, v in totals.items()}
