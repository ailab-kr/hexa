"""Reconcile a serial Qwen4 draft log with the matching Responses usage counters."""
import math
from collections import Counter, defaultdict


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
            block.append((width, accepted, other, *times))
    if block is not None:
        yield block


def _width_stats(width, counts):
    windows = counts["windows"]
    offered = (width - 1) * windows
    accepted = counts["accepted"]
    return dict(width=width, windows=windows, offered=offered, accepted=accepted,
                acceptance=accepted / offered if offered else None,
                first_acceptance=counts["one"] / windows if offered else None,
                tokens_per_window=(windows + accepted) / windows,
                mean_verify_ms=counts["verify_ms"] / windows,
                mean_window_ms=counts["ms"] / windows)


def _stats(counts, widths):
    windows = counts["windows"]
    offered = counts["offered"]
    eligible = counts["eligible"]
    single = counts["no_offer"] + counts["rejected"]
    second_checked = counts["one"] - counts["second_skipped"]
    return dict(windows=windows, emitted=counts["emitted"], offered=offered, accepted=counts["accepted"],
                acceptance=counts["accepted"] / offered if offered else None,
                tokens_per_window=counts["emitted"] / windows if windows else None,
                mean_window_ms=counts["ms"] / windows if windows else None,
                mean_pre_verify_ms=counts["pre_ms"] / windows if windows else None,
                mean_verify_ms=counts["verify_ms"] / windows if windows else None,
                mean_post_verify_ms=counts["post_ms"] / windows if windows else None,
                verify_time_fraction=counts["verify_ms"] / counts["ms"] if counts["ms"] else None,
                lookup_or_grammar_windows=counts["other"],
                eligible_by_width=[_width_stats(w, widths[w]) for w in sorted(widths)],
                prefix=dict(eligible_windows=eligible, no_offer_windows=counts["no_offer"],
                            first_rejected_windows=counts["rejected"],
                            second_not_offered_after_first=counts["second_skipped"],
                            second_rejected_after_first=second_checked - counts["two"],
                            second_acceptance_when_checked=counts["two"] / second_checked if second_checked else None,
                            two_token_acceptance_fraction=counts["two"] / eligible if eligible else None,
                            accepted_one_or_more=counts["one"], accepted_two_or_more=counts["two"],
                            accepted_three_or_more=counts["three"],
                            single_token_fraction=single / eligible if eligible else None,
                            single_token_time_fraction=counts["single_ms"] / counts["eligible_ms"]
                            if counts["eligible_ms"] else None))


def draft_phases(rows, lines):
    """One initial reasoning block and one answer, no tools, one engine pass per row.

    A window is indivisible. Isolate the end (which may include EOS) and any
    window spanning the reasoning boundary. Never estimate a split from time.
    """
    totals = {name: Counter() for name in ("reasoning", "answer", "boundary", "terminal", "all")}
    widths = {name: defaultdict(Counter) for name in totals}
    if not rows:
        raise ValueError("no requests")
    for row, block in zip(rows, _blocks(lines), strict=True):
        t = row.get("timings") or {}
        r = row.get("reasoning_tokens")
        n, offered, accepted = (t.get(k) for k in ("predicted_n", "draft_n", "draft_n_accepted"))
        if (not block or any(type(v) is not int or v < 0 for v in (r, n, offered, accepted))
                or r >= n or accepted > offered):
            raise ValueError("incomplete or invalid usage for draft log")
        if "decode_windows" in t and (type(t["decode_windows"]) is not int or len(block) != t["decode_windows"]):
            raise ValueError("window count mismatch")
        if "decode_window_tokens" in t and (type(t["decode_window_tokens"]) is not int or t["decode_window_tokens"] != n):
            raise ValueError("decode window token count mismatch")
        pos = drafts = hits = 0
        for j, (width, a, other, pre, verify, post) in enumerate(block):
            ms = pre + verify + post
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
            for phase in (name, "all"):
                bucket = totals[phase]
                bucket.update(windows=1, emitted=end - pos, offered=width - 1, accepted=a, ms=ms, other=other,
                              pre_ms=pre, verify_ms=verify, post_ms=post)
                # Only compare ordinary decoding windows entirely inside one phase.
                if j and name in ("reasoning", "answer"):
                    widths[phase][width].update(windows=1, accepted=a, one=a >= 1, verify_ms=verify, ms=ms)
                    bucket.update(eligible=1, eligible_ms=ms, no_offer=width == 1,
                                  rejected=width > 1 and a == 0, one=a >= 1, two=a >= 2,
                                  second_skipped=width == 2 and a == 1,
                                  three=a >= 3, single_ms=ms if a == 0 else 0)
            pos = end
            drafts += width - 1
            hits += a
        if (pos, drafts, hits) != (n, offered, accepted):
            raise ValueError("draft log and usage differ, check for extra requests, passes or truncated windows")
    return {k: _stats(v, widths[k]) for k, v in totals.items()}
