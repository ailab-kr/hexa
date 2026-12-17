"""Reconcile a serial Qwen4 draft log with the matching Responses usage counters."""
import math
from collections import Counter, defaultdict


def _blocks(lines):
    block = probe = None
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        if probe is not None and kind != "W":
            raise ValueError("first-candidate record must precede one window")
        if kind == "R":
            if block is not None:
                yield block
            block = []
        elif block is None or kind not in ("W", "K", "C", "F"):
            raise ValueError("unexpected draft log record")
        elif kind == "F":
            if len(parts) != 4 or parts[1] != "1" or parts[2] not in ("0", "1"):
                raise ValueError("invalid first-candidate record")
            confidence = float(parts[3])
            if not 0 <= confidence <= 1:
                raise ValueError("invalid first-candidate confidence")
            probe = int(parts[2]), confidence
        elif kind == "W":
            if len(parts) < 7:
                raise ValueError("truncated draft window")
            width, accepted, other = map(int, parts[1:4])
            times = list(map(float, parts[4:7]))
            if (not 0 <= accepted < width or other not in (0, 1)
                    or any(v < 0 or not math.isfinite(v) for v in times) or not math.isfinite(sum(times))):
                raise ValueError("invalid draft window")
            if probe is not None and (width != 1 or other):
                raise ValueError("first-candidate record requires a no-offer window")
            block.append((width, accepted, other, *times, probe))
            probe = None
    if probe is not None:
        raise ValueError("missing first-candidate window")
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


def _unoffered(counts):
    observed = counts["observed"]
    matched = counts["matched"]
    return dict(observed=observed, matched=matched,
                coverage=observed / counts["no_offer"] if counts["no_offer"] else None,
                match_rate=matched / observed if observed else None,
                by_confidence=[dict(decile=i, observed=counts["obs", i], matched=counts["hit", i])
                               for i in range(10) if counts["obs", i]])


def _neural_prefix(counts):
    """Pool eligible windows, including time spent on skips and first-token misses."""
    ms = counts["neural_ms"]
    windows = counts["neural_windows"]
    pairs = counts["neural_two"]
    checked = counts["neural_second_checked"]
    accepted = counts["neural_prefix_tokens"]
    return dict(windows=windows, window_ms=ms, accepted=accepted,
                accepted_one_or_more=counts["neural_one"], accepted_two_or_more=pairs,
                second_checked=checked,
                second_not_offered_after_first=counts["neural_one"] - checked,
                second_rejected_after_first=checked - pairs,
                second_acceptance_when_checked=pairs / checked if checked else None,
                two_token_fraction=pairs / windows if windows else None,
                two_token_windows_per_second=1000 * pairs / ms if ms else None,
                accepted_tokens_per_second=1000 * accepted / ms if ms else None)


def _neural_cost(width, counts):
    """Cost per emitted token includes the mandatory token even on a miss."""
    stats = _width_stats(width, counts)
    emitted = counts["windows"] + counts["accepted"]
    stats.update(emitted=emitted, verify_ms_per_emitted_token=counts["verify_ms"] / emitted,
                 window_ms_per_emitted_token=counts["ms"] / emitted)
    return stats


def _stats(counts, widths, neural_widths):
    windows = counts["windows"]
    offered = counts["offered"]
    neural = offered - counts["other_offered"]
    hits = counts["accepted"] - counts["other_accepted"]
    eligible = counts["eligible"]
    single = counts["no_offer"] + counts["rejected"]
    second_checked = counts["one"] - counts["second_skipped"]
    return dict(windows=windows, emitted=counts["emitted"], offered=offered, accepted=counts["accepted"],
                acceptance=counts["accepted"] / offered if offered else None,
                tokens_per_window=counts["emitted"] / windows if windows else None,
                mean_window_ms=counts["ms"] / windows if windows else None,
                mean_pre_verify_ms=counts["pre_ms"] / windows if windows else None,
                mean_verify_ms=counts["verify_ms"] / windows if windows else None,
                verify_ms_per_emitted_token=counts["verify_ms"] / counts["emitted"] if counts["emitted"] else None,
                mean_post_verify_ms=counts["post_ms"] / windows if windows else None,
                verify_time_fraction=counts["verify_ms"] / counts["ms"] if counts["ms"] else None,
                lookup_or_grammar_windows=counts["other"],
                neural_offered=neural, neural_accepted=hits,
                neural_acceptance=hits / neural if neural else None,
                neural_prefix=_neural_prefix(counts),
                neural_by_width=[_neural_cost(w, neural_widths[w]) for w in sorted(neural_widths)],
                unoffered_first=_unoffered(counts),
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


def decode_split(t, reasoning):
    """Return first-pass length and server-inserted token count for a serial reasoning/answer pair."""
    if "decode_pass_tokens" not in t:
        return None, 0
    passes = t["decode_pass_tokens"]
    if (not isinstance(passes, list) or len(passes) != 2
            or any(type(v) is not int or v <= 0 for v in passes)
            or any(type(t.get(k)) is not int for k in ("predicted_n", "decode_window_tokens", "decode_windows"))
            or t["decode_window_tokens"] != sum(passes) or not 2 <= t["decode_windows"] <= sum(passes)
            or type(reasoning) is not int or not 0 <= reasoning < t["predicted_n"]):
        raise ValueError("invalid decode pass counts")
    # Only subtract an inserted close if the gap ends exactly at the reasoning boundary.
    inserted = t["predicted_n"] - sum(passes)
    if inserted < 0 or (inserted and reasoning != passes[0] + inserted):
        raise ValueError("unexpected tokens between passes")
    return passes[0], inserted


def draft_phases(rows, lines):
    """One initial reasoning block and one answer, no tools, one pass or an explicit two-pass split.

    A window is indivisible. Isolate the end (which may include EOS) and any
    window spanning the reasoning boundary. Never estimate a split from time.
    """
    totals = {name: Counter() for name in ("reasoning", "answer", "boundary", "terminal", "all")}
    widths = {name: defaultdict(Counter) for name in totals}
    neural_widths = {name: defaultdict(Counter) for name in totals}
    if not rows:
        raise ValueError("no requests")
    blocks = iter(_blocks(lines))
    for row in rows:
        block = next(blocks, None)
        t = row.get("timings") or {}
        r = row.get("reasoning_tokens")
        n, offered, accepted = (t.get(k) for k in ("predicted_n", "draft_n", "draft_n_accepted"))
        if (not block or any(type(v) is not int or v < 0 for v in (r, n, offered, accepted))
                or r >= n or accepted > offered):
            raise ValueError("incomplete or invalid usage for draft log")
        first_tokens, inserted = decode_split(t, r)
        n -= inserted
        r -= inserted
        restart = None
        if first_tokens is not None:
            second = next(blocks, None)
            if not second:
                raise ValueError("missing second decode pass")
            restart = len(block)
            block.extend(second)
        if "decode_windows" in t and (type(t["decode_windows"]) is not int or len(block) != t["decode_windows"]):
            raise ValueError("window count mismatch")
        if "decode_window_tokens" in t and (type(t["decode_window_tokens"]) is not int or t["decode_window_tokens"] != n):
            raise ValueError("decode window token count mismatch")
        pos = drafts = hits = 0
        for j, (width, a, other, pre, verify, post, probe) in enumerate(block):
            ms = pre + verify + post
            if j == restart and pos != first_tokens:
                raise ValueError("first decode pass length mismatch")
            if j == 0 or j == restart:
                # All first-window rows except the last are forced prompt rows.
                if a != width - 1:
                    raise ValueError("unexpected prompt rows")
                width, a = 1, 0
            end = pos + a + 1
            if j + 1 in (restart, len(block)):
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
                              other_offered=other * (width - 1), other_accepted=other * a,
                              pre_ms=pre, verify_ms=verify, post_ms=post)
                # Only compare ordinary decoding windows entirely inside one phase.
                if j and j != restart and name in ("reasoning", "answer"):
                    if probe is not None:
                        match, confidence = probe
                        decile = min(int(confidence * 10), 9)
                        bucket.update(observed=1, matched=match)
                        bucket["obs", decile] += 1
                        bucket["hit", decile] += match
                    if not other:
                        neural_widths[phase][width].update(windows=1, accepted=a, one=a >= 1,
                                                           verify_ms=verify, ms=ms)
                        bucket.update(neural_windows=1, neural_ms=ms, neural_prefix_tokens=a,
                                      neural_one=a >= 1, neural_two=a >= 2,
                                      neural_second_checked=a >= 1 and width >= 3)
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
    if next(blocks, None) is not None:
        raise ValueError("extra decode pass")
    return {k: _stats(v, widths[k], neural_widths[k]) for k, v in totals.items()}
