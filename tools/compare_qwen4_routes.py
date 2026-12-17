"""Compare two Hexa runs of the public MAGMA Qwen4-35B-A3B transfer probe.

Pass two stems. Each names a CLI .log and a --dump-routing .routes file.
This deliberately rejects other prompts, window schedules and accepted drafts.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct


RECORD = struct.Struct("<10i8f")
WIDTHS = (1,) + (8,) * 7
LAYERS = 40
SIZE = RECORD.size * sum(WIDTHS) * LAYERS


def field(log, name):
    values = re.findall(rf"^{name}[ \t]+(.+)$", log, re.M)
    if len(values) != 1:
        raise ValueError(f"expected one {name} line")
    return values[0].strip()


def parse(log, raw):
    if field(log, "prompt").split() != [":", "1", "2", "3", "4"]:
        raise ValueError("expected the public four-token prompt")
    parts = field(log, "output").split()
    if len(parts) != 9 or parts[0] != ":" or not all(re.fullmatch("[0-9]+", x) for x in parts[1:]):
        raise ValueError("expected eight output token IDs")
    tokens = list(map(int, parts[1:]))
    if max(tokens) >= 248320:
        raise ValueError("invalid output token ID")
    if not re.match(r"8 rounds of 8, drafts accepted 0 of 49\b", field(log, "speculation")):
        raise ValueError("cannot label committed rows for this acceptance history")
    histogram = field(log, "window sizes").split("(")[0].split()
    if histogram != [f"T{i}:{WIDTHS.count(i)}" for i in range(1, 9)]:
        raise ValueError("unexpected window histogram")
    if len(raw) != SIZE:
        raise ValueError(f"expected {SIZE} trace bytes")
    records = RECORD.iter_unpack(raw)
    rows = {}
    for step, width in enumerate(WIDTHS):
        for layer in range(LAYERS):
            for offset in range(width):
                row = next(records)
                ids = row[2:10]
                if row[:2] != (layer, 8):
                    raise ValueError("unexpected layer order or K")
                if len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= 256:
                    raise ValueError("invalid expert selection")
                if not all(math.isfinite(x) for x in row[10:]):
                    raise ValueError("non-finite routing weight")
                rows[step, layer, offset] = ids
    return tokens, rows, hashlib.sha256(raw).hexdigest()


def load(stem):
    log = Path(str(stem) + ".log").read_text(encoding="utf-8")
    with Path(str(stem) + ".routes").open("rb") as f:
        return parse(log, f.read(SIZE + 1))


def compare(left, right):
    ta, a, ha = left
    tb, b, hb = right
    # A changed output becomes an input on the following step.
    diff = next((i for i in range(len(ta)) if ta[i] != tb[i]), None)
    limit = len(ta) if diff is None else diff + 1

    def summarize(keys):
        counts = Counter(rows=0, ordered_changed=0, set_changed=0, replacements=0)
        for key in keys:
            lost = len(set(a[key]).difference(b[key]))
            counts.update(rows=1, ordered_changed=int(a[key] != b[key]),
                          set_changed=int(lost > 0), replacements=lost)
        return dict(counts)

    anchors = [(s, layer, 0) for s in range(limit) for layer in range(LAYERS)]
    layers = []
    for layer in range(LAYERS):
        keys = [(s, layer, 0) for s in range(limit)]
        frequencies = [dict(sorted(Counter(i for k in keys for i in routes[k]).items()))
                       for routes in (a, b)]
        layers.append(dict(layer=layer, **summarize(keys), top8_counts=frequencies))
    return dict(schema="hexa.qwen4.routes.v1", trace_sha256=[ha, hb], output_ids=[ta, tb],
                first_output_difference=diff, aligned_steps=limit, excluded_steps=len(ta) - limit,
                anchors=summarize(anchors), layers=layers, margin_8_9=None,
                # Proposed token IDs are unavailable. These counts describe executed work only.
                speculative_by_position=summarize(k for k in a if k[2] and k[0] < limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        report = compare(load(args.reference), load(args.candidate))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
