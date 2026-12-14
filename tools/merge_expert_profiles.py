"""Combine full v1 expert rankings from the same model without changing the input profiles."""
from __future__ import annotations

import argparse
import struct
from fractions import Fraction
from pathlib import Path

HEADER = struct.Struct("<5I")
PAIR = struct.Struct("<HH")


def read_profile(data: bytes):
    if len(data) < HEADER.size:
        raise ValueError("truncated profile header")
    version, layers, experts, slots, count = HEADER.unpack_from(data)
    if version != 1 or not (0 < layers <= 65536 and 0 < experts <= 65536):
        raise ValueError("expected a v1 profile with nonempty layers and experts")
    if count != layers * experts or slots != count or len(data) != HEADER.size + 8 * count:
        raise ValueError("expected one ranked pair and one inverse rank per expert")
    end = HEADER.size + PAIR.size * count
    ranks = struct.unpack_from(f"<{count}i", data, end)
    for rank, (layer, expert) in enumerate(PAIR.iter_unpack(memoryview(data)[HEADER.size:end])):
        if layer >= layers or expert >= experts or ranks[layer * experts + expert] != rank:
            raise ValueError("inconsistent expert coordinates or inverse ranks")
    return (layers, experts), ranks


def merge(profiles: list[bytes], *, rrf_k: int | None = None) -> bytes:
    if len(profiles) < 2:
        raise ValueError("provide at least two profiles")
    if rrf_k is not None and (type(rrf_k) is not int or rrf_k < 0):
        raise ValueError("rrf_k must be a nonnegative integer")

    def cost(rank):
        # One-based ranks for reciprocal rank fusion. Exact sums keep ties independent of input order.
        return rank if rrf_k is None else -Fraction(1, rrf_k + rank + 1)

    shape, first = read_profile(profiles[0])
    sums = [cost(rank) for rank in first]
    for data in profiles[1:]:
        other, ranks = read_profile(data)
        if shape != other:
            raise ValueError("profiles have different model dimensions")
        for i, rank in enumerate(ranks):
            sums[i] += cost(rank)

    # Break ties by layer and then expert.
    count = len(sums)
    order = sorted(range(count), key=sums.__getitem__)
    result = bytearray(HEADER.pack(1, *shape, count, count))
    inverse = [0] * count
    for rank, index in enumerate(order):
        result.extend(PAIR.pack(*divmod(index, shape[1])))
        inverse[index] = rank
    result.extend(struct.pack(f"<{count}i", *inverse))
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--rrf-k", type=int, metavar="K",
                        help="combine by reciprocal rank 1/(K + rank), starting at rank 1 (default: mean rank)")
    args = parser.parse_args()
    try:
        combined = merge([path.read_bytes() for path in args.inputs], rrf_k=args.rrf_k)
        with args.output.open("xb") as out:
            out.write(combined)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
