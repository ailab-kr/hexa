"""Compare ordered decode IDs from seeded basalt-bench --token-ids -o json runs.

Use identical fixtures, tokenizer, settings and expert placement. The reports identify
tests by name and repetition, not by prompt contents or where each expert ran.
Use --check-work for kernel A/B runs with full draft diagnostics. It also checks
aggregate draft and cache counts. Use --check-cpu for runs with CPU expert
work and --decode-timing. Equal totals cannot prove identical execution order.
Optionally validate the Qwen structured JSON fixture against its answer key.
Token equality alone cannot certify answer quality or speed.
"""
import argparse
import json
import re
import sys
from pathlib import Path


def decode_rows(report):
    seed = report.get("seed")
    if not isinstance(seed, str) or not re.fullmatch(r"[1-9][0-9]{0,19}", seed) or int(seed) >= 2**64:
        raise ValueError("expected an explicit --seed in the token report")
    reps = report["repetitions"]
    if type(reps) is not int or reps < 1:
        raise ValueError("invalid repetition count")
    rows = {}
    for row in report["results"]:
        name, rep = row["test"], row["repetition"]
        if not isinstance(name, str) or not name.startswith("tg ") or not name[3:].strip():
            raise ValueError("expected decode-only reports (use -t without -p)")
        if type(rep) is not int or not 1 <= rep <= reps or (name, rep) in rows:
            raise ValueError("duplicate or invalid repetition")
        ids = row["token_ids"]
        if (not isinstance(ids, list) or not ids or type(row["tokens"]) is not int or len(ids) != row["tokens"]
                or any(type(x) is not int or not 0 <= x < 2**31 for x in ids)):
            raise ValueError("invalid token IDs or count")
        if not isinstance(row["finish"], str) or not row["finish"]:
            raise ValueError("missing finish reason")
        rows[name, rep] = row
    if not rows or len(rows) != reps * len({name for name, _ in rows}):
        raise ValueError("missing decode test or repetition")
    return rows


def work_counts(row, check_cpu):
    """Require a complete breakdown so two missing traces cannot pass."""
    def count(obj, key):
        value = obj.get(key) if isinstance(obj, dict) else None
        if type(value) is not int or value < 0:
            raise ValueError(f"missing or invalid {key} counter")
        return value

    fields = ("windows", "drafted", "accepted")
    counts = {key: count(row, key) for key in (*fields, "hits", "lookups")}
    if not counts["windows"] or counts["hits"] > counts["lookups"]:
        raise ValueError("invalid window or cache totals")
    split = row.get("draft_windows")
    empty = count(split, "windows_without_drafts")
    counts["windows_without_drafts"] = empty
    sources = ("suffix", "non_suffix")
    for source in sources:
        part = split.get(source)
        windows, drafted, accepted = (count(part, key) for key in fields)
        if accepted > drafted or windows > drafted or (drafted and not windows):
            raise ValueError(f"inconsistent {source} counts")
        for key in fields:
            counts[f"{source}.{key}"] = part[key]
    for key in fields:
        total = sum(counts[f"{source}.{key}"] for source in sources)
        if total + (empty if key == "windows" else 0) != counts[key]:
            raise ValueError(f"inconsistent {key} total")
    if check_cpu:
        cpu = row.get("cpu_experts")
        for key in ("jobs", "routed_entries", "logical_blob_bytes"):
            counts[f"cpu_experts.{key}"] = count(cpu, key)
        if not 0 < cpu["jobs"] <= cpu["routed_entries"] or not cpu["logical_blob_bytes"]:
            raise ValueError("inconsistent CPU expert counts")
    return counts


def compare(reference, candidate, *, check_work=False, check_cpu=False):
    a, b = decode_rows(reference), decode_rows(candidate)
    if reference["seed"] != candidate["seed"] or list(a) != list(b):
        raise ValueError("different seed, tests, repetitions or run order")
    differences = []
    for (name, rep), row in a.items():
        other = b[name, rep]
        x, y = row["token_ids"], other["token_ids"]
        changed = {}
        if check_work or check_cpu:
            left, right = work_counts(row, check_cpu), work_counts(other, check_cpu)
            changed = {k: [v, right[k]] for k, v in left.items() if v != right[k]}
        if not changed and x == y and row["finish"] == other["finish"]:
            continue
        first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        differences.append(dict(test=name, repetition=rep, first_token_index=first if x != y else None,
                                lengths=[len(x), len(y)], finish_changed=row["finish"] != other["finish"]))
        if changed:
            differences[-1]["work_changes"] = changed
    return dict(passed=not differences, rows=len(a), reference_tokens=sum(r["tokens"] for r in a.values()),
                differences=differences)


def grade_struct(text):
    """Check the ordered objects requested by data/bench/struct.ids."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        items = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return dict(passed=False, error="invalid JSON or duplicate key")
    if not isinstance(items, list):
        return dict(passed=False, error="expected a JSON array")
    errors = []
    for i, item in enumerate(items[:200], 1):
        expected = dict(id=i, name=f"item_{i}", category=("alpha", "beta", "gamma", "delta")[(i - 1) % 4],
                        value=i * 7, active=i % 2 == 0, tags=["t1", "t2"])
        # Preserve key order and distinguish JSON booleans from integers.
        if not isinstance(item, dict) or list(item) != list(expected) or any(
                type(item[k]) is not type(v) or item[k] != v for k, v in expected.items()):
            errors.append(i)
    return dict(passed=len(items) == 200 and not errors, objects=len(items),
                correct=min(len(items), 200) - len(errors), first_wrong=errors[0] if errors else None)


def check_struct(report, tokenizer):
    end = tokenizer.token_to_id("<|im_end|>")
    if end is None:
        raise ValueError("expected a Qwen tokenizer with <|im_end|>")
    results = []
    for row in report["results"]:
        if row["test"] != "tg struct":
            continue
        ids = row["token_ids"]
        if any(tokenizer.id_to_token(i) is None for i in set(ids)):
            raise ValueError("unknown token in structured output")
        if row["finish"] != "stop" or ids[-1] != end:
            grade = dict(passed=False, error="expected stop and terminal <|im_end|>")
        else:
            grade = grade_struct(tokenizer.decode(ids[:-1], skip_special_tokens=False))
        results.append(dict(repetition=row["repetition"], **grade))
    if not results:
        raise ValueError("missing tg struct fixture")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--check-work", action="store_true",
                        help="require equal cache and draft counts per row, including draft_windows")
    parser.add_argument("--check-cpu", action="store_true",
                        help="also require equal CPU expert work on every row (implies --check-work)")
    parser.add_argument("--qwen-struct-tokenizer", type=Path, metavar="TOKENIZER_JSON",
                        help="also grade each standard Qwen tg struct result against all 200 expected objects")
    args = parser.parse_args()
    try:
        if args.reference.samefile(args.candidate):
            raise ValueError("expected two separate runs")
        reports = [json.loads(path.read_text(encoding="utf-8")) for path in (args.reference, args.candidate)]
        result = compare(*reports, check_work=args.check_work, check_cpu=args.check_cpu)
        if args.qwen_struct_tokenizer:
            try:
                from tokenizers import Tokenizer
                tokenizer = Tokenizer.from_file(str(args.qwen_struct_tokenizer))
            except Exception as exc:
                parser.error(f"cannot load Qwen tokenizer: {exc}")
            grades = {label: check_struct(report, tokenizer)
                      for label, report in zip(("reference", "candidate"), reports)}
            result["struct"] = grades
            result["passed"] &= all(g["passed"] for rows in grades.values() for g in rows)
    except (OSError, TypeError, KeyError, AttributeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
