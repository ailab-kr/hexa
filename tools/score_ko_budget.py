"""Grade one run of the Korean budget probes, with one JSON object per line.

Each object needs item (integer), finish (stop for a completed answer), and text
(visible assistant text only). Filter to one budget and repetition before scoring.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


CASES = Path(__file__).resolve().parents[1] / "docs" / "qwen4-ko-budget-cases.tsv"


def cases():
    with CASES.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if ([int(row["item"]) for row in rows] != list(range(80))
            or len({row["prompt"] for row in rows}) != len(rows)):
        raise ValueError("expected 80 distinct prompts in order")
    return rows


def correct(case, text):
    text = text.strip()
    if not text:
        return False
    expected = case["expected"]
    # The recall questions ask for only an answer. Puzzles allow work before the last line.
    recall = case["family"] == "fresh"
    answer = text if recall else text.splitlines()[-1].strip()
    if recall:
        answer = answer.removesuffix(".")
    if answer.startswith("**") and answer.endswith("**"):
        answer = answer[2:-2]
    if recall:
        return answer.replace(" ", "") == expected.replace(" ", "")
    if case["family"] == "day":
        return answer == expected
    return answer in (expected, format(int(expected), ","))


def score(rows):
    suite = cases()
    seen, wrong, unfinished = set(), [], []
    passed = Counter()
    for row in rows:
        item = row["item"]
        if type(item) is not int or not 0 <= item < len(suite) or item in seen:
            raise ValueError("duplicate or invalid item ID")
        seen.add(item)
        case = suite[item]
        text = row["text"]
        if not isinstance(text, str):
            raise ValueError("expected a string for visible text")
        if row["finish"] != "stop" or not text.strip():
            unfinished.append(item)
        elif correct(case, text):
            passed[case["family"]] += 1
            continue
        wrong.append(item)
    if len(seen) != len(suite):
        raise ValueError("incomplete run")
    return dict(total=len(suite), passed=sum(passed.values()), passed_by_family=dict(passed),
                wrong=sorted(wrong), unfinished=sorted(unfinished))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with args.run.open(encoding="utf-8") as f:
        result = score(json.loads(line) for line in f)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
