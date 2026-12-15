"""Audit final replies against a separate manifest. See docs/multilingual.md."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

# Script families, not a guess at the author's language. Han is shared by Japanese and Chinese.
SCRIPTS = {
    "ko": {"HANGUL"},
    "en": {"LATIN"},
    "ja": {"HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA", "CJK", "IDEOGRAPHIC"},
    "zh": {"CJK", "IDEOGRAPHIC"},
}
VERSION = 1
# Ignore only *closed* code spans. Keep link labels and the rest of a mixed-script sentence.
CODE = re.compile(r"```[^`]*```|(?<!`)`[^`\n]+`(?!`)")
URL = re.compile(r"https?://[a-zA-Z0-9._~:/?#@!$&'*+,;=%-]+")
WORD = re.compile(r"[A-Za-z]+")
# Conventional abbreviations and unit symbols. Additional names must be declared in the manifest.
COMMON = frozenset("AI API CPU GPU RAM SSD USB PDF PC URL HTML CSS QR SNS TV SMS GPS KTX LED WiFi "
                   "GB MB KB TB kg km cm mm mL ml g m L kmh Hz kHz ms".split())


def normalized(text):
    return unicodedata.normalize("NFC", text)


def prose(text):
    return URL.sub(" ", CODE.sub(" ", text))


def unexpected(text, language, allowed):
    """Return script hints, with no answer text. A flag requests inspection, not rejection."""
    permitted = SCRIPTS[language]
    text = prose(normalized(text))
    # ASCII boundaries allow a Korean particle after a proper name, but never exempt a longer word.
    for term in sorted(allowed, key=len, reverse=True):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(normalized(term)) + r"(?![A-Za-z0-9])", " ", text)
    if language != "en":
        text = WORD.sub(lambda m: " " if m[0] in COMMON else m[0], text)
    scripts = set()
    for c in text:
        if not c.isalpha():
            continue
        # Normalize compatibility forms for script detection only. Exact answers retain case and width.
        script = unicodedata.name(unicodedata.normalize("NFKC", c)[0], "UNKNOWN").split(" ", 1)[0]
        if script not in permitted:
            scripts.add(script)
    return sorted(scripts)


def repeated_tail(text):
    """Detect a short alphabetic loop at the end, even if the last unit was cut off."""
    tail = " ".join(text.split()).rstrip(".,!?。！？…")[-768:]
    for width in range(1, min(96, len(tail) // 6) + 1):
        copies = max(6, (48 + width - 1) // width)
        if copies * width > len(tail):
            continue
        unit = tail[-width:]
        if any(c.isalpha() for c in unit) and tail.endswith(unit * copies):
            return True
    return False


def strings(row, key):
    items = row.get(key, [])
    if not isinstance(items, list) or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError(f"{key} must be a list of nonempty strings")
    return items


def index(rows, fields):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() - fields:
            raise ValueError("invalid record or unknown field")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError("missing or duplicate id")
        result[key] = row
    return result


def audit(cases, replies):
    manifest = index(cases, {"id", "language", "expected", "required", "allow"})
    outputs = index(replies, {"id", "status", "answer"})
    if not manifest or outputs.keys() - manifest.keys():
        raise ValueError("empty manifest or unexpected reply id")
    rows = []
    by_language = {}
    for key, case in manifest.items():
        lang = case.get("language")
        if not isinstance(lang, str) or lang not in SCRIPTS:
            raise ValueError("unsupported answer language")
        allowed = strings(case, "allow")
        required = strings(case, "required")
        exact = "expected" in case
        if exact and (not isinstance(case["expected"], str) or not case["expected"].strip()):
            raise ValueError("expected must be a nonempty string")
        reply = outputs.get(key)
        raw = "" if reply is None else reply.get("answer", "")
        if not isinstance(raw, str):
            raise ValueError("answer must be a string")
        answer = normalized(raw.strip())
        status = "missing" if reply is None else reply.get("status")
        if reply is not None and status not in ("completed", "failed", "incomplete", "cancelled"):
            raise ValueError("invalid reply status")
        issues = []
        if status != "completed":
            issues.append(status)
        elif not answer:
            issues.append("empty")
        if exact and answer != normalized(case["expected"].strip()):
            issues.append("mismatch")
        if any(normalized(term) not in answer for term in required):
            issues.append("omission")
        # An exact target can intentionally contain mixed-script identifiers.
        matched = exact and "mismatch" not in issues
        if not matched and repeated_tail(answer):
            issues.append("loop")
        scripts = [] if matched else unexpected(answer, lang, allowed)
        row = {"id": key, "language": lang, "sha256": hashlib.sha256(raw.encode()).hexdigest(),
               "issues": issues, "review_scripts": scripts}
        rows.append(row)
        counts = by_language.setdefault(lang, Counter())
        counts["total"] += 1
        counts["flagged"] += int(bool(scripts))
        counts["issues"] += int(bool(issues))
        counts["exact_total"] += int(exact)
        counts["exact_passed"] += int(exact and not issues)
        counts.update(issues)
    return {"version": VERSION, "languages": by_language, "rows": rows,
            "issue_count": sum(bool(r["issues"]) for r in rows),
            "review_count": sum(bool(r["review_scripts"]) for r in rows)}


def compare_labels(report, labels):
    """Measure review flags against a frozen, independently labeled answer panel."""
    expected = index(labels, {"id", "sha256", "mixing"})
    if expected.keys() != {r["id"] for r in report["rows"]}:
        raise ValueError("labels must cover exactly the audit panel")
    results = {}
    for row in report["rows"]:
        label = expected[row["id"]]
        if label.get("sha256") != row["sha256"]:
            raise ValueError("label refers to a different answer")
        counts = results.setdefault(row["language"], dict(tp=0, fp=0, tn=0, fn=0, unsure=0, unusable=0))
        verdict = label.get("mixing")
        if verdict not in ("yes", "no", "unsure"):
            raise ValueError("expected yes, no or unsure for mixing")
        if any(i in row["issues"] for i in ("missing", "empty", "failed", "cancelled", "incomplete", "loop")):
            counts["unusable"] += 1
        elif verdict == "unsure":
            counts["unsure"] += 1
        elif row["review_scripts"]:
            counts["tp" if verdict == "yes" else "fp"] += 1
        else:
            counts["fn" if verdict == "yes" else "tn"] += 1
    for counts in results.values():
        positives = counts["tp"] + counts["fn"]
        negatives = counts["tn"] + counts["fp"]
        counts["miss_rate"] = counts["fn"] / positives if positives else None
        counts["false_positive_rate"] = counts["fp"] / negatives if negatives else None
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("replies", type=Path)
    parser.add_argument("--labels", type=Path, help="blind review labels bound to each raw answer SHA-256")
    args = parser.parse_args()

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate JSON key")
        return dict(pairs)

    def read(path):
        with path.open(encoding="utf-8-sig") as f:
            return [json.loads(line, object_pairs_hook=unique) for line in f]

    try:
        cases, replies = read(args.manifest), read(args.replies)
        report = audit(cases, replies)
        if args.labels:
            report["validation"] = compare_labels(report, read(args.labels))
        encoded = json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()
        report["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(report["issue_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
