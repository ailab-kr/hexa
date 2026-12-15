"""Offline checks for answer coverage, Unicode and review hints."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.audit_answers import audit, compare_labels, main, repeated_tail, unexpected


def case(key="1", **fields):
    return dict(id=key, language="ko", **fields)


def reply(text, key="1", status="completed"):
    return dict(id=key, answer=text, status=status)


class AnswerAudit(unittest.TestCase):
    def test_missing_incomplete_empty_and_incorrect_stay_in_denominator(self):
        cases = [case(str(i), expected="예") for i in range(6)]
        replies = [reply("예", "2", "incomplete"), reply("예", "1"), reply(" ", "3"),
                   reply("아니요", "4"), reply("예", "5", "failed")]
        report = audit(cases, replies)
        counts = report["languages"]["ko"]
        self.assertEqual((counts["exact_passed"], counts["exact_total"], counts["issues"]), (1, 6, 5))
        self.assertEqual([r["issues"] for r in report["rows"]],
                         [["missing", "mismatch"], [], ["incomplete"], ["empty", "mismatch"],
                          ["mismatch"], ["failed"]])

    def test_missing_marker_and_exact_format(self):
        a = audit([case(required=["하늘", "별"])], [reply("하늘")])
        self.assertEqual(a["rows"][0]["issues"], ["omission"])
        for text in ("**별**", "별입니다", "별!"):
            self.assertEqual(audit([case(expected="별")], [reply(text)])["issue_count"], 1)
        answer = "  가-Text  "
        b = audit([case(expected="가-Text")], [reply(answer)])
        self.assertEqual((b["issue_count"], b["review_count"]), (0, 0))
        self.assertEqual(b["rows"][0]["sha256"], hashlib.sha256(answer.encode()).hexdigest())

    def test_review_is_separate_from_failure(self):
        for fragment in ("하루를 happier하게", "again이 됩니다", "잘했어 proud하다", "멋진계란fried라이스",
                         "격려해 줘요. lắng nghe", "바로 使用时间", "가요 です", "여기কে"):
            result = audit([case()], [reply(fragment)])
            self.assertEqual((result["issue_count"], result["review_count"]), (0, 1), fragment)

    def test_explicit_names_code_and_urls(self):
        valid = ("QuantumAI에서 API를 연결합니다.\n"
                 "예시 `run_test()`와 https://example.com/test 및 \n```py\nprint('hello')\n```")
        self.assertFalse(unexpected(valid, "ko", ["QuantumAI"]))
        self.assertEqual(unexpected(valid + "와 wrongly", "ko", ["QuantumAI"]), ["LATIN"])
        self.assertTrue(unexpected("https://example.org/ 잘못 wrong", "ko", []))
        self.assertTrue(unexpected("제품SuperQuantumAI", "ko", ["QuantumAI"]))
        self.assertTrue(unexpected("음식이 `tasty", "ko", []))
        self.assertTrue(unexpected("이름은 CASE입니다", "ko", ["Case"]))

    def test_requested_scripts(self):
        for language, good, bad in (("ko", "한글과 PDF", "언어東京"), ("en", "a café", "a 책"),
                                    ("zh", "欢迎您！", "请wait"), ("ja", "朝のコーヒー。ｶﾌｪ", "昼に 커피")):
            self.assertFalse(unexpected(good, language, []))
            self.assertTrue(unexpected(bad, language, []))

    def test_repeated_or_cut_off_and_legitimate_repetition(self):
        for text in ("prefix" + " happens" * 2000, "쉬엄쉬엄 " * 30 + "쉬엄", "다시.\n" * 60, "はい" * 40):
            self.assertTrue(repeated_tail(text))
        for text in ("정말 정말 좋아요", "--------" * 30, "1 2 3 " * 30, " "):
            self.assertFalse(repeated_tail(text))
        text = "같은 말 " * 100
        self.assertEqual(audit([case()], [reply(text, status="incomplete")])["rows"][0]["issues"],
                         ["incomplete", "loop"])
        self.assertEqual(audit([case(expected=text)], [reply(text)])["issue_count"], 0)

    def test_malformed_or_misaligned(self):
        for manifest, replies in (([], []), ([case(), case()], []), ([case()], [reply("a"), reply("b")]),
                                  ([case()], [reply("a", "other")]), ([case(required="name")], []),
                                  ([case(expected=None)], []), ([case(allowed=["a"])], []),
                                  ([case()], [reply(None)]), ([case()], [reply("x", status="unknown")])):
            with self.assertRaises(ValueError):
                audit(manifest, replies)

    def test_confusion_counts_exclude_abstentions_and_invalid_text(self):
        cases = [case(str(i)) for i in range(6)] + [dict(id="en", language="en")]
        answers = ["가", "foreign", "나", "unknown", "선택", ""]
        panel = [reply(x, str(i)) for i, x in enumerate(answers)] + [reply("text", "en")]
        report = audit(cases, panel)
        verdicts = ["no", "yes", "yes", "no", "unsure", "no", "no"]
        labels = [dict(id=r["id"], sha256=r["sha256"], mixing=v)
                  for r, v in zip(report["rows"], verdicts, strict=True)]
        result = compare_labels(report, reversed(labels))
        self.assertEqual(result["ko"], dict(tp=1, tn=1, fp=1, fn=1, unusable=1, unsure=1,
                                            miss_rate=0.5, false_positive_rate=0.5))
        self.assertIsNone(result["en"]["miss_rate"])
        self.assertEqual(result["en"]["false_positive_rate"], 0)
        for bad in (labels[1:], labels + labels, [dict(labels[0], sha256="changed")] + labels[1:],
                    [dict(labels[0], mixing=True)] + labels[1:]):
            with self.assertRaises(ValueError):
                compare_labels(report, bad)

    def test_cli_no_answer_or_terms_in_report(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder, "m"), Path(folder, "a")
            first.write_text(json.dumps(case(required=["unseen"])), encoding="utf8")
            second.write_text(json.dumps(reply("sensitive")), encoding="utf8")
            args = ["audit", str(first), str(second)]
            with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(), 1)
            report = out.getvalue()
            self.assertNotIn("sensitive", report)
            self.assertNotIn("unseen", report)
            self.assertEqual(json.loads(report)["review_count"], 1)
            second.write_text('{"id":"1","id":"1"}', encoding="utf8")
            with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
