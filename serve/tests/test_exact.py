"""Cross-check generated reference answers using independent computations."""
import ast
import re
import unittest

from tools.evaluate_exact import PROMPTS, evaluate, fixtures, problems, request_options


class ExactTests(unittest.TestCase):
    def test_effort_changes_only_reasoning(self):
        off = request_options("qwen4", "none", 1024, True)
        low = request_options("qwen4", "low", 1024, True)
        default = request_options("qwen4", "default", 1024, True)
        self.assertEqual(off, dict(default, reasoning={"effort": "none"}))
        self.assertEqual(low, dict(default, reasoning={"effort": "low"}))
        self.assertNotIn("reasoning", default)
        self.assertEqual(default["max_output_tokens"], 1024)
        self.assertNotIn("instructions", request_options("qwen4", "none", 32, False))

    def test_references(self):
        for i in range(256):
            math, field, code = problems(i)
            a, b, c = map(int, re.findall(r"\d+", math[1]))
            self.assertEqual(math[2], str(a * c + b * c))
            table = dict(line.split("=") for line in field[1].splitlines())
            self.assertEqual(len(set(table.values())), 3)
            key = ("K001", "K010", "K100")[i % 3]
            self.assertEqual(table[key], field[2])
            nums = ast.literal_eval(code[1].splitlines()[0].split(" = ")[1])
            self.assertEqual(code[1].splitlines()[1], "print(sum(xs[1::2]))")
            self.assertEqual(code[2], str(sum(nums[1::2])))
            other = list(problems(i, "indices"))[-1]
            self.assertEqual(other[1], f"xs = {nums}\nprint(xs[1] + xs[3])")
            self.assertEqual(other[2], code[2])

    def test_language_pairs(self):
        for i in range(6):
            cases = list(fixtures(i, 1))
            self.assertEqual(len(cases), 12)
            for j, (_, data, expected) in enumerate(problems(i)):
                group = cases[4 * j:4 * j + 4]
                self.assertEqual({r[2] for r in group}, set(PROMPTS))
                self.assertEqual({r[4] for r in group}, {expected})
                for _, family, _, prompt, _ in group:
                    self.assertTrue(prompt.endswith("\n" + data))
                    if family == "field":
                        key = next(line.split("=")[0] for line in data.splitlines() if line.endswith(expected))
                        self.assertIn(key, prompt.splitlines()[0])

    def test_mutations(self):
        cases = list(fixtures(0, 3))
        for transform in (lambda x: x + ".", lambda x: "**" + x + "**", lambda x: x + "0",
                          lambda x: x + "\u200b", lambda x: "Answer: " + x):
            replies = iter((transform(case[-1]), None) for case in cases)
            result = evaluate(cases, lambda _: next(replies))
            self.assertEqual(result["total"], {"exact": 0, "wrong": 36, "error": 0})
            self.assertEqual(result["paired_exact"], 0)
        replies = [(case[-1], None) for case in cases]
        replies[1] = (None, "incomplete")
        replies[5] = ("wrong", None)
        result = evaluate(cases, lambda _: replies.pop(0))
        self.assertEqual(result["total"], {"exact": 34, "wrong": 1, "error": 1})
        self.assertEqual((result["paired_exact"], result["paired_total"]), (7, 9))
