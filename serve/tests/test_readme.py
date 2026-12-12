"""Keep the two quick starts usable from a source checkout."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class QuickStart(unittest.TestCase):
    def test_examples_match_and_python_parses(self):
        def examples(name):
            text = (ROOT / name).read_text(encoding="utf-8")
            return re.findall(r"^```(\w+)\n(.*?)^```", text, re.MULTILINE | re.DOTALL)

        blocks = examples("README.md")
        self.assertEqual(blocks, examples("README.ko.md"))
        self.assertIn("python", [language for language, _ in blocks])
        for language, source in blocks:
            if language == "python":
                ast.parse(source)

    def test_local_links(self):
        for name in ("README.md", "README.ko.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            for link in re.findall(r'(?:\]\(|(?:href|src)=")([^")]+)', text):
                if not link.startswith(("https://", "http://", "#")):
                    with self.subTest(document=name, link=link):
                        self.assertTrue((ROOT / link.split("#")[0]).exists())
