"""Small exact-answer probes for local Responses servers. See docs/multilingual.md."""
import json
import os
import unicodedata
import unittest
from urllib.request import Request, urlopen

# Keep both options in each prompt. Alternate the position of the correct choice.
CASES = (
    ("ko", "하늘의 색은 빨강과 파랑 중 무엇인가요? 맑은 낮을 기준으로 단어 하나만 쓰세요.", "파랑"),
    ("en", "Which is colder, ice or steam? Answer with just the chosen word.", "ice"),
    ("ja", "犬と猫のうち、ニャーと鳴くのはどちらですか。答えの一語だけを書いてください。", "猫"),
    ("zh", "苹果和石头，哪个是水果？只输出选中的词。", "苹果"),
    ("es", "¿Cuál es un planeta, Luna o Marte? Escribe solo la palabra elegida.", "Marte"),
    ("fr", "Lequel est un fruit, pêche ou pierre ? Écris seulement le mot choisi.", "pêche"),
    ("de", "Welches Tier bellt, Katze oder Hund? Gib nur das gewählte Wort aus.", "Hund"),
    ("pt", "Qual é uma fruta, maçã ou pedra? Responda apenas com a palavra escolhida.", "maçã"),
    ("ru", "Что холоднее, пар или лёд? Напиши только выбранное слово.", "лёд"),
    ("ar", "أيهما فاكهة، تفاح أم حجر؟ اكتب الكلمة المختارة فقط.", "تفاح"),
    ("hi", "कौन सा फल है, पत्थर या आम? केवल चुना हुआ शब्द लिखें।", "आम"),
    ("vi", "Đâu là trái cây, táo hay đá? Chỉ viết từ đã chọn.", "táo"),
    ("mixed", "Return only the site ID from this record: zone=서울, site=東京-A7, owner=민수", "東京-A7"),
    ("en-ko", "Write the name of South Korea's capital in Hangul only, without a suffix.", "서울"),
    ("en-ja", "Write the name of Japan's capital in kanji only, without a suffix.", "東京"),
)


def answer(result):
    if result.get("status") != "completed":
        raise ValueError("response did not complete")
    text = "".join(part["text"] for item in result["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")
    return unicodedata.normalize("NFC", text.strip())


def classify(key, actual, expected):
    """Keep strict results separate from narrow, unambiguous presentation differences."""
    if actual == expected:
        return "exact"
    if key == "mixed":
        return "mismatch"
    word = actual[2:-2] if actual.startswith("**") and actual.endswith("**") else actual
    return "presentation" if word.casefold() == expected.casefold() else "mismatch"


class Scoring(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(classify("fr", "Pêche", "pêche"), "presentation")
        self.assertEqual(classify("ko", "**파랑**", "파랑"), "presentation")
        self.assertEqual(classify("mixed", "東京-a7", "東京-A7"), "mismatch")
        self.assertEqual(classify("en-ko", "Answer: 서울", "서울"), "mismatch")
        self.assertEqual(classify("en", "steam", "ice"), "mismatch")


    def test_strict_match(self):
        def result(text):
            return {"status": "completed", "output": [{"type": "reasoning"},
                    {"type": "message", "content": [{"type": "output_text", "text": text}]}]}

        self.assertEqual(answer(result(" " + unicodedata.normalize("NFD", "pêche") + "\n")), "pêche")
        for text in ("peche", "Pêche", "pêche.", "pêche苹果"):
            self.assertNotEqual(answer(result(text)), "pêche")
        with self.assertRaises(ValueError):
            answer(dict(result("pêche"), status="incomplete"))
        self.assertEqual(len(set(key for key, _, _ in CASES)), len(CASES))


@unittest.skipUnless(os.getenv("HEXA_TEST_MODEL"), "requires a running local model")
class Live(unittest.TestCase):
    def test_exact_answers(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))
        modes = ("off", "auto")
        if os.getenv("HEXA_TEST_REVERSE") == "1":
            modes = modes[::-1]
        for key, prompt, expected in CASES:
            for mode in modes:
                with self.subTest(case=key, script_filter=mode):
                    body = {"model": os.environ["HEXA_TEST_MODEL"], "input": prompt,
                            "temperature": 0, "seed": 97, "max_output_tokens": 32,
                            "reasoning": {"effort": "none"}, "script_filter": mode}
                    req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                                  {"Content-Type": "application/json"})
                    with urlopen(req, timeout=60) as response:
                        actual = answer(json.load(response))
                    print(json.dumps([key, mode, actual, classify(key, actual, expected)]), flush=True)
                    self.assertEqual(actual, expected)
