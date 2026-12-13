"""Small exact-answer probes for local Responses servers. See docs/multilingual.md."""
import hashlib
import json
import os
import unicodedata
import unittest
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve.tests.test_replay import extract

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


EXTRA = (
    ("tr-ko", "Translate the weekday Monday into Korean. Return only the full weekday name in Hangul.", "월요일"),
    ("tr-ja", "Translate the weekday Friday into Japanese. Output only its full name in kanji.", "金曜日"),
    ("tr-ru", "Translate Monday into Russian. Return only the lowercase weekday name in Cyrillic.", "понедельник"),
    ("tr-es", "Translate Wednesday into Spanish. Return only the lowercase weekday name.", "miércoles"),
    ("tr-en", "화요일을 영어로 번역하세요. 첫 글자만 대문자로 쓰고 요일 이름만 출력하세요.", "Tuesday"),
    ("id-ko", "담당자 東京, 현장 번호 한강-007, 구역 A. 현장 번호만 그대로 출력하세요.", "한강-007"),
    ("id-ja", "次の識別子だけを大文字と小文字を変えずに出力してください。서울-aB03", "서울-aB03"),
    ("fmt-zh", "只输出下列数字的升序排列，用半角逗号分隔，不要空格。8 2 5", "2,5,8"),
    ("fmt-fr", "Écris uniquement le nombre 43 sur quatre chiffres en ajoutant des zéros à gauche.", "0043"),
)


TRANSFER = (
    ("en-material", "Which conducts electricity better, rubber or copper? Reply with just the chosen word.", "copper"),
    ("es-animal", "¿Cuál es un mamífero, ballena o tiburón? Escribe solo la palabra elegida.", "ballena"),
    ("fr-month", "Quel mois vient après avril, juin ou mai ? Réponds uniquement par le mois choisi.", "mai"),
    ("ko-city", "일본과 한국 중 부산이 있는 나라를 고르세요. 나라 이름만 쓰세요.", "한국"),
    ("tr-ko-month", "Translate August into Korean using a single Arabic digit followed by the Hangul month suffix.", "8월"),
    ("tr-ja-month", "Write December in Japanese using Arabic digits and the kanji month suffix only.", "12月"),
    ("id-ar", "انسخ الرمز فقط دون تغيير حالة الأحرف أو الأرقام: Tx-004", "Tx-004"),
    ("fmt-de", "Gib nur die Zahl 6 mit genau drei Stellen und führenden Nullen aus.", "006"),
)


def answer(result):
    text, issue = extract(result)
    if issue:
        raise ValueError(issue)
    return unicodedata.normalize("NFC", text.strip())


def target_mode(key):
    # Only prompts that explicitly name an output script or language absent from their input.
    if key in ("en-ko", "tr-ko", "tr-ko-month"):
        return "auto+hangul"
    if key in ("en-ja", "tr-ja", "tr-ja-month"):
        return "auto+cjk"
    if key == "tr-ru":
        return "auto+cyrillic"
    return "auto"


def unexpected_scripts(actual, expected):
    """Flag extra writing systems in these probes. Shared scripts do not identify a language."""
    def scripts(text):
        known = {"HANGUL", "CJK", "HIRAGANA", "KATAKANA", "LATIN", "ARABIC", "CYRILLIC", "DEVANAGARI"}
        return {unicodedata.name(c, "").split(" ")[0] for c in text if c.isalpha()} & known
    return sorted(scripts(actual) - scripts(expected))


def classify(key, actual, expected):
    """Keep strict results separate from narrow, unambiguous presentation differences."""
    if actual == expected:
        return "exact"
    if key == "mixed" or key.startswith(("id-", "fmt-")):
        return "mismatch"
    word = actual[2:-2] if actual.startswith("**") and actual.endswith("**") else actual
    return "presentation" if word.casefold() == expected.casefold() else "mismatch"


class Scoring(unittest.TestCase):
    def test_scripts_and_format(self):
        self.assertEqual(unexpected_scripts("東京-A7", "東京-A7"), [])
        self.assertEqual(unexpected_scripts("서울です", "서울"), ["HIRAGANA"])
        self.assertEqual(unexpected_scripts("월요일中文", "월요일"), ["CJK"])
        self.assertEqual(unexpected_scripts("Madrid", "lunes"), [])
        # A visually similar Kangxi radical must not pass as the requested ideograph.
        self.assertEqual(classify("tr-ja-month", "12⽉", "12月"), "mismatch")
        self.assertEqual(classify("id-ja", "서울-AB03", "서울-aB03"), "mismatch")
        self.assertEqual(classify("fmt-fr", "**0043**", "0043"), "mismatch")
        for result in (None, {"status": "completed", "output": []}):
            with self.assertRaises(ValueError):
                answer(result)
        self.assertEqual(len({key for key, _, _ in CASES + EXTRA + TRANSFER}), 32)

    def test_reversed_runs(self):
        rows = {"ko": {"auto": {"sha256": "a"}, "off": {"grade": "error"}}}
        a = dict(suite="s", order=["auto", "off"], rows=rows)
        b = dict(a, order=["off", "auto"])
        self.assertEqual(compare_runs(a, b), [["ko", "off"]])
        with self.assertRaises(ValueError):
            compare_runs(a, a)
        with self.assertRaises(ValueError):
            compare_runs(a, dict(b, suite="other"))

    def test_target_mode(self):
        self.assertEqual(target_mode("en-ko"), "auto+hangul")
        self.assertEqual(target_mode("tr-ja-month"), "auto+cjk")
        self.assertEqual(target_mode("tr-ru"), "auto+cyrillic")
        self.assertEqual(target_mode("mixed"), "auto")

    def test_pairs(self):
        for off, auto, expected in (
            ("exact", "error", "unavailable"), ("mismatch", "exact", "auto_only"),
            ("exact", "presentation", "off_only"), ("exact", "exact", "both_exact"),
            ("presentation", "mismatch", "neither"),
        ):
            rows = {"case": {"off": {"grade": off}, "auto": {"grade": auto}}}
            self.assertEqual(summarize(rows), {"case": expected})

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


def summarize(rows):
    pairs = {}
    for key, modes in rows.items():
        a, b = modes["off"]["grade"], modes["auto"]["grade"]
        if "error" in (a, b):
            pairs[key] = "unavailable"
        elif a == b == "exact":
            pairs[key] = "both_exact"
        elif a == "exact":
            pairs[key] = "off_only"
        elif b == "exact":
            pairs[key] = "auto_only"
        else:
            pairs[key] = "neither"
    return pairs


def compare_runs(report, reference):
    if report["suite"] != reference.get("suite"):
        raise ValueError("different cases, model ID or request options")
    if list(report["order"]) != list(reversed(reference["order"])):
        raise ValueError("reverse the filter order for the second run")
    changes = []
    for key, pair in report["rows"].items():
        for mode, row in pair.items():
            previous = reference["rows"][key][mode]
            if row.get("sha256") is None or row["sha256"] != previous.get("sha256"):
                changes.append([key, mode])
    return changes


def probe(port, body, *, timings=None):
    req = Request(f"http://127.0.0.1:{port}/v1/responses", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=60) as response:
            reply = json.load(response)
    except HTTPError as exc:
        exc.close()
        return None, f"http_{exc.code}"
    except (OSError, HTTPException):
        return None, "transport"
    except ValueError:
        return None, "malformed"
    try:
        result = answer(reply)
        if timings is not None and isinstance(reply.get("timings"), dict):
            timings.update(reply["timings"])
        return result, None
    except ValueError as exc:
        return None, str(exc)


@unittest.skipUnless(os.getenv("HEXA_TEST_MODEL"), "requires a running local model")
class Live(unittest.TestCase):
    def test_exact_answers(self):
        port = int(os.getenv("HEXA_TEST_PORT", "8080"))
        modes = ("off", "auto")
        if os.getenv("HEXA_TEST_REVERSE") == "1":
            modes = modes[::-1]
        cases = CASES + EXTRA if os.getenv("HEXA_TEST_EXTENDED") == "1" else CASES
        if os.getenv("HEXA_TEST_TRANSFER") == "1":
            cases = TRANSFER
        path = os.getenv("HEXA_TEST_REPORT")
        if path and Path(path).exists():
            self.fail("choose a new HEXA_TEST_REPORT path")
        options = {"model": os.environ["HEXA_TEST_MODEL"], "temperature": 0, "seed": 97,
                   "max_output_tokens": 32, "reasoning": {"effort": "none"}}
        if os.getenv("HEXA_TEST_STRICT") == "1":
            options["instructions"] = (
                "Return only the requested answer, without explanation, punctuation or Markdown. "
                "When choosing between options, copy the correct option exactly, preserving case. "
                "Follow any explicit formatting or target language requirement."
            )
        suite = hashlib.sha256(json.dumps([cases, options], sort_keys=True).encode()).hexdigest()
        targeted = os.getenv("HEXA_TEST_TARGETED") == "1"
        if targeted:
            settings = [(key, target_mode(key)) for key, _, _ in cases]
            suite = hashlib.sha256(json.dumps([suite, settings]).encode()).hexdigest()
        rows = {}
        for key, prompt, expected in cases:
            rows[key] = {}
            for mode in modes:
                setting = target_mode(key) if targeted and mode == "auto" else mode
                actual, issue = probe(port, dict(options, input=prompt, script_filter=setting))
                if issue:
                    row = {"grade": "error", "issue": issue}
                else:
                    row = {"grade": classify(key, actual, expected),
                           "extra_scripts": unexpected_scripts(actual, expected),
                           "sha256": hashlib.sha256(actual.encode()).hexdigest()}
                row["script_filter"] = setting
                rows[key][mode] = row
                print(json.dumps([key, setting, actual, row["grade"]]), flush=True)
        report = dict(suite=suite, order=modes, rows=rows, pairs=summarize(rows))
        reference = os.getenv("HEXA_TEST_REFERENCE")
        if path:
            with Path(path).open("x", encoding="utf-8") as out:
                json.dump(report, out, indent=2)
        if reference:
            with self.subTest(check="reversed filter order"):
                previous = json.loads(Path(reference).read_text(encoding="utf-8"))
                self.assertEqual(compare_runs(report, previous), [])
        for key, modes_by_case in rows.items():
            for mode, row in modes_by_case.items():
                with self.subTest(case=key, script_filter=mode):
                    self.assertEqual(row["grade"], "exact", row)
