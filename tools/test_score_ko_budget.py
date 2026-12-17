import unittest

from tools.score_ko_budget import cases, correct, score


class BudgetScoring(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(item=i, text=c["expected"], finish="stop") for i, c in enumerate(cases())]

    def test_whole_answer(self):
        self.assertEqual(score(self.rows)["passed"], 80)
        case = cases()[0]
        self.assertEqual(case["expected"], "11")
        self.assertTrue(correct(case, "풀이\n**11**\n"))
        for wrong in ("", "-11", "1.11", "999 또는 11", "정답은 11이 아님", "1,1", "11\n12"):
            self.assertFalse(correct(case, wrong))
        self.assertFalse(correct(cases()[5], "월요일 또는 화요일"))
        self.assertFalse(correct(cases()[64], "다른 답\n두부"))
        self.assertTrue(correct(cases()[64], "**두부**."))

    def test_incomplete_or_mixed(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows + [dict(item=True)]):
            with self.assertRaises(ValueError):
                score(rows)
        self.rows[2]["finish"] = "length"
        self.rows[0]["text"] = " "
        result = score(reversed(self.rows))
        self.assertEqual(result["unfinished"], [0, 2])
        self.assertEqual(result["wrong"], [0, 2])
