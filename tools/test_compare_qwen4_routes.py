import math
import unittest

from tools.compare_qwen4_routes import RECORD, WIDTHS, compare, parse


LOG = """prompt  : 1 2 3 4
output  : 5 6 363 2 9 10 4838 1665
speculation              8 rounds of 8, drafts accepted 0 of 49 (0.000), 1.00 tokens per round
window sizes             T1:1 T2:0 T3:0 T4:0 T5:0 T6:0 T7:0 T8:7  (cumulative draft rule)
"""


def record(layer, ids=range(8), k=8, weight=0.0):
    return RECORD.pack(layer, k, *ids, *([weight] * 8))


RAW = b"".join(record(layer) * width for width in WIDTHS for layer in range(40))


class RouteComparison(unittest.TestCase):
    def test_replay(self):
        reference = parse(LOG, RAW)
        r = compare(reference, reference)
        self.assertEqual(r["anchors"], dict(rows=320, ordered_changed=0, set_changed=0, replacements=0))
        self.assertEqual(r["speculative_by_position"]["rows"], 1960)
        self.assertEqual(r["aligned_steps"], 8)
        self.assertIsNone(r["first_output_difference"])
        self.assertIsNone(r["margin_8_9"])
        self.assertEqual(r["layers"][0]["top8_counts"][0], dict.fromkeys(range(8), 8))

    def test_order_membership_and_rejected_rows(self):
        other = bytearray(RAW)
        for i, layer, ids in [(0, 0, reversed(range(8))), (48, 1, range(2, 10)), (49, 1, range(8, 16))]:
            other[i * RECORD.size:(i + 1) * RECORD.size] = record(layer, ids)
        r = compare(parse(LOG, RAW), parse(LOG, other))
        self.assertEqual(r["anchors"], dict(rows=320, ordered_changed=2, set_changed=1, replacements=2))
        self.assertEqual(r["speculative_by_position"]["replacements"], 8)
        self.assertEqual(r["layers"][1]["top8_counts"][1][0], 7)
        self.assertEqual(r["layers"][1]["top8_counts"][1][9], 1)

    def test_never_compare_after_a_changed_input(self):
        r = compare(parse(LOG, RAW), parse(LOG.replace("5 6 ", "5 7 "), RAW))
        self.assertEqual(r["first_output_difference"], 1)
        self.assertEqual(r["aligned_steps"], 2)
        self.assertEqual(r["excluded_steps"], 6)
        self.assertEqual(r["anchors"]["rows"], 80)
        self.assertEqual(r["speculative_by_position"]["rows"], 280)

    def test_reject_malformed_traces(self):
        for bad in [record(1), record(0, k=7), record(0, [1] * 8), record(0, range(-1, 7)),
                    record(0, range(249, 257)), record(0, weight=math.inf), record(0, weight=math.nan)]:
            with self.assertRaises(ValueError):
                parse(LOG, bad + RAW[RECORD.size:])
        for bad in [RAW[:-1], RAW + b"x", RAW[:-RECORD.size], b""]:
            with self.assertRaises(ValueError):
                parse(LOG, bad)

    def test_reject_incompatible_probes(self):
        for old, new in [("0 of 49", "1 of 49"), ("T1:1", "T1:0"), ("1 2 3 4", "1 2 4 3"),
                         ("4838", "248320"), ("4838", "-1"), ("4838", ""), ("output", "missing")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                parse(LOG.replace(old, new), RAW)
        with self.assertRaises(ValueError):
            parse(LOG + LOG, RAW)
