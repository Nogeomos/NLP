"""Numerical invariants of the paper and adversarial checks of the joins."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from study import analyze as a, blind, freeze, language
from study.io import ROOT, indexed, permute, rows


class PaperStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(rows(ROOT / "snapshots/decisions.jsonl"))
        cls.words = list(rows(ROOT / "snapshots/recurrence.jsonl"))

    def test_cases_share_candidates_and_preserve_precision(self):
        self.assertEqual([r["id"] for r in self.cases], list(range(1, 361)))
        self.assertEqual({r["prefix"] for r in self.cases}, set(range(360)))
        self.assertEqual(len({r["ref_digest"] for r in self.cases}), 360)
        self.assertEqual(sum(r["first100"] for r in self.cases), 100)
        self.assertEqual(sum(v == 95 for r in self.cases for v in r["y"]), 4)
        for r in self.cases:
            self.assertEqual(r["first100"], int(r["prefix"] < 100))
            self.assertTrue(set(a.MAIN[1:]) <= r["cloud"].keys())
            self.assertEqual(len(r["y"]), 4)
            self.assertEqual(sorted(r["order"]), [0, 1, 2, 3])
            self.assertEqual(sorted(r["judge_order"]), [0, 1, 2, 3])
            self.assertTrue(all(j in range(4) for k in ["local", "cloud"] for j in r[k].values()))
            self.assertTrue(all(0 <= t <= 100 for t in r["y"]))

    def test_ties_and_selected_scores(self):
        xs = self.cases
        self.assertEqual(sum(r["y"].count(max(r["y"])) > 1 for r in xs), 105)
        self.assertEqual(sum(len(set(r["y"])) == 1 for r in xs), 21)
        self.assertEqual(sum(max(r["y"]) < 50 for r in xs), 189)
        self.assertEqual(sum(max(r["y"]) for r in xs), 18390)
        for name, points, hits in [
            ("first", 15030, 220),
            ("H", 15045, 217),
            ("M", 15370, 227),
            ("SIB", 15330, 234),
        ]:
            stats = a.describe(xs, name)
            self.assertEqual(stats["hits"], hits)
            self.assertAlmostEqual(stats["mean"], points / 36000, 7)
            self.assertAlmostEqual(stats["regret"], stats["between"] + stats["within"], 7)
            self.assertAlmostEqual(stats["mean"] + stats["regret"], 18390 / 36000, 7)

    def test_disagreements_are_not_all_score_changes(self):
        stats = a.paired(self.cases, "SIB", "M")
        self.assertEqual(
            [stats[k] for k in ("changed", "wins", "ties", "losses")], [93, 38, 291, 31]
        )
        self.assertEqual((stats["gain"], stats["lost"]), (7.2, 7.6))
        self.assertEqual((stats["lower"], stats["upper"]), (-0.01388889, 0.01083333))
        self.assertAlmostEqual(stats["mean_delta"], (7.2 - 7.6) / 360, 7)
        with (ROOT / "snapshots/coding.csv").open(encoding="utf-8") as f:
            ids = [int(r["id"]) for r in csv.DictReader(f)]
        self.assertEqual(ids, [r["id"] for r in self.cases if r["cloud"]["SIB"] != r["cloud"]["M"]])
        self.assertEqual(
            sum(
                v == 0
                for v in (
                    a.score(self.cases[i - 1], "SIB") - a.score(self.cases[i - 1], "M") for i in ids
                )
            ),
            24,
        )

    def test_example_scores(self):
        for rid, full, summary in [(348, 10, 90), (239, 100, 70)]:
            r = self.cases[rid - 1]
            self.assertEqual((a.score(r, "SIB"), a.score(r, "M")), (full, summary))

    def test_each_field_added_to_three_nonempty_profiles(self):
        with patch.object(a, "REPS", 160):
            fields, parts, _ = a.nonempty_fields(self.cases)
        self.assertEqual(len(parts), 9)
        for effect in fields:
            field = effect["field"]
            family = [r for r in parts if r["field"] == field]
            self.assertEqual(len(family), 3)
            self.assertAlmostEqual(sum(r["delta"] for r in family) / 3, effect["mean_delta"], 7)
            for r in family:
                self.assertNotIn(r["old"], ("H", "M", ""))
                self.assertNotIn(field, r["old"])
                self.assertEqual(set(r["new"]), set(r["old"]) | {field})
        b = next(x for x in fields if x["field"] == "B")
        self.assertEqual((b["wins"], b["ties"], b["losses"]), (54, 280, 26))
        self.assertAlmostEqual(b["mean_delta"], 0.00986111)
        self.assertAlmostEqual(b["holm_sign_p"], 0.00697362)

    def test_sign_test_and_holm(self):
        self.assertEqual(a.sign_p([0, 0]), 1)
        self.assertEqual(a.sign_p([1, 0, 1, 1, 1]), 0.125)
        self.assertEqual(a.sign_p([1, -9]), 1)
        self.assertEqual(a.holm([0.04, 0.01, 0.3]), [0.08, 0.03, 0.3])
        self.assertEqual(a.holm([0.3, 0.3, 0.35]), [0.3 * 3] * 3)
        self.assertEqual(a.bounds([0] * 10)["upper"], 0)

    def test_common_intersection_and_worst_case(self):
        pilot = [r for r in self.cases if r["first100"]]
        joint = [r for r in pilot if "A" in r["cloud"] and set(r["local"]) == set(a.LOCAL[1:])]
        self.assertEqual(len(joint), 86)
        self.assertEqual(a.describe(joint, "SIB", "local")["hits"], 38)
        self.assertEqual(a.describe(joint, "A", "local")["hits"], 28)
        self.assertEqual([sum(r[k] for r in joint) for k in ("clip", "clip_extract")], [61, 68])

        def limit(k, func):
            return (
                sum(a.score(r, k, "local") if k in r["local"] else func(r["y"]) for r in pilot)
                / 10000
            )

        self.assertEqual([limit("A", min), limit("A", max)], [0.2915, 0.3335])
        self.assertEqual([limit("SIB", min), limit("SIB", max)], [0.3475, 0.3505])
        self.assertLess(limit("A", max), limit("SIB", min))

    def test_lexical_reuse_and_disjoint_turns(self):
        check = [r for r in self.words if r["subset"] == "remaining"]
        self.assertFalse(any("lex" in x for x in check))
        for label, expected in [
            ("plain", (639, 92, 53, 66, 428)),
            ("separated", (147, 17, 18, 10, 102)),
        ]:
            sample = [r for r in check if label in r]
            s = language.estimate(sample, label, 0.5, False)
            self.assertEqual(
                tuple(s[k] for k in ["n", "high_high", "high_low", "low_high", "low_low"]), expected
            )
        filtered = [r for r in check if r["t"] >= 3]
        self.assertTrue(all(r["separated"][1] == r["plain"][1] for r in filtered))

    def test_multiset_and_lexical_tie(self):
        x = language.tokenize("It's blue blue 2")
        y = language.tokenize("blue blue blue")
        self.assertAlmostEqual(language.overlap(x, y), 4 / 7)
        self.assertEqual(language.overlap(language.tokenize(""), language.tokenize("")), 0)
        self.assertEqual(
            language.lexical_pick([{"content": "abc"}, {}], ["a", "b", "c", "d"], [3, 2, 1, 0]), 3
        )

    def test_training_subset_matches_epoch_fractions(self):
        s = ROOT / "snapshots"
        meta = json.loads((s / "metadata.json").read_text())["training"]
        lengths = json.loads((s / "retained_lengths.json").read_text())
        self.assertEqual(len(lengths), 274)
        self.assertLessEqual(max(lengths), 1344)
        self.assertEqual(meta["global_step"], 35)
        self.assertEqual([x["step"] for x in meta["log_history"]], [10, 20, 30])
        for x in meta["log_history"]:
            self.assertAlmostEqual(x["epoch"], 8 * x["step"] / len(lengths))

    def test_order_mismatch_and_incomplete_rank_rejected(self):
        example = {
            "presentation_order": permute("42:test"),
            "ranking": [2, 3, 1, 0],
            "selected_idx": 2,
        }
        self.assertEqual(freeze.selected(example, "test"), 2)
        for bad in [
            dict(example, selected_idx=0),
            dict(example, ranking=[2, 2, 1, 0]),
            dict(example, presentation_order=example["presentation_order"][::-1]),
        ]:
            with self.assertRaises(ValueError):
                freeze.selected(bad, "test")

    def test_duplicate_ids_rejected_and_unicode_separator_safe(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "example.jsonl"
            row = json.dumps(dict(sample_id="X", value="a\u2028b"), ensure_ascii=False) + "\n"
            p.write_text(row * 2, encoding="utf-8")
            self.assertEqual(len(list(rows(p))), 2)
            with self.assertRaises(ValueError):
                indexed(p)

    def test_blind_labels_reversed_and_skips_ignored(self):
        key = {"one": {"x": [2, "A"], "y": [5, "B"]}, "two": {"z": [2, "B"]}}
        left = blind.decode(
            key, {"form": "one", "answers": {"x": {"choice": "A"}, "y": {"skip": True}}}
        )
        right = blind.decode(key, {"form": "two", "answers": {"z": {"choice": "B"}}})
        self.assertEqual(left, right)
        self.assertEqual(left, {2: {"choice": "profile"}})
        with self.assertRaises(ValueError):
            blind.decode(key, {"form": "one", "answers": {"x": {"action": "unknown"}}})

    def test_kappa_undefined_and_random_agreement(self):
        self.assertIsNone(blind.agreement([])["kappa"])
        self.assertIsNone(blind.agreement([("A", "A")])["kappa"])
        self.assertEqual(blind.agreement([("a", "a"), ("b", "b")])["kappa"], 1)
        self.assertEqual(
            blind.agreement([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])["kappa"], 0
        )
