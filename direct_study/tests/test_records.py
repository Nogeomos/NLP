"""Unit tests for pairing, splitting, resampling, sign interpretation, and redaction."""

from pathlib import Path
from tempfile import TemporaryDirectory
import math
from dataclasses import replace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Direct"))
import records as rec
import analysis as stats
import report
import run


def make(i):
    return rec.Sample(
        rec.Visible(
            f"Past turn {i}",
            f"Text user example {i}",
            (f"style {i}!", f"behavior {i}", f"goal {i}"),
            ("Words about the transcript. " * 3)[: 25 + i % 7],
            2 + i % 3,
        ),
        f"zz secret target {i}",
    )


def enc(s):
    return tuple(map(ord, s))


class DirectTest(unittest.TestCase):
    def test_invariance_and_mismatched_notes(self):
        cases = [make(i) for i in range(10)]
        visible = [s.visible for s in cases]
        groups = rec.swap_groups(visible)
        (
            ev,
            _,
        ) = rec.tokenize(cases, [], groups, enc)
        self.assertEqual(set(range(len(ev))), {t.donor for t in ev})
        altered = [replace(t, target="CHANGED TO SOMETHING ELSE") for t in cases]
        ev2, _ = rec.tokenize(altered, [], groups, enc)
        for i, (a, b) in enumerate(zip(ev, ev2)):
            self.assertNotEqual(i, a.donor)
            self.assertEqual(a.notes, b.notes)
            self.assertNotEqual(a.target, b.target)
            self.assertEqual(len(a.notes["P"]), len(a.notes["M"]))
            self.assertEqual(len(a.notes["A"]), len(a.notes["X"]))
            self.assertNotEqual(a.notes["A"], a.notes["X"])
            self.assertEqual(a.notes["A"][-6:], a.notes["X"][-6:])
            self.assertEqual(rec.bucket(a.rounds), rec.bucket(ev[a.donor].rounds))
            for k in a.notes:
                self.assertEqual(a.context(k), b.context(k))
                self.assertFalse("zz secret target" in "".join(map(chr, a.context(k))))
                self.assertEqual(a.inputs(k), a.context(k) + a.target[:-1])

    def test_cut_and_alignment(self):
        cases = [make(1), make(4)]
        a, _ = rec.tokenize(cases, [], [[0, 1]], enc)
        x = a[0]
        n = rec.CAP - len(x.context("P"))
        ok = replace(x, target=(1,) * n)
        long = replace(x, target=(1,) * (n + 1))
        self.assertEqual(rec.select([long, ok]), [1])
        self.assertLess(len(long.context("H")) + n, rec.CAP)
        self.assertEqual(len(long.target), n + 1)
        self.assertEqual(
            len(a[0].notes["P"]),
            min(len(cases[0].visible.summary), len("\n".join(cases[0].visible.profile))),
        )

    def test_statistics(self):
        meta = rec.read(rec.HERE / "reference.json")["meta"]
        parts = stats.make_clusters(meta, list(range(360)))
        self.assertEqual(len(parts), 179)
        self.assertEqual(sum(map(len, parts)), 360)
        self.assertEqual(sorted(map(len, parts))[-2:], [3, 3])
        vals = [dict(PP=1.0, HH=1.25) for _ in range(12)]
        r = stats.contrast(vals, meta, "PP", "HH", "test")
        self.assertEqual((r["gain"], r["low95"], r["high95"], r["wins"]), (0.25, 0.25, 0.25, 12))
        self.assertEqual(stats.boot({0: 1.0}), (None, None))
        vals = [dict(PA=1.0, PX=0.5) for _ in range(360)]
        row = stats.contrast(vals, meta, "PA", "PX", "test")
        self.assertEqual(row["units"], 179)
        self.assertEqual(row["gain"], -0.5)
        self.assertEqual(row["losses"], 360)
        self.assertEqual((row["low95"], row["high95"]), (-0.5, -0.5))

    def test_micro_macro_and_semantic(self):
        meta = rec.read(rec.HERE / "reference.json")["meta"]
        records = []
        labels = set(rec.FROZEN + rec.TRAINED["P"] + rec.TRAINED["H"])
        for i in range(2):
            size = meta[i][2]
            scores = {}
            for name in labels:
                nll = 1 + i - 0.25 * int(name == "PP")
                scores[name] = [size * nll, nll, min(size, 8) * nll]
            records.append(dict(i=i, scores=scores))

        def grade(a):
            return {"prob": [int(j == a) * 1000000 for j in range(5)], "flag": 0, "cut": 0, "empty": 0}

        r = stats.compare(
            dict(
                phase="complete",
                n=2,
                test=records,
                intent=[dict(HH=grade(2), PP=grade(3)) for _ in records],
                version="0",
                code="x",
            )
        )
        h = next(x for x in r["metrics"] if x["method"] == "HH")
        self.assertEqual(h["turn_nll"], 1.5)
        self.assertEqual(h["ppl"], math.exp((meta[0][2] + meta[1][2] * 2) / (meta[0][2] + meta[1][2])))
        self.assertAlmostEqual(next(x for x in r["comparisons"] if x["metric"] == "intent")["gain"], 0.25)
        self.assertEqual(r["comparisons"][0]["gain"], 0.25)
        self.assertEqual(
            next(x for x in r["comparisons"] if x["metric"] == "interaction_nll")["gain"], 0.25
        )

    def test_reject(self):
        for v in [[-1.0, 0.0, 1.0], [1, 1, 0], [1, 1, math.nan], [4, 1, 2]]:
            with self.assertRaises(ValueError):
                report.validate_score(v, 3)
        with self.assertRaises(ValueError):
            rec.parse('{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            rec.text_only("raw text <|im_end|>")
        with self.assertRaises(ValueError):
            rec.encode({"x": math.inf})
        with self.assertRaises(ValueError):
            report.check_grade(dict(len=4, empty=1, cut=0, flag=0, prob=[0, 0, 0, 0, 1000000]))
        with self.assertRaises(ValueError):
            report.validate_log([[1, 7, 0.002, 3.0, 1.0]], 454, False)

    def test_checkpoint_guard(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "s.json"
            run.persist(p, "a", {"x": 21})
            self.assertEqual(run.recover(p, "a"), {"x": 21})
            with self.assertRaises(ValueError):
                run.recover(p, "b")
            p.write_bytes(p.read_bytes().replace(b"21", b"22"))
            with self.assertRaises(ValueError):
                run.recover(p, "a")
            with run.writer(Path(temp)):
                with self.assertRaises(RuntimeError):
                    with run.writer(Path(temp)):
                        pass

    def test_input_schema(self):
        root = Path(__file__).resolve().parents[2] / "private"
        if not (root / rec.FILES["test"]).exists():
            self.skipTest("No local data.")
        records, sig = rec.load_files(root)
        self.assertEqual(sig, rec.read(rec.HERE / "reference.json")["signatures"])
        rec.audit(records)
        x = next(iter(records["train"].values()))
        y = next(iter(records["test"].values()))
        x["history"][0]["content"] = y["history"][0]["content"]
        with self.assertRaises(ValueError):
            rec.audit(records)


if __name__ == "__main__":
    unittest.main()
