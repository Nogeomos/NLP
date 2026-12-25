"""Synthetic tests only. No model inference. No dialogue files or results are sent anywhere."""

import contextlib
from copy import deepcopy
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Stage"))
import analysis as an
import data as d
import gpu
import predict as pred
import report
import review
import run

REF = d.reference()["cases"]
SIGN = d.study_id()
DEMO = {
    "gpu": "TEST ONLY",
    "versions": {k: "0" for k in gpu.LIBS},
    "precision": "torch.bfloat16",
    "revision": "0" * 64,
}
CANARY = "PRIVATE_target_9373"
CAND = "OLD_candidate_only"
NOTE = "NoteSecret"
HIST = "HistoricDialogText"
ATTACK = '<script>confirm("bad")</script>'


def corpus(n=2):
    prefixes = [
        d.Prefix(
            f"{HIST}-{i} {ATTACK}",
            {"H": "", "P": NOTE + " profile", "M": NOTE + " summary"},
            REF[i]["order"],
        )
        for i in range(n)
    ]
    held = [d.Held(f"{CANARY}-{i} {ATTACK}", tuple(f"{CAND}:{j}" for j in range(4))) for i in range(n)]
    return prefixes, held, REF


class Stub:
    run = DEMO

    def __init__(self, stop=None, mode="normal"):
        self.calls = []
        self.stop = stop
        self.mode = mode

    def trace(self, kind, msgs):
        if len(self.calls) == self.stop:
            raise KeyboardInterrupt()
        txt = msgs[1]["content"]
        assert HIST in txt
        if kind != "judge":
            assert CANARY not in txt and CAND not in txt
        else:
            assert CANARY in txt and NOTE not in txt
            assert "[Supplemental notes]" not in txt
            assert "[Candidates]" not in txt
        self.calls.append((kind, d.sha(msgs)))
        return int(d.sha(msgs)[:12], 16)

    def generate(self, msgs, cap):
        assert cap == 80
        h = self.trace("gen", msgs)
        if self.mode == "dup":
            return "User: Same", 2, False
        if self.mode == "blank":
            return "", 1, False
        if self.mode == "cap":
            return 'User: "' + str(h) + '"', cap, True
        return 'User: "Generated-Q-' + str(h) + '"', 6, False

    def prob(self, msgs, alphabet):
        h = self.trace("rank" if alphabet == "ABCD" else "judge", msgs)
        scores = random.Random(h).sample(range(2, 100), len(alphabet))
        return [x / sum(scores) for x in scores]

    def tokens(self, note):
        return len(note)


def mock_row(i):
    p = random.Random(i + 1)

    def probabilities(n):
        xs = p.sample(range(1, 70), n)
        return pred.quantize([x / sum(xs) for x in xs])

    return {
        "i": i,
        "id": REF[i]["id"],
        "words": REF[i]["words"],
        "note_tokens": [50, 60],
        "lengths": [20] * 12,
        "cut": [0] * 12,
        "flag": [0] * 12,
        "identity": list(range(1, 17)),
        "rank": {k: [probabilities(4) for _ in range(4)] for k in d.CELLS},
        "grades": [probabilities(5) for _ in range(16)],
        "overlap": list(range(16)),
    }


def do(folder, engine=None, n=2, items=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return run.execute(folder, items or corpus(n), n, SIGN, engine)


class Temporary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.d = self.tmp / "NLP 中文 (trial) !" / "work"


class Core(Temporary):
    def test_parse_and_words(self):
        self.assertEqual(pred.parse_output(' User: "Try it" ', 5, False)["text"], "Try it")
        self.assertTrue(pred.parse_output("1. hello\n2. hi", 6, False)["flag"])
        self.assertFalse(pred.parse_output("工具呢？", 2, False)["flag"])
        self.assertEqual(pred.parse_output("用户：", 3, False)["text"], "")
        p = {k: {"summary": " ".join([k] * 50), "has_sufficient_evidence": True} for k in d.DIMS}
        p[d.DIMS[1]]["has_sufficient_evidence"] = False
        for n in (3, 20, 48, 76):
            aux = d.notes(p, "test " * n)
            self.assertEqual(len(aux["P"].split()), len(aux["M"].split()))
            self.assertIn("No", aux["P"])
            self.assertEqual(aux["H"], "")
            self.assertLessEqual(len(aux["P"].split()), 60)

    def test_rotation_mapping(self):
        order = [1, 2, 3, 0]
        vectors = []
        for perm in d.rotations(order):
            vectors.append([d.SCALE if ix == 3 else 0 for ix in perm])
        self.assertEqual(pred.selection(vectors, order), (3, [3] * 4, [0, 0, 0, 4000000]))
        left = [[d.SCALE, 0, 0, 0]] * 4
        self.assertEqual(pred.selection(left, order), (1, order, [d.SCALE] * 4))
        with self.assertRaises(ValueError):
            pred.quantize([0.25, -0.2, 0.7, 0.25])
        with self.assertRaises(ValueError):
            pred.quantize([0.25, float("nan"), 0.25, 0.25])
        self.assertEqual(sum(pred.quantize([1 / 3, 1 / 3, 1 / 3, 0])), d.SCALE)
        self.assertEqual(pred.grade([0, 0, 0, 0, d.SCALE]), 1)
        self.assertEqual(pred.grade([d.SCALE, 0, 0, 0, 0]), 0)
        self.assertEqual(pred.grade([200000] * 5), 0.5)
        self.assertEqual(pred.overlap("介绍 Code", "CODE 介绍！"), d.SCALE)
        self.assertEqual(pred.overlap("abc", ""), 0)

    def test_phase_boundaries(self):
        motor = Stub()
        path, rows = do(self.d, motor)
        self.assertEqual(len(motor.calls), 128)
        for i in (0, 64):
            self.assertEqual(
                [t for t, _ in motor.calls[i : i + 64]], ["gen"] * 12 + ["rank"] * 36 + ["judge"] * 16
            )
        self.assertEqual(len(rows), 2)
        payload = report.load_zip(path, diagnostic=True)
        self.assertTrue(payload["complete"])
        with self.assertRaises(ValueError):
            report.load_zip(path)
        with zipfile.ZipFile(path) as z:
            self.assertEqual(z.namelist(), ["results.json"])
            s = z.read("results.json").decode()
            for raw in (CANARY, NOTE, CAND, HIST, ATTACK, "Generated-Q-", str(self.tmp)):
                self.assertNotIn(raw, s)
        self.assertEqual(do(self.d, None)[1], rows)
        motor2 = Stub()
        self.assertEqual(do(self.d, motor2)[1], rows)
        self.assertEqual(motor2.calls, [])
        changed = corpus()
        changed[1][0] = d.Held("REPLACED " + CANARY, changed[1][0].previous)
        with self.assertRaisesRegex(ValueError, "Changed input"):
            do(self.d, Stub(), items=changed)
        new = Stub()
        q = do(self.tmp / "diff", new, items=changed)[1]
        self.assertEqual(q[0]["rank"], rows[0]["rank"])
        self.assertNotEqual(q[0]["grades"], rows[0]["grades"])
        self.assertEqual(new.calls[:48], motor.calls[:48])

    def test_interrupt_every_phase(self):
        baseline = Stub()
        good, rows = do(self.d, baseline)
        for count in (0, 3, 26, 48, 61, 64, 71, 121, 127):
            folder = self.tmp / str(count)
            interrupted = Stub(stop=count)
            with self.assertRaises(KeyboardInterrupt):
                do(folder, interrupted)
            self.assertFalse((folder / "SMOKE_2.zip").exists())
            if count >= 64:
                part = report.load_zip(folder / "PARTIAL_to_2.zip", diagnostic=True)
                self.assertFalse(part["complete"])
                self.assertEqual(part["rows"], rows[:1])
            resumed = Stub()
            path, again = do(folder, resumed)
            self.assertEqual(interrupted.calls + resumed.calls, baseline.calls)
            self.assertEqual(rows, again)
            self.assertEqual(good.read_bytes(), path.read_bytes())

    def test_bad_state_or_environment_fails(self):
        do(self.d, Stub())
        s = run.state_path(self.d, 0)
        data = d.read(s)
        data["value"]["lock"] = "broken"
        d.save(s, data)
        with self.assertRaisesRegex(ValueError, "Interrupted or changed state"):
            do(self.d, Stub())
        run.store(s, data["value"])
        with self.assertRaisesRegex(ValueError, "Changed predictions"):
            do(self.d, Stub())
        with self.assertRaisesRegex(ValueError, "Model, GPU"):
            run.manifest(self.d, SIGN, {**DEMO, "gpu": "different"})
        with self.assertRaisesRegex(ValueError, "Package changed"):
            run.manifest(self.d, "changed")
        with run.writer(self.tmp / "lock"):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with run.writer(self.tmp / "lock"):
                    pass

    def test_empty_duplicates_caps(self):
        for mode, calls, count in [("blank", 52, 0), ("dup", 53, 1), ("cap", 64, 4)]:
            motor = Stub(mode=mode)
            _, rows = do(self.tmp / mode, motor)
            self.assertEqual(len(motor.calls), calls * 2)
            for i, row in enumerate(rows):
                m = an.measure(row, REF[i])
                self.assertEqual(m["distinct_H"], count)
                if mode == "blank":
                    self.assertEqual(m["HH"], 0)
                    self.assertEqual(m["PP"], 0)
                    self.assertTrue(report.health(rows))
                if mode == "dup":
                    self.assertEqual(m["primary_switch"], 0)
                    self.assertEqual(m["different_votes_HH"], 0)
                    self.assertEqual(m["same_order_PM_H"], 0)
                    self.assertEqual(m["rotation_PM_H"], 0)
                if mode == "cap":
                    self.assertEqual(m["clip_M"], 1)
                    self.assertTrue(report.health(rows))

    def test_fresh_input_and_bad_hash(self):
        self.assertEqual(len(REF), 360)
        self.assertEqual(len(set(m["id"] for m in REF)), 360)
        self.assertEqual(round(sum(r["words"] for r in REF[:100]) / 100, 2), 46.14)
        root = self.tmp / "input"
        (root / d.PREFIX).parent.mkdir(parents=True)
        with (root / d.PREFIX).open("w") as f:
            for n in range(360):
                print(d.encode({"sample_id": str(n)}), file=f)
        self.assertEqual(d.choose_root(root), root.resolve())
        with self.assertRaisesRegex(ValueError, "Changed input"):
            d.load(root)
        with self.assertRaises(ValueError):
            d.parse('{"dup":1,"dup":2}')

    def test_zip_tamper_and_whitelist(self):
        rows = [mock_row(i) for i in range(2)]
        original = report.assembly(rows, DEMO, 2, SIGN)

        def mutate(path, value):
            obj = deepcopy(original)
            cur = obj["payload"]
            for step in path[:-1]:
                cur = cur[step]
            cur[path[-1]] = value
            obj["checksum"] = d.sha(obj["payload"])
            with self.assertRaises(ValueError):
                report.validate(obj, diagnostic=True)

        for field, value in [
            (["source"], "some-other-protocol"),
            (["n"], 3),
            (["run", "user"], "private"),
            (["run", "gpu"], "D:\\Local"),
            (["rows", 1, "id"], REF[0]["id"]),
            (["rows", 0, "words"], 1),
            (["rows", 0, "rank", "PP", 0, 0], 0),
            (["rows", 0, "rank", "MP"], []),
            (["rows", 0, "lengths", 1], 81),
            (["rows", 0, "grades", 1, 2], -1),
            (["rows", 0, "identity", 0], 2),
            (["rows", 0, "identity", 15], 0),
            (["rows", 0, "overlap", 0], False),
            (["rows", 0, "text"], "never include this"),
            (["rows", 0, "cut", 1], 1),
        ]:
            mutate(field, value)
        original["checksum"] = "a"
        with self.assertRaisesRegex(ValueError, "checksum"):
            report.validate(original, diagnostic=True)
        with zipfile.ZipFile(self.tmp / "bad.zip", "w") as z:
            z.writestr("results.json", "{}")
            z.writestr("extra.txt", "unsafe")
        with self.assertRaisesRegex(ValueError, "only results"):
            report.load_zip(self.tmp / "bad.zip")

    def test_metrics_and_bridge_perfect_and_reversed(self):
        row = mock_row(0)
        ref = deepcopy(REF)
        ref[0]["old"] = [0, 25, 50, 100]

        def onehot(k):
            return [int(i == k) * d.SCALE for i in range(5)]

        row["grades"][-4:] = [onehot(k) for k in (0, 1, 2, 4)]
        stats, _ = an.bridge([row], ref)
        self.assertEqual(stats["pair_agreement"], 1.0)
        self.assertEqual(stats["mae"], 0)
        self.assertEqual(stats["top_agreement"], 1)
        self.assertEqual(stats["top_uniform"], 0.25)
        row["grades"][-4:] = list(reversed(row["grades"][-4:]))
        stats, _ = an.bridge([row], ref)
        self.assertEqual(stats["pair_macro"], 0)
        self.assertEqual(stats["top_agreement"], 0)
        row["grades"][-4:] = [onehot(2)] * 4
        stats, _ = an.bridge([row], ref)
        self.assertEqual(stats["pair_agreement"], 0.5)
        self.assertEqual(stats["top_agreement"], 0.25)
        ref[0]["old"] = [25] * 4
        self.assertIsNone(an.bridge([row], ref)[0]["pair_macro_ci"])
        row["grades"][:4] = [onehot(k) for k in (3, 1, 0, 4)]
        row["grades"][8:12] = [onehot(k) for k in (1, 2, 4, 3)]
        for k, index in [("HH", 1), ("PH", 2), ("HP", 0), ("PP", 1)]:
            row["rank"][k] = [[int(v == index) * d.SCALE for v in o] for o in d.rotations(ref[0]["order"])]
        out = an.measure(row, ref[0])
        self.assertEqual(out["stage_primary"], 0.25)
        self.assertEqual(out["profile_generation"], 0.75)
        self.assertEqual(out["profile_interaction"], -1)
        self.assertEqual(out["R_PH"], 0)
        self.assertEqual(out["O_H"], 1)
        self.assertEqual(out["F_H"], 0.75)
        self.assertEqual(out["U_P"], 0.625)
        self.assertEqual(out["recovered_best_PH"], 1)
        self.assertEqual(out["gain_PH"], 1)
        self.assertEqual(out["lost_best_HH"], 0)
        self.assertEqual(out["loss_HH"], 1)
        row["grades"][0] = onehot(4)
        out = an.measure(row, ref[0])
        self.assertEqual(out["lost_best_HH"], 1)
        self.assertEqual(out["lost_best_HP"], 0)
        self.assertEqual(out["first_best_H"], 1)
        self.assertEqual(an.interval([0.25] * 10), (0.25, 0.25))
        self.assertEqual(an.interval([1, -1] * 8), an.interval([1, -1] * 8))

    def test_analysis_extension_and_blinding(self):
        rows = [mock_row(i) for i in range(360)]
        file = report.export(self.d, rows, DEMO, 360, SIGN, REF)
        payload = report.load_zip(file)
        jobs, task = review.plan(payload)
        self.assertEqual(len({i for i, _, _ in jobs}), 20)
        self.assertTrue(all(i < 100 for i, _, _ in jobs))
        self.assertEqual((jobs, task), review.plan({**payload, "rows": rows[:100]}))
        ans = {"task": task, "scores": [[4] * len(x[2]) for x in jobs]}
        low = {"task": task, "scores": [[0] * len(x[2]) for x in jobs]}
        result = review.summarize(payload, [ans, low])
        self.assertEqual(result["exact_agreement"], 0)
        self.assertEqual(result["abs_grade_difference"], 4)
        self.assertEqual(result["human"]["means"]["PH"], 0.5)
        self.assertEqual(result["human"]["PH-HP"], 0)
        ans["scores"][0][0] = None
        with self.assertRaises(ValueError):
            review.decode_scores(payload, ans)
        with (
            patch.object(an, "interval", lambda deltas: (min(deltas), max(deltas))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            an.analyze(file, self.tmp / "analysis")
        for fmt, n in [("extension_260", 260), ("pilot_100", 100), ("pooled_360", 360)]:
            folder = self.tmp / "analysis" / fmt
            self.assertEqual(d.read(folder / "diagnostics.json")["n"], n)
            self.assertEqual(len((folder / "per_case.csv").read_text().splitlines()), n + 1)
            self.assertNotIn("TEST ONLY", (folder / "summary.md").read_text())
            self.assertEqual(len((folder / "cells.csv").read_text().splitlines()), 10)

    def test_review_html_escaped(self):
        c = corpus(100)
        rows = [mock_row(i) for i in range(100)]
        payload = report.assembly(rows, DEMO, 100, SIGN)["payload"]
        settings = run.manifest(self.d, SIGN, DEMO)
        for i, _, _ in review.plan(payload)[0]:
            cache = run.Cache(self.d, settings, i, REF[i], Stub())
            rows[i] = pred.process(i, REF[i], c[0][i], c[1][i], cache)[0]
        with patch.object(review, "load", return_value=c), contextlib.redirect_stdout(io.StringIO()):
            path = review.make_form(payload, Path("."), self.d)
        content = path.read_text()
        self.assertNotIn(ATTACK, content)
        self.assertIn("&lt;script&gt;", content)
        self.assertNotIn(NOTE, content)
        self.assertNotIn("TASK_PLACEHOLDER", content)
        self.assertEqual(content.count("<section>"), 20)
        self.assertNotIn('="http', content)
        self.assertIn("connect-src 'none'", content)


if __name__ == "__main__":
    unittest.main()
