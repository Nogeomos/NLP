"""Exercise released ZIP on real *input files* with synthetic outputs only. All work stays temporary."""

from pathlib import Path
import contextlib
import copy
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from unittest.mock import patch
from tokenizers import Tokenizer

base = Path(__file__).resolve().parents[1]
project = (base.parent / "private").resolve()
tokenizer = Tokenizer.from_file(
    str(project / "checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json")
)


def test():
    with tempfile.TemporaryDirectory(prefix="nlp-direct-mock-") as td:
        root = Path(td) / "NLP 中文路径 (1) ! test"
        home = root / "NLP31_Direct"
        with zipfile.ZipFile(base / "output" / "NLP31_Direct.zip") as f:
            assert len(f.namelist()) == 11 and all(
                p.startswith("NLP31_Direct/") and ".." not in p for p in f.namelist()
            )
            f.extractall(root)
        sys.path.insert(0, str(home))
        import records as rec
        import network as nn
        import analysis
        import run
        import report

        assert rec.HERE.resolve() == home.resolve()
        for path in rec.FILES.values():
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(project / path)

        def execute(*cmd):
            r = subprocess.run(
                [sys.executable, "-B", *map(str, cmd)],
                cwd=home,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, r.stderr[-390:]
            return r.stdout

        assert "Data check passed" in execute("run.py", "--check")
        assert not (home / "work").exists()
        original = rec.code_id()
        print("Archive, auto-root and full data hashes passed.", flush=True)
        state = dict(score=0, generate=0, grade=0, steps=0, run=0, halt=True)

        class Engine:
            run = {
                "gpu": "TEST ONLY",
                "precision": "bfloat16/NF4/SDPA",
                "revision": "a" * 64,
                "versions": {k: "0" for k in nn.LIBS},
            }
            max_tokens = 4000
            nparam = 3686400
            initial_sha = "b" * 64

            def __init__(self, name):
                assert name == rec.MODEL
                self.arm = "F"
                state["run"] += 1

            def encode(self, s):
                return tuple(tokenizer.encode(s, add_special_tokens=False).ids)

            def peak(self):
                return 11

            def sanity(self, example):
                self.selfcheck = 0.0

            def evaluate(self):
                pass

            def prepare(self):
                pass

            def reset(self):
                self.params = self.initial_sha
                self.arm = None

            def score(self, x, key):
                state["score"] += 1
                loss = 2 + ((x.target[1] + len(x.context(key)) + ord(self.arm)) % 11) / 10
                t = len(x.target)
                return [loss * t, loss, loss * min(8, t)]

            def train_step(self, chunk, a, k, n):
                if a == "P" and k == 10 and state["halt"]:
                    state["halt"] = False
                    raise KeyboardInterrupt()
                self.arm = a
                self.params = rec.sha([a, k])
                state["steps"] += 1
                return [k, len(chunk), nn.lr_at(k, n), 3.0, 0.5]

            def checkpoint(self, path, tag, log):
                rec.seal(path, [tag, self.arm, self.params, log])

            def resume(self, path, tag):
                t, self.arm, self.params, log = rec.opened(path)
                assert tag == t
                return log

            def export_adapter(self, path):
                path.mkdir(exist_ok=True)
                for suffix in ("adapter_model.safetensors", "adapter_config.json"):
                    (path / suffix).write_text("TEST ONLY")

            def clear(self):
                pass

        def pred(engine, context):
            assert state["grade"] == 0
            state["generate"] += 1
            return dict(
                text="UNIQUE_SYNTHETIC_TEXT_" + engine.arm + str(len(context)),
                len=9,
                cut=0,
                empty=0,
                flag=0,
            )

        def judge(engine, hist, actual, proposed):
            assert state["generate"] == 200 and "UNIQUE_SYNTHETIC_TEXT_" in proposed
            assert engine.arm == "P"
            state["grade"] += 1
            return [0, 500000, 500000, 0, 0]

        def invoke(*args):
            out = io.StringIO()
            with contextlib.ExitStack() as stack:
                for name, val in [
                    ("Qwen", Engine),
                    ("params_sha", lambda p: p),
                    ("predict", pred),
                    ("grade", judge),
                ]:
                    stack.enter_context(patch.object(run, name, val))
                stack.enter_context(contextlib.redirect_stdout(out))
                run.main(args)
            return out.getvalue()

        assert "DONE" in invoke("--limit", "2")
        assert "DONE" in execute("run.py", "--limit", "2", "--report")
        print("2-dialogue smoke, report-only mode and automatic discovery passed.", flush=True)
        assert "DONE" in invoke("--frozen")
        work = home / "work"
        frozen = report.load_zip(work / "NLP31_frozen_360.zip")
        assert frozen["n"] == 360 and frozen["phase"] == "frozen"
        assert state["steps"] == 0
        assert state["score"] == 360 * 5 - 143 + 4, state
        print("Frozen extension 2 to 360, no repeated scored cases, all 360 rows passed.", flush=True)
        try:
            invoke()
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Expected pause")
        assert state["steps"] == 66 and state["generate"] == 100
        assert not (work / "NLP31_direct_360.zip").exists()
        print("Interruption injected during P at step 10. Recovering...", flush=True)
        output = invoke()
        assert "Restored optimizer step 8 of 57" in output and "DONE" in output
        assert state["steps"] == 115 and state["grade"] == 200 and state["generate"] == 200, state
        assert state["score"] == 360 * 12 - 2 * 143 + 8, state
        assert (work / "NLP31_nll_360.zip").is_file()
        ret = work / "NLP31_direct_360.zip"
        v = report.load_zip(ret)
        assert v["n"] == 360 and len(v["intent"]) == 100 and v["code"] == original
        with zipfile.ZipFile(ret) as z:
            content = z.read("results.json")
            for bad in (
                b"UNIQUE_SYNTHETIC",
                b"/Users/",
                b"<|im_start|>",
                b"target_user_utterance",
                b"sample_id",
                str(root).encode(),
            ):
                assert bad not in content
        for change in ["extra", "nan", "lost", "dup", "grade", "reorder", "score", "train", "code"]:
            wrong = copy.deepcopy(v)
            if change == "extra":
                wrong["test"][0]["text"] = "undesired"
            if change == "nan":
                wrong["test"][0]["scores"]["PP"][0] = float("nan")
            if change == "lost":
                wrong["test"].pop()
            if change == "dup":
                wrong["test"][4] = wrong["test"][5]
            if change == "grade":
                wrong["intent"][0]["PP"]["prob"][1] = 12
            if change == "reorder":
                wrong["fits"]["P"]["order"] = "0" * 64
            if change == "score":
                wrong["test"][0]["scores"]["HH"][1] = 10000.0
            if change == "train":
                wrong["fits"]["H"]["initial"] = "e" * 64
            if change == "code":
                wrong["code"] = "b" * 64
            try:
                report.validate(wrong)
            except (ValueError, AssertionError):
                pass
            else:
                raise AssertionError(change)
        print("Return ZIP allowlist, output validation and 9 tamper checks passed.", flush=True)
        old = hashlib.sha256(ret.read_bytes()).hexdigest()
        before = state.copy()
        assert "DONE" in invoke()
        assert state == before and old == hashlib.sha256(ret.read_bytes()).hexdigest()
        assert "Analysis:" in execute("analysis.py", ret, "--out", work / "recomputed")
        folder = work / "analysis_complete_360"
        assert len(list(folder.iterdir())) == 6
        for file in folder.iterdir():
            assert file.read_bytes() == (work / "recomputed" / file.name).read_bytes(), file
        stats = rec.read(folder / "statistics.json")
        assert stats["n"] == 360 and stats["metrics"][0]["target_tokens"] == 14272
        assert len(stats["metrics"]) == 12 and len(stats["semantic"]) == 2
        clusters = analysis.make_clusters(rec.read(rec.HERE / "reference.json")["meta"], range(360))
        assert len(clusters) == 179
        print("Completed run re-entry and offline recomputation passed, 6 matching files.", flush=True)
        print("Synthetic scores only, all temporary results discarded.", flush=True)


if __name__ == "__main__":
    test()
