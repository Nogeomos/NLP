"""Full fresh-package smoke test. No weights, network, or retained sample text."""

import contextlib
import hashlib
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

BASE = Path(__file__).resolve().parents[1]
HOME = BASE / "output" / "NLP31_Stage.zip"


def execute(root):
    root = root.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "NLP 中文 trial (1)!"
        project.mkdir()
        with zipfile.ZipFile(HOME) as z:
            assert z.testzip() is None and len(z.namelist()) == 11
            assert all(
                x.startswith("NLP31_Stage/") and ".." not in x and "\\" not in x for x in z.namelist()
            )
            z.extractall(project)
        pkg = project / "NLP31_Stage"
        sys.path.insert(0, str(pkg))
        import data as d
        import report as rep
        import run
        import gpu
        import review
        from predict import LETTERS, DIGITS

        assert Path(run.__file__).resolve().parent == pkg.resolve()
        sign = d.study_id()
        assert sign == d.sha(
            {f: d.digest((BASE / "NLP31_Stage" / f).read_text(encoding="utf-8-sig")) for f in d.CODE}
        )
        for path in d.FILES:
            p = project / path
            p.parent.mkdir(exist_ok=True, parents=True)
            # Temporary read-only inputs are symlinks to existing files, never packaged.
            p.symlink_to(root / path)

        def call(*args):
            proc = subprocess.run(
                [sys.executable, "-B", *map(str, args)],
                cwd=pkg,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stderr[-320:]
            return proc.stdout

        assert "CHECK OK" in call("run.py", "--check")
        assert not (pkg / "work").exists()
        print("Extract, exact protocol, automatic input discovery and read-only check passed.", flush=True)

        class Fake:
            run = {
                "versions": {k: "0.0" for k in gpu.LIBS},
                "precision": "torch.float16",
                "gpu": "TEST ONLY",
                "revision": "1" * 64,
            }
            calls = 0

            def __init__(self, name):
                assert name == d.MODEL

            def generate(self, msgs, cap):
                Fake.calls += 1
                return "Synthetic " + d.sha(msgs)[:15], 9, False

            def tokens(self, text):
                return len(text.split()) + 5

            def prob(self, msgs, alphabet):
                Fake.calls += 1
                assert alphabet in (LETTERS, DIGITS)
                x = random.Random(int(d.sha(msgs), 16)).sample(range(1, 85), len(alphabet))
                return [x0 / sum(x) for x0 in x]

        def simulate(*args):
            output = io.StringIO()
            with (
                patch.object(run, "Qwen", Fake),
                patch.object(sys, "argv", ["run.py", *args]),
                contextlib.redirect_stdout(output),
            ):
                run.main()
            return output.getvalue()

        assert "DIAGNOSTIC ONLY" in simulate("--limit", "2")
        assert Fake.calls == 128
        assert "DIAGNOSTIC ONLY" in call("run.py", "--report")
        assert (pkg / "work" / "PARTIAL_to_100.zip").exists()
        assert "DONE" in simulate()
        assert Fake.calls == 6400
        print(
            "Simulated calls: 2→100 = 6,400 total, no repeat work, no models. Testing offline CLI.",
            flush=True,
        )
        path = pkg / "work" / "NLP31_stage_100.zip"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        payload = rep.load_zip(path)
        assert len(payload["rows"]) == 100 and payload["run"]["gpu"] == "TEST ONLY"
        assert "DONE" in call("run.py", "--report")
        assert before == hashlib.sha256(path.read_bytes()).hexdigest()
        assert "Validated 100/100" in call("analysis.py", path, "--out", "offline")
        a = pkg / "work" / "analysis_100" / "pilot_100"
        b = pkg / "offline" / "pilot_100"
        assert len(list(a.iterdir())) == 7
        assert all((b / p.name).read_bytes() == p.read_bytes() for p in a.iterdir())
        assert "Local only" in call("review.py")
        html = (pkg / "work" / "private" / "review_local.html").read_text(encoding="utf8")
        assert (
            html.count("<section>") == 20 and html.count("<script>") == 1 and html.count("</script>") == 1
        )
        js = html.split("<script>")[1].split("</script>")[0]
        (pkg / "check_js.js").write_text(js, encoding="utf8")
        subprocess.run(["node", "--check", "check_js.js"], check=True, cwd=pkg)
        subprocess.run(["node", str(BASE / "tests" / "review_ui.cjs"), "check_js.js"], check=True, cwd=pkg)
        jobs, tag = review.plan(payload)
        for i in range(2):
            ratings = {"task": tag, "scores": [[i + 2] * len(j[2]) for j in jobs]}
            d.save(pkg / f"reviewer{i}.json", ratings)
        assert "Saved" in call("review.py", "--scores", "reviewer0.json", "reviewer1.json")
        assert d.read(pkg / "work" / "review_summary.json")["raters"] == 2
        print(
            "Fresh ZIP: 100-case analysis identical across replay, all seven tables checked, blind form and two score files verified.",
            flush=True,
        )
        assert "DONE" in simulate("--limit", "360")
        assert Fake.calls == 360 * 64
        ext = pkg / "work" / "analysis_360"
        assert all((ext / "pilot_100" / p.name).read_bytes() == p.read_bytes() for p in a.iterdir())
        assert d.read(ext / "extension_260" / "diagnostics.json")["n"] == 260
        assert d.read(ext / "pooled_360" / "diagnostics.json")["n"] == 360
        assert len(rep.load_zip(pkg / "work" / "NLP31_stage_360.zip")["rows"]) == 360
        assert before == hashlib.sha256(path.read_bytes()).hexdigest()
        d.load(root)
        print(
            "Fresh ZIP: 100→360 extension reused all pilot results. Inputs unchanged. Synthetic files will be removed with test temp directory.",
            flush=True,
        )
    print("PASS. No GPU results generated or retained.")


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
