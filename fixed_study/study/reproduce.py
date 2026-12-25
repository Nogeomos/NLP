"""Rebuild all v1 results in an isolated directory. Does not run a model."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from . import analyze, language, wording, tables
from .io import ROOT, require


def verify_directory(actual: Path, reference: Path, extensions: set[str]) -> int:
    def names(folder):
        return {x.name for x in folder.iterdir() if x.is_file() and x.suffix in extensions}

    expected, created = names(reference), names(actual)
    require(expected and expected == created, f"Unexpected files in {actual}: {expected ^ created}")
    for name in sorted(expected):
        x = (actual / name).read_text(encoding="utf-8")
        y = (reference / name).read_text(encoding="utf-8")
        # JSON key order and platform newline conventions do not change values.
        equal = json.loads(x) == json.loads(y) if name.endswith(".json") else x == y
        require(equal, f"{name} differs from the supplied result")
    return len(created)


def rebuild(folder: Path) -> tuple[int, int]:
    src = ROOT / "snapshots"
    dest, generated = folder / "results", folder / "paper" / "generated"
    require(not folder.exists() or not any(folder.iterdir()), "Choose an empty output directory.")
    analyze.build(src, dest)
    language.analyze(src, dest)
    wording.analyze(src, dest)
    tables.main(dest, generated)
    n = verify_directory(dest, ROOT / "results", {".json", ".csv"})
    t = verify_directory(generated, ROOT / "paper" / "generated", {".tex"})
    print(f"PASS. {n} result files and {t} LaTeX fragments match the submission.")
    print("This check starts from saved predictions and judgments. It does not regenerate them.")
    return n, t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep the regenerated files in an empty location")
    args = parser.parse_args()
    if args.out:
        rebuild(args.out.resolve())
    else:
        with TemporaryDirectory(prefix="nlp31-") as tmp:
            rebuild(Path(tmp))


if __name__ == "__main__":
    main()
