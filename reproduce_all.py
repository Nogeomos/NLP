#!/usr/bin/env python3
"""One-command offline verification for Group 31's three-stage NLP code repository.

Requires only Python 3.9+ standard library (no GPU, network, or third-party packages).
Verifies:
  1. Study 1 (fixed_study): recomputes 26 CSV/JSON statistics + 10 baseline table fragments & runs 25 unit tests.
  2. Study 2 (stage_study): runs 13 unit tests & verifies the allowlisted Windows GPU archive builder.
  3. Study 3 (direct_study): verifies protocol SHA-256 + 360-dialogue QLoRA/NLL results against
     results/analysis_complete_360/, runs unit tests, & verifies the Windows GPU archive builder.
  4. Privacy & repository hygiene audit across all tracked files (no personal paths, credentials, weights, or raw dialogues).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def banner(step: str) -> None:
    print(f"\n{'=' * 72}\n{step}\n{'=' * 72}")


def run_cmd(args: list[str], cwd: Path) -> None:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([PY, "-B", *args], cwd=str(cwd), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"FAILED in {cwd.relative_to(ROOT) if cwd != ROOT else '.'}: {' '.join(args)}")


def check_fixed_study() -> None:
    banner("[1/4] Verifying Study 1: fixed-candidate ranking & extractor control (fixed_study/)")
    cwd = ROOT / "fixed_study"
    run_cmd(["-m", "study.reproduce"], cwd)
    run_cmd(["-m", "unittest", "discover", "-s", "tests", "-v"], cwd)


def check_stage_study() -> None:
    banner("[2/4] Verifying Study 2: crossed generation vs. selection (stage_study/)")
    cwd = ROOT / "stage_study"
    run_cmd(["-m", "unittest", "discover", "-s", "tests", "-v"], cwd)
    out_zip = cwd / "output" / "NLP31_Stage.zip"
    out_sha = cwd / "output" / "NLP31_Stage.zip.sha256"
    existed = out_zip.exists()
    try:
        run_cmd(["release.py"], cwd)
        with ZipFile(out_zip) as zf:
            assert zf.testzip() is None and len(zf.namelist()) == 11
    finally:
        if not existed:
            out_zip.unlink(missing_ok=True)
            out_sha.unlink(missing_ok=True)
    print("PASS. Study 2 unit tests and 11-file Windows GPU package check succeeded.")


def check_direct_study() -> None:
    banner("[3/4] Verifying Study 3: paired QLoRA direct next-turn NLL & donor swap (direct_study/)")
    cwd = ROOT / "direct_study"
    archive = cwd / "results" / "NLP31_direct_360.zip"
    ref_dir = cwd / "results" / "analysis_complete_360"
    if not archive.is_file():
        raise SystemExit("Missing direct_study/results/NLP31_direct_360.zip")
    with TemporaryDirectory(prefix="nlp31-direct-check-") as tmp:
        tmp_path = Path(tmp) / "recomputed"
        run_cmd(["NLP31_Direct/analysis.py", str(archive), "--out", str(tmp_path)], cwd)
        expected = sorted(p.name for p in ref_dir.iterdir() if p.is_file())
        actual = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
        if expected != actual or len(expected) != 6:
            raise SystemExit(f"Unexpected analysis outputs: {actual} vs {expected}")
        for name in expected:
            if (tmp_path / name).read_bytes() != (ref_dir / name).read_bytes():
                raise SystemExit(f"Recomputed {name} differs from direct_study/results/analysis_complete_360/{name}")
    print("PASS. All 6 Study 3 statistical files match results/analysis_complete_360/ byte-for-byte.")
    run_cmd(["-m", "unittest", "discover", "-s", "tests", "-v"], cwd)
    out_dir = cwd / "output"
    existed = out_dir.exists()
    try:
        run_cmd(["release.py"], cwd)
        with ZipFile(out_dir / "NLP31_Direct.zip") as zf:
            assert zf.testzip() is None and len(zf.namelist()) == 11
    finally:
        if not existed and out_dir.exists():
            shutil.rmtree(out_dir)
    print("PASS. Study 3 unit tests and 11-file Windows GPU package check succeeded.")


def check_privacy_and_hygiene() -> None:
    banner("[4/4] Auditing repository files for privacy, paths, credentials & text-free invariants")
    git_dir = ROOT / ".git"
    if git_dir.exists() and shutil.which("git"):
        out = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(ROOT)).decode("utf-8")
        rel_paths = [entry for entry in out.split("\0") if entry]
    else:
        rel_paths = [
            p.relative_to(ROOT).as_posix()
            for p in sorted(ROOT.rglob("*"))
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
        ]

    forbidden_ext = {".safetensors", ".pt", ".bin", ".pth", ".ckpt", ".pem", ".key", ".html", ".pdf"}
    forbidden_dirs = {"private", "work", "checkpoints", "__pycache__", ".venv"}
    secret_re = re.compile(
        rb"(?:sk-[A-Za-z0-9_-]{18,}|(?:hf_|ghp_|gho_)[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}"
        + rb"|BEGIN [A-Z0-9 ]*"
        + rb"PRIVATE KEY)"
    )
    personal_tokens = [
        ("/" + "Users/yzy").encode(),
        ("/" + "mnt/data/").encode(),
        ("/" + "private/var/").encode(),
        (r"C:\Users" + "\\").encode(),
        (r"D:\Users" + "\\").encode(),
        ("chatgpt.com" + "/c/").encode(),
    ]
    host_user_re = re.compile(rb"/" + rb"Users/[A-Za-z0-9._-]+")
    dialogue_keys = [
        ('"target_' + 'user_utterance":').encode(),
        ('"raw_' + 'reasoning":').encode(),
        ('"source_' + 'conv_id":').encode(),
    ]
    allowlisted_jsonl_dirs = {"fixed_study/snapshots"}

    for rel in rel_paths:
        path = ROOT / rel
        parts = set(Path(rel).parts)
        if parts & forbidden_dirs:
            raise SystemExit(f"Forbidden directory in tracked path: {rel}")
        if path.suffix.lower() in forbidden_ext:
            raise SystemExit(f"Forbidden binary/document file tracked: {rel}")
        raw = path.read_bytes()
        if path.suffix.lower() != ".zip":
            if secret_re.search(raw):
                raise SystemExit(f"Credential pattern detected in {rel}")
            for tok in personal_tokens:
                if tok in raw:
                    raise SystemExit(f"Local path or session URL detected in {rel}")
            if host_user_re.search(raw):
                raise SystemExit(f"Host user path reference detected in {rel}")
        if path.suffix == ".jsonl":
            parent = Path(rel).parent.as_posix()
            if parent not in allowlisted_jsonl_dirs:
                raise SystemExit(f"Unallowlisted .jsonl file tracked: {rel}")
            for key in dialogue_keys:
                if key in raw:
                    raise SystemExit(f"Raw dialogue transcript field leaked in {rel}")

    with ZipFile(ROOT / "direct_study" / "results" / "NLP31_direct_360.zip") as zf:
        assert zf.namelist() == ["results.json"] and zf.testzip() is None
        payload = zf.read("results.json")
        for key in dialogue_keys + personal_tokens:
            if key in payload:
                raise SystemExit("Unexpected text or path inside NLP31_direct_360.zip")

    print(f"PASS. Audited {len(rel_paths)} files: 0 personal paths, 0 secrets, 0 raw transcripts, 0 weights.")


def main() -> None:
    check_fixed_study()
    check_stage_study()
    check_direct_study()
    check_privacy_and_hygiene()
    print(f"\n{'=' * 72}\nALL CHECKS PASSED. Code repository is clean and offline-reproducible.\n{'=' * 72}")


if __name__ == "__main__":
    main()
