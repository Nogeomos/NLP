"""Verify the submitted numerical snapshot against the original local files. No inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from . import freeze, language, wording
from .io import ROOT, corpus, require, rows
from gpu import run


def audit_splits(root: Path, dest: Path):
    """Optional. Requires Pydantic 2 and all four authorized source files."""
    sys.path.insert(0, str(ROOT / "original" / "src"))
    from profile_rerank import data_prep
    from profile_rerank.config import DataConfig, BudgetConfig
    from profile_rerank.io_utils import load_jsonl_models
    from profile_rerank.profile_extractor import export_profile_lora_sft_dataset
    from profile_rerank.schemas import DialogueSample
    from profile_rerank.evaluator import _offline_char_tfidf
    from profile_rerank.schemas import UserProfile
    from .io import KEYS

    source = root / "data" / "raw"
    files = (
        "LMSYS_ProUtt_10K_sft.json",
        "usp_eval.jsonl",
        "usp_test.jsonl",
        "usp_train_subset.jsonl",
    )
    require(
        all((source / f).is_file() and (source / f).stat().st_size > 0 for f in files),
        "All four original raw files are required for --raw",
    )

    # Use the original split code with the source location redirected, and forbid all network access.
    def local_only(repo, filename, path, max_lines=None):
        require(path.name in files and path.parent == source, "Unexpected source path")
        return path

    from unittest.mock import patch

    with (
        patch.object(data_prep, "PROJECT_ROOT", root),
        patch.object(data_prep, "download_hf_file", local_only),
    ):
        rebuilt = data_prep.prepare_all_splits(DataConfig(), dest / "splits")
    for label, f in rebuilt.items():
        require(
            list(rows(f)) == list(rows(root / "data" / "processed" / f.name)),
            label + " differs from original",
        )
    source_data = root / "data" / "processed"
    train = load_jsonl_models(source_data / "train_pool.jsonl", DialogueSample)
    teacher = {
        p.sample_id: p
        for p in load_jsonl_models(source_data / "train_teacher_profiles.jsonl", UserProfile)
    }
    made = dest / "profile_extractor_sft.jsonl"
    count = export_profile_lora_sft_dataset(
        train, teacher, BudgetConfig(max_total_words=90, max_dim_words=30), made
    )
    require(
        count == 598 and list(rows(made)) == list(rows(source_data / made.name)),
        "Training messages differ from the saved export",
    )
    print("PASS. All 598 historical SFT examples regenerated from cached teacher profiles.")
    a, b, c, _, p = corpus(root)
    notes = 0
    for sid in a:
        scores = _offline_char_tfidf([a[sid]["target_user_utterance"], *b[sid]["candidates"]])
        require(scores == c[sid]["lexical_cosines"], "Lexical mismatch")
        profile = UserProfile.model_validate(p[sid])
        for k in ["S", "I", "B", "SI", "SB", "IB", "SIB"]:
            rendered = profile.render_for_condition(KEYS[k], max_total_words=90)
            require(
                len(rendered.split()) == freeze.profile_words(p[sid], k),
                "Displayed word count differs",
            )
            notes += 1
    print(
        "PASS. Four split files,", 4 * len(a), "TF-IDF cosines and", notes, "profile lengths match."
    )


def check(root: Path, raw: bool = False):
    root = root.resolve()
    run.read_inputs(root)
    with TemporaryDirectory(prefix="nlp31-private-") as tmp:
        tmp = Path(tmp)
        freeze.create(root, tmp)
        language.extract(root, tmp)
        wording.extract(root, tmp)
        for name in ["decisions", "recurrence", "wording"]:
            f = name + ".jsonl"
            require(list(rows(tmp / f)) == list(rows(ROOT / "snapshots" / f)), f + " has changed")

        def load(path):
            return json.loads(path.read_text(encoding="utf-8"))

        actual = load(tmp / "metadata.json")
        expected = load(ROOT / "snapshots/metadata.json")
        changed = actual.pop("input_sha256") != expected.pop("input_sha256")
        require(actual == expected, "Metadata mismatch")
        if changed:
            print(
                "NOTICE. Some file bytes or filenames differ. Check line endings and cache provenance."
            )
        print("PASS. Input digests checked by the GPU runner. All three numerical snapshots match.")
        if raw:
            audit_splits(root, tmp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Original local NLP project")
    parser.add_argument(
        "--raw", action="store_true", help="Also reconstruct original splits with Pydantic 2"
    )
    a = parser.parse_args()
    check(a.root, a.raw)
