"""Copy shared cached evaluation artifacts (candidates, judge_evals, summaries, baselines) across experiment dirs."""

from __future__ import annotations

import shutil
import json
from profile_rerank.provenance import digest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs" / "pilot_v1"


def main() -> None:
    lora_dir = ROOT / "outputs" / "lora_profile_v1"
    lora_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "candidates.jsonl",
        "judge_evals.jsonl",
        "summaries.jsonl",
        "rerank_history_only.jsonl",
        "rerank_history_summary.jsonl",
    ):
        src_f = SRC / fname
        dst_f = lora_dir / fname
        if not src_f.exists():
            raise FileNotFoundError(src_f)
        if dst_f.exists() and dst_f.read_bytes() != src_f.read_bytes():
            raise RuntimeError(f"Different cached inputs. Use a fresh output folder: {dst_f}")
        if not dst_f.exists():
            shutil.copy2(src_f, dst_f)
            print(f"[copied] {fname} -> {lora_dir.name}/")

    copied = (
        "candidates.jsonl",
        "judge_evals.jsonl",
        "summaries.jsonl",
        "rerank_history_only.jsonl",
        "rerank_history_summary.jsonl",
    )
    (lora_dir / ".imported").write_text(json.dumps({k: digest(SRC / k) for k in copied}))
    local_rerank_dir = ROOT / "outputs" / "local_3b_rerank_v1"
    local_rerank_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("candidates.jsonl", "judge_evals.jsonl", "summaries.jsonl", "profiles.jsonl"):
        src_f = SRC / fname
        dst_f = local_rerank_dir / fname
        if not src_f.exists():
            raise FileNotFoundError(src_f)
        if dst_f.exists() and dst_f.read_bytes() != src_f.read_bytes():
            raise RuntimeError(f"Different cached inputs. Use a fresh output folder: {dst_f}")
        if not dst_f.exists():
            shutil.copy2(src_f, dst_f)
            print(f"[copied] {fname} -> {local_rerank_dir.name}/")

    copied = ("candidates.jsonl", "judge_evals.jsonl", "summaries.jsonl", "profiles.jsonl")
    (local_rerank_dir / ".imported").write_text(json.dumps({k: digest(SRC / k) for k in copied}))


if __name__ == "__main__":
    main()
