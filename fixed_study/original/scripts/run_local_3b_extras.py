"""Run two fast follow-up conditions on the local Qwen2.5-3B Reranker:
1. Teacher Profile without Style (`ablation_no_style`) -> Local Qwen2.5-3B Reranker
2. Fully Local End-to-End: Local Qwen2.5-3B QLoRA Profile -> Local Qwen2.5-3B Reranker
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from profile_rerank.config import PROJECT_ROOT, load_config
from profile_rerank.io_utils import load_jsonl_models
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.reranker import rerank_sample
from profile_rerank.schemas import CandidateSet, DialogueSample, RerankPrediction, UserProfile
from scripts.run_pilot import run_cached_stage


async def main() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "local_3b_rerank_config.yaml")
    samples = load_jsonl_models(
        PROJECT_ROOT / "data" / "processed" / "pilot_test.jsonl", DialogueSample
    )[:100]

    loc_dir = PROJECT_ROOT / "outputs" / "local_3b_rerank_v1"
    from profile_rerank.provenance import lock_run, digest

    lock_run(loc_dir, cfg, PROJECT_ROOT / "data" / "processed" / "pilot_test.jsonl")
    cands = {c.sample_id: c for c in load_jsonl_models(loc_dir / "candidates.jsonl", CandidateSet)}
    teacher_profiles = {
        p.sample_id: p for p in load_jsonl_models(loc_dir / "profiles.jsonl", UserProfile)
    }
    aux = PROJECT_ROOT / "outputs" / "lora_profile_v1" / "profiles.jsonl"
    sig_path = loc_dir / ".extras_source"
    if not aux.is_file():
        raise FileNotFoundError("Run the adapted profile extraction first.")
    sig = digest(aux)
    if sig_path.exists():
        if sig_path.read_text().strip() != sig:
            raise RuntimeError("External profiles changed. Choose a fresh local output folder.")
    else:
        if (loc_dir / "rerank_end2end_lora_full.jsonl").exists():
            raise RuntimeError("Unknown origin of previously adapted profiles.")
        sig_path.write_text(sig + "\n")
    lora_profiles = {p.sample_id: p for p in load_jsonl_models(aux, UserProfile)}

    rerank_client = UnifiedLLMClient(cfg.reranker, concurrency=4)

    # 1. Teacher ablation_no_style on Local 3B Reranker
    await run_cached_stage(
        [s for s in samples if s.sample_id in teacher_profiles],
        loc_dir / "rerank_ablation_no_style.jsonl",
        RerankPrediction,
        lambda s: rerank_sample(
            sample=s,
            candidates=cands[s.sample_id],
            condition="ablation_no_style",
            client=rerank_client,
            budget=cfg.budget,
            profile=teacher_profiles[s.sample_id],
            debias_mode="seeded_shuffle",
            seed=cfg.data.seed,
        ),
        "Local 3B Rerank [Teacher Profile - No Style]",
    )

    # 2. Fully Local End-to-End: LoRA 3B Profile -> Local 3B Reranker
    await run_cached_stage(
        [s for s in samples if s.sample_id in lora_profiles],
        loc_dir / "rerank_end2end_lora_full.jsonl",
        RerankPrediction,
        lambda s: rerank_sample(
            sample=s,
            candidates=cands[s.sample_id],
            condition="history_full_profile",
            client=rerank_client,
            budget=cfg.budget,
            profile=lora_profiles[s.sample_id],
            debias_mode="seeded_shuffle",
            seed=cfg.data.seed,
        ),
        "Fully Local End-to-End [3B QLoRA Profile -> 3B Reranker]",
    )


if __name__ == "__main__":
    asyncio.run(main())
