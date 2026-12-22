"""Distill Evidence-Grounded Teacher Profiles on `train_pool.jsonl` to create QLoRA SFT training data."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rich.console import Console

from profile_rerank.config import PROJECT_ROOT, load_config
from profile_rerank.io_utils import load_jsonl_models
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.profile_extractor import (
    export_profile_lora_sft_dataset,
    extract_profile_for_sample,
)
from profile_rerank.schemas import DialogueSample, UserProfile
from scripts.run_pilot import run_cached_stage

console = Console()


async def _run(config_path: Path, max_samples: int) -> None:
    cfg = load_config(config_path)
    train_pool_path = PROJECT_ROOT / "data" / "processed" / "train_pool.jsonl"
    samples = load_jsonl_models(train_pool_path, DialogueSample)[:max_samples]
    if not samples:
        raise RuntimeError(
            f"Missing {train_pool_path}. Run `uv run python scripts/prepare_data.py` first."
        )

    cache_path = PROJECT_ROOT / "data" / "processed" / "train_teacher_profiles.jsonl"
    sft_out_path = PROJECT_ROOT / "data" / "processed" / "profile_extractor_sft.jsonl"

    from profile_rerank.provenance import lock_run

    lock_run(cache_path.parent, cfg, train_pool_path, stage="distill")
    client = UnifiedLLMClient(cfg.profile_extractor, concurrency=cfg.rerank_settings.concurrency)
    profiles = await run_cached_stage(
        samples,
        cache_path,
        UserProfile,
        lambda s: extract_profile_for_sample(s, client, cfg.budget),
        "Distilling Teacher Evidence-Grounded Profiles",
    )
    count = export_profile_lora_sft_dataset(samples, profiles, cfg.budget, sft_out_path)
    console.print(f"[bold green]Exported {count} SFT samples to {sft_out_path}[/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LoRA SFT dataset for the Profile Extractor."
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "pilot_config.yaml"
    )
    parser.add_argument("--max-samples", type=int, default=1200)
    args = parser.parse_args()
    asyncio.run(_run(args.config, args.max_samples))


if __name__ == "__main__":
    main()
