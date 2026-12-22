"""End-to-end resumable Pilot & Ablation runner for Profile-Assisted ProUtt Candidate Reranking."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Awaitable, Callable, TypeVar
from pydantic import BaseModel
from rich.console import Console
from tqdm import tqdm

from profile_rerank.candidate_gen import generate_candidates_for_sample
from profile_rerank.config import PROJECT_ROOT, ExperimentConfig, load_config
from profile_rerank.evaluator import judge_candidates_for_sample
from profile_rerank.provenance import lock_run
from profile_rerank.io_utils import append_jsonl_model, load_jsonl_models
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.profile_extractor import (
    extract_profile_for_sample,
    summarize_history_for_sample,
)
from profile_rerank.reranker import rerank_sample
from profile_rerank.schemas import (
    ALL_CONDITIONS,
    CORE_PILOT_CONDITIONS,
    CandidateJudgeEval,
    CandidateSet,
    ContentSummary,
    DialogueSample,
    RerankCondition,
    RerankPrediction,
    UserProfile,
)

console = Console()
M = TypeVar("M", bound=BaseModel)


async def run_cached_stage(
    samples: list[DialogueSample],
    cache_path: Path,
    model_cls: type[M],
    worker_fn: Callable[[DialogueSample], Awaitable[M]],
    desc: str,
) -> dict[str, M]:
    """Run an async stage over `samples` with incremental JSONL caching so interrupted runs resume cleanly."""
    existing = {
        getattr(item, "sample_id"): item for item in load_jsonl_models(cache_path, model_cls)
    }
    todo = [s for s in samples if s.sample_id not in existing]
    if not todo:
        console.print(
            f"[green][cached][/green] {desc}: all {len(samples)} items loaded from {cache_path.name}"
        )
        return existing

    console.print(f"[cyan][run][/cyan] {desc}: {len(todo)} remaining (cached={len(existing)})")
    write_lock = asyncio.Lock()
    failures: list[tuple[str, str]] = []

    async def _one(s: DialogueSample, pbar: tqdm) -> None:
        try:
            res = await worker_fn(s)
            async with write_lock:
                append_jsonl_model(cache_path, res)
                existing[s.sample_id] = res
        except Exception as exc:
            failures.append((s.sample_id, str(exc)))
        finally:
            pbar.update(1)

    with tqdm(total=len(todo), desc=desc) as pbar:
        await asyncio.gather(*(_one(s, pbar) for s in todo))

    if failures:
        console.print(
            f"[yellow][warn][/yellow] {desc}: {len(failures)} samples failed (re-run command to retry). First error: {failures[0]}"
        )
    return existing


async def run_pipeline(
    cfg: ExperimentConfig,
    split_file: Path,
    stage: str,
    limit: int | None,
    conditions_override: list[RerankCondition] | None,
) -> None:
    out_dir = PROJECT_ROOT / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    lock_run(out_dir, cfg, split_file)
    all_samples = load_jsonl_models(split_file, DialogueSample)
    if not all_samples:
        raise RuntimeError(
            f"No samples found at {split_file}. Run `uv run python scripts/prepare_data.py` first."
        )
    samples = all_samples[:limit] if limit else all_samples
    console.print(
        f"[bold]Experiment:[/bold] {cfg.experiment_name} | Samples: {len(samples)} | Out: {out_dir}"
    )

    cand_path = out_dir / "candidates.jsonl"
    judge_path = out_dir / "judge_evals.jsonl"
    prof_path = out_dir / "profiles.jsonl"
    sum_path = out_dir / "summaries.jsonl"

    # 1. ProUtt 4-Candidate Generation
    if stage in {"all", "candidates"}:
        cand_client = UnifiedLLMClient(
            cfg.candidate_generator, concurrency=cfg.rerank_settings.concurrency
        )
        cands = await run_cached_stage(
            samples,
            cand_path,
            CandidateSet,
            lambda s: generate_candidates_for_sample(s, cand_client),
            "Step 1: ProUtt 4-Candidate Generation",
        )
    else:
        cands = {c.sample_id: c for c in load_jsonl_models(cand_path, CandidateSet)}

    # 2. Pre-score all 4 candidates once per sample (reusable across ALL reranking conditions!)
    if stage in {"all", "judge"}:
        judge_client = UnifiedLLMClient(cfg.judge, concurrency=cfg.rerank_settings.concurrency)
        ready_for_judge = [s for s in samples if s.sample_id in cands]
        await run_cached_stage(
            ready_for_judge,
            judge_path,
            CandidateJudgeEval,
            lambda s: judge_candidates_for_sample(s, cands[s.sample_id], judge_client),
            "Step 2a: Judge 4 Candidates (Oracle/Random Bounds)",
        )

    # 3. Evidence-Grounded 3-Dim User Profile Extraction
    if stage in {"all", "profiles"}:
        prof_client = UnifiedLLMClient(
            cfg.profile_extractor, concurrency=cfg.rerank_settings.concurrency
        )
        profiles = await run_cached_stage(
            samples,
            prof_path,
            UserProfile,
            lambda s: extract_profile_for_sample(s, prof_client, cfg.budget),
            "Step 2b: Evidence-Grounded Profile Extraction",
        )
    else:
        profiles = {p.sample_id: p for p in load_jsonl_models(prof_path, UserProfile)}

    # 4. Content Summary Generation
    if stage in {"all", "summaries"}:
        sum_client = UnifiedLLMClient(cfg.summarizer, concurrency=cfg.rerank_settings.concurrency)
        summaries = await run_cached_stage(
            samples,
            sum_path,
            ContentSummary,
            lambda s: summarize_history_for_sample(s, sum_client, cfg.budget),
            "Step 2c: Content Summary",
        )
    else:
        summaries = {s.sample_id: s for s in load_jsonl_models(sum_path, ContentSummary)}

    # 5. Shuffled Candidate Reranking across Experimental & Ablation Conditions
    active_conditions: list[RerankCondition] = (
        conditions_override
        if conditions_override
        else (ALL_CONDITIONS if cfg.rerank_settings.run_all_ablations else CORE_PILOT_CONDITIONS)
    )
    preds_by_cond: dict[str, dict[str, RerankPrediction]] = {}

    if stage in {"all", "rerank"}:
        rerank_client = UnifiedLLMClient(cfg.reranker, concurrency=cfg.rerank_settings.concurrency)
        for cond in active_conditions:
            cond_path = out_dir / f"rerank_{cond}.jsonl"
            eligible = [
                s
                for s in samples
                if s.sample_id in cands
                and (cond != "history_summary" or s.sample_id in summaries)
                and (cond in {"history_only", "history_summary"} or s.sample_id in profiles)
            ]
            preds_by_cond[cond] = await run_cached_stage(
                eligible,
                cond_path,
                RerankPrediction,
                lambda s, _c=cond: rerank_sample(
                    sample=s,
                    candidates=cands[s.sample_id],
                    condition=_c,
                    client=rerank_client,
                    budget=cfg.budget,
                    summary=summaries.get(s.sample_id),
                    profile=profiles.get(s.sample_id),
                    debias_mode=cfg.rerank_settings.debias_mode,
                    seed=cfg.data.seed,
                ),
                f"Step 3: Rerank [{cond}]",
            )
    else:
        for cond in active_conditions:
            cond_path = out_dir / f"rerank_{cond}.jsonl"
            preds_by_cond[cond] = {
                p.sample_id: p for p in load_jsonl_models(cond_path, RerankPrediction)
            }

    console.print(
        f"Rankings stored in {out_dir}. Use study.freeze and study.analyze for the archived experiment."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Profile-Assisted ProUtt Reranking Pilot pipeline."
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "pilot_config.yaml"
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "pilot_test.jsonl",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "candidates", "judge", "profiles", "summaries", "rerank"],
        default="all",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only first N samples (e.g. --limit 20 for quick check).",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Run only the 3 core conditions (H, H+Summary, H+FullProfile) instead of all 9 ablations.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    conds = CORE_PILOT_CONDITIONS if args.core_only else None
    asyncio.run(run_pipeline(cfg, args.split_file, args.stage, args.limit, conds))


if __name__ == "__main__":
    main()
