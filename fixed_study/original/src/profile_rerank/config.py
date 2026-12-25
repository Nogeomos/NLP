"""Configuration loader combining YAML experiment configs and .env credentials."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class DataConfig(BaseModel):
    hf_usp_repo: str = "wangkevin02/LMSYS-USP"
    hf_proutt_repo: str = "jqwang/LMSYS_ProUtt_10K"
    min_prefix_rounds: int = 2
    max_prefix_rounds: int = 8
    min_target_chars: int = 15
    max_target_chars: int = 1200
    max_history_chars: int = 8000
    pilot_test_size: int = 360
    dev_size: int = 200
    train_pool_size: int = 2000
    seed: int = 42


class BudgetConfig(BaseModel):
    max_total_words: int = 120
    max_dim_words: int = 40


class ModelRoleConfig(BaseModel):
    backend: Literal["api", "hf_local"] = "api"
    model_name: str = ""
    lora_path: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    load_in_4bit: bool = True


class RerankConfig(BaseModel):
    debias_mode: Literal["seeded_shuffle", "cyclic_4x"] = "seeded_shuffle"
    run_all_ablations: bool = True
    concurrency: int = 8


class ExperimentConfig(BaseModel):
    experiment_name: str = "pilot_v1"
    output_dir: str = "outputs/pilot_v1"
    data: DataConfig = Field(default_factory=DataConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    candidate_generator: ModelRoleConfig = Field(
        default_factory=lambda: ModelRoleConfig(temperature=0.2, max_tokens=1400)
    )
    profile_extractor: ModelRoleConfig = Field(
        default_factory=lambda: ModelRoleConfig(temperature=0.0, max_tokens=700)
    )
    summarizer: ModelRoleConfig = Field(
        default_factory=lambda: ModelRoleConfig(temperature=0.0, max_tokens=300)
    )
    reranker: ModelRoleConfig = Field(
        default_factory=lambda: ModelRoleConfig(temperature=0.0, max_tokens=400)
    )
    judge: ModelRoleConfig = Field(
        default_factory=lambda: ModelRoleConfig(temperature=0.0, max_tokens=600)
    )
    rerank_settings: RerankConfig = Field(default_factory=RerankConfig)


def load_env() -> None:
    """Archive copy. No discovery of credentials in the home directory."""
    if os.getenv("NLP31_ALLOW_LEGACY_API") == "1":
        project_env = PROJECT_ROOT / ".env"
        if project_env.exists():
            from dotenv import load_dotenv

            load_dotenv(project_env, override=False, encoding="utf-8-sig")


def load_config(config_path: str | Path) -> ExperimentConfig:
    import yaml

    load_env()
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = ExperimentConfig.model_validate(raw)

    # Populate default model names from .env if left blank in YAML
    teacher_default = os.getenv("TEACHER_MODEL", "deepseek-chat")
    rerank_default = os.getenv("RERANK_MODEL", teacher_default)
    judge_default = os.getenv("JUDGE_MODEL", teacher_default)

    if not cfg.candidate_generator.model_name:
        cfg.candidate_generator.model_name = teacher_default
    if not cfg.profile_extractor.model_name:
        cfg.profile_extractor.model_name = teacher_default
    if not cfg.summarizer.model_name:
        cfg.summarizer.model_name = teacher_default
    if not cfg.reranker.model_name:
        cfg.reranker.model_name = rerank_default
    if not cfg.judge.model_name:
        cfg.judge.model_name = judge_default

    return cfg
