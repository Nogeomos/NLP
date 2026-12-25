"""Core typed schemas for the Profile-Assisted ProUtt Reranking pipeline."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

RerankCondition = Literal[
    "history_only",
    "history_summary",
    "history_full_profile",
    "ablation_only_style",
    "ablation_only_interaction",
    "ablation_only_background",
    "ablation_no_style",
    "ablation_no_interaction",
    "ablation_no_background",
]

ALL_CONDITIONS: list[RerankCondition] = [
    "history_only",
    "history_summary",
    "history_full_profile",
    "ablation_only_style",
    "ablation_only_interaction",
    "ablation_only_background",
    "ablation_no_style",
    "ablation_no_interaction",
    "ablation_no_background",
]

CORE_PILOT_CONDITIONS: list[RerankCondition] = [
    "history_only",
    "history_summary",
    "history_full_profile",
]

CONDITION_LABELS_ZH: dict[str, str] = {
    "history_only": "直接读取历史 (H)",
    "history_summary": "加入内容摘要 (H + Summary)",
    "history_full_profile": "加入完整画像 (H + Full Profile)",
    "ablation_only_style": "单维度：仅表达风格 (H + Style)",
    "ablation_only_interaction": "单维度：仅交互偏好 (H + Interaction)",
    "ablation_only_background": "单维度：仅背景与目标 (H + Background)",
    "ablation_no_style": "移除表达风格 (H - Style)",
    "ablation_no_interaction": "移除交互偏好 (H - Interaction)",
    "ablation_no_background": "移除背景与目标 (H - Background)",
}

ABSTAIN_TEXT = "No clear tendency observed in prior turns."


def truncate_words(text: str, max_words: int) -> str:
    """Enforce a strict word-count upper bound while keeping text clean."""
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    clipped = " ".join(words[:max_words])
    # Trim trailing incomplete punctuation if needed
    return clipped.rstrip(",;:") + "..."


def count_words(text: str) -> int:
    return len(text.strip().split()) if text.strip() else 0


class TurnMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class DialogueSample(BaseModel):
    """One prefix-truncated multi-turn conversation sample (H_{1:t} -> u_{t+1})."""

    sample_id: str
    source_conv_id: str
    split: Literal["train", "dev", "test"]
    prefix_rounds: int = Field(
        description="Number of complete (user, assistant) rounds in history H"
    )
    total_user_turns: int
    turn_bucket: Literal["short_2", "medium_3_4", "long_5_plus"]
    history: list[TurnMessage]
    target_user_utterance: str

    def format_proutt_history(self) -> str:
        """Format H into ProUtt's official [Round k] representation."""
        blocks: list[str] = []
        assert len(self.history) % 2 == 0, (
            "Prefix history must consist of complete (user, assistant) rounds"
        )
        for r_idx in range(0, len(self.history), 2):
            u_msg = self.history[r_idx]
            a_msg = self.history[r_idx + 1]
            round_no = r_idx // 2 + 1
            blocks.append(f"[Round {round_no}]\nUser: {u_msg.content}\nAssistant: {a_msg.content}")
        return "\n\n".join(blocks)

    def format_profile_history(
        self, max_user_words: int = 180, max_assistant_words: int = 60
    ) -> str:
        """Compact history retaining full user utterances and concise assistant context (prevents 8GB VRAM paging)."""
        blocks: list[str] = []
        assert len(self.history) % 2 == 0
        for r_idx in range(0, len(self.history), 2):
            u_words = self.history[r_idx].content.strip().split()
            u_txt = (
                " ".join(u_words)
                if len(u_words) <= max_user_words
                else " ".join(u_words[:max_user_words]) + "..."
            )
            a_words = self.history[r_idx + 1].content.strip().split()
            if len(a_words) <= max_assistant_words:
                a_txt = " ".join(a_words)
            else:
                head = max_assistant_words * 2 // 3
                tail = max_assistant_words - head
                a_txt = " ".join(a_words[:head]) + " [...] " + " ".join(a_words[-tail:])
            round_no = r_idx // 2 + 1
            blocks.append(f"[Round {round_no}]\nUser: {u_txt}\nAssistant: {a_txt}")
        return "\n\n".join(blocks)


class ProfileDimension(BaseModel):
    has_sufficient_evidence: bool = True
    evidence: str = Field(
        default="", description="Direct quote or [Round k] reference strictly from H"
    )
    summary: str = Field(
        default=ABSTAIN_TEXT, description="Concise trait description within per-dimension budget"
    )

    def normalized_summary(self, max_dim_words: int = 40) -> str:
        if not self.has_sufficient_evidence or not self.summary.strip():
            return ABSTAIN_TEXT
        return truncate_words(self.summary, max_dim_words)


class UserProfile(BaseModel):
    sample_id: str
    expression_style: ProfileDimension
    interaction_preference: ProfileDimension
    background_and_goals: ProfileDimension
    extractor_source: str = "teacher_api"

    def render_for_condition(self, condition: RerankCondition, max_total_words: int = 120) -> str:
        """Render the exact subset of profile dimensions required by an experimental condition."""
        per_dim = max(25, max_total_words // 3)
        parts: list[str] = []

        include_style = condition in {
            "history_full_profile",
            "ablation_only_style",
            "ablation_no_interaction",
            "ablation_no_background",
        }
        include_interaction = condition in {
            "history_full_profile",
            "ablation_only_interaction",
            "ablation_no_style",
            "ablation_no_background",
        }
        include_background = condition in {
            "history_full_profile",
            "ablation_only_background",
            "ablation_no_style",
            "ablation_no_interaction",
        }

        if include_style:
            parts.append(f"- Expression Style: {self.expression_style.normalized_summary(per_dim)}")
        if include_interaction:
            parts.append(
                f"- Interaction Preference: {self.interaction_preference.normalized_summary(per_dim)}"
            )
        if include_background:
            parts.append(
                f"- Background & Goals: {self.background_and_goals.normalized_summary(per_dim)}"
            )

        rendered = "\n".join(parts)
        return (
            truncate_words(rendered, max_total_words)
            if count_words(rendered) > max_total_words
            else rendered
        )


class ContentSummary(BaseModel):
    sample_id: str
    summary: str
    word_count: int
    summarizer_source: str = "teacher_api"


class CandidateSet(BaseModel):
    sample_id: str
    candidates: list[str] = Field(min_length=4, max_length=4)
    candidate_views: list[Literal["mining", "exploration"]] = Field(
        default_factory=lambda: ["mining", "mining", "exploration", "exploration"]
    )
    raw_reasoning: str = ""
    generator_source: str = "proutt_prompt"


class CandidateJudgeEval(BaseModel):
    sample_id: str
    intent_scores: list[float] = Field(
        min_length=4, max_length=4, description="Official ProUtt 0.0-1.0 similarity"
    )
    rubric_scores: list[int] = Field(
        min_length=4, max_length=4, description="Discrete 0-3 intent match rubric"
    )
    reasons: list[str] = Field(min_length=4, max_length=4)
    lexical_cosines: list[float] = Field(min_length=4, max_length=4)
    judge_model: str = ""

    @property
    def oracle_score(self) -> float:
        return max(self.intent_scores)

    @property
    def worst_score(self) -> float:
        return min(self.intent_scores)

    @property
    def random_score(self) -> float:
        return sum(self.intent_scores) / len(self.intent_scores)

    @property
    def score_spread(self) -> float:
        return self.oracle_score - self.worst_score

    @property
    def oracle_idx(self) -> int:
        return int(max(range(4), key=lambda i: self.intent_scores[i]))


class RerankPrediction(BaseModel):
    sample_id: str
    condition: RerankCondition
    selected_idx: int = Field(
        ge=0, le=3, description="Chosen candidate index in original 0..3 CandidateSet"
    )
    ranking: list[int] = Field(
        default_factory=list, description="Full ranking of original indices 0..3"
    )
    presentation_order: list[int] = Field(
        default_factory=list, description="Shuffled order presented as A, B, C, D"
    )
    rationale: str = ""
    reranker_source: str = ""
