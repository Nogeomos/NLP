"""Step 3: Position-debiased Candidate Reranker supporting all experimental & ablation conditions."""

from __future__ import annotations

import hashlib
import random
from typing import Literal

from profile_rerank.config import BudgetConfig
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.schemas import (
    CandidateSet,
    ContentSummary,
    DialogueSample,
    RerankCondition,
    RerankPrediction,
    UserProfile,
)

SLOT_LETTERS = ("A", "B", "C", "D")

RERANK_SYS_PROMPT = """You are an expert at predicting the next user turn in a multi-turn human-AI dialogue.
Given the conversation history{aux_header_hint} and four candidate next user utterances (A, B, C, D), rank the four candidates from MOST likely (#1) to LEAST likely (#4) to match the user's true next intent.

Guidelines:
- Pay close attention to the assistant's most recent reply and the trajectory of the conversation.
- {aux_guidance}
- Evaluate semantic intent and realistic follow-up direction rather than superficial length or politeness.

Return ONLY valid JSON in the exact format below:
{{
  "rationale": "<brief 1-2 sentence reasoning comparing top candidates>",
  "ranking": ["<best: A|B|C|D>", "<2nd>", "<3rd>", "<4th>"]
}}"""


def deterministic_presentation_order(sample_id: str, seed: int = 42) -> list[int]:
    """Generate a deterministic permutation of [0, 1, 2, 3] per sample_id, shared across all conditions."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    return order


def build_auxiliary_block(
    condition: RerankCondition,
    summary: ContentSummary | None,
    profile: UserProfile | None,
    budget: BudgetConfig,
) -> tuple[str, str, str]:
    """Return (aux_header_hint, aux_guidance, formatted_aux_section) for a given condition."""
    if condition == "history_only":
        return (
            "",
            "Infer the user's next intent directly from cues in the conversation history.",
            "",
        )

    if condition == "history_summary":
        if summary is None:
            raise ValueError("ContentSummary is required for condition 'history_summary'")
        return (
            ", an objective summary of the conversation so far,",
            "Use both the conversation history and the conversation summary to judge the most natural next user intent.",
            f"\n[Conversation Content Summary]:\n{summary.summary}\n",
        )

    if profile is None:
        raise ValueError(f"UserProfile is required for condition '{condition}'")
    rendered_profile = profile.render_for_condition(
        condition, max_total_words=budget.max_total_words
    )
    return (
        ", an observed profile of this user,",
        (
            "Use the observed user profile (when evidence is present) alongside the conversation history "
            "to distinguish whether the user will drill deeper, ask for examples/principles, refine constraints, "
            "or pivot to an adjacent aspect."
        ),
        f"\n[Observed User Profile]:\n{rendered_profile}\n",
    )


def _parse_letter_ranking(payload: object) -> tuple[list[int], str]:
    """Convert JSON {'ranking': ['C', 'A', ...]} into slot indices [2, 0, 1, 3]."""
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from reranker, got {type(payload).__name__}")

    rationale = str(payload.get("rationale", "")).strip()
    raw_rank = payload.get("ranking")
    chosen_slots: list[int] = []

    if isinstance(raw_rank, list):
        for item in raw_rank:
            token = str(item).strip().upper()
            # Handle "A" or "Option A"
            for idx, letter in enumerate(SLOT_LETTERS):
                if (
                    token == letter
                    or token.endswith(f" {letter}")
                    or token.startswith(f"{letter}:")
                ):
                    if idx not in chosen_slots:
                        chosen_slots.append(idx)
                    break

    # Fallback if 'best' or 'selected' key was returned
    if not chosen_slots:
        best = str(payload.get("best", payload.get("selected", ""))).strip().upper()
        if best in SLOT_LETTERS:
            chosen_slots.append(SLOT_LETTERS.index(best))

    if not chosen_slots:
        raise ValueError(f"Could not parse valid candidate ranking from {payload!r}")

    # Fill any omitted trailing slots deterministically
    for idx in range(4):
        if idx not in chosen_slots:
            chosen_slots.append(idx)

    return chosen_slots[:4], rationale


async def _score_single_order(
    sample: DialogueSample,
    candidates: CandidateSet,
    aux_hint: str,
    aux_guidance: str,
    aux_block: str,
    order: list[int],
    client: UnifiedLLMClient,
) -> tuple[list[int], str]:
    """Run one listwise ranking call for a given slot presentation order `order` (maps slot 0..3 -> orig idx)."""
    sys_prompt = RERANK_SYS_PROMPT.format(aux_header_hint=aux_hint, aux_guidance=aux_guidance)
    cand_lines = "\n".join(
        f"{SLOT_LETTERS[slot_i]}: {candidates.candidates[orig_idx]}"
        for slot_i, orig_idx in enumerate(order)
    )
    hist_str = (
        sample.format_profile_history(max_user_words=200, max_assistant_words=80)
        if client.cfg.backend == "hf_local"
        else sample.format_proutt_history()
    )
    user_prompt = (
        f"[Conversation History]:\n```\n{hist_str}\n```\n"
        f"{aux_block}\n"
        f"[Candidate Next User Utterances]:\n{cand_lines}"
    )
    payload = await client.complete_json(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    slot_ranking, rationale = _parse_letter_ranking(payload)
    orig_ranking = [order[slot_i] for slot_i in slot_ranking]
    return orig_ranking, rationale


async def rerank_sample(
    sample: DialogueSample,
    candidates: CandidateSet,
    condition: RerankCondition,
    client: UnifiedLLMClient,
    budget: BudgetConfig,
    summary: ContentSummary | None = None,
    profile: UserProfile | None = None,
    debias_mode: Literal["seeded_shuffle", "cyclic_4x"] = "seeded_shuffle",
    seed: int = 42,
) -> RerankPrediction:
    aux_hint, aux_guidance, aux_block = build_auxiliary_block(condition, summary, profile, budget)
    base_order = deterministic_presentation_order(sample.sample_id, seed=seed)

    if debias_mode == "seeded_shuffle":
        orig_ranking, rationale = await _score_single_order(
            sample, candidates, aux_hint, aux_guidance, aux_block, base_order, client
        )
        return RerankPrediction(
            sample_id=sample.sample_id,
            condition=condition,
            selected_idx=orig_ranking[0],
            ranking=orig_ranking,
            presentation_order=base_order,
            rationale=rationale,
            reranker_source=client.source_tag,
        )

    # cyclic_4x: run 4 cyclic shifts of base_order so every candidate appears in A, B, C, D once
    borda_scores = [0.0, 0.0, 0.0, 0.0]
    first_place_votes = [0, 0, 0, 0]
    rationales: list[str] = []
    for shift in range(4):
        shifted_order = base_order[shift:] + base_order[:shift]
        orig_ranking, rat = await _score_single_order(
            sample, candidates, aux_hint, aux_guidance, aux_block, shifted_order, client
        )
        rationales.append(rat)
        for rank_pos, orig_idx in enumerate(orig_ranking):
            borda_scores[orig_idx] += float(3 - rank_pos)
            if rank_pos == 0:
                first_place_votes[orig_idx] += 1

    # Tie-break by Borda score, then first-place votes, then base_order priority
    agg_ranking = sorted(
        range(4),
        key=lambda i: (borda_scores[i], first_place_votes[i], -base_order.index(i)),
        reverse=True,
    )
    return RerankPrediction(
        sample_id=sample.sample_id,
        condition=condition,
        selected_idx=agg_ranking[0],
        ranking=agg_ranking,
        presentation_order=base_order,
        rationale=rationales[0] if rationales else "",
        reranker_source=f"{client.source_tag}+cyclic4x",
    )
