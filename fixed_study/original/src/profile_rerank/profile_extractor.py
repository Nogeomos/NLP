"""Step 2: Evidence-grounded 3-dimension User Profile Extractor & Content Summarizer under the same word cap."""

from __future__ import annotations

import json
from pathlib import Path
from profile_rerank.config import BudgetConfig
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.schemas import (
    ABSTAIN_TEXT,
    ContentSummary,
    DialogueSample,
    ProfileDimension,
    UserProfile,
    count_words,
    truncate_words,
)

PROFILE_EXTRACTION_SYS_PROMPT = """You are an expert dialogue behavior analyst.
Given ONLY the historical user-assistant conversation rounds, extract an evidence-grounded User Profile across three orthogonal dimensions:

1. expression_style (表达风格):
   - Formality, directness/imperativeness, emotional tone, typical sentence length, level of detail, and recurring phrasing habits.
   - Focus strictly on HOW the user writes, NOT what topic they are discussing.

2. interaction_preference (交互偏好):
   - How the user habitually interacts and follows up across turns: e.g., repeatedly asking "why" / underlying principles & derivations, asking for concrete examples/analogies, requesting direct execution/code/rewrites, iteratively modifying constraints, or exploring adjacent subtopics vs. drilling deeper into one point.
   - Focus on behavioral interaction patterns evidenced in the turns.

3. background_and_goals (背景与目标):
   - Apparent domain knowledge/expertise level, current overarching task or objective, and explicit constraints stated by the user.

CRITICAL ANTI-HALLUCINATION RULES:
- Base every claim STRICTLY on the provided User messages in [Round 1]..[Round t].
- For each dimension, cite concrete evidence (e.g., "[Round 1] '...' and [Round 2] '...'").
- If the conversation history does NOT contain clear evidence for a dimension (for instance, no observable follow-up habit yet), set "has_sufficient_evidence": false, "evidence": "None", and "summary": "No clear tendency observed in prior turns." Do NOT guess or fabricate traits.
- Keep each dimension's "summary" concise: at most {max_dim_words} words.

Return ONLY valid JSON in the exact format below:
{{
  "expression_style": {{
    "has_sufficient_evidence": true,
    "evidence": "[Round 1] ... [Round 2] ...",
    "summary": "<concise description <= {max_dim_words} words>"
  }},
  "interaction_preference": {{
    "has_sufficient_evidence": true,
    "evidence": "[Round 1] ... [Round 2] ...",
    "summary": "<concise description <= {max_dim_words} words>"
  }},
  "background_and_goals": {{
    "has_sufficient_evidence": true,
    "evidence": "[Round 1] ... [Round 2] ...",
    "summary": "<concise description <= {max_dim_words} words>"
  }}
}}"""

PROFILE_EXTRACTION_USER_PROMPT = """[Conversation History]:
```
{chat_history}
```"""

CONTENT_SUMMARY_SYS_PROMPT = """You are an objective conversation summarizer.
Summarize the topical content of the provided user-assistant conversation history: what topics/questions were raised, what key information or solutions the assistant provided, and where the discussion currently stands.

CRITICAL CONSTRAINTS:
- Summarize ONLY objective conversation content (topics, facts, and progress).
- Do NOT speculate on user personality, communication style, or psychological traits.
- Length limit: at most {max_total_words} words (aim for a concise 60-75 words).
- Output ONLY the plain summary paragraph with no headings or markdown fences."""


def _parse_dimension(raw_dim: object, max_dim_words: int) -> ProfileDimension:
    if not isinstance(raw_dim, dict):
        return ProfileDimension(
            has_sufficient_evidence=False, evidence="None", summary=ABSTAIN_TEXT
        )
    has_ev = bool(raw_dim.get("has_sufficient_evidence", True))
    evidence = str(raw_dim.get("evidence", "")).strip()
    summary = str(raw_dim.get("summary", "")).strip()
    if not has_ev or not summary or summary.lower() in {"none", "unknown", "n/a"}:
        return ProfileDimension(
            has_sufficient_evidence=False, evidence="None", summary=ABSTAIN_TEXT
        )
    return ProfileDimension(
        has_sufficient_evidence=True,
        evidence=evidence or "Observed in prior user turns.",
        summary=truncate_words(summary, max_dim_words),
    )


async def extract_profile_for_sample(
    sample: DialogueSample,
    client: UnifiedLLMClient,
    budget: BudgetConfig,
) -> UserProfile:
    sys_prompt = PROFILE_EXTRACTION_SYS_PROMPT.format(max_dim_words=budget.max_dim_words)
    hist_text = (
        sample.format_profile_history()
        if client.cfg.backend == "hf_local"
        else sample.format_proutt_history()
    )
    user_prompt = PROFILE_EXTRACTION_USER_PROMPT.format(chat_history=hist_text)
    payload = await client.complete_json(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    if not isinstance(payload, dict):
        raise ValueError(f"Profile JSON must be an object, got {type(payload).__name__}")

    return UserProfile(
        sample_id=sample.sample_id,
        expression_style=_parse_dimension(payload.get("expression_style"), budget.max_dim_words),
        interaction_preference=_parse_dimension(
            payload.get("interaction_preference"), budget.max_dim_words
        ),
        background_and_goals=_parse_dimension(
            payload.get("background_and_goals"), budget.max_dim_words
        ),
        extractor_source=client.source_tag,
    )


async def summarize_history_for_sample(
    sample: DialogueSample,
    client: UnifiedLLMClient,
    budget: BudgetConfig,
) -> ContentSummary:
    sys_prompt = CONTENT_SUMMARY_SYS_PROMPT.format(max_total_words=budget.max_total_words)
    user_prompt = PROFILE_EXTRACTION_USER_PROMPT.format(chat_history=sample.format_proutt_history())
    raw = await client.complete(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    # Strip accidental <think> blocks if using a reasoning model
    from profile_rerank.llm_client import strip_think_blocks

    cleaned = strip_think_blocks(raw).replace("\n", " ").strip()
    clipped = truncate_words(cleaned, budget.max_total_words)
    return ContentSummary(
        sample_id=sample.sample_id,
        summary=clipped,
        word_count=count_words(clipped),
        summarizer_source=client.source_tag,
    )


def export_profile_lora_sft_dataset(
    samples: list[DialogueSample],
    profiles: dict[str, UserProfile],
    budget: BudgetConfig,
    output_path: str | Path,
) -> int:
    """Export (H -> Evidence-Grounded Profile JSON) pairs in standard messages SFT format for LoRA training."""
    sys_prompt = PROFILE_EXTRACTION_SYS_PROMPT.format(max_dim_words=budget.max_dim_words)
    records: list[dict[str, object]] = []
    for sample in samples:
        prof = profiles.get(sample.sample_id)
        if prof is None:
            continue
        target_json = {
            "expression_style": prof.expression_style.model_dump(),
            "interaction_preference": prof.interaction_preference.model_dump(),
            "background_and_goals": prof.background_and_goals.model_dump(),
        }
        records.append(
            {
                "sample_id": sample.sample_id,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": PROFILE_EXTRACTION_USER_PROMPT.format(
                            chat_history=sample.format_profile_history()
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(target_json, ensure_ascii=False, indent=2),
                    },
                ],
            }
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)
