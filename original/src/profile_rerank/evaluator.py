"""Evaluation module: ProUtt 0.0-1.0 Intent Judge, 0-3 rubric and lexical similarity."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.schemas import (
    CandidateJudgeEval,
    CandidateSet,
    DialogueSample,
)

# Adapted ProUtt-style scale, plus a separate rubric. Positions are shuffled.
JUDGE_SYS_PROMPT = """You are a "User Intent Similarity Analysis Expert."
Based on the [user-assistant conversation history], evaluate how well each of the 4 [predicted next user utterances] (labeled C1, C2, C3, C4) matches the [real next user utterance] in underlying communicative intent and semantic focus.

# Evaluation Dimensions:
1. Entity & Topic Alignment: Do both utterances focus on the same concept, entity, constraint, or sub-problem?
2. Action & Pragmatic Intent: Do both utterances pursue the same communicative goal (e.g., asking why/derivation, requesting an example, asking for code/execution, modifying constraints, or pivoting to an adjacent topic)?
Ignore superficial differences in politeness or sentence length unless they change the actual intent.

# Scoring Standards (provide BOTH for every candidate C1..C4):
1. `similarity` (ProUtt continuous scale from 0.0 to 1.0, rounded to 1 decimal place):
   - 1.0: Semantics and intent are almost completely identical.
   - 0.8-0.9: Highly similar intent; only minor wording or detail differences.
   - 0.4-0.7: Partial overlap in topic, but specific intent or direction is not fully aligned.
   - 0.1-0.3: Only a few shared keywords or broad topic; overall intent is different.
   - 0.0: Completely unrelated in meaning and intent.
2. `rubric` (integer 0, 1, 2, or 3):
   - 3: Core intent and target aspect strongly match.
   - 2: Same topic and general direction, with moderate detail difference.
   - 1: Same broad conversation topic, but goes in a different follow-up direction.
   - 0: Unrelated topic or contradictory intent.

Return ONLY valid JSON in the exact format below:
{{
  "evaluations": [
    {{"id": "C1", "reason": "<concise explanation>", "similarity": 0.0, "rubric": 0}},
    {{"id": "C2", "reason": "<concise explanation>", "similarity": 0.0, "rubric": 0}},
    {{"id": "C3", "reason": "<concise explanation>", "similarity": 0.0, "rubric": 0}},
    {{"id": "C4", "reason": "<concise explanation>", "similarity": 0.0, "rubric": 0}}
  ]
}}"""


def _offline_char_tfidf(docs: list[str]) -> list[float]:
    """Fallback for verifying the archived char_wb scores without scikit-learn."""
    from collections import Counter
    import math

    vectors = []
    for text in docs:
        grams = Counter()
        for word in text.lower().split():
            padded = " " + word + " "
            for length in range(3, 6):
                if length >= len(padded):
                    grams[padded] += 1
                    break
                grams.update(padded[j : j + length] for j in range(len(padded) - length + 1))
        vectors.append(grams)
    df = Counter(term for vector in vectors for term in vector)
    idf = {k: 1 + math.log((1 + len(docs)) / (1 + d)) for k, d in df.items()}
    normalized = []
    for grams in vectors:
        weighted = {term: count * idf[term] for term, count in grams.items()}
        norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
        normalized.append({k: v / norm for k, v in weighted.items()})
    target = normalized[0]
    return [round(sum(v * target.get(k, 0.0) for k, v in doc.items()), 4) for doc in normalized[1:]]


def compute_lexical_cosines(target: str, candidates: list[str]) -> list[float]:
    """Compute deterministic word-boundary character TF-IDF cosine similarity between target and each of the 4 candidates."""
    docs = [target] + list(candidates)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        return _offline_char_tfidf(docs)
    try:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        mat = vec.fit_transform(docs)
        sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        return [round(float(x), 4) for x in sims]
    except ValueError:
        return [0.0, 0.0, 0.0, 0.0]


def _judge_shuffle_order(sample_id: str) -> list[int]:
    digest = hashlib.sha256(f"judge:{sample_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    return order


def _sim_to_rubric(sim: float) -> int:
    if sim >= 0.8:
        return 3
    if sim >= 0.5:
        return 2
    if sim >= 0.2:
        return 1
    return 0


async def judge_candidates_for_sample(
    sample: DialogueSample,
    candidates: CandidateSet,
    judge_client: UnifiedLLMClient,
) -> CandidateJudgeEval:
    """Score all 4 candidates against the ground-truth next user utterance in a single order-blinded call."""
    order = _judge_shuffle_order(sample.sample_id)
    cand_block = "\n".join(
        f"C{slot_i + 1}: {candidates.candidates[orig_i]}" for slot_i, orig_i in enumerate(order)
    )
    user_prompt = (
        f"[user-assistant conversation history]:\n```\n{sample.format_proutt_history()}\n```\n\n"
        f"[real next user utterance]:\n{sample.target_user_utterance}\n\n"
        f"[predicted next user utterances]:\n{cand_block}"
    )
    payload = await judge_client.complete_json(
        [
            {"role": "system", "content": JUDGE_SYS_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )
    eval_list = payload.get("evaluations") if isinstance(payload, dict) else payload
    if not isinstance(eval_list, list) or len(eval_list) < 4:
        raise ValueError(f"Expected 4 evaluations from judge, got: {payload!r}")

    # Map C1..C4 back to original indices 0..3
    intent_scores = [0.0] * 4
    rubric_scores = [0] * 4
    reasons = [""] * 4

    by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(eval_list[:4]):
        if isinstance(item, dict):
            cid = str(item.get("id", f"C{idx + 1}")).strip().upper()
            by_id[cid] = item

    for slot_i, orig_i in enumerate(order):
        item = by_id.get(f"C{slot_i + 1}") or (
            eval_list[slot_i] if isinstance(eval_list[slot_i], dict) else {}
        )
        sim = float(item.get("similarity", 0.0))
        sim = max(0.0, min(1.0, round(sim, 2)))
        rub = item.get("rubric")
        rub_int = (
            int(rub)
            if isinstance(rub, (int, float)) and 0 <= int(rub) <= 3
            else _sim_to_rubric(sim)
        )
        intent_scores[orig_i] = sim
        rubric_scores[orig_i] = rub_int
        reasons[orig_i] = str(item.get("reason", "")).strip()

    lex_cos = compute_lexical_cosines(sample.target_user_utterance, candidates.candidates)
    return CandidateJudgeEval(
        sample_id=sample.sample_id,
        intent_scores=intent_scores,
        rubric_scores=rubric_scores,
        reasons=reasons,
        lexical_cosines=lex_cos,
        judge_model=judge_client.source_tag,
    )
