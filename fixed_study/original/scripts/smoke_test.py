"""Offline deterministic smoke test covering every pipeline module with a mock LLM backend."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile

from profile_rerank.candidate_gen import generate_candidates_for_sample
from profile_rerank.config import BudgetConfig, ModelRoleConfig
from profile_rerank.evaluator import judge_candidates_for_sample
from profile_rerank.profile_extractor import (
    export_profile_lora_sft_dataset,
    extract_profile_for_sample,
    summarize_history_for_sample,
)
from profile_rerank.reranker import deterministic_presentation_order, rerank_sample
from profile_rerank.schemas import ALL_CONDITIONS, DialogueSample, TurnMessage, count_words


class MockLLMClient:
    """Deterministic offline mock client exercising real prompts, parsers, debiasing, and offline label parsing."""

    source_tag = "mock:offline_test"

    def __init__(self) -> None:
        self.cfg = ModelRoleConfig(backend="api", model_name="mock")

    async def complete(self, messages: list[dict[str, str]], max_retries: int = 2) -> str:
        user_txt = messages[-1]["content"]
        sys_txt = messages[0]["content"] if len(messages) > 1 else ""

        if "# Step 1: Build the User Intent Tree" in user_txt:
            return (
                "<think>Intent tree & dual-view analysis</think>\n"
                "<predict>Can you walk me through a concrete numerical example of L2 regularization?</predict>\n"
                "<predict>Why mathematically does penalizing squared weights shrink parameters without zeroing them?</predict>\n"
                "<predict>How does dropout compare with weight decay in neural networks?</predict>\n"
                "<predict>What Python library should I use to tune the regularization hyperparameter?</predict>"
            )
        if "objective conversation summarizer" in sys_txt:
            return (
                "The user asked about overfitting and regularization in machine learning. "
                "The assistant explained bias-variance tradeoff and noted that regularization constrains model complexity."
            )
        return "{}"

    async def complete_json(self, messages: list[dict[str, str]], max_retries: int = 2) -> object:
        from profile_rerank.llm_client import extract_json_payload

        sys_txt = messages[0]["content"]
        user_txt = messages[-1]["content"]

        if "three orthogonal dimensions" in sys_txt:
            raw = """<think>Checking user turns only</think>
            ```json
            {
              "expression_style": {
                "has_sufficient_evidence": true,
                "evidence": "[Round 1] Direct concise questions",
                "summary": "Concise, polite academic phrasing using direct conceptual questions."
              },
              "interaction_preference": {
                "has_sufficient_evidence": true,
                "evidence": "[Round 1] 'why does...' and [Round 2] 'can you derive...'",
                "summary": "Consistently asks why a mechanism works and requests mathematical derivations over code."
              },
              "background_and_goals": {
                "has_sufficient_evidence": true,
                "evidence": "[Round 1-2] ML fundamentals study",
                "summary": "Studying statistical learning fundamentals to understand regularization theory deeply."
              }
            }
            ```"""
            return extract_json_payload(raw)

        if "User Intent Similarity Analysis Expert" in sys_txt:
            # Score whichever Ck contains 'mathematically' as 0.9, example as 0.5, others lower
            evals = []
            for line in user_txt.splitlines():
                if line.startswith(("C1:", "C2:", "C3:", "C4:")):
                    cid = line[:2]
                    if "mathematically" in line:
                        evals.append(
                            {
                                "id": cid,
                                "reason": "Matches derivation intent",
                                "similarity": 0.9,
                                "rubric": 3,
                            }
                        )
                    elif "numerical example" in line:
                        evals.append(
                            {
                                "id": cid,
                                "reason": "Same topic, example vs why",
                                "similarity": 0.5,
                                "rubric": 2,
                            }
                        )
                    else:
                        evals.append(
                            {
                                "id": cid,
                                "reason": "Different direction",
                                "similarity": 0.2,
                                "rubric": 1,
                            }
                        )
            return {"evaluations": evals}

        if "rank the four candidates" in sys_txt:
            # If Interaction Preference is present in prompt, pick the 'mathematically' option; otherwise pick 'numerical example'
            want = (
                "mathematically" if "Interaction Preference:" in user_txt else "numerical example"
            )
            best_letter = "A"
            for line in user_txt.splitlines():
                if line.startswith(("A:", "B:", "C:", "D:")) and want in line:
                    best_letter = line[0]
                    break
            rest = [x for x in ("A", "B", "C", "D") if x != best_letter]
            return {
                "rationale": "Selected based on available context.",
                "ranking": [best_letter] + rest,
            }

        raise AssertionError(f"Unhandled prompt in mock: {sys_txt[:100]}")


async def run_smoke() -> None:
    samples = [
        DialogueSample(
            sample_id=f"test_000{i}_r3",
            source_conv_id=f"conv_{i}",
            split="test",
            prefix_rounds=3,
            total_user_turns=4,
            turn_bucket="medium_3_4",
            history=[
                TurnMessage(
                    role="user", content="Why does a high-degree polynomial overfit small datasets?"
                ),
                TurnMessage(
                    role="assistant",
                    content="Because high capacity fits noise in training samples.",
                ),
                TurnMessage(
                    role="user", content="Can you derive how variance grows with parameter freedom?"
                ),
                TurnMessage(role="assistant", content="Sure, in OLS variance scales with d/n..."),
                TurnMessage(role="user", content="How do we prevent this mathematically?"),
                TurnMessage(
                    role="assistant",
                    content="Regularization limits model complexity to mitigate overfitting.",
                ),
            ],
            target_user_utterance="Why does adding that L2 penalty term mathematically shrink the weights?",
        )
        for i in range(1, 5)
    ]

    client = MockLLMClient()  # type: ignore[assignment]
    budget = BudgetConfig(max_total_words=120, max_dim_words=40)

    cands = {}
    judges = {}
    profiles = {}
    summaries = {}
    preds_by_cond = {c: {} for c in ALL_CONDITIONS}

    for s in samples:
        cands[s.sample_id] = await generate_candidates_for_sample(s, client)  # type: ignore[arg-type]
        judges[s.sample_id] = await judge_candidates_for_sample(s, cands[s.sample_id], client)  # type: ignore[arg-type]
        profiles[s.sample_id] = await extract_profile_for_sample(s, client, budget)  # type: ignore[arg-type]
        summaries[s.sample_id] = await summarize_history_for_sample(s, client, budget)  # type: ignore[arg-type]

        # Verify equal word cap enforcement
        prof_words = count_words(
            profiles[s.sample_id].render_for_condition("history_full_profile", 120)
        )
        assert prof_words <= 120 and summaries[s.sample_id].word_count <= 120

        # Verify presentation order is identical across all 9 conditions for the same sample
        expected_order = deterministic_presentation_order(s.sample_id, seed=42)
        for cond in ALL_CONDITIONS:
            pred = await rerank_sample(
                sample=s,
                candidates=cands[s.sample_id],
                condition=cond,
                client=client,  # type: ignore[arg-type]
                budget=budget,
                summary=summaries[s.sample_id],
                profile=profiles[s.sample_id],
                debias_mode="seeded_shuffle",
                seed=42,
            )
            assert pred.presentation_order == expected_order
            preds_by_cond[cond][s.sample_id] = pred

    # Also test cyclic_4x mode
    cyc_pred = await rerank_sample(
        sample=samples[0],
        candidates=cands[samples[0].sample_id],
        condition="history_full_profile",
        client=client,  # type: ignore[arg-type]
        budget=budget,
        profile=profiles[samples[0].sample_id],
        debias_mode="cyclic_4x",
        seed=42,
    )
    assert cyc_pred.selected_idx == 1  # Index 1 is the 'mathematically' candidate (score 0.9)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sft_count = export_profile_lora_sft_dataset(
            samples, profiles, budget, tmp_dir / "sft.jsonl"
        )
        assert sft_count == len(samples)
        for key, predictions in preds_by_cond.items():
            assert len(predictions) == len(samples)
            for sid, pred in predictions.items():
                assert sorted(pred.ranking) == [0, 1, 2, 3]
                assert pred.selected_idx == pred.ranking[0]
        print("[PASS] Parsers and listwise ranking checks passed.")


if __name__ == "__main__":
    asyncio.run(run_smoke())
