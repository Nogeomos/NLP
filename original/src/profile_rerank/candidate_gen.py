"""Step 1: ProUtt 4-candidate generation (2 Mining View + 2 Exploration View) using an adapted ProUtt prompt."""

from __future__ import annotations

import re
from profile_rerank.llm_client import UnifiedLLMClient
from profile_rerank.schemas import CandidateSet, DialogueSample

# Adapted from INFER_PROMPT in jqwangai/ProUtt (src/prompts.py)
PROUTT_INFER_PROMPT = """Your task is to infer and analyze based on the [user-assistant conversation history] and predict the user’s most likely next input.

# Step 1: Build the User Intent Tree
Extract the user’s intents from the conversation and organize them as a tree. Use the following output format:
{{
  "Type1": {{
    "Slot1": "Value (concise and brief)",
    "Slot2": "Value (concise and brief)"
  }},
  "Type2": {{
    "Slot1": "Value (concise and brief)"
  }}
}}

- "Type1", "Type2": Represent the intent topics.
- "Slot1", "Slot2": Represent the attributes under each intent topic.
- "Value": The value of the attribute, which must be a string. Values must be concise. If too long, shorten or summarize.

# Step 2: Sentence Category Inference for the User’s Next Input
- Based on the conversation history (especially the assistant’s most recent reply), predict the sentence category of the user’s next input—choose only one of the three: Statement, Question, or Instruction.
   - Statement: The user expresses an opinion, feeling, fact, explanation, or feedback, in a calm tone, usually without a question or command nature.
   - Question: The user raises a query, seeking information, confirmation, or explanation, usually starting with an interrogative word or with a rising intonation.
   - Instruction: The user issues a request, command, or directive for the assistant to perform an action, often in a clear or urgent tone.
- First output a detailed reasoning process, then output the predicted sentence category.
- The sentence category of all predicted inputs must exactly match the predicted sentence category (Statement / Question / Instruction).

# Step 3: Predict the User’s Most Likely Next Input
Based on [user-assistant conversation history] (especially the assistant’s last reply), the [User Intent Tree], and the [predicted sentence category], infer the user's potential next-turn input from both “Mining” and “Exploration” Views. Each view predicts two possible inputs (language consistent with historical conversations).
1. Mining View
  - Based on the existing nodes in the intent tree and the assistant’s last reply, infer other potentially interesting or related attributes or changes in attribute values under the current topic that the user may inquire about next.
  - During reasoning, explicitly display the intent tree mining path in the format: Existing Topic Node -> New Attribute Node (or Attribute Value Change)
2. Exploration View
  - From the overall intent tree and the assistant’s last reply, infer new but closely related topics (not yet mentioned) and their attributes that the user might switch to next.
  - During reasoning, explicitly display the intent tree exploration path in the format: Existing Topic Node -> New Topic Node-Attribute Node.
  - Note: The exploration path must include a new topic node, not just a new attribute under an existing topic.

# Output Format:
<think>Detailed reasoning for each step</think>
<predict>Prediction #1 (Mining View 1)</predict>
<predict>Prediction #2 (Mining View 2)</predict>
<predict>Prediction #3 (Exploration View 1)</predict>
<predict>Prediction #4 (Exploration View 2)</predict>

IMPORTANT: Inside each <predict>...</predict> tag, write ONLY the literal predicted user utterance itself (do NOT include prefixes like "Prediction #1:" or "(Mining View)"). Produce EXACTLY 4 <predict> tags.

--Input Information--
[user-assistant conversation history]:
```
{chat_history}
```"""

_PREDICT_RE = re.compile(r"<predict>\s*(.*?)\s*</predict>", flags=re.DOTALL | re.IGNORECASE)
_THINK_EXTRACT_RE = re.compile(r"<think>\s*(.*?)\s*</think>", flags=re.DOTALL | re.IGNORECASE)
_LABEL_PREFIX_RE = re.compile(
    r"^(?:prediction\s*#?\d+\s*(?:\([^)]*\))?\s*[:\-]\s*|\((?:mining|exploration)\s*view(?:\s*\d+)?\)\s*[:\-]?\s*)",
    flags=re.IGNORECASE,
)


def parse_proutt_output(raw_output: str) -> tuple[list[str], str]:
    """Extract the 4 <predict> utterances and optional <think> reasoning from ProUtt output."""
    think_match = _THINK_EXTRACT_RE.search(raw_output)
    reasoning = think_match.group(1).strip() if think_match else ""

    preds: list[str] = []
    for m in _PREDICT_RE.finditer(raw_output):
        cleaned = _LABEL_PREFIX_RE.sub("", m.group(1).strip()).strip().strip('"')
        if cleaned and cleaned not in preds:
            preds.append(cleaned)

    if len(preds) < 4:
        raise ValueError(
            f"Expected 4 distinct <predict> candidates, got {len(preds)}: {raw_output[:250]!r}"
        )
    return preds[:4], reasoning


async def generate_candidates_for_sample(
    sample: DialogueSample,
    client: UnifiedLLMClient,
    max_attempts: int = 3,
) -> CandidateSet:
    prompt = PROUTT_INFER_PROMPT.format(chat_history=sample.format_proutt_history())
    messages = [{"role": "user", "content": prompt}]

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        raw = await client.complete(messages)
        try:
            preds, reasoning = parse_proutt_output(raw)
            return CandidateSet(
                sample_id=sample.sample_id,
                candidates=preds,
                candidate_views=["mining", "mining", "exploration", "exploration"],
                raw_reasoning=reasoning,
                generator_source=client.source_tag,
            )
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_attempts:
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "Format error: please output <think>...</think> followed by EXACTLY four distinct "
                            "<predict>...</predict> tags containing only the literal predicted user utterances."
                        ),
                    },
                ]
    raise RuntimeError(f"Candidate generation failed for {sample.sample_id}: {last_err}")
