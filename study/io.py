"""Data contracts. Paths must be chosen explicitly. All raw files stay local."""

import hashlib
import json
import random
from pathlib import Path

PILOT, LOCAL, ADAPT = "pilot_v1", "local_3b_rerank_v1", "lora_profile_v1"
KEYS = {
    "H": "history_only",
    "M": "history_summary",
    "SIB": "history_full_profile",
    "S": "ablation_only_style",
    "I": "ablation_only_interaction",
    "B": "ablation_only_background",
    "IB": "ablation_no_style",
    "SB": "ablation_no_interaction",
    "SI": "ablation_no_background",
    "A": "end2end_lora_full",
}
DIMS = {"S": "expression_style", "I": "interaction_preference", "B": "background_and_goals"}
ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:  # splitlines() also splits U+2028 inside real messages
            if line.strip():
                yield json.loads(line)


def indexed(path, key="sample_id"):
    result = {}
    for obj in rows(path):
        sid = obj[key]
        if sid in result:
            raise ValueError(f"Duplicate {sid} in {path}")
        result[sid] = obj
    return result


def cache(folder, name):
    return indexed(folder / (name + ".jsonl"))


def save(path, body):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as output:
        output.write(body)
    tmp.replace(path)


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hsh(x):
    return hashlib.sha256(dumps(x).encode()).hexdigest()


def filehash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def permute(label):
    order = list(range(4))
    random.Random(int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)).shuffle(order)
    return order


def jsonlines(path, records):
    save(path, "".join(dumps(x) + "\n" for x in records))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def consistent_turns(row):
    hist = row["history"]
    require(len(hist) == 2 * row["prefix_rounds"], "bad prefix length")
    for j, msg in enumerate(hist):
        require(
            msg["role"] == ("user", "assistant")[j % 2] and msg["content"].strip(), "bad history"
        )


def corpus(root):
    data = root / "data" / "processed"
    samples = cache(data, "pilot_test")
    for row in samples.values():
        consistent_turns(row)
    pilot = root / "outputs" / PILOT
    candidates = cache(pilot, "candidates")
    judge = cache(pilot, "judge_evals")
    summaries = cache(pilot, "summaries")
    prof = cache(pilot, "profiles")
    require(
        all(x.keys() == samples.keys() for x in [candidates, judge, summaries, prof]),
        "unaligned cache",
    )
    for i, item in candidates.items():
        require(
            item["candidate_views"] == ["mining"] * 2 + ["exploration"] * 2,
            "different generation scheme",
        )
        require(len(set(item["candidates"])) == len(item["candidates"]) == 4, "candidate count")
        scores = judge[i]["intent_scores"]
        require(
            len(scores) == 4 and all(0 <= x <= 1 and round(x, 2) == x for x in scores),
            "invalid scores",
        )
    return samples, candidates, judge, summaries, prof
