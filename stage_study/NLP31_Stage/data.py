"""Read and validate the five original files. This module never loads a model."""

from __future__ import annotations
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
PREFIX = Path("data/processed/pilot_test.jsonl")
NAMES = ("pilot_test", "candidates", "judge_evals", "profiles", "summaries")
FILES = [PREFIX] + [Path("outputs/pilot_v1") / (k + ".jsonl") for k in NAMES[1:]]
DIMS = ("expression_style", "interaction_preference", "background_and_goals")
BLANK = "No clear tendency observed in prior turns."
ARMS = "HMP"
CELLS = tuple(a + b for a in ARMS for b in ARMS)
MODEL = "Qwen/Qwen2.5-3B-Instruct"
VERSION = "stage-v1"
MAX_NEW = 80
STUDY_SIZE = 360
PILOT = 100
SCALE = 1000000
CODE = (
    "data.py",
    "predict.py",
    "gpu.py",
    "run.py",
    "report.py",
    "analysis.py",
    "review.py",
    "reference.json",
    "protocol.md",
)


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def unique_pairs(pairs):
    obj = dict(pairs)
    ensure(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def parse(s):
    return json.loads(s, object_pairs_hook=unique_pairs)


def read(p):
    return parse(Path(p).read_text(encoding="utf-8-sig"))


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha(obj):
    return digest(encode(obj))


def study_id():
    # Line endings are not experimental factors.
    return sha({f: digest((HERE / f).read_text(encoding="utf-8-sig")) for f in CODE})


def save_text(p, s):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(s)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(p)


def save(p, obj):
    save_text(p, encode(obj) + "\n")


def reference():
    return read(HERE / "reference.json")


def choose_root(given=None):
    for p in [Path(given).expanduser().resolve()] if given else [HERE, *list(HERE.parents)[:4], Path.cwd()]:
        if (p / PREFIX).is_file():
            return p
    raise FileNotFoundError(
        'Extract NLP31_Stage inside your original NLP project, next to data and outputs, or set --root "D:\\NLP".'
    )


def permutation(sid):
    order = list(range(4))
    random.Random(int(digest("42:" + sid)[:16], 16)).shuffle(order)
    return order


def rotations(order):
    return [order[i:] + order[:i] for i in range(4)]


def balanced(profile, cap):
    parts = [
        (profile[d]["summary"] if profile[d]["has_sufficient_evidence"] else BLANK).split()[:30]
        for d in DIMS
    ]
    used = [0, 0, 0]
    for _ in range(cap):
        eligible = [i for i in range(3) if len(parts[i]) > used[i]]
        if not eligible:
            break
        used[min(eligible, key=lambda i: used[i])] += 1
    return "\n".join(" ".join(p[: used[i]]) for i, p in enumerate(parts))


def notes(profile, summary):
    # Same observed word cap and field allocation as the earlier local controls.
    cap = min(60, len(summary.split()), len(balanced(profile, 60).split()))
    pair = {"H": "", "M": " ".join(summary.split()[:cap]), "P": balanced(profile, cap)}
    ensure(cap >= 3 and len(pair["P"].split()) == len(pair["M"].split()) == cap, "Bad word match")
    return pair


def history_text(history):
    return "\n\n".join(
        f"[Round {j // 2 + 1}]\nUser: {history[j]['content']}\nAssistant: {history[j + 1]['content']}"
        for j in range(0, len(history), 2)
    )


@dataclass(frozen=True)
class Prefix:
    history: str
    notes: dict
    order: list


@dataclass(frozen=True)
class Held:
    target: str
    previous: tuple


def load(root, known=None):
    """The forecasting interface gets Prefix only. Old labels are audit metadata."""
    if known is None:
        known = reference()
    groups = []
    for name, path in zip(NAMES, FILES):
        with (root / path).open(encoding="utf-8-sig") as f:
            records = [parse(line) for line in f if line.strip()]
        data = {r["sample_id"]: r for r in records}
        ensure(len(data) == len(records) == STUDY_SIZE, "Expected 360 distinct IDs in " + name)
        ensure(
            sha(records if name == "pilot_test" else data) == known["hashes"][name],
            "Changed input: " + name + ". Use your original pilot files, without reordering pilot_test.",
        )
        groups.append(data)
    hist, cand, judge, prof, summ = groups
    ensure(all(set(t) == set(hist) for t in groups), "Mismatched input IDs")
    ensure(len({r["source_conv_id"] for r in hist.values()}) == len(hist), "Repeated conversations")
    prefixes, held, meta = [], [], []
    for sid, x in hist.items():
        h = x["history"]
        ensure(
            len(h) == 2 * x["prefix_rounds"]
            and all(
                u["role"] == ("user", "assistant")[i % 2] and isinstance(u["content"], str)
                for i, u in enumerate(h)
            ),
            "Invalid history",
        )
        prev = tuple(cand[sid]["candidates"])
        target = x["target_user_utterance"]
        ensure(
            isinstance(target, str) and target.strip() and len(prev) == len(set(prev)) == 4,
            "Bad held-out data",
        )
        scores = judge[sid]["intent_scores"]
        ensure(
            len(scores) == 4 and all(0 <= s <= 1 and abs(s * 100 - round(s * 100)) < 1e-6 for s in scores),
            "Invalid old scores",
        )
        aux = notes(prof[sid], summ[sid]["summary"])
        order = permutation(sid)
        prefixes.append(Prefix(history_text(h), aux, order))
        held.append(Held(target, prev))
        meta.append(
            {
                "id": digest(sid),
                "order": order,
                "words": len(aux["M"].split()),
                "rounds": len(h) // 2,
                "old": [round(s * 100) for s in scores],
            }
        )
    if "cases" in known:
        ensure(meta == known["cases"], "Reference table mismatch")
    return prefixes, held, meta
