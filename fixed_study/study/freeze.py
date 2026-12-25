"""Build a numerical snapshot, without conversation text. Run with python -m study.freeze --root ..."""

import argparse
import hashlib
import json
import re
import collections
from pathlib import Path
from .io import (
    PILOT,
    LOCAL,
    ADAPT,
    KEYS,
    DIMS,
    ROOT,
    cache,
    filehash,
    permute,
    corpus,
    require,
    save,
    jsonlines,
)


def evidence_type(dim, rounds):
    if not dim["has_sufficient_evidence"]:
        return 0
    ids = [int(j) for j in re.findall(r"round\s*(\d+)", dim["evidence"], re.I)]
    if not ids:
        return -1
    if min(ids) < 1 or max(ids) > rounds:
        return -2
    return 1


def selected(rec, i):
    order = permute("42:" + i)
    require(rec["presentation_order"] == order, "presentation order mismatch: " + i)
    require(sorted(rec["ranking"]) == list(range(4)), "incomplete ranking: " + i)
    require(rec["selected_idx"] == rec["ranking"][0], "wrong top-1: " + i)
    return rec["selected_idx"]


def predictions(folder, key):
    return {i: selected(t, i) for i, t in cache(folder, "rerank_" + KEYS[key]).items()}


def history_clip(history, maxu, maxa):
    return int(
        any(len(x["content"].split()) > (maxu if x["role"] == "user" else maxa) for x in history)
    )


def first_word_type(text):
    """Surface forms, not semantic classes. No candidate or model output enters here."""
    m = re.search("[a-z]+", text.lower())
    if not m:
        return "other"
    token = m[0]
    if token in "who whom whose what which when where why how".split():
        return "wh"
    if (
        token
        in (
            "be am is are was were have has had do does did can could may might "
            "must shall should will would"
        ).split()
    ):
        return "aux"
    return "other"


def profile_words(p, mask):
    # Match UserProfile.render_for_condition from the v1 pipeline including header words.
    sizes = {"S": 3, "I": 3, "B": 4}
    n = sum(
        sizes[k]
        + (
            min(30, len(p[DIMS[k]]["summary"].split()))
            if p[DIMS[k]]["has_sufficient_evidence"]
            else 7
        )
        for k in mask
    )
    return min(90, n)


def create(root, target):
    examples, candidates, judge, summary, prof = corpus(root)
    pilot, local, adapt = (root / "outputs" / f for f in [PILOT, LOCAL, ADAPT])
    require(len(examples) == 360, "This snapshot requires the 360-dialogue pilot.")
    for f in (local, adapt):
        for key, ref in [
            ("candidates", candidates),
            ("judge_evals", judge),
            ("summaries", summary),
        ]:
            require(cache(f, key) == ref, "cache inconsistency: " + key)
    require(cache(local, "profiles") == prof, "local teacher is different")
    require(
        all(t["generator_source"] == "api:deepseek-chat" for t in candidates.values()),
        "wrong generator",
    )
    require(all(t["judge_model"] == "api:deepseek-chat" for t in judge.values()), "wrong judge")
    qprofiles = cache(adapt, "profiles")
    first = set(list(examples)[:100])
    prefix_index = {sid: j for j, sid in enumerate(examples)}
    require(
        all(x["extractor_source"] == "api:deepseek-chat" for x in prof.values()),
        "unexpected teacher",
    )
    require(
        all(x["summarizer_source"] == "api:deepseek-chat" for x in summary.values()),
        "unexpected summarizer",
    )
    for k in KEYS:
        if k != "A":
            require(
                all(
                    x["reranker_source"] == "api:deepseek-chat"
                    for x in cache(pilot, "rerank_" + KEYS[k]).values()
                ),
                "unexpected reranker",
            )
    main = {k: predictions(pilot, k) for k in KEYS if k != "A"}
    small = {k: predictions(local, k) for k in ("H", "M", "SIB", "IB", "A")}
    require(all(d.keys() == examples.keys() for d in main.values()), "pilot cache incomplete")
    main["A"] = predictions(adapt, "SIB")
    require(main["A"].keys() == qprofiles.keys(), "missing adapted profiles")
    require(all(v.keys() <= first for v in [*small.values(), main["A"]]), "unexpected local sample")
    require(small["A"].keys() <= qprofiles.keys(), "missing local profile")
    widths = collections.Counter()
    # Order preserves the sort used by the pairing script. IDs reveal no source row or text.
    records = []
    for n, i in enumerate(sorted(examples)):
        r = examples[i]
        t = r["prefix_rounds"]

        def evidence(p):
            return [evidence_type(p[d], t) for d in DIMS.values()]

        def get_choices(group):
            return {k: v[i] for k, v in group.items() if i in v}

        widths[t] += 1
        record = dict(
            id=n + 1,
            t=t,
            first100=int(i in first),
            prefix=prefix_index[i],
            ref_digest=hashlib.sha256(i.encode()).hexdigest(),
            y=[round(100 * s) for s in judge[i]["intent_scores"]],
            rubric=judge[i]["rubric_scores"],
            judge_order=permute("judge:" + i),
            order=permute("42:" + i),
            cloud=get_choices(main),
            local=get_choices(small),
            words={
                **{k: profile_words(prof[i], k) for k in KEYS if k not in ("H", "M", "A")},
                "M": len(summary[i]["summary"].split()),
            },
            clip=history_clip(r["history"], 200, 80),
            clip_extract=history_clip(r["history"], 180, 60),
            form=first_word_type(r["target_user_utterance"]),
            refs=evidence(prof[i]),
        )
        if i in qprofiles:
            record["refs_A"] = evidence(qprofiles[i])
        records.append(record)
    jsonlines(target / "decisions.jsonl", records)
    statdir = root / "data" / "processed"
    checkpoint = root / "checkpoints/profile_extractor_qwen25_3b"
    state = json.loads(
        (checkpoint / "checkpoint-35/trainer_state.json").read_text(encoding="utf-8-sig")
    )
    adapter = checkpoint / "final_adapter/adapter_model.safetensors"
    train = cache(statdir, "profile_extractor_sft")
    pool = cache(statdir, "train_pool")
    require(train.keys() <= pool.keys(), "training pool mismatch")
    holdout = cache(statdir, "full_test_pool")
    require(examples.keys() <= holdout.keys(), "test prefix missing")
    require(all(holdout[i] == r for i, r in examples.items()), "changed sample")

    def initials(items):
        return {
            re.sub(r"\s+", " ", s["history"][0]["content"].strip().lower())[:300]
            for s in items.values()
        }

    trainset, devset, testset = map(initials, (pool, cache(statdir, "dev"), holdout))
    require(not (trainset & devset or trainset & testset or devset & testset), "overlap found")
    metadata = {
        "turn_counts": dict(widths),
        "dataset_stats": json.loads(
            (statdir / "dataset_stats.json").read_text(encoding="utf-8-sig")
        ),
        "unused_turns": dict(
            collections.Counter(s["prefix_rounds"] for i, s in holdout.items() if i not in examples)
        ),
        "exported_sft": len(train),
        "exported_turns": dict(collections.Counter(pool[i]["prefix_rounds"] for i in train)),
        "training": {
            k: state[k]
            for k in ("epoch", "global_step", "max_steps", "train_batch_size", "log_history")
        },
        "adapter_sha256": filehash(adapter),
        "input_sha256": {
            f"{f.parent.name}/{f.name}": filehash(f)
            for f in sorted(
                [
                    *pilot.glob("*.jsonl"),
                    *local.glob("*.jsonl"),
                    *adapt.glob("*.jsonl"),
                    statdir / "pilot_test.jsonl",
                ]
            )
        },
    }
    save(target / "metadata.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print("Frozen", len(records), "records with zero text fields from the conversations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root of the original NLP project")
    parser.add_argument("--out", type=Path, default=ROOT / "snapshots")
    args = parser.parse_args()
    create(args.root, args.out)
