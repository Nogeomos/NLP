"""Create offline double-rating forms in a PRIVATE folder, or compare two independent exports."""

import argparse
import hashlib
import json
import secrets
import random
from collections import Counter
from pathlib import Path
from .io import ROOT, require, save, rows, corpus
from .analyze import idx, score

CODES = {
    "relation": ["same", "variant", "different"],
    "action": ["challenge", "refine", "supply", "repeat", "detail", "switch", "continue"],
    "choice": ["A", "B", "tie", "neither"],
}


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def build(root, out):
    out = out.resolve()
    require(
        out != ROOT and ROOT not in out.parents,
        "Use a private output folder outside the submission repo.",
    )
    require(
        not out.exists() or not any(out.iterdir()),
        "Specify an empty directory to protect existing ratings.",
    )
    examples, cand, judge, _, _ = corpus(root)
    cases = list(rows(ROOT / "snapshots/decisions.jsonl"))
    require(len(cases) == len(examples) == 360, "Unrecognized pilot.")
    entries = []
    for r, sid in zip(cases, sorted(examples)):
        require(hashlib.sha256(sid.encode()).hexdigest() == r["ref_digest"], "Incorrect pilot id.")
        require(
            r["y"] == [round(100 * y) for y in judge[sid]["intent_scores"]], "Input labels differ."
        )
        a, b = idx(r, "SIB"), idx(r, "M")
        if a == b:
            continue
        ex = examples[sid]
        entries.append(
            (
                r["id"],
                dict(
                    dialogue=[m["content"] for m in ex["history"]],
                    target=ex["target_user_utterance"],
                    pair=[cand[sid]["candidates"][j] for j in [a, b]],
                ),
            )
        )
    require(len(entries) == 93, "Unexpected number of disagreements")
    template = Path(__file__).with_name("rating_template.htm").read_text(encoding="utf-8")
    master = {}
    for n in [1, 2]:
        name = "rater-" + str(n)
        uuid = secrets.token_hex(12)
        assignment = {}
        shuffled = entries[:]
        random.SystemRandom().shuffle(shuffled)
        booklet = []
        for rid, details in shuffled:
            nonce = secrets.token_hex(12)
            rev = secrets.randbelow(2)
            booklet.append({**details, "key": nonce, "pair": details["pair"][:: -1 if rev else 1]})
            assignment[nonce] = [rid, "B" if rev else "A"]
        data = {"form": uuid, "cases": booklet, "codes": CODES}
        js = (
            json.dumps(data, ensure_ascii=True)
            .replace("<", r"\u003c")
            .replace(">", r"\u003e")
            .replace("&", r"\u0026")
        )
        save(out / (name + ".html"), template.replace("__BOOKLET__", js))
        master[uuid] = assignment
    save(out / "organizer-only.json", json.dumps(master, indent=2))
    print(
        "Created two PRIVATE forms, each with",
        len(entries),
        "items. Keep the key with the organizer.",
    )


def agreement(pairs):
    if not pairs:
        return {"n": 0, "observed": None, "kappa": None}
    a, b = map(Counter, zip(*pairs))
    n = len(pairs)
    same = sum(x == y for x, y in pairs)
    expected = sum(a[v] * b[v] for v in set(a) | set(b))
    denom = n * n - expected
    return {
        "n": n,
        "observed": round(same / n, 5),
        "kappa": round((same * n - expected) / denom, 5) if denom else None,
        "rater1": dict(a),
        "rater2": dict(b),
        "cross": {f"{x}/{y}": c for (x, y), c in Counter(pairs).items()},
    }


def decode(master, form):
    require(form.get("form") in master, "Wrong form or mapping")
    lookup = master[form["form"]]
    ratings = form["answers"]
    require(isinstance(ratings, dict) and ratings.keys() <= lookup.keys(), "Unrecognized ratings")
    output = {}
    for key, entry in ratings.items():
        require(
            isinstance(entry, dict) and type(entry.get("skip", False)) is bool,
            "Invalid entry or skip marker",
        )
        if entry.get("skip"):
            continue
        require(set(entry) <= set(CODES) | {"skip"}, "Invalid entry")
        require(all(v in CODES[k] for k, v in entry.items() if k != "skip"), "Invalid code")
        rid, letter = lookup[key]
        record = {k: v for k, v in entry.items() if k in CODES}
        if record.get("choice") in ["A", "B"]:
            record["choice"] = "profile" if entry["choice"] == letter else "summary"
        if record:
            output[rid] = record
    return output


def compare(key, left, right, out=None):
    master = read(key)
    forms = read(left), read(right)
    require(forms[0]["form"] != forms[1]["form"], "Two independent forms are required")
    a, b = [decode(master, x) for x in forms]
    sets = [len(x) for x in [a, b]]
    result = {"items_with_any_label": sets, "n_disagreements": 93}
    records = {r["id"]: r for r in rows(ROOT / "snapshots/decisions.jsonl")}
    for k in CODES:
        shared = sorted(i for i in a.keys() & b.keys() if k in a[i] and k in b[i])
        result[k] = agreement([(a[i][k], b[i][k]) for i in shared])
        if k == "choice":
            consensus = [i for i in shared if a[i][k] == b[i][k]]
            result["agreeing_preference_counts"] = dict(Counter(a[i][k] for i in consensus))

            def auto(i):
                s = score(records[i], "SIB") - score(records[i], "M")
                return "profile" if s > 0 else "summary" if s < 0 else "tie"

            strict = [i for i in consensus if a[i][k] in ["profile", "summary"]]
            result["strict_consensus_vs_cached_judge"] = {
                "n": len(strict),
                "same": sum(a[i][k] == auto(i) for i in strict),
                "judge_tied": sum(auto(i) == "tie" for i in strict),
            }
    body = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if out:
        save(out, body)
    print(body)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    for k in ["key", "left", "right"]:
        c.add_argument(k, type=Path)
    c.add_argument("--out", type=Path)
    args = vars(p.parse_args())
    (build if args.pop("mode") == "build" else compare)(**args)


if __name__ == "__main__":
    main()
