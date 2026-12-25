"""Descriptive checks on word reuse. None of these target similarities enters a ranking prompt."""

import argparse
from pathlib import Path
from statistics import mean
from .language import tokenize, overlap
from .io import ROOT, DIMS, corpus, rows, require, jsonlines
from .analyze import idx, table, bounds


def extract(root, out):
    hist, candidates, judge, summ, profile = corpus(root)
    records = []
    for n, sid in enumerate(sorted(hist), 1):
        x = hist[sid]
        words = set(
            tokenize(" ".join(m["content"] for m in x["history"] if m["role"] == "user"), True)
        )

        def note(k):
            if k == "M":
                return summ[sid]["summary"]
            return " ".join(
                profile[sid][DIMS[q]]["summary"]
                for q in k
                if profile[sid][DIMS[q]]["has_sufficient_evidence"]
            )

        shared = {}
        for k in ["S", "I", "B", "SIB", "M"]:
            terms = set(tokenize(note(k), True))
            shared[k] = [len(words & terms), len(terms), len(words)]
        record = dict(id=n, terms=shared, tfidf=judge[sid]["lexical_cosines"])
        for filtered, name in [(False, "dice"), (True, "filtered_dice")]:
            y = tokenize(x["target_user_utterance"], filtered)
            record[name] = [
                round(overlap(y, tokenize(c, filtered)), 8) for c in candidates[sid]["candidates"]
            ]
        records.append(record)
    jsonlines(out / "wording.jsonl", records)


def analyze(source, out):
    data = list(rows(source / "decisions.jsonl"))
    text = list(rows(source / "wording.jsonl"))
    require(len(data) == len(text) == 360, "expected the pilot")
    require(all(r["id"] == x["id"] for r, x in zip(data, text)), "different order")
    info = []
    for k in ["S", "I", "B", "SIB", "M"]:
        vals = [x["terms"][k] for x in text if x["terms"][k][1] > 0]
        info.append(
            dict(
                note=k,
                n=len(vals),
                mean_matched=round(mean(v[0] for v in vals), 7),
                share_in_users=round(mean(v[0] / v[1] for v in vals), 7),
                user_coverage=round(mean(v[0] / v[2] if v[2] else 0 for v in vals), 7),
            )
        )
    table(out / "wording.csv", info)
    cs = {
        "full-summary": [("SIB", "M")],
        "B_added": [("IB", "I"), ("SB", "S"), ("SIB", "SI")],
        "S_added": [("SI", "I"), ("SB", "B"), ("SIB", "IB")],
        "I_added": [("SI", "S"), ("IB", "B"), ("SIB", "SB")],
    }
    effects = []
    for metric in ["tfidf", "dice", "filtered_dice"]:

        def value(r, x, k):
            return round(10000 * x[metric][idx(r, k)])

        for k, sets in cs.items():
            d = [sum(value(r, x, a) - value(r, x, b) for a, b in sets) for r, x in zip(data, text)]
            effects.append(dict(metric=metric, comparison=k, **bounds(d, len(sets) * 10000)))
    table(out / "surface_checks.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "snapshots")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--extract", type=Path)
    a = p.parse_args()
    if a.extract:
        extract(a.extract, a.input)
    analyze(a.input, a.out)
