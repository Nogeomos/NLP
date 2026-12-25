"""Rebuild all primary, paired and exploratory evidence from text-free decisions."""

from __future__ import annotations
import argparse
import csv
import io
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from .io import ROOT, KEYS, require, rows, save

mean = statistics.mean
PAIRS = [
    ("SIB", "M"),
    ("SIB", "H"),
    ("M", "H"),
    ("IB", "M"),
    ("IB", "SIB"),
    ("IB", "H"),
    ("SIB", "first"),
    ("M", "first"),
    ("H", "first"),
    ("B", "M"),
]
MAIN = ["first"] + [c for c in KEYS if c != "A"]
LOCAL = ["first", "H", "M", "SIB", "IB", "A"]
REPS = 5000
SEED = 42
DIMS = "SIB"


def table(path, records):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    save(path, out.getvalue())


def pct(x):
    return round(100 * x, 4)


def bounds(delta, den=100):
    # Each element is one dialogue, including when it aggregates three field contrasts.
    n = len(delta)
    rng = random.Random(SEED)
    vals = sorted(sum(rng.choices(delta, k=n)) for _ in range(REPS))
    return dict(
        mean_delta=round(sum(delta) / (n * den), 8),
        lower=round(vals[REPS // 40 - 1] / (n * den), 8),
        upper=round(vals[REPS - REPS // 40 - 1] / (n * den), 8),
        wins=sum(x > 0 for x in delta),
        ties=sum(x == 0 for x in delta),
        losses=sum(x < 0 for x in delta),
    )


def sign_p(deltas):
    # Exact two-sided binomial test conditional on non-ties, not a test of the mean.
    w = sum(v > 0 for v in deltas)
    losses = sum(v < 0 for v in deltas)
    n = w + losses
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(w, losses) + 1)) / 2**n)


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    corrected = [1.0] * len(values)
    prev = 0.0
    for j, i in enumerate(order):
        prev = max(prev, min(1.0, values[i] * (len(order) - j)))
        corrected[i] = prev
    return corrected


def idx(r, k, model="cloud"):
    return 0 if k == "first" else r[model][k]


def score(r, k, model="cloud"):
    return r["y"][idx(r, k, model)]


def describe(rs, k, model="cloud"):
    scores = [score(r, k, model) for r in rs]
    gaps = [max(r["y"]) - v for r, v in zip(rs, scores)]
    within = []
    for r, v in zip(rs, scores):
        g = idx(r, k, model) // 2
        within.append(max(r["y"][2 * g : 2 * g + 2]) - v)
    require(all(0 <= a <= b for a, b in zip(within, gaps)), "invalid regret")
    return dict(
        n=len(rs),
        mean=round(mean(scores) / 100, 8),
        hits=gaps.count(0),
        hit_pct=pct(gaps.count(0) / len(rs)),
        mean_rubric=round(mean(r["rubric"][idx(r, k, model)] for r in rs), 6),
        picks_34=sum(idx(r, k, model) >= 2 for r in rs),
        between=round((sum(gaps) - sum(within)) / (len(rs) * 100), 8),
        within=round(mean(within) / 100, 8),
        regret=round(mean(gaps) / 100, 8),
    )


def paired(rs, a, b, model="cloud"):
    diff = [score(r, a, model) - score(r, b, model) for r in rs]
    moves = [idx(r, a, model) != idx(r, b, model) for r in rs]
    n = sum(moves)
    return dict(
        model=model,
        new=a,
        ref=b,
        n=len(rs),
        changed=n,
        gain=round(sum(x for x in diff if x > 0) / 100, 4),
        lost=round(-sum(x for x in diff if x < 0) / 100, 4),
        mean_abs_moved=round(sum(abs(v) for v in diff) / (100 * n), 8) if n else 0.0,
        **bounds(diff),
    )


def move_split(rs, a, b):
    for cross in (False, True):
        vals = [
            score(r, a) - score(r, b)
            for r in rs
            if idx(r, a) != idx(r, b) and (idx(r, a) // 2 != idx(r, b) // 2) == cross
        ]
        yield dict(
            new=a,
            ref=b,
            move="between" if cross else "within",
            n=len(vals),
            higher=sum(x > 0 for x in vals),
            tie=vals.count(0),
            lower=sum(x < 0 for x in vals),
            net=round(sum(vals) / (len(rs) * 100), 8),
        )


def combine(old, add):
    return "".join(k for k in DIMS if k in old + add)


def nonempty_fields(rs):
    # Avoid using H as a zero-field profile: H also changes the instruction.
    parts = []
    out = []
    sensitivity = []
    for k in DIMS:
        starts = [c for c in ("S", "I", "B", "SI", "SB", "IB") if k not in c]
        require(len(starts) == 3, "expected three matched additions")
        differences = []
        for b in starts:
            a = combine(b, k)
            v = [score(r, a) - score(r, b) for r in rs]
            differences.append(v)
            parts.append(
                dict(
                    field=k,
                    old=b,
                    new=a,
                    delta=round(mean(v) / 100, 8),
                    higher=sum(x > 0 for x in v),
                    unchanged=v.count(0),
                    lower=sum(x < 0 for x in v),
                )
            )
        ds = list(map(sum, zip(*differences)))
        est = bounds(ds, 300)
        out.append(dict(field=k, n=len(rs), **est, sign_p=sign_p(ds)))
        for name, check in [
            ("t2", lambda r: r["t"] == 2),
            ("t34", lambda r: r["t"] in (3, 4)),
            ("t5plus", lambda r: r["t"] >= 5),
            ("no_abstention", lambda r: min(r["refs"]) == 1),
            ("unique_best", lambda r: r["y"].count(max(r["y"])) == 1),
        ]:
            batch = [v for v, r in zip(ds, rs) if check(r)]
            sensitivity.append(
                dict(field=k, split=name, n=len(batch), mean_delta=round(mean(batch) / 300, 8))
            )
    for row, p in zip(out, holm([o["sign_p"] for o in out])):
        row["holm_sign_p"] = round(p, 8)
        row["sign_p"] = round(row["sign_p"], 8)
    return out, parts, sensitivity


def slot_checks(rs):
    out = []
    for cond in ("first", "H", "M", "SIB", "IB"):
        for g in (1, 0, -1):
            items = [
                r
                for r in rs
                if (max(r["y"][:2]) > max(r["y"][2:])) - (max(r["y"][:2]) < max(r["y"][2:])) == g
            ]
            out.append(
                dict(
                    condition=cond,
                    better_pair={1: "12", 0: "tie", -1: "34"}[g],
                    **describe(items, cond),
                )
            )
    return out


def build(source, target):
    data = list(rows(source / "decisions.jsonl"))
    require([r["id"] for r in data] == list(range(1, 361)), "unexpected cases or order")
    rs = [r for r in data if set(r["local"]) == set(LOCAL[1:]) and "A" in r["cloud"]]
    require(len(rs) == 86, "check intersection before publishing")
    informative = [r for r in data if max(r["y"]) >= 50 and max(r["y"]) - min(r["y"]) >= 30]
    unique = [r for r in data if r["y"].count(max(r["y"])) == 1]
    subgroups = {
        "main": data,
        "oracle_filtered": informative,
        "unique_best": unique,
        "t2": [r for r in data if r["t"] == 2],
        "t34": [r for r in data if 3 <= r["t"] <= 4],
        "t5plus": [r for r in data if r["t"] >= 5],
    }
    summary = [
        dict(subset=k, condition=c, **describe(batch, c))
        for k, batch in subgroups.items()
        for c in MAIN
    ]
    table(target / "scores.csv", summary)
    # Deterministic bounds on the historical first 100. No missing-at-random assumption.
    first100 = [r for r in data if r["first100"]]
    require(len(first100) == 100, "unexpected local cohort")
    missing = []
    for key in LOCAL:
        available = [x for x in first100 if key == "first" or key in x["local"]]
        absent = [x for x in first100 if key != "first" and key not in x["local"]]
        value = sum(score(x, key, "local") for x in available)

        def fill(rule):
            return round((value + sum(rule(x["y"]) for x in absent)) / (100 * len(first100)), 8)

        missing.append(
            dict(
                condition=key,
                observed=len(available),
                missing=len(absent),
                observed_mean=round(value / (100 * len(available)), 8),
                minimum=fill(min),
                maximum=fill(max),
            )
        )
    table(target / "missing_bounds.csv", missing)
    table(
        target / "paired_86.csv",
        [
            dict(model=m, condition=c, **describe(rs, c, m))
            for m in ("cloud", "local")
            for c in LOCAL
        ],
    )
    table(
        target / "paired_differences.csv",
        [paired(data, a, b) for a, b in PAIRS]
        + [
            paired(rs, a, b, m)
            for m in ("local", "cloud")
            for a, b in [
                ("SIB", "H"),
                ("SIB", "M"),
                ("A", "SIB"),
                ("A", "H"),
                ("A", "M"),
                ("A", "first"),
            ]
        ],
    )
    table(target / "switches.csv", [o for a, b in PAIRS for o in move_split(data, a, b)])
    table(target / "slot_groups.csv", slot_checks(data))
    effects, parts, sensitivity = nonempty_fields(data)
    table(target / "fields.csv", effects)
    table(target / "field_components.csv", parts)
    # Keep the number of profile fields fixed. Word counts can still differ.
    swaps = [("B", "S"), ("B", "I"), ("SB", "SI"), ("IB", "SI")]
    cs = [
        dict(model="cloud", add=a, drop=b, **bounds([score(r, a) - score(r, b) for r in data]))
        for a, b in swaps
    ]
    all_swaps = [sum(score(r, a) - score(r, b) for a, b in swaps) for r in data]
    table(
        target / "swaps.csv",
        cs + [dict(model="cloud", add="B", drop="average", **bounds(all_swaps, 400))],
    )
    table(
        target / "position.csv",
        [
            dict(
                model=m,
                condition=k,
                n=len(batch),
                **{
                    v: sum(r["order"][j] == idx(r, k, m) for r in batch)
                    for j, v in enumerate("ABCD")
                },
            )
            for m, batch, ks in [("cloud", data, MAIN), ("local", rs, LOCAL)]
            for k in ks
        ],
    )
    table(
        target / "differences_histogram.csv",
        [
            dict(delta=d / 100, count=q)
            for d, q in sorted(Counter(score(r, "SIB") - score(r, "M") for r in data).items())
        ],
    )
    table(
        target / "movement.csv",
        [
            dict(
                compare="full-minus-summary",
                id=r["id"],
                t=r["t"],
                full_slot=idx(r, "SIB") + 1,
                summary_slot=idx(r, "M") + 1,
                full_score=score(r, "SIB") / 100,
                summary_score=score(r, "M") / 100,
                delta=(score(r, "SIB") - score(r, "M")) / 100,
            )
            for r in data
            if idx(r, "SIB") != idx(r, "M")
        ],
    )
    table(target / "field_sensitivity.csv", sensitivity)
    table(
        target / "coverage.csv",
        [
            dict(
                subset=name,
                n=len(group),
                mean_random=round(mean(mean(r["y"]) for r in group) / 100, 8),
                mean_best=round(mean(max(r["y"]) for r in group) / 100, 8),
                mean_worst=round(mean(min(r["y"]) for r in group) / 100, 8),
                low=sum(max(r["y"]) < 50 for r in group),
                tie_best=sum(r["y"].count(max(r["y"])) > 1 for r in group),
                all_equal=sum(max(r["y"]) == min(r["y"]) for r in group),
                random_hit_pct=round(mean(r["y"].count(max(r["y"])) * 25 for r in group), 6),
                **{
                    f"slot_{j + 1}": round(mean(r["y"][j] for r in group) / 100, 8)
                    for j in range(4)
                },
            )
            for name, group in {**subgroups, "paired86": rs}.items()
        ],
    )
    other = []
    for metric in ("hit", "rubric"):

        def m(r, k):
            return r["rubric"][idx(r, k)] if metric == "rubric" else int(score(r, k) == max(r["y"]))

        for label, sets in [
            ("full-summary", [("SIB", "M")]),
            ("B added", [("IB", "I"), ("SB", "S"), ("SIB", "SI")]),
        ]:
            ds = [sum(m(r, a) - m(r, b) for a, b in sets) for r in data]
            other.append(dict(metric=metric, contrast=label, **bounds(ds, den=len(sets))))
    table(target / "secondary.csv", other)
    table(
        target / "lengths.csv",
        [
            dict(
                input=k,
                mean=round(mean(r["words"][k] for r in data), 5),
                minimum=min(r["words"][k] for r in data),
                maximum=max(r["words"][k] for r in data),
            )
            for k in MAIN[2:]
        ],
    )
    table(
        target / "checks.csv",
        [
            dict(
                field=k,
                model=m,
                n=len(refs),
                in_range=refs.count(1),
                abstained=refs.count(0),
                missing=refs.count(-1),
                out_of_range=refs.count(-2),
            )
            for m, col in [("teacher", "refs"), ("adapter", "refs_A")]
            for j, k in enumerate(DIMS)
            for refs in [[r[col][j] for r in data if col in r]]
        ],
    )
    table(
        target / "legacy_log.csv",
        json.loads((source / "metadata.json").read_text())["training"]["log_history"],
    )
    info = {
        "n": len(data),
        "n_86": len(rs),
        "n_168": len(informative),
        "local_counts": dict(Counter(k for r in data for k in r["local"])),
        "paired_ranker_clip": sum(r["clip"] for r in rs),
        "paired_extract_clip": sum(r["clip_extract"] for r in rs),
        "tie_handling": "any candidate attaining the maximum counts as a hit",
        "seed": SEED,
        "bootstrap_per_contrast": REPS,
        "change_of_at_least_030": sum(abs(score(r, "SIB") - score(r, "M")) >= 30 for r in data),
    }
    save(target / "audit.json", json.dumps(info, indent=2) + "\n")
    print("Rebuilt tables in", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "snapshots")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    build(args.input, args.out)
