"""Post-hoc dialogue analysis plus a separate held-out check of lexical reuse."""

import argparse
import csv
import random
import re
from collections import Counter
from statistics import mean
from pathlib import Path
from .io import ROOT, PILOT, cache, require, rows, permute, jsonlines, consistent_turns
from .analyze import score, idx, paired, describe, table, REPS, SEED

STOP = set(
    """a an the and but or nor so yet if then than to in of on with by as at for from into this that
these those there is are was were be been being have has had do does did i me my we us our you your he
him his she her they them their it its what why when where which how can could should will would may might
please not no yes""".split()
)


def tokenize(text, filtered=False):
    words = re.findall("[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return Counter(w for w in words if not filtered or (w not in STOP and not w.isdigit()))


def overlap(a, b):
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values()) or 1)


def recurrence(row, filtered=False):
    turns = [tokenize(t["content"], filtered) for t in row["history"][-4::2]]
    output = tokenize(row["target_user_utterance"], filtered)
    return [round(overlap(*turns), 8), round(overlap(turns[-1], output), 8)]


def lexical_pick(history, candidates, order):
    # Deliberately accepts no target, future score, profile or summary.
    current = tokenize(history[-2]["content"])
    return max(order, key=lambda j: overlap(current, tokenize(candidates[j])))


def extract(root, out):
    pool = cache(root / "data/processed", "full_test_pool")
    pilot = cache(root / "data/processed", "pilot_test")
    cand = cache(root / "outputs" / PILOT, "candidates")
    require(
        len(pool) == 999 and len(pilot) == 360 and set(pilot) <= set(pool), "unexpected sample set"
    )
    cohort = []
    for group, ids in [("pilot", sorted(pilot)), ("remaining", sorted(set(pool) - set(pilot)))]:
        for j, sid in enumerate(ids, 1):
            row = pool[sid]
            consistent_turns(row)
            x = dict(
                subset=group,
                id=j,
                t=row["prefix_rounds"],
                plain=recurrence(row),
                filtered=recurrence(row, True),
            )
            if x["t"] >= 3:
                # Additional post-hoc diagnostic with four distinct user messages.
                previous = [tokenize(m["content"]) for m in row["history"][-6:-2:2]]
                x["separated"] = [round(overlap(*previous), 8), x["plain"][1]]
            if group == "pilot":
                require(row == pilot[sid], "mismatched history")
                x["lex"] = lexical_pick(
                    row["history"], cand[sid]["candidates"], permute("42:" + sid)
                )
            cohort.append(x)
    jsonlines(out / "recurrence.jsonl", cohort)


def estimate(group, key, tau, ci):
    pairs = [(int(r[key][0] >= tau), int(r[key][1] >= tau)) for r in group]
    counts = Counter(pairs)

    def rates(ct):
        n1 = ct[(1, 1)] + ct[(1, 0)]
        n0 = ct[(0, 1)] + ct[(0, 0)]
        return (ct[(1, 1)] / n1 if n1 else None, ct[(0, 1)] / n0 if n0 else None)

    p, q = rates(counts)
    result = dict(
        n=len(group),
        high_high=counts[(1, 1)],
        high_low=counts[(1, 0)],
        low_high=counts[(0, 1)],
        low_low=counts[(0, 0)],
        rate_high=round(p, 7) if p is not None else "",
        rate_low=round(q, 7) if q is not None else "",
        diff=round(p - q, 7) if p is not None and q is not None else "",
        lower="",
        upper="",
    )
    if ci:
        rng = random.Random(SEED)
        vals = []
        for _ in range(REPS):
            a, b = rates(Counter(rng.choices(pairs, k=len(pairs))))
            if a is not None and b is not None:
                vals.append(a - b)
        require(len(vals) == REPS, "bootstrap produced empty group")
        vals.sort()
        result.update(
            lower=round(vals[REPS // 40 - 1], 7), upper=round(vals[REPS * 39 // 40 - 1], 7)
        )
    return result


def analyze(source, target):
    cohort = list(rows(source / "recurrence.jsonl"))
    data = list(rows(source / "decisions.jsonl"))
    cont = []
    for split in ["pilot", "remaining"]:
        g = [r for r in cohort if r["subset"] == split]
        require(len(g) == (360 if split == "pilot" else 639), "wrong cohort")
        for f, tau in [("plain", 0.5), ("plain", 0.4), ("plain", 0.6), ("filtered", 0.5)]:
            cont.append(
                dict(
                    subset=split,
                    t="all",
                    tokens=f,
                    threshold=tau,
                    **estimate(g, f, tau, tau == 0.5 and f == "plain"),
                )
            )
        for length in sorted(set(r["t"] for r in g)):
            cont.append(
                dict(
                    subset=split,
                    t=length,
                    tokens="plain",
                    threshold=0.5,
                    **estimate([r for r in g if r["t"] == length], "plain", 0.5, False),
                )
            )
    table(target / "recurrence.csv", cont)
    table(
        target / "separated.csv",
        [
            dict(
                subset=split,
                t="3+",
                tokens="plain",
                threshold=0.5,
                **estimate(
                    [r for r in cohort if r["subset"] == split and r["t"] >= 3],
                    "separated",
                    0.5,
                    True,
                ),
            )
            for split in ["pilot", "remaining"]
        ],
    )
    pilot = [x for x in cohort if x["subset"] == "pilot"]
    require(len(data) == len(pilot), "wrong pilot size")
    for r, x in zip(data, pilot):
        require(r["id"] == x["id"] and r["t"] == x["t"], "join mismatch")
        r["cloud"]["lex"] = x["lex"]
        r["past"], r["future"] = x["plain"]
    table(
        target / "lexical.csv",
        [
            dict(
                past=h,
                future=u,
                condition=k,
                **describe(
                    [
                        r
                        for r in data
                        if (h == "all" or (r["past"] >= 0.5) == h)
                        and (u == "all" or (r["future"] >= 0.5) == u)
                    ],
                    k,
                ),
            )
            for h in ["all", True, False]
            for u in ["all", True, False]
            for k in ["lex", "M", "SIB", "H", "IB", "first"]
        ],
    )
    table(
        target / "continuity_deltas.csv",
        [
            dict(
                prior=group, **paired([r for r in data if (r["past"] >= 0.5) == group], "SIB", "M")
            )
            for group in (True, False)
        ],
    )
    diff = {r["id"]: r for r in data if idx(r, "SIB") != idx(r, "M")}
    with (source / "coding.csv").open(encoding="utf-8") as f:
        coded = list(csv.DictReader(f))
    require(
        len(coded) == len(diff) and set(int(x["id"]) for x in coded) == set(diff), "coding mismatch"
    )
    tagged = []
    for field in ("action", "relation"):
        for tag in sorted({x[field] for x in coded}):
            g = [diff[int(r["id"])] for r in coded if r[field] == tag]
            d = [score(x, "SIB") - score(x, "M") for x in g]
            tagged.append(
                dict(
                    dimension=field,
                    code=tag,
                    n=len(g),
                    within=sum(idx(r, "SIB") // 2 == idx(r, "M") // 2 for r in g),
                    higher=sum(x > 0 for x in d),
                    equal=d.count(0),
                    lower=sum(x < 0 for x in d),
                    net=round(sum(d) / 100, 4),
                    oracle=round(mean(max(x["y"]) for x in g) / 100, 6),
                    mean_delta=round(mean(d) / 100, 6),
                )
            )
    table(target / "reading.csv", tagged)
    print("Lexical and coding tables rebuilt.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        type=Path,
        help="Path to private NLP project with original data, used only to rebuild inputs",
    )
    parser.add_argument("--input", type=Path, default=ROOT / "snapshots")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.extract:
        extract(args.extract, args.input)
    analyze(args.input, args.out)
