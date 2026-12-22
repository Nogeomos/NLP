"""Validate the separate controlled GPU run and compute paired contrasts offline."""

from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile
from statistics import mean
from .io import ROOT, rows, require, save
from .analyze import bounds, table
from gpu import run as runner


def open_zip(file):
    with zipfile.ZipFile(file) as z:
        require(z.namelist() == ["results.json"], "Expected a single results.json in the GPU zip.")
        f = z.getinfo("results.json")
        require(f.file_size < 8 * 1024**2, "Unusually large file")
        body = z.read(f)
    return json.loads(body)


def reference():
    return dict(
        protocol="controlled-v2",
        rotations=4,
        model=runner.BASE,
        prompt=runner.sha([runner.PROMPT, runner.USER, runner.SYSTEM]),
        reference=runner.sha(runner.read(runner.HERE / "reference.json")),
        source=runner.sha(Path(runner.__file__).read_text(encoding="utf-8-sig")),
    )


def validate(data, allow_partial=False):
    run = data["run"]
    for k, v in reference().items():
        require(run[k] == v, "Different protocol or source: " + k)
    for k in ["gpu", "precision", "revision", "versions"]:
        require(run.get(k), "Missing hardware/software field: " + k)
    require(
        all(
            run["versions"].get(k)
            for k in ("torch", "peft", "transformers", "accelerate", "safetensors", "bitsandbytes")
        ),
        "incomplete package versions",
    )
    require(type(data["requested"]) is int and 1 <= data["requested"] <= 360, "bad requested count")
    n = data["n"]
    require(
        type(n) is int and n == len(data["predictions"]) and 0 < n <= data["requested"],
        "invalid row count",
    )
    require(
        type(data["finished"]) is bool and data["finished"] == (n == data["requested"]),
        "incorrect completion flag",
    )
    require(
        allow_partial or (data["finished"] and n in (100, 360)),
        "Incomplete or smoke run. Use --diagnostic for troubleshooting only.",
    )
    expected = sorted(rows(ROOT / "snapshots/decisions.jsonl"), key=lambda x: x["prefix"])
    ids = {x["ref_digest"]: j for j, x in enumerate(expected)}
    labels = {}
    order = []
    for record in data["predictions"]:
        sid = record["sample_id"]
        key = hashlib.sha256(sid.encode()).hexdigest()
        require(key in ids, "unrecognized ID")
        j = ids[key]
        order.append(j)
        require(j < data["requested"] and sid not in labels, "duplicate or out-of-range ID")
        labels[sid] = [k / 100 for k in expected[j]["y"]]
        require(set(record["status"]) == {"adapter", "base"}, "status schema mismatch")
        active = set(runner.CONDITIONS)
        for k, s in record["status"].items():
            require(
                s in ("ok", "invalid_json", "wrong_schema", "no_round_id", "round_out_of_range"),
                "invalid status",
            )
            if s != "ok":
                active.remove(k)
        require(set(record["rank"]) == active, "missing or unexpected condition")
        cap = record["rank"]["summary"]["words"]
        require(3 <= cap <= 60, "bad word budget")
        for k, v in record["rank"].items():
            p = v["probs"]
            require(
                len(p) == 4
                and all(type(q) in (int, float) and math.isfinite(q) and 0 <= q <= 1 for q in p)
                and abs(sum(p) - 1) < 0.0002,
                "invalid averaged probabilities",
            )
            require(
                type(v["idx"]) is int and 0 <= v["idx"] < 4 and max(p) - p[v["idx"]] <= 1.1e-7,
                "not an argmax",
            )
            require(
                len(v["rotation_votes"]) == 4
                and all(type(x) is int and x in range(4) for x in v["rotation_votes"]),
                "invalid rotation votes",
            )
            require(type(v["words"]) is int, "word count must be an integer")
            if k == "H":
                require(v["words"] == 0, "history condition contains a note")
            elif k == "no_style":
                require(0 < v["words"] < cap, "incorrect removal")
            else:
                require(v["words"] == cap, "unmatched budget")
    require(sorted(order) == order, "different order")
    if data["finished"]:
        require(order == list(range(data["requested"])), "unmatched sample cohort")
    require(
        runner.summarize(data["predictions"], labels) == data["summary"],
        "reported aggregates do not match",
    )
    return labels


def paired_output(data, labels, folder):
    loc = folder.resolve()
    require(loc != ROOT / "results" and loc != ROOT / "snapshots", "Keep v2 separate from v1.")
    stats = []
    contrasts = []
    stability = []
    preds = data["predictions"]
    for mode in ("fallback", "complete"):
        batch = [r for r in preds if mode == "fallback" or len(r["rank"]) == len(runner.CONDITIONS)]
        if not batch:
            continue

        def chosen(r, k):
            return runner.select(r, k, mode)

        def score(r, k):
            return round(100 * labels[r["sample_id"]][chosen(r, k)])

        for k in ("first", *runner.CONDITIONS):
            q = [score(r, k) for r in batch]
            stats.append(
                dict(
                    sample=mode,
                    condition=k,
                    n=len(q),
                    mean=round(mean(q) / 100, 8),
                    hits=sum(
                        v == round(max(labels[r["sample_id"]]) * 100) for r, v in zip(batch, q)
                    ),
                    fallback=sum(k not in r["rank"] and k != "first" for r in batch),
                )
            )
        for a, b in runner.PAIRS:
            d = [score(r, a) - score(r, b) for r in batch]
            contrasts.append(
                dict(
                    sample=mode,
                    new=a,
                    reference=b,
                    n=len(batch),
                    changed=sum(chosen(r, a) != chosen(r, b) for r in batch),
                    **bounds(d),
                )
            )
    for k in runner.CONDITIONS:
        active = [r["rank"][k] for r in preds if k in r["rank"]]
        if not active:
            continue
        agree = [v["rotation_votes"].count(v["idx"]) for v in active]
        stability.append(
            dict(
                condition=k,
                n=len(active),
                all_four_agree=agree.count(4),
                mean_votes_for_final=round(mean(agree), 6),
                mean_words=round(mean(v["words"] for v in active), 4),
            )
        )
    table(folder / "controlled_scores.csv", stats)
    table(folder / "controlled_paired.csv", contrasts)
    table(folder / "rotations.csv", stability)
    save(
        folder / "quality.json",
        json.dumps(
            dict(
                n=data["n"],
                finished=data["finished"],
                requested=data["requested"],
                status=data["summary"]["quality"],
                run=data["run"],
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    return stats, contrasts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--out", type=Path, help="Use an empty folder outside v1 results")
    p.add_argument(
        "--diagnostic", action="store_true", help="Inspect a partial/smoke run, no effect estimates"
    )
    a = p.parse_args()
    d = open_zip(a.file)
    labels = validate(d, a.diagnostic)
    print("Validated", len(labels), "of", d["requested"], "cases. Status:", d["summary"]["quality"])
    if a.diagnostic:
        return
    out = a.out or ROOT / "work" / ("controlled_" + str(d["n"]))
    require(
        not out.exists() or not any(out.iterdir()), "Please provide an empty v2 results folder."
    )
    _, cs = paired_output(d, labels, out)
    print("Results in", out)
    for c in cs:
        if (c["new"], c["reference"]) == ("adapter", "base"):
            print(
                c["sample"], "adapter minus base", c["mean_delta"], "95% CI", c["lower"], c["upper"]
            )


if __name__ == "__main__":
    main()
