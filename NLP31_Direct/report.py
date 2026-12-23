"""Validate a self-contained, text-free return archive before writing or using it."""

from __future__ import annotations
import io
import math
import re
import zipfile
from records import (
    FROZEN,
    TRAINED,
    MODEL,
    VER,
    NTEST,
    HERE,
    check,
    encode,
    parse,
    read,
    sha,
    write,
    code_id,
)
from network import ACC, LIBS, TRAIN_HYPER, lr_at
from forecast import NUM_INTENT, MAX_NEW


def keys(obj, names):
    check(
        isinstance(obj, dict) and set(obj) == set(names),
        "Unexpected fields, check package version or progress.",
    )


def number(x, lo, hi):
    check(type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi, "Invalid numeric result.")


def integer(x, lo, hi):
    check(type(x) is int and lo <= x <= hi, "Integer out of bounds.")


def digest(s):
    check(isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s), "Invalid fingerprint.")


def run_check(run):
    keys(run, ["gpu", "precision", "versions", "revision"])
    check(
        isinstance(run["gpu"], str) and re.fullmatch(r"[a-zA-Z0-9 +()._-]{1,96}", run["gpu"]),
        "Unexpected GPU name.",
    )
    check(run["precision"] == "bfloat16/NF4/SDPA", "Unexpected precision.")
    keys(run["versions"], LIBS)
    for s in run["versions"].values():
        check(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9.+_-]{1,64}", s), "Invalid library version.")
    digest(run["revision"])


def validate_score(xs, t):
    check(type(xs) is list and len(xs) == 3, "Need total, first and first-eight losses.")
    for x in xs:
        number(x, 0, 1000 * t)
    total, first, eight = xs
    check(
        first <= eight <= total and (t > 8 or total == eight) and (t > 1 or first == total),
        "Corrupt partial NLL.",
    )


def validate_log(log, n, done=True):
    total = math.ceil(n / ACC)
    check(
        isinstance(log, list) and len(log) <= total and (not done or len(log) == total),
        "Wrong training step count.",
    )
    for step, row in enumerate(log, 1):
        check(type(row) is list and len(row) == 5, "Incorrect training log format.")
        integer(row[0], step, step)
        size = min(ACC, n - ACC * (step - 1))
        integer(row[1], size, size)
        number(row[2], 0, 1)
        check(abs(row[2] - lr_at(step, total)) < 1e-12, "Learning rate mismatch.")
        number(row[3], 0, 1000)
        number(row[4], 0, 1e12)
    if log:
        check(log[0][4] > 0, "No training gradients.")


def validate_fit(obj, n):
    keys(obj, ["initial", "final", "nparam", "log", "order"])
    for f in ["initial", "final", "order"]:
        digest(obj[f])
    check(obj["initial"] != obj["final"], "Training did not change the adapter.")
    integer(obj["nparam"], 3686400, 3686400)
    validate_log(obj["log"], n)


def check_grade(g):
    keys(g, ["len", "empty", "cut", "flag", "prob"])
    integer(g["len"], 0, MAX_NEW)
    for k in ["empty", "cut", "flag"]:
        integer(g[k], 0, 1)
    check(not g["cut"] or g["len"] == MAX_NEW, "Bad cutoff flag.")
    vec = g["prob"]
    check(type(vec) is list and len(vec) == 5, "Wrong grade count.")
    for v in vec:
        integer(v, 0, 1_000_000)
    check(sum(vec) == 1_000_000 and (not g["empty"] or vec[0] == 1_000_000), "Invalid grades.")


def validate(d):
    keys(
        d,
        [
            "version",
            "code",
            "model",
            "run",
            "phase",
            "n",
            "test",
            "fits",
            "training",
            "shift_max",
            "peak_mib",
            "intent",
        ],
    )
    check(
        d["version"] == VER and d["code"] == code_id() and d["model"] == MODEL,
        "Use analysis.py from the same release.",
    )
    run_check(d["run"])
    number(d["shift_max"], 0, 0.05)
    integer(d["peak_mib"], 0, 1024 * 1024)
    ref = read(HERE / "reference.json")
    n = d["n"]
    integer(n, 1, NTEST)
    stage = d["phase"]
    check(stage in ("frozen", "trained", "complete"), "Unknown phase.")
    check(type(d["test"]) is list and len(d["test"]) == n, "Wrong number of rows.")
    required = list(FROZEN)
    keys(d["fits"], [] if stage == "frozen" else list(TRAINED))
    if stage == "frozen":
        check(d["training"] is None, "Must not train during frozen study.")
    else:
        check(d["training"] == TRAIN_HYPER, "Training setup changed.")
        for arm, models in TRAINED.items():
            required.extend(models)
            obj = d["fits"][arm]
            validate_fit(obj, ref["train_count"])
            check(obj["order"] == ref["train_order"], "Training order changed.")
        a, b = d["fits"]["H"], d["fits"]["P"]
        check(
            a["initial"] == b["initial"] and a["final"] != b["final"], "Check adapter reset between runs."
        )
    for i, row in enumerate(d["test"]):
        keys(row, ["i", "scores"])
        integer(row["i"], i, i)
        keys(row["scores"], required)
        meta = ref["meta"][i]
        for v in row["scores"].values():
            validate_score(v, meta[2])
        if meta[7]:
            for k in ("F", "P") if stage != "frozen" else ("F",):
                check(
                    row["scores"][k + "P"] == row["scores"][k + "A"],
                    "Identical notes must have identical cached losses.",
                )
    count = min(NUM_INTENT, n) if stage == "complete" else 0
    check(
        isinstance(d["intent"], list) and len(d["intent"]) == count,
        "Unexpected semantic evaluation length.",
    )
    for i, z in enumerate(d["intent"]):
        keys(z, ["i", "HH", "PP", "same"])
        integer(z["i"], i, i)
        integer(z["same"], 0, 1)
        check_grade(z["HH"])
        check_grade(z["PP"])
        if z["same"]:
            check(z["PP"]["prob"] == z["HH"]["prob"], "Duplicate texts received different grades.")
    return d


def load_zip(file):
    with zipfile.ZipFile(file, "r") as z:
        check(
            z.namelist() == ["results.json"] and z.getinfo("results.json").file_size < 3_000_000,
            "Expected one small results.json.",
        )
        obj = parse(z.read("results.json").decode("utf-8"))
    keys(obj, ["payload", "checksum"])
    check(sha(obj["payload"]) == obj["checksum"], "Result archive checksum mismatch.")
    return validate(obj["payload"])


def export(data, path):
    validate(data)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("results.json", encode({"payload": data, "checksum": sha(data)}))
    b.seek(0)
    check(load_zip(b) == data, "Archive roundtrip failed.")
    write(path, b.getvalue())
    return path
