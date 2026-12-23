"""Numeric-only exports, strict re-import, and cell-independent sanity checks."""

from __future__ import annotations
import math
import re
import zipfile
from pathlib import Path

from data import (
    CELLS,
    MAX_NEW,
    MODEL,
    PILOT,
    SCALE,
    STUDY_SIZE,
    VERSION,
    encode,
    ensure,
    parse,
    reference,
    sha,
    study_id,
)
from gpu import LIBS
from predict import selection


def keys(obj, fields):
    ensure(isinstance(obj, dict) and set(obj) == set(fields), "Unexpected fields in result")


def integer(x, lo, hi):
    ensure(type(x) is int and lo <= x <= hi, "Expected an integer within limits")


def vector(xs, n, lo, hi):
    ensure(type(xs) is list and len(xs) == n, "Wrong array length")
    for x in xs:
        integer(x, lo, hi)


def prob(v, n):
    vector(v, n, 0, SCALE)
    ensure(sum(v) == SCALE, "Probabilities do not sum to 1")


def check_run(run):
    keys(run, ("gpu", "precision", "versions", "revision"))
    ensure(
        isinstance(run["gpu"], str) and re.fullmatch(r"[A-Za-z0-9 +()._-]{1,96}", run["gpu"]),
        "Unexpected GPU model name",
    )
    ensure(run["precision"] in ("torch.bfloat16", "torch.float16"), "Unexpected precision")
    ensure(re.fullmatch("[a-f0-9]{64}", run["revision"]), "Bad revision digest")
    keys(run["versions"], LIBS)
    for v in run["versions"].values():
        ensure(
            isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9.+_-]{1,64}", v), "Unexpected package version"
        )


def validate_row(row, i, meta):
    keys(
        row,
        (
            "i",
            "id",
            "words",
            "note_tokens",
            "lengths",
            "cut",
            "flag",
            "rank",
            "identity",
            "grades",
            "overlap",
        ),
    )
    integer(row["i"], i, i)
    ensure(row["id"] == meta["id"], "Wrong sample or order")
    integer(row["words"], meta["words"], meta["words"])
    vector(row["note_tokens"], 2, 1, 8192)
    vector(row["lengths"], 12, 1, MAX_NEW)
    vector(row["cut"], 12, 0, 1)
    vector(row["flag"], 12, 0, 1)
    ensure(all(not t or n == MAX_NEW for t, n in zip(row["cut"], row["lengths"])), "Inconsistent token cap")
    ids = row["identity"]
    vector(ids, 16, 0, 16)
    seen = {}
    for j, k in enumerate(ids):
        if k == 0:
            ensure(j < 12, "Missing original candidate")
            continue
        if k not in seen:
            ensure(k == len(seen) + 1, "Bad within-row candidate IDs")
            seen[k] = j
    ensure(len(set(ids[12:])) == 4, "Lost original candidates")
    n = len(seen)
    ensure(type(row["grades"]) is list and len(row["grades"]) == n, "Wrong grade count")
    for v in row["grades"]:
        prob(v, 5)
    vector(row["overlap"], n, 0, SCALE)
    keys(row["rank"], CELLS)
    for cell in CELLS:
        vs = row["rank"][cell]
        ensure(type(vs) is list and len(vs) == 4, "Need all four rotations")
        for v in vs:
            prob(v, 4)
        chosen, _, totals = selection(vs, meta["order"])
        ensure(math.isclose(sum(totals), 4 * SCALE) and totals[chosen] == max(totals), "Invalid selection")


def assembly(rows, run, requested, protocol):
    payload = {
        "version": VERSION,
        "source": protocol,
        "model": MODEL,
        "requested": requested,
        "n": len(rows),
        "complete": len(rows) == requested,
        "run": run,
        "rows": rows,
    }
    return {"payload": payload, "checksum": sha(payload)}


def validate(obj, protocol=None, refs=None, diagnostic=False):
    keys(obj, ("payload", "checksum"))
    p = obj["payload"]
    ensure(sha(p) == obj["checksum"], "Result checksum mismatch")
    keys(p, ("version", "source", "model", "requested", "n", "complete", "run", "rows"))
    ensure(
        p["version"] == VERSION and p["model"] == MODEL and p["source"] == (protocol or study_id()),
        "Wrong package/protocol. Use the matching analysis.py.",
    )
    check_run(p["run"])
    integer(p["requested"], 1, STUDY_SIZE)
    integer(p["n"], 1, p["requested"])
    ensure(
        p["complete"] is (p["n"] == p["requested"])
        and type(p["rows"]) is list
        and len(p["rows"]) == p["n"],
        "Bad completion data",
    )
    if not diagnostic:
        ensure(
            p["complete"] and p["n"] in (PILOT, STUDY_SIZE),
            "For incomplete or smoke results use --diagnostic",
        )
    refs = refs or reference()["cases"]
    for i, r in enumerate(p["rows"]):
        validate_row(r, i, refs[i])
    return p


def load_zip(path, diagnostic=False):
    with zipfile.ZipFile(path) as z:
        ensure(z.namelist() == ["results.json"], "Expected only results.json")
        ensure(z.getinfo("results.json").file_size <= 8 * 1024 * 1024, "Unexpectedly large archive")
        obj = parse(z.read("results.json").decode("utf-8"))
    return validate(obj, diagnostic=diagnostic)


def export(folder, rows, run, requested, protocol, refs):
    n = len(rows)
    if not n:
        return None
    obj = assembly(rows, run, requested, protocol)
    validate(obj, protocol, refs, True)
    if n == requested and n in (PILOT, STUDY_SIZE):
        filename = f"NLP31_stage_{n}.zip"
    elif n == requested:
        filename = f"SMOKE_{n}.zip"
    else:
        filename = f"PARTIAL_to_{requested}.zip"
    p = Path(folder) / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".zip.part")
    info = zipfile.ZipInfo("results.json", (2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(info, encode(obj).encode("utf-8"))
    tmp.replace(p)
    return p


def health(rows):
    n = len(rows)
    empty = sum(r["identity"][:12].count(0) for r in rows)
    clips = sum(sum(r["cut"]) for r in rows)
    same = sum(len(set(r["identity"][i : i + 4]) - {0}) <= 1 for r in rows for i in (0, 4, 8))
    warnings = []
    if empty:
        warnings.append(f"{empty}/{12 * n} empty predictions (scored 0)")
    if clips / (12 * n) > 0.10:
        warnings.append(f"{clips}/{12 * n} predictions hit token cap")
    if same / (3 * n) > 0.20:
        warnings.append(f"{same}/{3 * n} pools with <2 distinct nonempty options")
    if n >= 10 and len({max(range(5), key=v.__getitem__) for r in rows for v in r["grades"]}) == 1:
        warnings.append("Judge uses only one modal label; inspect bridge before interpretation")
    return warnings
