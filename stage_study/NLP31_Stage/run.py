"""Stage-placement study. Double-click START.cmd from the existing Windows NLP project."""

from __future__ import annotations
import argparse
import contextlib
import os
from pathlib import Path
import platform
import sys
import time
import traceback

from data import (
    HERE,
    MODEL,
    PILOT,
    STUDY_SIZE,
    VERSION,
    choose_root,
    ensure,
    load,
    read,
    save,
    sha,
    study_id,
)
from gpu import Qwen, offline
from predict import parse_output, process, quantize
from report import check_run, export, health, validate_row

WORK = HERE / "work"


@contextlib.contextmanager
def writer(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".running").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another process is already using work. Close other copies of START.cmd."
            ) from exc
        yield


def checked(p):
    box = read(p)
    ensure(
        sha(box["value"]) == box["checksum"],
        "Interrupted or changed state: " + p.name + ". Keep a backup, do not edit the file.",
    )
    return box["value"]


def store(p, data):
    save(p, {"value": data, "checksum": sha(data)})


def manifest(folder, source, run=None):
    f = folder / "settings.json"
    if f.exists():
        current = checked(f)
        ensure(
            current["source"] == source and current["version"] == VERSION,
            "Package changed. Use an intact copy of the same package.",
        )
        ensure(
            run is None or current["run"] == run,
            "Model, GPU or environment changed. Use a fresh directory. Do not combine runs.",
        )
        check_run(current["run"])
        return current
    ensure(run is not None, "No saved run. Start with START.cmd first.")
    check_run(run)
    current = {"source": source, "version": VERSION, "run": run}
    store(f, current)
    return current


def state_path(folder, i):
    return folder / "private" / f"{i + 1:03d}.json"


class Cache:
    """A write after every model call. Recovery checks the input and protocol for every event."""

    def __init__(self, folder, settings, index, record, engine, verbose=False):
        self.path = state_path(folder, index)
        self.engine = engine
        self.verbose = verbose
        self.calls = 0
        self.seen = set()
        signature = sha([settings, index, record["id"]])
        if self.path.is_file():
            self.state = checked(self.path)
            ensure(self.state["signature"] == signature, "Wrong checkpoint identifier")
        else:
            self.state = {"signature": signature, "events": {}}
        self.events = self.state["events"]
        self.committed = False

    def event(self, k, x, fn):
        tag = sha(x)
        ensure(k not in self.seen, "Duplicate step")
        self.seen.add(k)
        if k in self.events:
            ensure(self.events[k][0] == tag, "Changed input at " + k)
            return self.events[k][1]
        ensure(self.engine is not None, "Incomplete checkpoint at " + k)
        ensure("result" not in self.state, "Missing event in completed checkpoint")
        if self.verbose and (
            k.startswith("gen/") or (k.startswith("rank/") and k.endswith("/0")) or k == "judge/1"
        ):
            print("   " + k, flush=True)
        v = fn()
        self.calls += 1
        self.events[k] = [tag, v]
        store(self.path, self.state)
        return v

    def generate(self, k, msgs, cap):
        ensure(not self.committed, "Cannot generate after evaluation")
        return self.event(k, [msgs, cap], lambda: parse_output(*self.engine.generate(msgs, cap)))

    def prob(self, k, msgs, alphabet):
        ensure(k.startswith("judge/") == self.committed, "Wrong phase")
        return self.event(k, [msgs, alphabet], lambda: quantize(self.engine.prob(msgs, alphabet)))

    def commit(self, tag):
        ensure(len(self.seen) == 48 and not self.committed, "Unexpected number of prediction calls")
        if "lock" in self.state:
            ensure(tag == self.state["lock"], "Changed predictions after lock")
        else:
            ensure(self.engine is not None, "Missing prediction lock")
            self.state["lock"] = tag
            store(self.path, self.state)
        self.committed = True

    def tokens(self, text):
        ensure(self.committed, "Wrong phase")
        return self.event("tokens/" + str(len(self.seen)), text, lambda: self.engine.tokens(text))

    def finish(self, row):
        ensure(set(self.events) == self.seen, "Unexpected events in checkpoint")
        if "result" in self.state:
            ensure(row == self.state["result"], "Mismatch on deterministic replay")
        else:
            ensure(self.engine is not None, "Incomplete checkpoint")
            self.state["result"] = row
            store(self.path, self.state)


def replay(folder, index, meta, prefix, held, settings):
    c = Cache(folder, settings, index, meta, None)
    row, gen = process(index, meta, prefix, held, c)
    validate_row(row, index, meta)
    return row, gen


def eta(t):
    t = max(0, round(t))
    return f"{t // 3600:02d}:{(t // 60) % 60:02d}:{t % 60:02d}"


def execute(folder, corpus, limit, source, engine=None):
    prefixes, held, refs = corpus
    settings = manifest(folder, source, engine.run if engine is not None else None)
    run = settings["run"]
    rows = []
    start = time.monotonic()
    fresh = 0
    sec = 0.0
    path = None
    try:
        for i in range(limit):
            p = state_path(folder, i)
            if engine is None and (not p.is_file() or "result" not in checked(p)):
                break
            t0 = time.monotonic()
            c = Cache(folder, settings, i, refs[i], engine, verbose=i < 2)
            row, _ = process(i, refs[i], prefixes[i], held[i], c)
            validate_row(row, i, refs[i])
            rows.append(row)
            if c.calls:
                fresh += 1
                sec += time.monotonic() - t0
            n = len(rows)
            label = (
                "cached"
                if not c.calls
                else f"{time.monotonic() - t0:.1f}s, rough remaining {eta((limit - n) * sec / fresh)}"
            )
            print(f"[{n:3d}/{limit}] {label}, elapsed {eta(time.monotonic() - start)}", flush=True)
            if engine is not None and (n == 2 or n % 10 == 0) and n != limit:
                path = export(folder, rows, run, limit, source, refs)
                print(f"Saved {n} complete cases. " + path.name, flush=True)
                for msg in health(rows):
                    print("QC:", msg, flush=True)
    finally:
        if rows:
            path = export(folder, rows, run, limit, source, refs)
            print("Saved:", path, flush=True)
    ensure(rows, "No complete cases saved yet. Resume START.cmd.")
    return path, rows


def main():
    offline()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--model", default=os.environ.get("NLP31_MODEL", MODEL))
    ap.add_argument("--limit", type=int, default=PILOT, choices=(2, PILOT, STUDY_SIZE))
    flags = ap.add_mutually_exclusive_group()
    flags.add_argument("--check", action="store_true", help="Validate all inputs, no model or GPU")
    flags.add_argument(
        "--report", action="store_true", help="Replay complete checkpoints without loading Qwen"
    )
    args = ap.parse_args()
    print("NLP31 | stage-v1 | 3 x 3 | offline | Python " + platform.python_version(), flush=True)
    root = choose_root(args.root)
    source = study_id()
    corpus = load(root)
    print("Verified 360 matched cases, 5 source files. Protocol " + source[:16], flush=True)
    if args.check:
        print("CHECK OK. No model loaded. No results created.")
        return
    with writer(WORK):
        if (WORK / "settings.json").exists():
            manifest(WORK, source)
        engine = None if args.report else Qwen(args.model)
        if engine is not None:
            print(
                "Frozen base Qwen ready. First 2 cases are automatic smoke checks. Ctrl+C to pause.",
                flush=True,
            )
        path, rows = execute(WORK, corpus, args.limit, source, engine)
        for msg in health(rows):
            print("QC:", msg)
        if len(rows) == args.limit and args.limit in (PILOT, STUDY_SIZE):
            print("Complete ZIP saved. Recomputing paired statistics offline...", flush=True)
            from analysis import analyze

            analyze(path, WORK / ("analysis_" + str(args.limit)))
            print("DONE. Send only " + str(path), flush=True)
            print("Do not share work/private, raw dialogues, model files or credentials.", flush=True)
        else:
            if len(rows) < args.limit and args.limit == 360:
                print("DIAGNOSTIC ONLY. Continue the extension with START.cmd --limit 360.")
            else:
                print("DIAGNOSTIC ONLY. Double-click START.cmd to resume the 100-case pilot.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused. Restart the same command to resume.")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        print(
            "Stopped. Check README.txt. Keep the work folder. Share only the last error lines with personal paths removed."
        )
        sys.exit(1)
