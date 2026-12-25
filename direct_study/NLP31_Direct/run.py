"""Direct next-user modelling. Offline script for the existing Windows Qwen environment."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import time
import traceback

from records import (
    FROZEN,
    TRAINED,
    MODEL,
    HERE,
    NTEST,
    VER,
    check,
    read,
    seal,
    opened,
    sha,
    code_id,
    locate,
    expected,
    tokenize,
    select,
    signature,
    counts,
)
from network import offline, Qwen, ACC, TRAIN_HYPER, params_sha
from report import run_check, validate_fit, validate_log, validate_score, check_grade, export
from analysis import analyze
from forecast import NUM_INTENT, predict, grade

WORK = HERE / "work"


@contextmanager
def writer(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".running").open("a+b") as f:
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
                "This experiment is open in another window. Keep only one running copy."
            ) from exc
        yield


class Progress:
    def __init__(self, label, total):
        self.total = total
        self.label = label
        self.start = time.monotonic()
        self.fresh = 0

    def tick(self, i, new=True, detail=""):
        self.fresh += int(new)
        if i in (1, 2, self.total) or i % 10 == 0:
            elapsed = time.monotonic() - self.start
            estimate = (
                f" about {(self.total - i) * elapsed / self.fresh / 60:.1f} min left in this stage"
                if self.fresh
                else " cached"
            )
            print(f"  {self.label} {i}/{self.total} {detail}{estimate}", flush=True)


def frozen_name(n):
    return f"NLP31_frozen_{n}.zip"


def archive_name(stage, n):
    if stage == "frozen":
        return frozen_name(n)
    if stage == "trained":
        return f"NLP31_nll_{n}.zip"
    return f"NLP31_direct_{n}.zip"


def persist(path, tag, value):
    seal(path, {"tag": tag, "value": value})


def recover(path, tag):
    obj = opened(path)
    check(
        obj["tag"] == tag, "Cache differs from this release or experiment. Keep it and use a fresh folder."
    )
    return obj["value"]


def manifest(folder, engine):
    path = folder / "session.json"
    run_check(engine.run)
    obj = {"version": VER, "code": code_id(), "run": engine.run, "model": MODEL}
    if path.is_file():
        check(
            opened(path) == obj,
            "Code, model or environment changed. Keep work and use a fresh extraction.",
        )
    else:
        seal(path, obj)
    return obj


def evaluate(folder, settings, engine, rows, arm, fit=None):
    cells = FROZEN if arm == "F" else TRAINED[arm]
    engine.evaluate()
    progress = Progress("NLL " + arm, len(rows))
    final = []
    sig = sha([settings, arm, fit])
    for i, x in enumerate(rows):
        path = folder / "private" / "scores" / arm / f"{i:03d}.json"
        tag = sha([sig, i, x.fingerprint()])
        fresh = not path.is_file()
        saved = {} if fresh else recover(path, tag)
        check(set(saved) <= set(cells), "Bad cached score keys.")
        for cell in cells:
            if cell not in saved:
                if cell[1] == "A" and x.notes["A"] == x.notes["P"]:
                    saved[cell] = saved[arm + "P"]
                else:
                    saved[cell] = engine.score(x, cell[1])
                validate_score(saved[cell], len(x.target))
                persist(path, tag, saved)
            validate_score(saved[cell], len(x.target))
        final.append({"i": i, "scores": saved})
        progress.tick(i + 1, fresh)
    return final


def fit_model(folder, settings, engine, train, order, arm):
    print("\nFit " + arm + " | same initialization, same example order, new optimizer", flush=True)
    engine.prepare()
    engine.reset()
    n = len(order)
    total = math.ceil(n / ACC)
    tag = sha([settings, arm, TRAIN_HYPER, engine.initial_sha, sha(order)])
    dest = folder / "private" / "fit" / arm
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "state.pt"
    if path.is_file():
        log = engine.resume(path, tag)
        validate_log(log, n, False)
        print("  Restored optimizer step", len(log), "of", total)
    else:
        check(params_sha(engine.params) == engine.initial_sha, "Initialization was not reset.")
        log = []
    progress = Progress("train " + arm, total)
    for j in range(len(log) + 1, total + 1):
        chunk = [train[i] for i in order[(j - 1) * ACC : j * ACC]]
        result = engine.train_step(chunk, arm, j, total)
        log.append(result)
        if j in (1, total) or j % 4 == 0:
            engine.checkpoint(path, tag, log)
        progress.tick(j, True, f"loss={result[3]:.4f},")
    engine.evaluate()
    obj = {
        "log": log,
        "initial": engine.initial_sha,
        "final": params_sha(engine.params),
        "order": sha(order),
        "nparam": engine.nparam,
    }
    validate_fit(obj, n)
    final = dest / "done.json"
    if final.is_file():
        check(recover(final, tag) == obj, "Adapter checksum changed on resume.")
    adir = dest / "adapter"
    if (
        not final.is_file()
        or not (adir / "adapter_model.safetensors").is_file()
        or not (adir / "adapter_config.json").is_file()
    ):
        engine.export_adapter(adir)
        persist(final, tag, obj)
    engine.clear()
    print("  Checkpoint ready for", arm, "| peak allocated MiB", engine.peak())
    return obj


def make_forecasts(folder, settings, engine, rows, arm, fit):
    engine.evaluate()
    res = []
    size = min(NUM_INTENT, len(rows))
    prog = Progress("generate " + arm + arm, size)
    for i, x in enumerate(rows[:size]):
        context = x.context(arm)
        tag = sha([settings, fit["final"], i, arm, context])
        path = folder / "private" / "predictions" / arm / f"{i:03d}.json"
        fresh = not path.is_file()
        if fresh:
            data = predict(engine, context)
            persist(path, tag, data)
        else:
            data = recover(path, tag)
        res.append(data)
        prog.tick(i + 1, fresh)
    return res


def judge_all(folder, settings, engine, examples, predictions):
    # No call to grade occurs while any forecast is missing.
    n = min(NUM_INTENT, len(examples))
    check(
        set(predictions) == {"H", "P"} and all(len(x) == n for x in predictions.values()),
        "Incomplete forecasts.",
    )
    tag = sha([settings, predictions])
    lock = folder / "private" / f"committed_{n}.json"
    if lock.is_file():
        check(opened(lock) == tag, "Forecasts changed after commitment.")
    else:
        seal(lock, tag)
    engine.evaluate()
    engine.clear()
    rows = []
    prog = Progress("blind grading", n)
    for i, r in enumerate(examples[:n]):
        cands = [predictions[arm][i] for arm in ("H", "P")]
        fresh = False
        row = {"i": i, "same": int(cands[0]["text"] == cands[1]["text"])}
        for a, z in zip(("HH", "PP"), cands):
            file = folder / "private" / "grade" / a / f"{i:03d}.json"
            stamp = sha([settings, i, z, r.target])
            if a == "PP" and row["same"]:
                g = row["HH"]["prob"]
            elif file.is_file():
                g = recover(file, stamp)
            else:
                g = grade(engine, r.visible.history, r.target, z["text"])
                persist(file, stamp, g)
                fresh = True
            row[a] = {k: z[k] for k in ("len", "empty", "cut", "flag")}
            row[a]["prob"] = g
            check_grade(row[a])
        rows.append(row)
        prog.tick(i + 1, fresh)
    return rows


def finish(folder, stage, settings, engine, scores, fits, intent, make_report=True):
    n = len(scores)
    data = {
        **settings,
        "phase": stage,
        "n": n,
        "test": scores,
        "fits": fits,
        "training": TRAIN_HYPER if fits else None,
        "shift_max": engine.selfcheck,
        "peak_mib": engine.peak(),
        "intent": intent,
    }
    path = folder / archive_name(stage, n)
    export(data, path)
    print("  Saved:", path, flush=True)
    if make_report:
        print("  Computing paired intervals ...", flush=True)
        analyze(path, folder / f"analysis_{stage}_{n}")
    return path


def execute(folder, raw, engine, limit, phase):
    ref = read(HERE / "reference.json")
    test, train, groups = raw
    test_enc, train_enc = tokenize(test, train, groups, engine.encode)
    check(
        signature(test_enc) == ref["test_tokens"],
        "Tokenizer changed on the test split. Check the model folder.",
    )
    order = []
    if phase != "frozen":
        check(signature(train_enc) == ref["train_tokens"], "Tokenizer changed on the training split.")
        order = select(train_enc)
        check(
            sha(order) == ref["train_order"] and len(order) == ref["train_count"], "Training set changed."
        )
        print(
            "Retained paired training examples:",
            len(order),
            "of",
            len(train_enc),
            "| steps per arm:",
            math.ceil(len(order) / ACC),
        )
    rows = test_enc[:limit]
    info = counts(rows)
    check(info["max_input"] <= engine.max_tokens, "Context window too small for untruncated evaluation.")
    print(
        "Test:",
        len(rows),
        "dialogues,",
        info["target_tokens"],
        "target tokens, longest full input",
        info["max_input"],
    )
    settings = manifest(folder, engine)
    engine.sanity(rows[0])
    print("Checking the longest evaluation prompt ...")
    engine.score(max(rows, key=lambda x: len(x.inputs("P"))), "P")
    print("Checking the largest target ...")
    engine.score(max(rows, key=lambda x: len(x.target)), "P")
    print("Evaluation memory check passed. Peak allocated MiB", engine.peak())
    print("\n[1] Freeze Qwen and compare history, summary, profile and matched behavioral notes.")
    scores = evaluate(folder, settings, engine, rows, "F")
    path = finish(folder, "frozen", settings, engine, scores, {}, [], True)
    if phase == "frozen":
        return path
    fits = {}
    predictions = {}
    print("\n[2] Train the two direct predictors and evaluate each on identical targets.")
    for arm in ("H", "P"):
        result = fit_model(folder, settings, engine, train_enc, order, arm)
        fits[arm] = result
        current = evaluate(folder, settings, engine, rows, arm, result)
        for i, r in enumerate(current):
            scores[i]["scores"].update(r["scores"])
        if phase == "complete" and arm == "H":
            print("  Saving one independent HH forecast per dialogue (first 100 maximum).")
            predictions[arm] = make_forecasts(folder, settings, engine, rows, arm, result)
    path = finish(folder, "trained", settings, engine, scores, fits, [], True)
    if phase == "trained":
        return path
    print("\n[3] Predict one utterance with PP. Then disable adapters to evaluate both outputs.")
    predictions["P"] = make_forecasts(folder, settings, engine, rows, "P", fits["P"])
    intent = judge_all(folder, settings, engine, test[:limit], predictions)
    return finish(folder, "complete", settings, engine, scores, fits, intent, True)


def options(argv=None):
    p = argparse.ArgumentParser(description="Group 31 | direct prediction of the next real user turn")
    p.add_argument("--root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--frozen", action="store_true", help="frozen model only (no training files required)"
    )
    mode.add_argument("--nll-only", action="store_true", help="both adapters, skip generation")
    p.add_argument("--limit", type=int, default=NTEST, choices=(2, 100, NTEST))
    p.add_argument("--check", action="store_true", help="only verify original data")
    p.add_argument("--report", action="store_true", help="recompute from existing result ZIP")
    return p.parse_args(argv)


def main(argv=None):
    args = options(argv)
    phase = "frozen" if args.frozen else ("trained" if args.nll_only else "complete")
    if args.limit == 2:
        phase = "frozen"
    offline()
    print("NLP31 Direct | offline |", VER, "|", phase, "| n =", args.limit)
    if args.check:
        raw = expected(locate(args.root), phase != "frozen")
        print(
            "Data check passed. Test",
            len(raw[0]),
            "paired training",
            len(raw[1]),
            "donor groups",
            len(raw[2]),
        )
        return
    dest = WORK / archive_name(phase, args.limit)
    with writer(WORK):
        if args.report or dest.is_file():
            analyze(dest, WORK / f"analysis_{phase}_{args.limit}")
        else:
            raw = expected(locate(args.root), phase != "frozen")
            engine = Qwen(os.environ.get("NLP31_MODEL", "").strip() or MODEL)
            dest = execute(WORK, raw, engine, args.limit, phase)
    print("\nDONE. Return ONLY this ZIP:", dest)
    if args.limit != NTEST:
        print("This is a partial or smoke run. Double-click START.cmd to continue with the full 360.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPaused. Restart with the same command. Completed steps have been saved.")
        sys.exit(130)
    except Exception as exc:
        traceback.print_exc()
        print("\nNo partial run is counted as complete. Retry the same command after fixing the error.")
        if "out of memory" in str(exc).lower():
            print(
                "Close other GPU programs before resuming. Preserve work. A completed frozen or NLL ZIP can be used separately."
            )
        if isinstance(exc, ModuleNotFoundError):
            print(
                "Use the existing NLP virtual environment. No automatic package installation is performed."
            )
        sys.exit(1)
