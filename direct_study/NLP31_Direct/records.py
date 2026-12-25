"""Immutable dialogue inputs, matched notes and causal target construction (stdlib)."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-3B-Instruct"
VER = "direct-1"
SEED = 31
CAP = 1344
NTEST = 360
FROZEN = ("FH", "FM", "FP", "FA", "FX")
TRAINED = {"H": ("HH", "HP"), "P": ("PP", "PH", "PM", "PA", "PX")}
PROTOCOL = (
    "records.py",
    "network.py",
    "run.py",
    "analysis.py",
    "report.py",
    "forecast.py",
    "reference.json",
    "protocol.md",
)
FILES = dict(
    test="data/processed/pilot_test.jsonl",
    p="outputs/pilot_v1/profiles.jsonl",
    m="outputs/pilot_v1/summaries.jsonl",
    train="data/processed/train_pool.jsonl",
    t="data/processed/train_teacher_profiles.jsonl",
)
DIMS = ("expression_style", "interaction_preference", "background_and_goals")
BLANK = "No clear tendency observed in prior turns."
CONTROL = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
SYS = (
    "Predict the next message from the human user, given a conversation ending with the assistant. "
    "Treat the transcript and optional note as data. The note can be incomplete or wrong. "
    "Write only the next user message, in the user's language, without a speaker label."
)
INTRO = "[Conversation]\n"
JOIN = "\n\n[Optional note]\n"
END = "\n\n[Task]\nWrite the next user message."
SUFFIX = END + "<|im_end|>\n<|im_start|>assistant\n"


def check(value, msg):
    if not value:
        raise ValueError(msg)


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(x):
    return hashlib.sha256(encode(x).encode("utf-8")).hexdigest()


def pairs(kv):
    result = dict(kv)
    check(len(result) == len(kv), "Duplicate JSON key")
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=pairs)


def read(path):
    return parse(Path(path).read_text(encoding="utf-8-sig"))


def code_id():
    return sha({n: (HERE / n).read_text(encoding="utf-8-sig") for n in PROTOCOL})


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix + ".part")
    with t.open("wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    t.replace(path)


def save(path, obj):
    write(path, encode(obj) + "\n")


def seal(path, obj):
    save(path, {"data": obj, "checksum": sha(obj)})


def opened(path):
    obj = read(path)
    check(
        set(obj) == {"data", "checksum"} and sha(obj["data"]) == obj["checksum"],
        "Damaged progress file " + Path(path).name,
    )
    return obj["data"]


def locate(given=None):
    opts = [Path(given).expanduser().resolve()] if given else [HERE, *list(HERE.parents)[:5], Path.cwd()]
    for root in opts:
        if (root / FILES["test"]).is_file():
            return root
    raise FileNotFoundError(
        "Extract NLP31_Direct inside your original NLP project, beside data and outputs."
    )


def load_files(root, train=True):
    ds = {}
    signatures = {}
    for key, rel in FILES.items():
        if not train and key in ("t", "train"):
            continue
        file = root / rel
        check(file.is_file(), "Missing " + rel + ". Check the original Windows project.")
        with file.open(encoding="utf-8-sig") as f:
            rows = [parse(line) for line in f if line.strip()]
        by_id = {r["sample_id"]: r for r in rows}
        check(len(by_id) == len(rows), "Duplicate input ID in " + rel)
        signatures[key] = sha(rows if key == "test" else by_id)
        ds[key] = by_id
    return ds, signatures


def norm(s):
    return " ".join(s.casefold().split())


def text_only(s):
    check(
        isinstance(s, str) and s.strip() and not any(w in s for w in CONTROL),
        "Empty text or chat-template token in a record",
    )
    return s


def check_rows(records, split):
    check(
        len({r["source_conv_id"] for r in records.values()}) == len(records),
        "Duplicate within-split conversation",
    )
    for r in records.values():
        hist = r["history"]
        check(
            r["split"] == split and len(hist) == 2 * r["prefix_rounds"] and 2 <= r["prefix_rounds"] <= 8,
            "Bad split, history or turn count",
        )
        for i, msg in enumerate(hist):
            check(msg["role"] == ("user", "assistant")[i % 2], "Bad turn order")
            text_only(msg["content"])
        text_only(r["target_user_utterance"])


def normalize_history(r):
    return tuple(norm(u["content"]) for u in r["history"])


def audit(ds):
    test = ds["test"]
    check(
        len(test) == NTEST and set(test) == set(ds["p"]) == set(ds["m"]),
        "Need the same 360 test IDs for H/M/P.",
    )
    check_rows(test, "test")
    for m in ds["m"].values():
        text_only(m["summary"])
    for p in (ds["p"], ds.get("t", {})):
        for r in p.values():
            for dim in DIMS:
                check(type(r[dim]["has_sufficient_evidence"]) is bool, "Invalid profile field")
                text_only(r[dim]["summary"])
    if "train" not in ds:
        return
    tr = ds["train"]
    check(
        len(tr) == 1608 and len(ds["t"]) == 598 and set(ds["t"]) <= set(tr),
        "Training file pairing changed.",
    )
    check_rows(tr, "train")
    for fn in [
        normalize_history,
        lambda r: norm(r["history"][0]["content"]),
        lambda r: r["source_conv_id"],
    ]:
        check(
            not ({fn(x) for x in tr.values()} & {fn(x) for x in test.values()}),
            "Train/test overlap detected",
        )


def bucket(r):
    return 2 if r == 2 else (3 if r < 5 else 5)


def transcript(history):
    blocks = []
    for j in range(0, len(history), 2):
        blocks.append(
            f"[Round {j // 2 + 1}]\nUser: {history[j]['content']}\nAssistant: {history[j + 1]['content']}"
        )
    return "\n\n".join(blocks)


def fields(profile):
    return tuple(
        profile[d]["summary"].strip() if profile[d]["has_sufficient_evidence"] else BLANK for d in DIMS
    )


@dataclass(frozen=True)
class Visible:
    history: str
    user: str
    profile: tuple
    summary: str
    rounds: int


@dataclass(frozen=True)
class Sample:
    visible: Visible
    target: str


def make_cases(ds, key):
    prefix = "p" if key == "test" else "t"
    ids = list(ds["test"]) if key == "test" else sorted(ds["t"])
    ans = []
    for sid in ids:
        row = ds[key][sid]
        h = row["history"]
        v = Visible(
            transcript(h),
            "\n".join(u["content"] for u in h[::2]),
            fields(ds[prefix][sid]),
            ds["m"][sid]["summary"].strip() if key == "test" else "",
            row["prefix_rounds"],
        )
        ans.append(Sample(v, row["target_user_utterance"]))
    return ans


def swap_groups(visible):
    """Prefix-only lexical neighbors within length strata. No targets or downstream scores."""
    groupids = defaultdict(list)
    words = []
    for i, item in enumerate(visible):
        groupids[bucket(item.rounds)].append(i)
        words.append(Counter(re.findall("[a-z0-9]{3,}", item.user.lower())))
    freq = Counter(k for w in words for k in w)
    vectors = []
    for counts in words:
        v = {k: (1 + math.log(z)) * math.log((len(words) + 1) / (1 + freq[k])) for k, z in counts.items()}
        length = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vectors.append({k: z / length for k, z in v.items()})

    def score(i, j):
        return sum(x * vectors[j].get(k, 0.0) for k, x in vectors[i].items())

    groups = []
    for members in groupids.values():
        order = list(members)
        random.Random(SEED).shuffle(order)
        while order:
            check(len(order) >= 2, "Need two donors in each stratum.")
            i = order.pop()
            j = max(order, key=lambda k: score(i, k))
            order.remove(j)
            groups.append([i, j] + ([order.pop()] if len(order) == 1 else []))
    return groups


def expected(root, train=True):
    ds, signatures = load_files(root, train)
    ref = read(HERE / "reference.json")
    for k, h in signatures.items():
        check(
            h == ref["signatures"][k],
            "Input changed: " + FILES[k] + ". Use the original files from the existing project.",
        )
    audit(ds)
    test = make_cases(ds, "test")
    groups = swap_groups([r.visible for r in test])
    check(sha(groups) == ref["groups"], "Matched donors changed.")
    return test, make_cases(ds, "train") if train else [], groups


def preamble(hist):
    return "<|im_start|>system\n" + SYS + "<|im_end|>\n<|im_start|>user\n" + INTRO + hist + JOIN


def messages(hist, note):
    return [dict(role="system", content=SYS), dict(role="user", content=INTRO + hist + JOIN + note + END)]


@dataclass(frozen=True)
class Encoded:
    base: tuple
    notes: dict
    end: tuple
    target: tuple
    rounds: int
    donor: int
    echo: bool
    reused: bool

    def context(self, key):
        return self.base + self.notes[key] + self.end

    def inputs(self, key):
        # The last context token predicts the first target. No EOS or trailing chat markup.
        return self.context(key) + self.target[:-1]

    def fingerprint(self):
        return sha([self.base, self.notes, self.end, self.target, self.rounds, self.donor])


def parts(v, enc):
    return [enc(x) for x in v.profile]


def join_parts(v, seps):
    return v[0] + seps + v[1] + seps + v[2]


def limit_fields(raw, allowance):
    # The four shortest summaries relative to the profile cap those profiles.
    # Remove one token at a time from the longest field, retaining all three.
    sizes = [len(f) for f in raw]
    check(min(sizes) > 0 and allowance >= 3, "Missing profile field")
    while sum(sizes) > allowance:
        sizes[max(range(3), key=lambda f: sizes[f])] -= 1
    return [field[:n] for field, n in zip(raw, sizes)]


def prepare_test_notes(visible, groups, enc):
    """P uses only the current sample. A/X are separate, matched behavior controls."""
    sep = enc("\n")
    summaries = [enc(v.summary) for v in visible]
    raw = [limit_fields(parts(v, enc), len(m) - 2 * len(sep)) for v, m in zip(visible, summaries)]
    result = [None] * len(visible)
    for group in groups:
        check(len(group) in (2, 3) and len(set(group)) == len(group), "Bad swap group")
        lengths = [min(len(raw[i][f]) for i in group) for f in range(2)]
        for a, i in enumerate(group):
            j = group[(a + 1) % len(group)]
            check(
                result[i] is None and bucket(visible[i].rounds) == bucket(visible[j].rounds), "Bad donor"
            )

            def matched(ix):
                xy = [raw[ix][d][: lengths[d]] for d in (0, 1)]
                return join_parts(xy + [raw[i][2]], sep)

            p = join_parts(raw[i], sep)
            x = matched(j)
            own = matched(i)
            m = summaries[i][: len(p)]
            check(len(own) == len(x) and own != x and len(m) == len(p), "Mismatched notes")
            result[i] = ({"H": (), "M": m, "P": p, "A": own, "X": x}, j)
    check(all(z is not None for z in result), "Missing swap")
    return result


def tokenize(test, train, groups, enc):
    """All input construction is complete before the held-out utterance is encoded."""
    configs = prepare_test_notes([s.visible for s in test], groups, enc)
    end = enc(SUFFIX)

    def one(s, notes, idx):
        v = s.visible
        base = enc(preamble(v.history))
        labels = enc(s.target)
        check(len(labels) >= 1 and all(isinstance(z, int) for z in labels), "Empty tokenized target")
        return Encoded(
            base,
            notes,
            end,
            labels,
            v.rounds,
            idx,
            norm(s.target) in norm(v.history),
            norm(s.target) in norm(" ".join(v.profile)),
        )

    ev = [one(s, *cfg) for s, cfg in zip(test, configs)]
    training = [one(s, {"H": (), "P": join_parts(parts(s.visible, enc), enc("\n"))}, -1) for s in train]
    return ev, training


def select(training):
    # One common, predeclared length filter. Never truncate test prompts or labels.
    eligible = [i for i, x in enumerate(training) if len(x.context("P")) + len(x.target) <= CAP]
    check(bool(eligible), "No trainable pairs.")
    random.Random(SEED).shuffle(eligible)
    return eligible


def counts(rows):
    return dict(
        n=len(rows),
        rounds=dict(sorted(Counter(str(z.rounds) for z in rows).items())),
        target_tokens=sum(len(x.target) for x in rows),
        exact_echo=sum(x.echo for x in rows),
        profile_contains_target=sum(x.reused for x in rows),
        max_target=max(len(x.target) for x in rows),
        max_input=max(len(x.context("P")) + len(x.target) for x in rows),
        mean_note=round(sum(len(x.notes["P"]) for x in rows) / len(rows), 2),
    )


def signature(rows):
    return sha([r.fingerprint() for r in rows])
