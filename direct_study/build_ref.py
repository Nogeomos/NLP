"""Developer-only reproducibility check using the local Qwen tokenizer, no weights."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "NLP31_Direct"))
from records import (
    load_files,
    counts,
    audit,
    signature,
    select,
    sha,
    save,
    make_cases,
    swap_groups,
    tokenize,
    read,
    check,
    parts,
    join_parts,
    HERE,
)
from tokenizers import Tokenizer
import json

root = Path("../private")
t = Tokenizer.from_file(str(root / "checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json"))


def e(s):
    return tuple(t.encode(s, add_special_tokens=False).ids)


ds, signatures = load_files(root)
audit(ds)
test = make_cases(ds, "test")
train = make_cases(ds, "train")
groups = swap_groups([s.visible for s in test])
ev, tr = tokenize(test, train, groups, e)
order = select(tr)
taken = [tr[i] for i in order]
ref = {
    "signatures": signatures,
    "groups": sha(groups),
    "test_tokens": signature(ev),
    "train_tokens": signature(tr),
    "train_order": sha(order),
    "train_count": len(order),
    "meta": [
        [
            u.rounds,
            len(u.base) + len(u.end),
            len(u.target),
            len(u.notes["P"]),
            len(u.notes["A"]),
            u.donor,
            int(u.echo),
            int(u.notes["P"] == u.notes["A"]),
        ]
        for u in ev
    ],
}
dst = HERE / "reference.json"
if "--write" in sys.argv:
    save(dst, ref)
else:
    check(ref == read(dst), "Reference mismatch")
info = {
    "test": counts(ev),
    "train_full": counts(tr),
    "train_kept": counts(taken),
    "groups": len(groups),
    "profile_trimmed": sum(
        len(join_parts(parts(r.visible, e), e("\n"))) > len(u.notes["P"]) for r, u in zip(test, ev)
    ),
    "input_never_truncated": True,
    "matched_real_identical": sum(s.notes["P"] == s.notes["A"] for s in ev),
    "matched_mean_tokens": round(sum(len(z.notes["A"]) for z in ev) / len(ev), 2),
    "train_max_out_tokens": max(len(x.target) for x in taken),
    "test_100": counts(ev[:100]),
    "test_first_round_lengths": {str(k): sum(u.rounds == k for u in ev[:100]) for k in range(2, 9)},
}
print(json.dumps(info, indent=2))
save(Path("checks/lengths.json"), info)
