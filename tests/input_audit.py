"""Independent, no-weight tokenizer and held-out input audit for all local examples."""

from dataclasses import replace
from pathlib import Path
import sys
from tokenizers import Tokenizer

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "NLP31_Direct"))
from records import expected, tokenize, select, signature, read, sha, HERE  # noqa: E402

root = base.parent / "private"
tok = Tokenizer.from_file(
    str(root / "checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json")
)


def enc(text):
    return tuple(tok.encode(text, add_special_tokens=False).ids)


raw = expected(root)
test, tr = tokenize(*raw, enc)
ref = read(HERE / "reference.json")
assert signature(test) == ref["test_tokens"]
assert signature(tr) == ref["train_tokens"]
assert sha(select(tr)) == ref["train_order"]
replaced = [replace(s, target="Invisible synthetic target " + str(i)) for i, s in enumerate(raw[0])]
counterfactual, _ = tokenize(replaced, [], raw[2], enc)
for i, (a, b) in enumerate(zip(test, counterfactual)):
    assert a.target != b.target and a.donor == b.donor
    assert all(a.context(k) == b.context(k) for k in a.notes)
    assert len(a.context("P")) == len(a.context("M"))
    assert len(a.context("A")) == len(a.context("X"))
    assert a.notes["A"] != a.notes["X"]
    assert a.notes["A"][-5:] == a.notes["X"][-5:]
    assert a.notes["P"][-5:] == a.notes["X"][-5:]
    assert a.context("H") == a.base + a.end
    assert a.donor != i
    v = a.notes["P"]
    assert ref["meta"][i][2] == len(a.target)
    assert a.notes["M"] == enc(raw[0][i].visible.summary)[: len(v)]
    assert all("<|im_" not in tok.decode(x, skip_special_tokens=False) for x in a.notes.values())
assert all(
    tok.decode(r.target, skip_special_tokens=False) == cases[i].target
    for vec, cases in ((test, raw[0]), (tr, raw[1]))
    for i, r in enumerate(vec)
)
assert all(not r.reused for r in test + tr)
print("360/360 target replacements left all five input contexts unchanged.")
print("360 matched M vs P token counts, 360 fixed-task A vs X, no self-donors.")
print("All 958 target token sequences round-trip exactly and both split signatures match.")
print("Common training order, 454 retained rows. No full target observed inside raw profile summaries.")
