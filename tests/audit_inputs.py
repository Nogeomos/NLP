"""Offline integrity + Qwen BPE audit. Never imports a language model."""

import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Stage"))
from data import PILOT, STUDY_SIZE, load, ensure, MAX_NEW
from predict import generate_prompt, judge_prompt, rank_prompt
from tokenizers import Tokenizer


def audit(root):
    tok = Tokenizer.from_file(
        str(root / "checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json")
    )

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    def count(msgs):
        # No tools: matches the supplied template's two-message branch.
        s = (
            "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in msgs)
            + "<|im_start|>assistant\n"
        )
        return len(ids(s))

    ensure(
        [ids(c) for c in "ABCD01234"] == [[n] for n in [32, 33, 34, 35, 15, 16, 17, 18, 19]],
        "Unexpected labels",
    )
    prefixes, held, meta = load(root)
    rows = []
    for i, (prefix, target) in enumerate(zip(prefixes, held)):
        u = prefix.notes
        mp = [len(ids(u[k])) for k in "MP"]
        longest = max(mp + [0])
        length = meta[i]["words"]
        ensure(len(u["M"].split()) == len(u["P"].split()) == length, "Unmatched note")
        ensure(
            not any(
                tag in msg
                for tag in ["<|im_start|>", "<|im_end|>"]
                for msg in [prefix.history, *u.values(), target.target, *target.previous]
            ),
            "Control tokens found",
        )
        note = u["M" if mp[0] > mp[1] else "P"]
        # Prompt estimates only. Newly generated texts are unknown, actual lengths checked at runtime.
        g = count(generate_prompt(prefix.history, note, 3, ["X"] * 3)) + 4 * MAX_NEW
        r = count(rank_prompt(prefix.history, note, ["X"] * 4, prefix.order)) + 4 * MAX_NEW
        j = max(count(judge_prompt(prefix.history, target.target, x)) for x in target.previous)
        rows.append(dict(w=length, mt=mp[0], pt=mp[1], max_note=longest, gen=g, rank=r, old_judge=j))
    result = {}
    for key, subset in [("first100", rows[:PILOT]), ("all360", rows[:STUDY_SIZE])]:
        result[key] = {
            k: (
                round(fmean(r[k] for r in subset), 3)
                if k in ("w", "mt", "pt")
                else max(r[k] for r in subset)
            )
            for k in rows[0]
        }
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
