"""Independently reconstruct the SFT length filter. No model load, training or pickle deserialization."""

from pathlib import Path
import argparse
import json
from collections import Counter
from .io import rows, ROOT, require, save


def lengths(root, out):
    from tokenizers import Tokenizer

    p = root / "checkpoints/profile_extractor_qwen25_3b/final_adapter/tokenizer.json"
    tok = Tokenizer.from_file(str(p))
    counts = Counter()
    log = []
    for row in rows(root / "data/processed/profile_extractor_sft.jsonl"):
        messages = row["messages"]
        require(
            [m["role"] for m in messages] == ["system", "user", "assistant"],
            "chat template path changed",
        )
        text = "".join(
            "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages
        )
        n = len(tok.encode(text, add_special_tokens=False).ids)
        log.append(n)
        if len(log) <= 360 and n <= 1344:
            counts[int(row["sample_id"].rsplit("_r", 1)[1])] += 1
    obj = {
        "max_length": 1344,
        "exported": len(log),
        "assumed_prefix": 360,
        "all_under_limit": sum(k <= 1344 for k in log),
        "retained": sum(counts.values()),
        "retained_turns": dict(counts),
        "min": min(log),
        "max": max(log),
        "accumulation": 8,
        "estimated_steps": (sum(counts.values()) + 7) // 8,
    }
    save(
        out / "retained_lengths.json",
        json.dumps([n for n in log[:360] if n <= 1344], separators=(",", ":")) + "\n",
    )
    save(out / "training_filter.json", json.dumps(obj, indent=2, sort_keys=True) + "\n")
    print(obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "snapshots")
    a = p.parse_args()
    lengths(a.root, a.out)
