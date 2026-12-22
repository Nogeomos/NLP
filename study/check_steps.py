"""Reconstruct the logged checkpoints using only lengths and NumPy's MT19937 stream."""

import json
from .io import require, ROOT


def check(folder=ROOT / "snapshots"):
    import numpy as np

    stats = json.loads((folder / "training_filter.json").read_text())
    data = json.loads((folder / "retained_lengths.json").read_text())
    logs = json.loads((folder / "metadata.json").read_text())["training"]["log_history"]
    require(len(data) == stats["retained"] == 274, "unexpected training subset")
    # CPU random permutation, seed 42. Reconstruct from raw 32-bit outputs only.
    random = np.random.RandomState(42).randint(0, 2**32, len(data) - 1, dtype="uint32")
    for i, w in enumerate(random):
        other = i + int(w) % (len(data) - i)
        data[i], data[other] = data[other], data[i]
    for log in logs:
        examples = log["step"] * stats["accumulation"]
        # Training adds an end token to each formatted conversation.
        count = sum(data[:examples]) + examples
        require(
            count == int(log["num_tokens"]), "token count inconsistent at step " + str(log["step"])
        )
        require(abs(log["epoch"] - examples / len(data)) < 1e-9, "inconsistent epoch fraction")
        print(log["step"], examples, count, "matched")
    print("Consistent with the prefix reconstruction. The original command was not archived.")


if __name__ == "__main__":
    check()
