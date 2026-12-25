"""CLI Step 0: Download LMSYS-USP & ProUtt-10K and build non-overlapping train/dev/pilot_test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from rich.console import Console

from profile_rerank.config import PROJECT_ROOT, load_config
from profile_rerank.data_prep import prepare_all_splits

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LMSYS multi-turn dataset splits.")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "pilot_config.yaml"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    console.print(
        "[bold cyan]Preparing multi-turn LMSYS splits (with ProUtt-10K overlap exclusion)...[/bold cyan]"
    )
    paths = prepare_all_splits(cfg.data)

    stats_path = PROJECT_ROOT / "data" / "processed" / "dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    console.print("[bold green]Dataset preparation complete![/bold green]")
    console.print_json(data=stats)
    for name, p in paths.items():
        console.print(f"  - {name}: {p}")


if __name__ == "__main__":
    main()
