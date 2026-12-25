"""JSONL persistence and resumable incremental caching helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def load_jsonl_models(path: str | Path, model_cls: type[T]) -> list[T]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    items: list[T] = []
    seen = set()
    with file_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                entry = model_cls.model_validate_json(stripped)
                key = getattr(entry, "sample_id", None)
                if key is not None and key in seen:
                    raise ValueError(f"Duplicate sample_id in {file_path.name}: {key}")
                seen.add(key)
                items.append(entry)
    return items


def save_jsonl_models(path: str | Path, items: list[T]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
    tmp_path.replace(file_path)


def append_jsonl_model(path: str | Path, item: BaseModel) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as f:
        f.write(item.model_dump_json() + "\n")
