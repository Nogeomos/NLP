"""Fail closed on changed inputs/config in the archival pipeline. No secrets or model weights copied."""

from __future__ import annotations
from pathlib import Path
import hashlib
import json


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(cfg, split_file):
    base = Path(__file__).resolve().parent
    files = sorted(base.glob("*.py")) + sorted((base.parents[1] / "scripts").glob("*.py"))
    payload = {
        "config": cfg.model_dump(mode="json"),
        "split": digest(split_file),
        "sources": {f.name: digest(f) for f in files},
    }
    for name in ["profile_extractor", "reranker", "candidate_generator", "judge", "summarizer"]:
        role = getattr(cfg, name)
        if role.lora_path:
            adapter = Path(role.lora_path)
            for file in ["adapter_model.safetensors", "adapter_config.json"]:
                payload[name + "_" + file] = digest(adapter / file)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def lock_run(folder, cfg, split_file, *, stage="pilot"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig = signature(cfg, split_file)
    flag = folder / ("." + stage + "_run_id")
    allow = folder / ".imported"
    if stage == "pilot" and allow.exists():
        manifest = json.loads(allow.read_text(encoding="utf-8"))
        for name, recorded in manifest.items():
            if (
                Path(name).name != name
                or not name.endswith(".jsonl")
                or digest(folder / name) != recorded
            ):
                raise RuntimeError("Changed upstream input. Start with a new directory.")
        sig = hashlib.sha256((sig + digest(allow)).encode()).hexdigest()
    if flag.exists():
        if flag.read_text().strip() != sig:
            raise RuntimeError(
                "Data, code, adapter or configuration changed. Select a new output directory."
            )
        return
    # Shared upstream files can be imported by link_cached_artifacts.py into a fresh run.
    if stage == "pilot":
        prior = list(folder.glob("*.jsonl"))
        allow = folder / ".imported"
        manifest = json.loads(allow.read_text()) if allow.exists() else {}
        if any(manifest.get(p.name) != digest(p) for p in prior):
            raise RuntimeError("Cannot resume an undocumented cache. Work in a new directory.")
    if stage == "distill" and any(
        (folder / k).exists()
        for k in ("train_teacher_profiles.jsonl", "profile_extractor_sft.jsonl")
    ):
        raise RuntimeError("Undocumented teacher profiles. Use a new directory.")
    flag.write_text(sig + "\n")
