"""Dataset download, de-duplication against ProUtt-10K, and stratified multi-turn sample preparation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Literal

from profile_rerank.config import DataConfig, PROJECT_ROOT
from profile_rerank.io_utils import save_jsonl_models
from profile_rerank.schemas import DialogueSample, TurnMessage

_TRIVIAL_UTTERANCES = {
    "ok",
    "okay",
    "thanks",
    "thank you",
    "thank you!",
    "thanks!",
    "thx",
    "got it",
    "understood",
    "cool",
    "great",
    "nice",
    "yes",
    "no",
    "continue",
    "go on",
}

_ROUND1_USER_RE = re.compile(r"\[Round 1\]\s*User:\s*(.*?)\nAssistant:", flags=re.DOTALL)


def _norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha1(norm[:300].encode("utf-8")).hexdigest()


def _hf_endpoints() -> list[str]:
    env_ep = os.getenv("HF_ENDPOINT", "").strip().rstrip("/")
    eps = []
    if env_ep:
        eps.append(env_ep)
    for default_ep in ("https://huggingface.co", "https://hf-mirror.com"):
        if default_ep not in eps:
            eps.append(default_ep)
    return eps


def download_hf_file(repo_id: str, filename: str, dest: Path, max_lines: int | None = None) -> Path:
    """Download a dataset file from Hugging Face (or stream first `max_lines` lines for large JSONL files)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if os.getenv("NLP31_ALLOW_DATA_DOWNLOAD") != "1":
        raise FileNotFoundError(
            f"Place an authorized local copy at {dest}. Network downloads are off by default."
        )
    import requests
    from tqdm import tqdm

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    last_err: Exception | None = None
    for base in _hf_endpoints():
        url = f"{base}/datasets/{repo_id}/resolve/main/{filename}"
        try:
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                if max_lines is not None and filename.endswith(".jsonl"):
                    count = 0
                    with tmp.open("wb") as out:
                        for raw_line in resp.iter_lines():
                            if not raw_line:
                                continue
                            out.write(raw_line + b"\n")
                            count += 1
                            if count >= max_lines:
                                break
                else:
                    total = int(resp.headers.get("Content-Length", 0))
                    with (
                        tmp.open("wb") as out,
                        tqdm(
                            total=total, unit="B", unit_scale=True, desc=f"Downloading {filename}"
                        ) as pbar,
                    ):
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                out.write(chunk)
                                pbar.update(len(chunk))
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            continue
    raise RuntimeError(f"Failed to download {repo_id}/{filename}: {last_err}")


def load_proutt_10k_hashes(proutt_sft_path: Path) -> set[str]:
    """Collect normalized Round-1 user hashes from LMSYS_ProUtt_10K to screen for overlapping initial messages."""
    if not proutt_sft_path.exists():
        return set()
    data = json.loads(proutt_sft_path.read_text(encoding="utf-8"))
    hashes: set[str] = set()
    for item in data:
        msgs = item.get("messages", [])
        if not msgs:
            continue
        user_prompt = msgs[0].get("content", "")
        m = _ROUND1_USER_RE.search(user_prompt)
        if m:
            hashes.add(_norm_hash(m.group(1)))
    return hashes


def clean_alternating_turns(raw_conv: list[dict[str, str]]) -> list[TurnMessage]:
    """Strip USP's synthetic system prompt and extract clean alternating (user, assistant) turns."""
    filtered = [m for m in raw_conv if m.get("role") in ("user", "assistant")]
    turns: list[TurnMessage] = []
    expected = "user"
    for msg in filtered:
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        if role != expected or not content:
            break
        turns.append(TurnMessage(role=role, content=content))  # type: ignore[arg-type]
        expected = "assistant" if expected == "user" else "user"
    return turns


_EN_STOPWORDS = {
    "the",
    "is",
    "are",
    "to",
    "in",
    "of",
    "and",
    "for",
    "you",
    "can",
    "how",
    "what",
    "why",
    "with",
    "that",
    "this",
    "it",
    "my",
    "on",
    "be",
    "do",
    "have",
    "if",
    "would",
    "could",
    "should",
    "from",
    "about",
    "me",
    "we",
    "an",
    "as",
}
_NON_EN_MARKERS = {
    "você",
    "não",
    "são",
    "qual",
    "como",
    "para",
    "está",
    "também",
    "muito",
    "une",
    "avec",
    "dans",
    "vous",
    "est-ce",
    "c'est",
    "qu'est",
    "hola",
    "gracias",
    "cómo",
    "pero",
    "porque",
    "tiene",
    "und",
    "ich",
    "nicht",
    "oder",
    "bitte",
    "danke",
}


def is_english_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    ascii_ratio = sum(1 for ch in stripped if ord(ch) < 128) / len(stripped)
    if ascii_ratio < 0.96:
        return False
    tokens = set(re.findall(r"[a-zA-ZÀ-ÿ']+", stripped.lower()))
    if tokens & _NON_EN_MARKERS:
        return False
    return len(tokens & _EN_STOPWORDS) >= 1


def is_substantive_target(text: str, cfg: DataConfig) -> bool:
    stripped = text.strip()
    if len(stripped) < cfg.min_target_chars or len(stripped) > cfg.max_target_chars:
        return False
    lowered = re.sub(r"[^\w\s]", "", stripped.lower()).strip()
    if lowered in _TRIVIAL_UTTERANCES:
        return False
    return is_english_text(stripped)


def assign_turn_bucket(prefix_rounds: int) -> Literal["short_2", "medium_3_4", "long_5_plus"]:
    if prefix_rounds <= 2:
        return "short_2"
    if prefix_rounds <= 4:
        return "medium_3_4"
    return "long_5_plus"


def extract_samples_from_usp_jsonl(
    jsonl_path: Path,
    split: Literal["train", "dev", "test"],
    cfg: DataConfig,
    excluded_hashes: set[str],
    rng: random.Random,
) -> list[DialogueSample]:
    """Convert raw LMSYS-USP dialogues into strictly prefix-truncated (H_{1:t} -> u_{t+1}) samples (<=1 per dialogue)."""
    samples: list[DialogueSample] = []
    seen_hashes: set[str] = set()

    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            turns = clean_alternating_turns(row.get("conversation", []))
            # Need at least `min_prefix_rounds` pairs + 1 user turn => 2 * min_prefix_rounds + 1 messages
            if len(turns) < 2 * cfg.min_prefix_rounds + 1:
                continue

            first_hash = _norm_hash(turns[0].content)
            if first_hash in excluded_hashes or first_hash in seen_hashes:
                continue

            # Candidate cut-points `r` = number of complete (user, assistant) rounds in H
            max_r_in_conv = min(cfg.max_prefix_rounds, (len(turns) - 1) // 2)
            valid_cut_points: list[int] = []
            for r in range(cfg.min_prefix_rounds, max_r_in_conv + 1):
                target_msg = turns[2 * r]
                assert target_msg.role == "user"
                hist_Slice = turns[: 2 * r]
                hist_chars = sum(len(m.content) for m in hist_Slice)
                hist_user_text = " ".join(m.content for m in hist_Slice if m.role == "user")
                if (
                    hist_chars <= cfg.max_history_chars
                    and is_english_text(hist_user_text)
                    and is_substantive_target(target_msg.content, cfg)
                ):
                    valid_cut_points.append(r)

            if not valid_cut_points:
                continue

            # Uniformly sample one valid cut per conversation
            chosen_r = rng.choice(valid_cut_points)
            seen_hashes.add(first_hash)
            total_user_turns = (len(turns) + 1) // 2
            samples.append(
                DialogueSample(
                    sample_id=f"{split}_{idx:05d}_r{chosen_r}",
                    source_conv_id=f"{split}_conv_{idx:05d}",
                    split=split,
                    prefix_rounds=chosen_r,
                    total_user_turns=total_user_turns,
                    turn_bucket=assign_turn_bucket(chosen_r),
                    history=turns[: 2 * chosen_r],
                    target_user_utterance=turns[2 * chosen_r].content,
                )
            )
    return samples


def stratified_select(
    pool: list[DialogueSample],
    target_n: int,
    rng: random.Random,
) -> list[DialogueSample]:
    """Select `target_n` samples stratified across short_2 (25%), medium_3_4 (42%), and long_5_plus (33%)."""
    if len(pool) <= target_n:
        shuffled = list(pool)
        rng.shuffle(shuffled)
        return shuffled

    buckets: dict[str, list[DialogueSample]] = {
        "short_2": [],
        "medium_3_4": [],
        "long_5_plus": [],
    }
    for s in pool:
        buckets[s.turn_bucket].append(s)
    for b_list in buckets.values():
        rng.shuffle(b_list)

    quotas = {
        "short_2": int(round(target_n * 0.25)),
        "medium_3_4": int(round(target_n * 0.42)),
    }
    quotas["long_5_plus"] = target_n - quotas["short_2"] - quotas["medium_3_4"]

    selected: list[DialogueSample] = []
    leftovers: list[DialogueSample] = []
    for b_name, quota in quotas.items():
        b_items = buckets[b_name]
        take = min(len(b_items), quota)
        selected.extend(b_items[:take])
        leftovers.extend(b_items[take:])

    if len(selected) < target_n:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_n - len(selected)])

    rng.shuffle(selected)
    return selected


def prepare_all_splits(cfg: DataConfig, out_dir: Path | None = None) -> dict[str, Path]:
    """Download source files, deduplicate against ProUtt-10K, and write clean train/dev/pilot_test JSONLs."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    proc_dir = out_dir or (PROJECT_ROOT / "data" / "processed")
    rng = random.Random(cfg.seed)

    proutt_sft_file = download_hf_file(
        cfg.hf_proutt_repo,
        "LMSYS_ProUtt_10K_sft.json",
        raw_dir / "LMSYS_ProUtt_10K_sft.json",
    )
    proutt_hashes = load_proutt_10k_hashes(proutt_sft_file)

    usp_test_file = download_hf_file(cfg.hf_usp_repo, "test.jsonl", raw_dir / "usp_test.jsonl")
    usp_eval_file = download_hf_file(cfg.hf_usp_repo, "eval.jsonl", raw_dir / "usp_eval.jsonl")
    # Preserve the original 8,000-record training prefix.
    usp_train_file = download_hf_file(
        cfg.hf_usp_repo,
        "train.jsonl",
        raw_dir / "usp_train_subset.jsonl",
        max_lines=8000,
    )

    test_pool = extract_samples_from_usp_jsonl(usp_test_file, "test", cfg, proutt_hashes, rng)
    used_hashes = set(proutt_hashes) | {_norm_hash(s.history[0].content) for s in test_pool}

    dev_pool = extract_samples_from_usp_jsonl(usp_eval_file, "dev", cfg, used_hashes, rng)
    used_hashes |= {_norm_hash(s.history[0].content) for s in dev_pool}

    train_pool = extract_samples_from_usp_jsonl(usp_train_file, "train", cfg, used_hashes, rng)

    pilot_test = stratified_select(test_pool, cfg.pilot_test_size, rng)
    dev_set = stratified_select(dev_pool, cfg.dev_size, rng)
    train_set = stratified_select(train_pool, cfg.train_pool_size, rng)

    paths = {
        "pilot_test": proc_dir / "pilot_test.jsonl",
        "full_test_pool": proc_dir / "full_test_pool.jsonl",
        "dev": proc_dir / "dev.jsonl",
        "train_pool": proc_dir / "train_pool.jsonl",
    }
    save_jsonl_models(paths["pilot_test"], pilot_test)
    save_jsonl_models(paths["full_test_pool"], test_pool)
    save_jsonl_models(paths["dev"], dev_set)
    save_jsonl_models(paths["train_pool"], train_set)

    stats = {
        "proutt_10k_excluded_hashes": len(proutt_hashes),
        "test_pool_total": len(test_pool),
        "pilot_test_count": len(pilot_test),
        "pilot_test_buckets": {
            b: sum(1 for s in pilot_test if s.turn_bucket == b)
            for b in ("short_2", "medium_3_4", "long_5_plus")
        },
        "dev_count": len(dev_set),
        "train_pool_count": len(train_set),
    }
    (proc_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return paths
