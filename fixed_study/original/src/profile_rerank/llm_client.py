"""Unified LLM client supporting OpenAI-compatible async APIs and local 4-bit/LoRA Hugging Face models."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any
from profile_rerank.config import ModelRoleConfig, load_env

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models before parsing structured output."""
    return _THINK_TAG_RE.sub("", text).strip()


def extract_json_payload(raw_text: str) -> Any:
    """Extract and parse a JSON object or array from an LLM response robustly."""
    cleaned = strip_think_blocks(raw_text)

    # 1. Try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 2. Try fenced ```json ... ``` blocks
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # 3. Try outermost {...} or [...]
    first_obj = cleaned.find("{")
    last_obj = cleaned.rfind("}")
    first_arr = cleaned.find("[")
    last_arr = cleaned.rfind("]")

    candidates: list[str] = []
    if first_obj != -1 and last_obj > first_obj:
        candidates.append(cleaned[first_obj : last_obj + 1])
    if first_arr != -1 and last_arr > first_arr:
        candidates.append(cleaned[first_arr : last_arr + 1])

    # Sort so the earliest outer bracket is tried first
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            # Fix common Chinese full-width comma issue seen in some prompts
            normalized = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                return json.loads(normalized)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON from LLM output: {raw_text[:300]!r}")


class LocalHFBackend:
    """Lazy-loaded 4-bit / LoRA Hugging Face generator tailored for 8GB VRAM GPUs (e.g., RTX 4060)."""

    _cache: dict[tuple[str, str | None, bool], tuple[Any, Any]] = {}

    @classmethod
    def get_model_and_tokenizer(cls, cfg: ModelRoleConfig) -> tuple[Any, Any]:
        key = (cfg.model_name, cfg.lora_path, cfg.load_in_4bit)
        if key in cls._cache:
            return cls._cache[key]

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name,
            local_files_only=True,
            trust_remote_code=False,
            padding_side="left",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {
            "pretrained_model_name_or_path": cfg.model_name,
            "trust_remote_code": False,
            "local_files_only": True,
            "device_map": "auto",
            "use_kernels": False,
        }
        if cfg.load_in_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            model_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        if cfg.lora_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, cfg.lora_path, local_files_only=True)
        model.eval()

        cls._cache[key] = (model, tokenizer)
        return model, tokenizer

    @classmethod
    def generate_batch(
        cls, cfg: ModelRoleConfig, batch_messages: list[list[dict[str, str]]]
    ) -> list[str]:
        import torch

        model, tokenizer = cls.get_model_and_tokenizer(cfg)
        prompts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in batch_messages
        ]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3072,
        ).to(model.device)

        do_sample = cfg.temperature > 1e-5
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": cfg.max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = cfg.temperature
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        results: list[str] = []
        for row in output_ids:
            new_tokens = row[prompt_len:]
            results.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
        return results

    @classmethod
    def generate(cls, cfg: ModelRoleConfig, messages: list[dict[str, str]]) -> str:
        return cls.generate_batch(cfg, [messages])[0]


class UnifiedLLMClient:
    """Async wrapper over either an OpenAI-compatible endpoint or a local 4-bit/LoRA HuggingFace model."""

    def __init__(self, role_cfg: ModelRoleConfig, concurrency: int = 8) -> None:
        load_env()
        self.cfg = role_cfg
        self._sem = asyncio.Semaphore(concurrency if role_cfg.backend == "api" else 4)
        self._gpu_lock = asyncio.Lock()
        self._pending_batch: list[tuple[list[dict[str, str]], asyncio.Future[str]]] = []
        self._api_client: Any = None

        if role_cfg.backend == "api":
            if os.getenv("NLP31_ALLOW_LEGACY_API") != "1":
                raise RuntimeError(
                    "Legacy remote generation disabled. See README for offline analysis."
                )
            api_key = os.getenv("LLM_API_KEY")
            base_url = os.getenv("LLM_BASE_URL")
            if not base_url:
                raise RuntimeError("Legacy backend requires an explicit LLM_BASE_URL")
            if not api_key or api_key == "your_api_key_here":
                raise RuntimeError(
                    "Missing LLM_API_KEY in .env. Please configure LLM_API_KEY and LLM_BASE_URL first."
                )
            from openai import AsyncOpenAI

            self._api_client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0)

    @property
    def source_tag(self) -> str:
        if self.cfg.backend == "hf_local":
            suffix = f"+lora({self.cfg.lora_path})" if self.cfg.lora_path else ""
            return f"hf:{self.cfg.model_name}{suffix}"
        return f"api:{self.cfg.model_name}"

    async def _complete_hf_batched(self, messages: list[dict[str, str]], max_batch: int = 4) -> str:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        self._pending_batch.append((messages, fut))
        # Yield briefly so concurrent coroutines enqueue into the same GPU batch
        await asyncio.sleep(0.05)

        async with self._gpu_lock:
            if fut.done():
                return await fut
            batch_items = self._pending_batch[:max_batch]
            self._pending_batch = self._pending_batch[max_batch:]
            batch_msgs = [m for m, _ in batch_items]
            try:
                outputs = await asyncio.to_thread(
                    LocalHFBackend.generate_batch, self.cfg, batch_msgs
                )
                for (_, item_fut), out_txt in zip(batch_items, outputs):
                    if not item_fut.done():
                        item_fut.set_result(out_txt)
            except Exception as exc:
                for _, item_fut in batch_items:
                    if not item_fut.done():
                        item_fut.set_exception(exc)
        return await fut

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_retries: int = 4,
    ) -> str:
        async with self._sem:
            if self.cfg.backend == "hf_local":
                return await self._complete_hf_batched(messages)

            assert self._api_client is not None
            last_err: Exception | None = None
            for attempt in range(max_retries):
                try:
                    resp = await self._api_client.chat.completions.create(
                        model=self.cfg.model_name,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=self.cfg.temperature,
                        max_tokens=self.cfg.max_tokens,
                    )
                    content = resp.choices[0].message.content or ""
                    if content.strip():
                        return content.strip()
                    raise ValueError("Empty completion returned by API")
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(1.5 * (2**attempt))
            raise RuntimeError(f"LLM completion failed after {max_retries} retries: {last_err}")

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        max_retries: int = 3,
    ) -> Any:
        last_err: Exception | None = None
        cur_messages = list(messages)
        for attempt in range(max_retries):
            raw = await self.complete(cur_messages)
            try:
                return extract_json_payload(raw)
            except Exception as exc:
                last_err = exc
                if attempt + 1 < max_retries:
                    cur_messages = list(messages) + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "Your previous output was not valid JSON. Return ONLY valid JSON matching the requested schema, with no extra commentary.",
                        },
                    ]
        raise RuntimeError(f"Failed to obtain valid JSON after {max_retries} attempts: {last_err}")
