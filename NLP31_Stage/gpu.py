"""Offline inference on the original Windows environment. Never trains or downloads."""

from __future__ import annotations
import hashlib
import importlib.metadata as meta
import os
from pathlib import Path

from data import MODEL, ensure, sha
from predict import LETTERS, DIGITS

LIBS = ("torch", "transformers", "bitsandbytes", "accelerate", "safetensors", "tokenizers")


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
        DO_NOT_TRACK="1",
    )


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def model_fingerprint(name):
    if name == MODEL:
        return None
    p = Path(name)
    ensure(p.is_dir(), "NLP31_MODEL must name the local Qwen2.5-3B-Instruct base model folder.")
    parts = sorted(
        f for f in p.iterdir() if f.suffix in (".json", ".safetensors", ".jinja", ".txt", ".model")
    )
    ensure(
        any(f.suffix == ".safetensors" for f in parts) and not (p / "adapter_config.json").is_file(),
        "Need a local base model, not a LoRA folder.",
    )
    return sha([(f.name, file_sha(f)) for f in parts])


class Qwen:
    def __init__(self, name):
        offline()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from transformers.utils import logging as hf_logging

        ensure(
            torch.cuda.is_available(),
            "No CUDA. Use the original Windows project environment with CUDA-enabled PyTorch.",
        )
        # Prevent noisy sampling defaults, but preserve loader errors.
        hf_logging.set_verbosity_error()
        torch.manual_seed(42)
        self.torch = torch
        versions = {k: meta.version(k) for k in LIBS}
        print("Environment:", versions, flush=True)
        gpu = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print("GPU:", gpu, "Free MiB:", torch.cuda.mem_get_info(0)[0] // (1024 * 1024), flush=True)
        local = model_fingerprint(name)
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=False)
        self.ids = {}
        for alphabet in (LETTERS, DIGITS):
            ids = [self.tok.encode(s, add_special_tokens=False) for s in alphabet]
            ensure(
                all(len(v) == 1 for v in ids) and len(set(v[0] for v in ids)) == len(ids),
                "Expected distinct single-token answers: " + alphabet,
            )
            self.ids[alphabet] = [v[0] for v in ids]
        ensure(
            self.ids == {"ABCD": [32, 33, 34, 35], "01234": [15, 16, 17, 18, 19]},
            "Unexpected Qwen vocabulary",
        )
        nf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        # Transformers 5 can otherwise try to load a cached Liger kernel on Windows.
        v5 = int(versions["transformers"].split(".")[0]) >= 5
        options = {"dtype": dtype, "use_kernels": False} if v5 else {"torch_dtype": dtype}
        print(
            "Loading offline Qwen, NF4, PyTorch SDPA" + (" (use_kernels=False)" if v5 else ""), flush=True
        )
        self.net = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=nf,
            device_map={"": 0},
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
            **options,
        )
        cfg = self.net.config
        ensure(
            getattr(cfg, "model_type", "") == "qwen2"
            and getattr(cfg, "num_hidden_layers", 0) == 36
            and getattr(cfg, "hidden_size", 0) == 2048,
            "Wrong model. Need Qwen2.5-3B-Instruct.",
        )
        self.net.eval()
        self.maxlen = cfg.max_position_embeddings
        # Config may contain an absolute path on machines without a revision hash. Only send its digest.
        rev = getattr(cfg, "_commit_hash", None)
        self.run = {
            "gpu": gpu,
            "precision": str(dtype),
            "versions": versions,
            "revision": sha(
                [
                    rev,
                    local,
                    getattr(cfg, "_name_or_path", "") if not local else MODEL,
                    cfg.model_type,
                    cfg.num_hidden_layers,
                    self.maxlen,
                    self.tok.chat_template,
                    self.ids,
                ]
            ),
        }

    def tokens(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    def tensor(self, messages, reserve):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.tok(prompt, return_tensors="pt", truncation=False, add_special_tokens=False).to("cuda:0")
        ensure(
            x.input_ids.shape[1] + reserve <= self.maxlen, "Exceeded model context. No silent truncation."
        )
        return x

    def generate(self, msgs, cap):
        x = self.tensor(msgs, cap)
        with self.torch.inference_mode():
            out = self.net.generate(
                **x,
                max_new_tokens=cap,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.tok.eos_token_id,
            )
        seq = out[0, x.input_ids.shape[1] :].tolist()
        text = self.tok.decode(seq, skip_special_tokens=True)
        eos = self.net.generation_config.eos_token_id
        ends = eos if isinstance(eos, (list, tuple)) else [eos, self.tok.eos_token_id]
        return text, len(seq), len(seq) >= cap and seq[-1] not in ends

    def prob(self, msgs, alphabet):
        x = self.tensor(msgs, 1)
        with self.torch.inference_mode():
            logits = self.net(**x, use_cache=False, logits_to_keep=1).logits[0, -1, self.ids[alphabet]]
            return logits.float().softmax(dim=-1).cpu().tolist()
