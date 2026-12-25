"""Offline Qwen2.5 and response-only, memory-bounded cross entropy.

No sample text is written here. LoRA is added to the existing model once.
Only plain additive attention LoRA is supported. No prompt/prefix adapters.
"""

from __future__ import annotations
import gc
import hashlib
from importlib import metadata
import math
import os
from pathlib import Path

from records import MODEL, SEED, check, sha, messages, preamble, SUFFIX

CHUNK = 32
ACC = 8
RANK = 8
ALPHA = 16
PEAK = 1.0e-4
WARM = 5
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
TRAIN_HYPER = {
    "seed": SEED,
    "rank": RANK,
    "alpha": ALPHA,
    "accumulate": ACC,
    "lr": PEAK,
    "warm": WARM,
    "modules": list(MODULES),
    "epochs": 1,
    "dropout": 0.0,
    "chunk": CHUNK,
}
LIBS = ("torch", "transformers", "tokenizers", "bitsandbytes", "accelerate", "safetensors", "peft")


def offline():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
        DO_NOT_TRACK="1",
    )


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_signature(name):
    if name == MODEL:
        return None
    p = Path(name)
    check(
        p.is_dir() and not (p / "adapter_config.json").exists(),
        "NLP31_MODEL must be a local base-model folder.",
    )
    files = sorted(
        f
        for f in p.iterdir()
        if f.is_file() and f.suffix in (".safetensors", ".json", ".txt", ".model", ".jinja")
    )
    check(any(f.suffix == ".safetensors" for f in files), "Missing local safetensors weights.")
    return sha([(f.name, file_sha(f)) for f in files])


def losses(torch, decoder, head, example, key, device, scale=None, chunk=CHUNK):
    """One causal forward. Optional scale backpropagates the mean per target token.
    The decoder sees C, note and y[:-1]. Its last T hidden states predict y[0:T].
    For frozen W, dL/dh can be computed in chunks and sent through the decoder once.
    """
    train = scale is not None
    check(chunk > 0 and (not train or scale > 0), "Bad chunk or backward scale")
    check(
        not any(p.requires_grad for p in head.parameters()),
        "The vocabulary projection must remain frozen.",
    )
    ids = example.inputs(key)
    n = len(example.target)
    check(n > 0 and len(ids) >= n, "Invalid target length.")
    with torch.set_grad_enabled(train):
        x = torch.tensor([ids], device=device, dtype=torch.long)
        labels = torch.tensor(example.target, device=device, dtype=torch.long)
        hidden = decoder(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
        tail = hidden[0, -n:, :]
        check(len(tail) == n and (not train or tail.requires_grad), "Unexpected decoder hidden states.")
        vals = []
        if train:
            grad = torch.empty_like(tail)
        for pos in range(0, n, chunk):
            segment = tail[pos : pos + chunk].detach()
            if train:
                segment.requires_grad_(True)
            logits = head(segment.to(head.weight.dtype)).float()
            nll = torch.nn.functional.cross_entropy(logits, labels[pos : pos + chunk], reduction="none")
            if train:
                grad[pos : pos + chunk] = torch.autograd.grad(nll.sum() * (scale / n), segment)[0]
            vals.append(nll.detach())
            del logits, nll, segment
        if train:
            torch.autograd.backward(tail, grad)
        return torch.cat(vals)


def summarize(torch, vec):
    check(vec.ndim == 1 and len(vec) > 0 and torch.isfinite(vec).all().item(), "Non-finite target losses.")
    # Float64 totals and first 1 / 8 tokens only. No token identities in any export.
    xs = vec.detach().double().cpu().tolist()
    check(min(xs) >= 0, "Negative token NLL.")
    return [round(sum(xs), 8), round(xs[0], 8), round(sum(xs[:8]), 8)]


def lr_at(step, total):
    check(1 <= step <= total, "Bad optimizer step.")
    warm = min(WARM, total)
    if step <= warm:
        return PEAK * step / warm
    x = (step - warm) / (total - warm)
    return PEAK * (0.1 + 0.9 * (1 + math.cos(math.pi * x)) / 2)


def params_sha(parameters):
    h = hashlib.sha256()
    for key, v in sorted(parameters.items()):
        h.update(key.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def grad_norm(torch, params):
    value = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
    return float(value.detach().cpu())


def step(torch, decoder, head, params, opt, rows, arm, number, total, device):
    check(len(rows) > 0 and arm in ("H", "P"), "Bad training step.")
    opt.zero_grad(set_to_none=True)
    rate = lr_at(number, total)
    for pg in opt.param_groups:
        pg["lr"] = rate
    losses_by_row = []
    for row in rows:
        out = losses(torch, decoder, head, row, arm, device, 1 / len(rows))
        losses_by_row.append(out.mean())
    val = float(torch.stack(losses_by_row).mean().cpu())
    norm = grad_norm(torch, params)
    check(
        math.isfinite(val) and math.isfinite(norm) and (number > 1 or norm > 0),
        "Check training loss or adapter gradients.",
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    return [number, len(rows), rate, round(val, 8), round(norm, 8)]


def clone_trainables(params):
    return {n: p.detach().cpu().clone() for n, p in params.items()}


def restore(torch, params, copy):
    check(set(params) == set(copy), "Trainable adapter keys differ.")
    with torch.no_grad():
        for key, p in params.items():
            q = copy[key]
            check(
                q.shape == p.shape and q.dtype == p.dtype and torch.isfinite(q).all().item(),
                "Invalid adapter state.",
            )
            p.copy_(q)


def versions():
    info = {}
    for name in LIBS:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = "missing"
    return info


class Qwen:
    def __init__(self, name):
        offline()
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from transformers.utils import logging

        logging.set_verbosity_error()
        check(torch.cuda.is_available(), "CUDA unavailable. Use the original NVIDIA environment.")
        check(torch.cuda.is_bf16_supported(), "Need bfloat16 support as on the RTX 4060.")
        self.torch = torch
        self.device = "cuda:0"
        self.peft = None
        self.opt = None
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        info = versions()
        gpu = torch.cuda.get_device_name(0)
        print("GPU:", gpu, "free MiB", torch.cuda.mem_get_info(0)[0] // 2**20)
        print("Environment:", info)
        local = model_signature(name)
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=False)
        check(
            self.encode("<|im_start|>assistant\n") == (151644, 77091, 198), "Unexpected Qwen vocabulary."
        )
        template = self.tok.apply_chat_template(
            messages("sample", ""), tokenize=False, add_generation_prompt=True
        )
        check(template == preamble("sample") + SUFFIX, "Unexpected Qwen chat template.")
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        v5 = int(info["transformers"].split(".")[0]) >= 5
        args = {"dtype": torch.bfloat16, "use_kernels": False} if v5 else {"torch_dtype": torch.bfloat16}
        print("Loading the offline base model. NF4 / SDPA / no additional kernels ...")
        self.net = AutoModelForCausalLM.from_pretrained(
            name,
            device_map={"": 0},
            trust_remote_code=False,
            local_files_only=True,
            attn_implementation="sdpa",
            quantization_config=bnb,
            **args,
        )
        cfg = self.net.config
        check(
            cfg.model_type == "qwen2" and cfg.num_hidden_layers == 36 and cfg.hidden_size == 2048,
            "Expected Qwen2.5-3B-Instruct.",
        )
        check(getattr(self.net, "is_loaded_in_4bit", False), "Expected actual 4-bit weights.")
        self.net.config.use_cache = False
        self.net.requires_grad_(False)
        self.net.eval()
        self.decoder = self.net.model
        self.head = self.net.get_output_embeddings()
        self.max_tokens = cfg.max_position_embeddings
        self.run = {
            "gpu": gpu,
            "versions": info,
            "revision": sha(
                [
                    local,
                    getattr(cfg, "_commit_hash", None),
                    MODEL,
                    self.tok.chat_template,
                    cfg.num_hidden_layers,
                    cfg.vocab_size,
                    cfg.max_position_embeddings,
                ]
            ),
            "precision": "bfloat16/NF4/SDPA",
        }
        self.selfcheck = None

    def encode(self, s):
        return tuple(self.tok.encode(s, add_special_tokens=False))

    def evaluate(self):
        (self.peft if self.peft is not None else self.net).eval()

    def score(self, example, key):
        check(not self.decoder.training, "Evaluation called in train mode.")
        v = losses(self.torch, self.decoder, self.head, example, key, self.device)
        return summarize(self.torch, v)

    def sanity(self, example):
        """Independently check shift, head and full-vocabulary normalization."""
        torch = self.torch
        n = min(len(example.target), 4)
        ids = example.context("P") + example.target[: n - 1]
        with torch.no_grad():
            x = torch.tensor([ids], device=self.device)
            ref = self.net(input_ids=x, use_cache=False, logits_to_keep=n, return_dict=True).logits[0]
            check(ref.shape[0] == n, "Unexpected logits_to_keep implementation.")
            target = torch.tensor(example.target[:n], device=self.device)
            expected = torch.nn.functional.cross_entropy(ref.float(), target, reduction="none")
            from dataclasses import replace

            results = losses(
                torch,
                self.decoder,
                self.head,
                replace(example, target=example.target[:n]),
                "P",
                self.device,
            )
            gap = float((expected - results).abs().max().cpu())
        check(
            math.isfinite(gap) and gap <= 0.05,
            "Direct cross entropy differs from the built-in model forward.",
        )
        self.selfcheck = round(gap, 8)
        print("Shift / label / vocabulary check passed. Largest absolute error:", self.selfcheck)

    def prepare(self):
        if self.peft is not None:
            return
        torch = self.torch
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        # Keep frozen tied embeddings and the head at their initial precision.
        # Non-reentrant checkpointing permits a frozen embedding input.
        self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        conf = LoraConfig(
            r=RANK,
            lora_alpha=ALPHA,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(MODULES),
            init_lora_weights=True,
        )
        self.peft = get_peft_model(self.net, conf)
        self.decoder = self.net.model
        self.head = self.net.get_output_embeddings()
        self.params = {n: p for n, p in self.peft.named_parameters() if p.requires_grad}
        check(
            len(self.params) == self.net.config.num_hidden_layers * 4 * 2
            and all(".lora_" in n and any("." + m + "." in n for m in MODULES) for n in self.params),
            "Unexpected LoRA target modules or base parameters unfrozen.",
        )
        for p in self.params.values():
            if p.dtype != torch.float32:
                p.data = p.data.float()
        self.initial = clone_trainables(self.params)
        self.initial_sha = params_sha(self.initial)
        self.nparam = sum(t.numel() for t in self.params.values())
        print("New adapter tensors:", len(self.params), "trainable parameters:", self.nparam)
        self.peft.eval()

    def reset(self):
        self.opt = None
        self.torch.manual_seed(SEED)
        self.torch.cuda.manual_seed_all(SEED)
        restore(self.torch, self.params, self.initial)
        self.clear()
        self.opt = self.torch.optim.AdamW(
            list(self.params.values()),
            lr=PEAK,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            foreach=False,
        )
        self.peft.train()

    def train_step(self, rows, arm, number, total):
        return step(
            self.torch,
            self.decoder,
            self.head,
            self.params,
            self.opt,
            rows,
            arm,
            number,
            total,
            self.device,
        )

    def clear(self):
        gc.collect()
        if self.device != "cpu":
            self.torch.cuda.empty_cache()

    def checkpoint(self, path, tag, log):
        tmp = path.with_suffix(".part")
        state = {
            "tag": tag,
            "params": clone_trainables(self.params),
            "opt": self.opt.state_dict(),
            "log": log,
            "cpu": self.torch.get_rng_state(),
            "cuda": self.torch.cuda.get_rng_state(0) if self.device != "cpu" else None,
        }
        self.torch.save(state, tmp)
        tmp.replace(path)

    def resume(self, path, tag):
        raw = self.torch.load(path, map_location="cpu", weights_only=True)
        check(raw["tag"] == tag, "Checkpoint belongs to another experiment.")
        restore(self.torch, self.params, raw["params"])
        self.opt.load_state_dict(raw["opt"])
        self.torch.set_rng_state(raw["cpu"])
        if self.device != "cpu":
            self.torch.cuda.set_rng_state(raw["cuda"], 0)
        return raw["log"]

    def export_adapter(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.peft.save_pretrained(str(folder), safe_serialization=True, save_embedding_layers=False)
        check(
            (folder / "adapter_model.safetensors").is_file()
            and (folder / "adapter_config.json").is_file(),
            "Adapter export failed.",
        )

    def peak(self):
        return round(self.torch.cuda.max_memory_allocated(0) / 2**20)
