"""Validate the loader interface using strict test doubles. Never execute GPU operations."""

import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Stage"))
import gpu
from data import MODEL
from report import check_run


class Batch(dict):
    def __init__(self, n):
        self.input_ids = SimpleNamespace(shape=(1, n))
        super().__init__(input_ids=self.input_ids)

    def to(self, dev):
        assert dev == "cuda:0"
        return self


class Tokenizer:
    chat_template = "template"
    eos_token_id = 151645

    def encode(self, s, add_special_tokens):
        assert not add_special_tokens
        return [
            {"A": 32, "B": 33, "C": 34, "D": 35, "0": 15, "1": 16, "2": 17, "3": 18, "4": 19}.get(c, 123)
            for c in s
        ]

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "test prompt"

    def __call__(self, s, **kwargs):
        assert kwargs == {"return_tensors": "pt", "truncation": False, "add_special_tokens": False}
        return Batch(4)

    def decode(self, seq, skip_special_tokens):
        assert skip_special_tokens
        return "answer"


class Vector:
    def __init__(self, seq):
        self.seq = seq

    def __getitem__(self, key):
        if len(key) == 3:
            assert key[0] == 0 and key[1] == -1 and key[2] in ([32, 33, 34, 35], [15, 16, 17, 18, 19])
            self.seq = [1 / len(key[2])] * len(key[2])
        else:
            assert key[0] == 0 and key[1].start == 4
        return self

    def tolist(self):
        return self.seq

    def softmax(self, dim):
        assert dim == -1
        return self

    def cpu(self):
        return self

    def float(self):
        return self


class Network:
    generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
    config = SimpleNamespace(
        model_type="qwen2", num_hidden_layers=36, hidden_size=2048, max_position_embeddings=32768
    )

    def eval(self):
        self.frozen = True

    def __call__(self, input_ids, use_cache, logits_to_keep):
        assert self.frozen and logits_to_keep == 1 and not use_cache
        return SimpleNamespace(logits=Vector(None))

    def generate(self, input_ids, **kwargs):
        assert (
            self.frozen
            and kwargs["num_beams"] == 1
            and kwargs["do_sample"] is False
            and kwargs["use_cache"] is True
        )
        return Vector([50, 151645] if kwargs["max_new_tokens"] > 1 else [50])


class Case(unittest.TestCase):
    def test_cfg(self):
        for version in ("4.57.1", "5.26.0"):
            calls = []

            def tokenizer(name, **kw):
                self.assertEqual(name, MODEL)
                self.assertEqual(kw, {"local_files_only": True, "trust_remote_code": False})
                return Tokenizer()

            def load(name, **kw):
                self.assertEqual(name, MODEL)
                calls.append(kw)
                return Network()

            torch = SimpleNamespace(
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    get_device_name=lambda n: "NVIDIA GeForce RTX 4060 Laptop GPU",
                    mem_get_info=lambda n: (7000000000, 8000000000),
                    is_bf16_supported=lambda: version.startswith("5"),
                ),
                manual_seed=lambda n: None,
                bfloat16="torch.bfloat16",
                float16="torch.float16",
                inference_mode=contextlib.nullcontext,
            )
            tf = SimpleNamespace(
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
                AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
                BitsAndBytesConfig=lambda **kw: kw,
            )
            utils = SimpleNamespace(logging=SimpleNamespace(set_verbosity_error=lambda: None))
            with (
                patch.dict(sys.modules, {"torch": torch, "transformers": tf, "transformers.utils": utils}),
                patch.object(gpu.meta, "version", return_value=version),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                engine = gpu.Qwen(MODEL)
                check_run(engine.run)
                self.assertEqual(len(calls), 1)
                kw = calls[0]
                self.assertTrue(kw["local_files_only"])
                self.assertFalse(kw["trust_remote_code"])
                self.assertEqual(kw["attn_implementation"], "sdpa")
                self.assertEqual(kw["device_map"], {"": 0})
                self.assertEqual(kw["quantization_config"]["bnb_4bit_quant_type"], "nf4")
                self.assertTrue(kw["quantization_config"]["bnb_4bit_use_double_quant"])
                if version.startswith("5"):
                    self.assertFalse(kw["use_kernels"])
                    self.assertEqual(kw["dtype"], "torch.bfloat16")
                else:
                    self.assertNotIn("use_kernels", kw)
                    self.assertEqual(kw["torch_dtype"], "torch.float16")
                self.assertEqual(engine.generate([], 80), ("answer", 2, False))
                self.assertEqual(engine.generate([], 1), ("answer", 1, True))
                self.assertEqual(engine.prob([], "ABCD"), [0.25] * 4)
                self.assertEqual(engine.prob([], "01234"), [0.2] * 5)
                self.assertEqual(engine.tokens("test note"), 9)
                with self.assertRaisesRegex(ValueError, "Exceeded model context"):
                    engine.tensor([], 32768)

    def test_no_remote_model_override(self):
        with self.assertRaisesRegex(ValueError, "local"):
            gpu.model_fingerprint("not/a/model/name")
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)
            (p / "adapter_config.json").write_text("{}")
            (p / "adapter_model.safetensors").write_text("test")
            with self.assertRaisesRegex(ValueError, "base model"):
                gpu.model_fingerprint(f)
        with tempfile.TemporaryDirectory() as f:
            p = Path(f)
            (p / "model.safetensors").write_text("test")
            first = gpu.model_fingerprint(f)
            (p / "model.safetensors").write_text("changed")
            self.assertNotEqual(first, gpu.model_fingerprint(f))


if __name__ == "__main__":
    unittest.main()
