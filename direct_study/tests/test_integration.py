"""Check production interfaces on synthetic fixtures, never real LLM weights."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import contextlib
import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Direct"))
from records import MODEL, preamble, SUFFIX, Encoded
import forecast
import network
from report import check_grade, run_check

network.offline()


class Tokenizer:
    chat_template = "Synthetic tokenizer for integration tests"
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if not tokenize and add_generation_prompt:
            if messages[0]["content"] == forecast.JUDGE:
                return "grade prompt"
            return preamble("sample") + SUFFIX
        raise AssertionError()

    def encode(self, text, add_special_tokens=False):
        if text == "<|im_start|>assistant\n":
            return [151644, 77091, 198]
        if text in list("01234"):
            return [15 + int(text)]
        return [5, 2, 6, 3, 2, 8]

    def decode(self, x, skip_special_tokens):
        assert skip_special_tokens
        return "token" if x else ""


class Interface(unittest.TestCase):
    def test_windows_loader(self):
        class Net:
            config = SimpleNamespace(
                model_type="qwen2",
                num_hidden_layers=36,
                hidden_size=2048,
                max_position_embeddings=32768,
                vocab_size=151936,
                _commit_hash="synthetic",
            )
            is_loaded_in_4bit = True
            model = object()

            def eval(self):
                pass

            def requires_grad_(self, value):
                assert not value

            def get_output_embeddings(self):
                return object()

        class OnlyLocal:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                assert name == MODEL
                assert kwargs.pop("trust_remote_code") is False and kwargs.pop("local_files_only") is True
                if not kwargs:
                    return Tokenizer()
                assert kwargs.pop("use_kernels") is False
                assert kwargs.pop("device_map") == {"": 0}
                assert kwargs.pop("attn_implementation") == "sdpa"
                assert kwargs.pop("dtype") == "bf16"
                nf4 = kwargs.pop("quantization_config")
                assert not kwargs
                assert nf4 == {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": True,
                    "bnb_4bit_compute_dtype": "bf16",
                }
                return Net()

        cuda = SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            manual_seed_all=lambda s: None,
            get_device_name=lambda x: "NVIDIA GeForce RTX 4060 Laptop GPU",
            mem_get_info=lambda d: (2**32, 2**33),
        )
        t = SimpleNamespace(cuda=cuda, bfloat16="bf16", manual_seed=lambda s: None)
        tf = SimpleNamespace(
            AutoTokenizer=OnlyLocal, AutoModelForCausalLM=OnlyLocal, BitsAndBytesConfig=lambda **kw: kw
        )
        packages = {
            "torch": t,
            "transformers": tf,
            "transformers.utils": SimpleNamespace(
                logging=SimpleNamespace(set_verbosity_error=lambda: None)
            ),
        }
        meta = {k: "1.0" for k in network.LIBS}
        meta["transformers"] = "5.26.0"
        with (
            patch.dict(sys.modules, packages),
            patch.object(network, "versions", lambda: meta),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runner = network.Qwen(MODEL)
            run_check(runner.run)
            self.assertEqual(runner.device, "cuda:0")
            self.assertFalse(runner.net.config.use_cache)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            cuda.is_available = lambda: False
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                network.Qwen(MODEL)

    def test_synthetic_semantics(self):
        try:
            import torch
            import peft
            from transformers import Qwen2ForCausalLM, Qwen2Config
        except (ImportError, ModuleNotFoundError) as exc:
            if os.getenv("HF_REQUIRED"):
                raise
            self.skipTest(str(exc))
        self.assertTrue(hasattr(peft, "get_peft_model"))
        torch.manual_seed(42)
        config = Qwen2Config(
            vocab_size=32,
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            pad_token_id=0,
            bos_token_id=3,
            eos_token_id=1,
            attention_dropout=0.0,
            tie_word_embeddings=True,
        )
        m = Qwen2ForCausalLM(config).requires_grad_(False).eval()
        engine = network.Qwen.__new__(network.Qwen)
        engine.device = "cpu"
        engine.max_tokens = 256
        engine.net = m
        engine.torch = torch
        engine.peft = None
        engine.tok = Tokenizer()
        engine.decoder = m.model
        engine.head = m.get_output_embeddings()
        params = ("synthetic history", "target sentence", "proposed text")
        reference = forecast.grade(engine, *params)
        self.assertEqual(sum(reference), 1_000_000)
        self.assertEqual(forecast.grade(engine, "x", "y", ""), [1_000_000, 0, 0, 0, 0])
        engine.prepare()
        engine.reset()
        e = Encoded((7, 8, 3), {"H": (), "P": (2, 5)}, (3, 2, 1), (11, 12, 13, 14), 2, -1, False, False)
        engine.train_step([e], "P", 1, 1)
        engine.evaluate()
        before = network.params_sha(engine.params)
        s = engine.score(e, "P")
        with patch.object(forecast, "MAX_NEW", 8):
            out = forecast.predict(engine, e.context("P"))
        self.assertIn(out["len"], range(1, 9))
        judge = forecast.grade(engine, *params)
        self.assertEqual(judge, reference)
        self.assertEqual(before, network.params_sha(engine.params))
        self.assertEqual(engine.score(e, "P"), s)
        self.assertFalse(engine.decoder.training)
        check_grade(dict(len=6, flag=0, cut=0, empty=0, prob=judge))
        print("Synthetic single generation, disabled-adapter judging, and score roundtrip passed.")


if __name__ == "__main__":
    unittest.main()
