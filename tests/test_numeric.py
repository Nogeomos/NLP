"""Small random tensors, NO course data and NO downloaded model weights."""

from pathlib import Path
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NLP31_Direct"))
import network
from records import Encoded

network.offline()
try:
    import torch
except ImportError:
    torch = None


def sample(n):
    return Encoded(
        (0, 13, 12, 1),
        {"H": (), "P": (16, 7, 7)},
        (2, 3, 9),
        tuple((j * 11 + 4) % 19 for j in range(n)),
        2,
        -1,
        False,
        False,
    )


@unittest.skipUnless(torch, "optional torch")
class LossTest(unittest.TestCase):
    def test_response_only(self):
        torch.manual_seed(31)
        head = torch.nn.Linear(16, 32, bias=False, dtype=torch.float64).requires_grad_(False)
        embed = torch.nn.Embedding(32, 16, dtype=torch.float64)

        def decoder(input_ids, **kw):
            return SimpleNamespace(last_hidden_state=embed(input_ids).cumsum(1))

        for n in (1, 2, 8, 34, 65):
            for k in "HP":
                ex = sample(n)
                ids = torch.tensor(ex.context(k) + ex.target)
                self.assertEqual(ids[:-1].tolist(), list(ex.inputs(k)))
                embed.zero_grad()
                x = network.losses(torch, decoder, head, ex, k, "cpu", 0.5, chunk=5)
                g = embed.weight.grad.clone()
                embed.zero_grad()
                y = ids[1:].clone()
                y[:-n] = -100
                logits = head(embed(ids).cumsum(0)).float()[:-1]
                loss = torch.nn.functional.cross_entropy(logits, y, reduction="none")
                (loss.sum() / (2 * n)).backward()
                torch.testing.assert_close(x, loss[-n:], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(embed.weight.grad, g, rtol=1e-5, atol=1e-6)
                self.assertIsNone(head.weight.grad)
                ev = network.losses(torch, decoder, head, ex, k, "cpu", chunk=3)
                torch.testing.assert_close(ev, x)
                self.assertFalse(ev.requires_grad)
                summed = network.summarize(torch, ev)
                self.assertAlmostEqual(summed[0], float(ev.double().sum()), places=6)
                self.assertAlmostEqual(summed[1], float(ev[0]), places=6)
                self.assertAlmostEqual(summed[2], float(ev.double()[:8].sum()), places=6)

    def test_numerical_guards(self):
        with self.assertRaises(ValueError):
            network.summarize(torch, torch.tensor([float("nan")]))
        with self.assertRaises(ValueError):
            network.losses(torch, None, torch.nn.Linear(1, 2), sample(1), "H", "cpu")

    def test_transformers(self):
        try:
            import peft

            self.assertTrue(hasattr(peft, "get_peft_model"))
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except (ModuleNotFoundError, ImportError) as exc:
            if os.getenv("HF_REQUIRED"):
                raise
            self.skipTest("optional transformers + peft: " + str(exc))
        torch.manual_seed(207)
        config = Qwen2Config(
            num_hidden_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            vocab_size=32,
            max_position_embeddings=512,
            tie_word_embeddings=True,
            use_cache=False,
            attention_dropout=0.0,
        )
        net = Qwen2ForCausalLM(config).requires_grad_(False).eval()
        engine = network.Qwen.__new__(network.Qwen)
        engine.torch = torch
        engine.net = net
        engine.peft = None
        engine.decoder = net.model
        engine.head = net.get_output_embeddings()
        engine.device = "cpu"
        r = sample(11)
        engine.sanity(r)
        scores = engine.score(r, "P")
        labels = torch.tensor([[-100] * len(r.context("P")) + list(r.target)])
        ids = torch.tensor([r.context("P") + r.target])
        loss = net(input_ids=ids, labels=labels, use_cache=False).loss
        self.assertAlmostEqual(float(loss), scores[0] / len(r.target), places=5)
        weights0 = net.get_input_embeddings().weight.clone()
        engine.prepare()
        engine.reset()
        engine.evaluate()
        self.assertAlmostEqual(engine.score(r, "P")[0], scores[0], places=5)
        engine.reset()
        raw = network.losses(torch, engine.decoder, engine.head, r, "P", "cpu", scale=1, chunk=3)
        expect = {n: p.grad.detach().clone() for n, p in engine.params.items()}
        engine.opt.zero_grad(set_to_none=True)
        reference = engine.peft(input_ids=ids, labels=labels, use_cache=False).loss
        reference.backward()
        self.assertAlmostEqual(raw.mean().item(), reference.item(), places=5)
        for n, p in engine.params.items():
            torch.testing.assert_close(expect[n], p.grad, rtol=1.0e-4, atol=5.0e-6)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            engine.reset()
            before = network.params_sha(engine.params)
            log = [engine.train_step([sample(11), sample(7)], "P", 1, 2)]
            self.assertGreater(log[0][-1], 0)
            self.assertNotEqual(network.params_sha(engine.params), before)
            engine.checkpoint(folder / "save.pt", "abc", log)
            engine.train_step([sample(8)], "P", 2, 2)
            end = network.params_sha(engine.params)
            engine.evaluate()
            out = engine.score(r, "P")
            engine.reset()
            self.assertEqual(network.params_sha(engine.params), before)
            self.assertEqual(engine.resume(folder / "save.pt", "abc"), log)
            engine.train_step([sample(8)], "P", 2, 2)
            self.assertEqual(network.params_sha(engine.params), end)
            engine.evaluate()
            self.assertEqual(engine.score(r, "P"), out)
            with self.assertRaises(ValueError):
                engine.resume(folder / "save.pt", "not matching")
            engine.export_adapter(folder / "weights")
            self.assertTrue((folder / "weights/adapter_model.safetensors").is_file())
            torch.testing.assert_close(net.get_input_embeddings().weight, weights0, rtol=0, atol=0)
            print(
                "Synthetic only: verified HF label masking, every LoRA gradient, checkpoint resume and export."
            )


if __name__ == "__main__":
    unittest.main()
