"""No CUDA required. Synthetic messages and test doubles never enter research results."""

from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from gpu import run
from study import returned


def profile(n=5):
    return {
        k: dict(
            has_sufficient_evidence=True,
            summary=" ".join(f"p{j}_{i}" for i in range(n)),
            evidence="[Round 1] direct",
        )
        for j, k in enumerate(run.DIMS)
    }


def sample():
    return {
        "history": [
            {"content": v} for v in ("café", "response 1", "second question", "second response")
        ],
        "teacher": profile(15),
        "summary": " ".join(str(x) for x in range(22)),
        "candidates": ["aa", "bb", "cc", "dd"],
    }


class Toy:
    def __init__(self, invalid=False):
        self.generated = []
        self.messages = []
        self.invalid = invalid

    def generate(self, history, adapt):
        self.generated.append(adapt)
        return "invalid" if self.invalid and adapt else json.dumps(profile(9 if adapt else 6))

    def probs(self, messages):
        self.messages.append(messages)
        text = messages[-1]["content"]
        correct = next(j for j, k in enumerate("ABCD") if f"{k}: cc" in text)
        return [0.7 if j == correct else 0.1 for j in range(4)]


def metadata():
    return {
        **returned.reference(),
        "gpu": "UNIT TEST ONLY",
        "revision": "synthetic",
        "precision": "test",
        "versions": {
            k: "fixture"
            for k in ("torch", "peft", "transformers", "accelerate", "safetensors", "bitsandbytes")
        },
    }


class QwenLoadTests(unittest.TestCase):
    """Stand in for CUDA. The fake v5 loader raises on the old implicit kernel defaults."""

    def test_windows_loader_does_not_request_liger(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _: "fixture",
                is_bf16_supported=lambda: True,
                mem_get_info=lambda _: (7000 * 1024**2, 8192 * 1024**2),
            ),
            bfloat16="bf16",
        )
        for version in ("5.26.0", "4.53.3"):
            with self.subTest(version=version):
                model = SimpleNamespace(
                    config=SimpleNamespace(
                        model_type="qwen2",
                        num_hidden_layers=36,
                        _commit_hash="mock-model",
                        max_position_embeddings=32768,
                    )
                )

                def load(name, **kwargs):
                    if version.startswith("5.") and kwargs.get("use_kernels") is not False:
                        raise ModuleNotFoundError("No module named 'triton'")
                    return model

                loader = Mock(side_effect=load)
                tokenizer = Mock()
                tokenizer.encode.side_effect = lambda letter, **_: [ord(letter)]
                transformers = SimpleNamespace(
                    AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader),
                    AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
                    BitsAndBytesConfig=Mock(return_value="quantization"),
                )
                peft = SimpleNamespace(PeftModel=Mock())
                modules = {"torch": torch, "transformers": transformers, "peft": peft}
                with (
                    patch.dict(sys.modules, modules),
                    patch.object(run.meta, "version", return_value=version),
                    redirect_stdout(io.StringIO()),
                ):
                    engine = run.Qwen(Path("example"), run.BASE)
                loader.assert_called_once()
                options = loader.call_args.kwargs
                if version.startswith("5."):
                    self.assertIs(options["use_kernels"], False)
                    self.assertEqual(options["dtype"], torch.bfloat16)
                else:
                    self.assertNotIn("use_kernels", options)
                    self.assertEqual(options["torch_dtype"], torch.bfloat16)
                self.assertEqual(options["attn_implementation"], "sdpa")
                self.assertEqual(options["device_map"], {"": 0})
                self.assertTrue(options["local_files_only"])
                self.assertIs(options["trust_remote_code"], False)
                self.assertEqual(options["quantization_config"], "quantization")
                self.assertEqual(
                    transformers.BitsAndBytesConfig.call_args.kwargs["bnb_4bit_quant_type"], "nf4"
                )
                peft.PeftModel.from_pretrained.assert_called_once_with(
                    model,
                    str(Path("example") / run.ADAPTER),
                    is_trainable=False,
                    local_files_only=True,
                )
                self.assertEqual(engine.model_id, "mock-model")
                engine.net.eval.assert_called_once_with()


class ControlledTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "fixture"
        self.folder.mkdir()

    def record(self, sid="test_x", invalid=False, engine=None):
        return run.run_one(
            engine or Toy(invalid), sid, sample(), self.folder / (sid + ".json"), self.folder, 4
        )

    def bundle(self, limit=2):
        preds = [self.record("z1"), self.record("z2", True)]
        labels = {"z1": [0.2, 0.4, 0.7, 0.4], "z2": [0.3, 0.4, 0.6, 0.8]}
        expected = [
            dict(
                prefix=j,
                ref_digest=hashlib.sha256(k.encode()).hexdigest(),
                y=[round(y * 100) for y in scores],
            )
            for j, (k, scores) in enumerate(labels.items())
        ]
        with redirect_stdout(io.StringIO()):
            run.export(self.folder, metadata(), preds, labels, limit)
        return (
            returned.open_zip(self.folder.parent / f"NLP31_results_{limit}.zip"),
            expected,
            labels,
        )

    def test_evidence_validation(self):
        p = profile()
        self.assertEqual(run.parse("~~~json\n" + json.dumps(p) + "\n~~~", 2)[1], "ok")
        self.assertEqual(run.parse("so sorry", 2)[1], "invalid_json")
        self.assertEqual(run.parse("[]", 2)[1], "wrong_schema")
        d = p[run.DIMS[0]]
        d["evidence"] = "[Round 3]"
        self.assertEqual(run.parse(json.dumps(p), 2)[1], "round_out_of_range")
        d["evidence"] = "no source"
        self.assertEqual(run.parse(json.dumps(p), 2)[1], "no_round_id")
        d["has_sufficient_evidence"] = False
        self.assertEqual(run.parse(json.dumps(p), 2)[0][run.DIMS[0]]["summary"], run.BLANK)

    def test_words_matched_and_no_style_is_nested(self):
        notes = run.notes(
            sample(), {k: {"profile": profile(n)} for k, n in [("adapter", 4), ("base", 6)]}
        )
        self.assertEqual(notes["H"], "")
        for k in ["summary", "teacher", "adapter", "base"]:
            self.assertEqual(len(notes[k].split()), 12)
        self.assertEqual(notes["no_style"], "\n".join(notes["teacher"].splitlines()[1:]))
        self.assertNotIn("p0_", notes["no_style"])

    def test_uneven_fields_receive_remaining_words(self):
        p = profile(25)
        p[run.DIMS[0]]["summary"] = "one"
        lengths = [len(x.split()) for x in run.balanced(p, 12).splitlines()]
        self.assertEqual(lengths, [1, 6, 5])

    def test_rotations_invert_permutations(self):
        engine = Toy()
        ans = run.rerank(engine, "sample", sample(), "abc", 4)
        self.assertEqual(ans["rotation_votes"], [2] * 4)
        self.assertEqual(ans["probs"], [0.1, 0.1, 0.7, 0.1])
        self.assertEqual(ans["idx"], 2)
        for candidate in sample()["candidates"]:
            for letter in run.LETTERS:
                self.assertEqual(
                    sum(f"{letter}: {candidate}" in m[-1]["content"] for m in engine.messages), 1
                )

    def test_fixed_letter_bias_cancels(self):
        class AlwaysA:
            def probs(self, messages):
                return [1.0, 0.0, 0.0, 0.0]

        ans = run.rerank(AlwaysA(), "z", sample(), "", 4)
        self.assertEqual(ans["probs"], [0.25] * 4)
        self.assertEqual(ans["idx"], run.permutation("z")[0])
        self.assertEqual(sorted(ans["rotation_votes"]), [0, 1, 2, 3])

    def test_resumes_each_completed_condition(self):
        engine = Toy()
        first = self.record(engine=engine)
        self.assertEqual(engine.generated, [False, True])
        self.assertEqual(len(engine.messages), 24)
        state = self.folder / "test_x.json"
        pending = run.read(state)
        del pending["rank"]["teacher"]
        run.write(state, pending)
        self.assertEqual(self.record(engine=engine), first)
        self.assertEqual(len(engine.messages), 28)
        self.assertEqual(self.record(engine=engine), first)
        self.assertEqual(len(engine.messages), 28)
        self.assertEqual(len(engine.generated), 2)
        self.assertFalse(list(self.folder.glob("*.part")))
        with self.assertRaisesRegex(ValueError, "mismatched resumed data"):
            run.run_one(engine, "test_x", dict(sample(), summary="changed"), state, self.folder, 4)

    def test_export_contains_no_dialogue_and_fallback_keeps_failure(self):
        data, expected, labels = self.bundle()
        self.assertNotIn("second question", json.dumps(data))
        self.assertNotIn("p0_", json.dumps(data))
        self.assertEqual(data["summary"]["fallback"]["n"], 2)
        self.assertEqual(data["summary"]["complete"]["n"], 1)
        failed = data["predictions"][-1]
        self.assertEqual(failed["status"]["adapter"], "invalid_json")
        self.assertEqual(run.select(failed, "adapter", "fallback"), failed["rank"]["H"]["idx"])
        with self.assertRaises(ValueError):
            run.select(failed, "adapter", "complete")
        with patch.object(returned, "rows", return_value=expected):
            self.assertEqual(returned.validate(data, True), labels)
            with self.assertRaisesRegex(ValueError, "Incomplete or smoke"):
                returned.validate(data)
        with patch("study.analyze.REPS", 80):
            scores, diffs = returned.paired_output(data, labels, self.folder / "results")
        self.assertTrue(any(r["condition"] == "adapter" and r["fallback"] == 1 for r in scores))
        self.assertEqual(len(diffs), 2 * len(run.PAIRS))

    def test_corruption_is_rejected(self):
        orig, expected, _ = self.bundle()
        for path, value in [
            (["summary", "complete", "n"], 99),
            (["run", "source"], "other"),
            (["run", "rotations"], 1),
            (["predictions", 1, "sample_id"], "z1"),
            (["predictions", 1, "status", "adapter"], "ok"),
            (["predictions", 0, "rank", "H", "idx"], 3),
            (["predictions", 0, "rank", "H", "idx"], True),
            (["predictions", 0, "rank", "base", "probs"], [1, 0, 1, 0]),
            (["predictions", 0, "rank", "base", "words"], 5),
            (["predictions", 0, "rank", "summary", "rotation_votes"], [0, 1, 8, 1]),
        ]:
            with self.subTest(path=path):
                data = copy.deepcopy(orig)
                branch = data
                for k in path[:-1]:
                    branch = branch[k]
                branch[path[-1]] = value
                with (
                    patch.object(returned, "rows", return_value=expected),
                    self.assertRaises(ValueError),
                ):
                    returned.validate(data, True)

    def test_premature_export_is_diagnostic_only(self):
        data, expected, labels = self.bundle(100)
        self.assertFalse(data["finished"])
        with patch.object(returned, "rows", return_value=expected):
            self.assertEqual(returned.validate(data, True), labels)
            with self.assertRaisesRegex(ValueError, "Incomplete or smoke"):
                returned.validate(data)

    def test_unexpected_zip_member_rejected(self):
        path = self.folder / "bad.zip"
        with ZipFile(path, "w") as f:
            f.writestr("results.json", "{}")
            f.writestr("unwanted.txt", "no")
        with self.assertRaises(ValueError):
            returned.open_zip(path)
