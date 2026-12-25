"""4-bit QLoRA fine-tuning module for RTX 4060 Laptop (8GB VRAM).

This study fits the profile extractor from teacher-provided chat transcripts.
The submitted adapter never received candidate choices or judge scores as training targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_sft_records(path: Path, max_samples: int | None = None) -> list[dict]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    if max_samples is not None:
        records = records[:max_samples]
    return records


def train_qlora_sft(
    train_file: Path,
    output_dir: Path,
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    max_seq_length: int = 2048,
    num_epochs: int = 2,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_samples: int | None = None,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected in current Python environment. Check the CUDA build of PyTorch."
        )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty directory. Training never overwrites prior runs.")
    records = load_sft_records(train_file, max_samples=max_samples)
    print(f"[QLoRA] Loaded {len(records)} training samples from {train_file}")

    tokenizer = AutoTokenizer.from_pretrained(
        base_model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted_texts = []
    skipped_long = 0
    for r in records:
        txt = tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=False
        )
        if len(tokenizer.encode(txt, add_special_tokens=False)) <= max_seq_length:
            formatted_texts.append(txt)
        else:
            skipped_long += 1
    print(
        f"[QLoRA] Kept {len(formatted_texts)}/{len(records)} complete non-truncated samples "
        f"(<= {max_seq_length} tokens; skipped {skipped_long} over-length samples)"
    )
    hf_dataset = Dataset.from_dict({"text": formatted_texts})

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=False,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # Tuned specifically for 8GB VRAM RTX 4060 WDDM (~5.7GB free VRAM: batch=1, grad_accum=8 stays in GDDR6)
    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_seq_length,
        dataset_text_field="text",
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=hf_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=sft_args,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(output_dir / "final_adapter"))
    print(f"[QLoRA] Saved adapter to {output_dir / 'final_adapter'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-bit QLoRA adapter on 8GB RTX 4060 GPU.")
    parser.add_argument(
        "--train-file", type=Path, required=True, help="SFT JSON/JSONL with 'messages' field."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to save LoRA checkpoints."
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    train_qlora_sft(
        train_file=args.train_file,
        output_dir=args.output_dir,
        base_model=args.base_model,
        max_seq_length=args.max_seq_length,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
