"""LoRA SFT with TRL on data exported by murmind.dataset (--format trl). An example; any trainer works.

    pip install trl peft datasets
    python examples/finetune/train_sft.py --data ft/sft_trl.jsonl --model Qwen/Qwen3-8B --out ft/adapter

The settings below are a short run's defaults, not a recommendation. The adapter directory can be
served at once: python -m murmind.serve --model Qwen/Qwen3-8B --lora flock-lora-v1=ft/adapter.
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="adapter")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=3072)
    a = ap.parse_args()

    ds = load_dataset("json", data_files=a.data, split="train").remove_columns(["meta"])
    if a.max_examples:
        ds = ds.shuffle(seed=0).select(range(min(a.max_examples, len(ds))))
    # Qwen3 answered without thinking in the simulation; train on the same template
    ds = ds.map(lambda x: {"chat_template_kwargs": {"enable_thinking": False}})
    cfg = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.batch,
                    gradient_accumulation_steps=a.grad_accum, max_length=a.max_length, bf16=True,
                    gradient_checkpointing=True, logging_steps=5, save_strategy="no", report_to="none",
                    lr_scheduler_type="cosine", warmup_steps=5, model_init_kwargs={"dtype": "bfloat16"})
    peft = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, peft_config=peft)
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
