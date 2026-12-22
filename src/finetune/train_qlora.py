"""Reproducible QLoRA / LoRA fine-tuning script for Qwen3.5 with 6GB local and 24GB cloud presets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings

PRESETS: dict[str, dict[str, Any]] = {
    "local_6gb": {
        "model_name": "Qwen/Qwen3.5-2B",
        "lora_r": 8,
        "lora_alpha": 16,
        "max_seq_len": 1024,
        "batch_size": 1,
        "grad_accum": 8,
        "learning_rate": 2e-4,
        "num_epochs": 2,
    },
    "cloud_24gb": {
        "model_name": "Qwen/Qwen3.5-4B",
        "lora_r": 16,
        "lora_alpha": 32,
        "max_seq_len": 4096,
        "batch_size": 2,
        "grad_accum": 8,
        "learning_rate": 1e-4,
        "num_epochs": 3,
    },
}


class SFTChatDataset(Dataset):
    """Tokenized ChatML dataset masking prompt tokens with -100 so loss only supervises answers."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_seq_len: int = 1024) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                msgs = rec["messages"]
                prompt_msgs = msgs[:-1]

                try:
                    prompt_text = tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    full_text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                    )
                except TypeError:
                    prompt_text = tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )
                    full_text = tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    )

                prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_seq_len)["input_ids"]
                full_enc = tokenizer(
                    full_text,
                    truncation=True,
                    max_length=max_seq_len,
                    padding="max_length",
                    return_tensors="pt",
                )
                input_ids = full_enc["input_ids"].squeeze(0)
                attention_mask = full_enc["attention_mask"].squeeze(0)
                labels = input_ids.clone()
                prompt_len = min(len(prompt_ids), max_seq_len)
                labels[:prompt_len] = -100
                labels[attention_mask == 0] = -100
                self.samples.append(
                    {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def run_training(
    preset_name: str = "local_6gb",
    model_name_override: str | None = None,
    output_dir_override: str | None = None,
    epochs_override: int | None = None,
    config_path: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run QLoRA training (or dry-run validation) and log compute/loss metrics."""
    settings = load_settings(config_path)
    preset = dict(PRESETS[preset_name])
    model_name = model_name_override or preset["model_name"]
    out_dir = Path(output_dir_override or settings.finetune.output_dir)
    epochs = epochs_override or preset["num_epochs"]

    train_file = settings.paths.finetune_dir / "train.jsonl"
    val_file = settings.paths.finetune_dir / "val.jsonl"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            f"SFT dataset not found in {settings.paths.finetune_dir}. Run `python -m src.finetune.prepare_sft_data` first."
        )

    if dry_run:
        with open(train_file, "r", encoding="utf-8") as f:
            n_train = sum(1 for _ in f)
        with open(val_file, "r", encoding="utf-8") as f:
            n_val = sum(1 for _ in f)
        return {
            "status": "dry_run_ok",
            "preset": preset_name,
            "model_name": model_name,
            "train_samples": n_train,
            "val_samples": n_val,
            "config": preset,
        }

    try:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    except ImportError as exc:
        raise ImportError("`peft` is required for QLoRA training. Install with `pip install peft bitsandbytes accelerate`.") from exc

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if torch.cuda.is_available():
        try:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        except Exception:
            quant_config = None

    load_kwargs: dict[str, Any] = {
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "trust_remote_code": True,
    }
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
    else:
        load_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except Exception:
        cls_name = getattr(transformers, "AutoModelForMultimodalLM", None)
        if cls_name is None:
            raise
        base_model = cls_name.from_pretrained(model_name, **load_kwargs)

    if quant_config is not None:
        base_model = prepare_model_for_kbit_training(base_model)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=preset["lora_r"],
        lora_alpha=preset["lora_alpha"],
        lora_dropout=settings.finetune.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable()

    train_ds = SFTChatDataset(train_file, tokenizer, max_seq_len=preset["max_seq_len"])
    val_ds = SFTChatDataset(val_file, tokenizer, max_seq_len=preset["max_seq_len"])
    train_loader = DataLoader(train_ds, batch_size=preset["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=preset["batch_size"], shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=preset["learning_rate"])
    device = next(model.parameters()).device

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    step_history: list[dict[str, float]] = []
    epoch_history: list[dict[str, float]] = []
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model(**inputs).loss / preset["grad_accum"]
            loss.backward()
            total_train_loss += float(loss.item() * preset["grad_accum"])

            if step % preset["grad_accum"] == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                step_history.append({"step": float(global_step), "train_loss": float(loss.item() * preset["grad_accum"])})

        avg_train_loss = total_train_loss / max(1, len(train_loader))

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs = {k: v.to(device) for k, v in batch.items()}
                total_val_loss += float(model(**inputs).loss.item())
        avg_val_loss = total_val_loss / max(1, len(val_loader))
        epoch_history.append({"epoch": float(ep), "train_loss": avg_train_loss, "val_loss": avg_val_loss})
        print(f"Epoch {ep}/{epochs} | train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f}")

    elapsed_sec = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    )

    log_payload = {
        "preset": preset_name,
        "model_name": model_name,
        "lora_r": preset["lora_r"],
        "lora_alpha": preset["lora_alpha"],
        "epochs": epochs,
        "gpu_name": gpu_name,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_seconds": round(elapsed_sec, 2),
        "steps": step_history,
        "epochs_summary": epoch_history,
        "adapter_dir": str(out_dir),
    }
    log_path = settings.paths.results_dir / "train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, ensure_ascii=False, indent=2)

    return log_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TCM Qwen3.5 QLoRA adapter.")
    parser.add_argument("--preset", choices=["local_6gb", "cloud_24gb"], default="local_6gb")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_training(
        preset_name=args.preset,
        model_name_override=args.model,
        output_dir_override=args.output_dir,
        epochs_override=args.epochs,
        config_path=args.config,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
