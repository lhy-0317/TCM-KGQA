"""Reproducible QLoRA / LoRA fine-tuning script for Qwen3.5 with 6GB local and 24GB cloud presets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings

PRESETS: dict[str, dict[str, Any]] = {
    "local_6gb": {
        "model_name": "Qwen/Qwen3.5-2B",
        "lora_r": 8,
        "lora_alpha": 16,
        "max_seq_len": 768,
        "max_train_samples": 240,
        "max_val_samples": 32,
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
        "max_train_samples": None,
        "max_val_samples": None,
        "batch_size": 2,
        "grad_accum": 8,
        "learning_rate": 1e-4,
        "num_epochs": 3,
    },
}


class SFTChatDataset(Dataset):
    """Dynamic-length ChatML dataset masking prompt tokens with -100 so loss only supervises answers."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: Any,
        max_seq_len: int = 768,
        max_samples: int | None = None,
    ) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if max_samples is not None and len(self.samples) >= max_samples:
                    break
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
                    return_tensors="pt",
                )
                input_ids = full_enc["input_ids"].squeeze(0)
                attention_mask = full_enc["attention_mask"].squeeze(0)
                labels = input_ids.clone()
                prompt_len = len(prompt_ids)
                if prompt_len >= input_ids.size(0):
                    prompt_len = max(0, input_ids.size(0) - 64)
                labels[:prompt_len] = -100
                labels[attention_mask == 0] = -100
                self.samples.append(
                    {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def collate_sft_batch(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Pad variable-length ChatML examples dynamically to the longest sequence in the batch."""
    if len(batch) == 1:
        item = batch[0]
        return {
            "input_ids": item["input_ids"].unsqueeze(0),
            "attention_mask": item["attention_mask"].unsqueeze(0),
            "labels": item["labels"].unsqueeze(0),
        }

    max_len = max(item["input_ids"].size(0) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=batch[0]["input_ids"].dtype)
    attention_mask = torch.zeros((bsz, max_len), dtype=batch[0]["attention_mask"].dtype)
    labels = torch.full((bsz, max_len), -100, dtype=batch[0]["labels"].dtype)

    for idx, item in enumerate(batch):
        seq_len = item["input_ids"].size(0)
        input_ids[idx, :seq_len] = item["input_ids"]
        attention_mask[idx, :seq_len] = item["attention_mask"]
        labels[idx, :seq_len] = item["labels"]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _compute_chunked_causal_lm_loss(
    model: Any,
    inputs: dict[str, torch.Tensor],
    chunk_size: int = 32,
) -> torch.Tensor:
    """Compute cross-entropy in 32-token slices to avoid full-vocab logit VRAM spikes."""
    causal = getattr(getattr(model, "base_model", None), "model", None)
    if causal is not None and hasattr(causal, "model") and hasattr(causal, "lm_head"):
        hidden = causal.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        ).last_hidden_state[:, :-1, :]
        shift_labels = inputs["labels"][:, 1:]
        mask = shift_labels != -100
        valid_hidden = hidden[mask]
        valid_labels = shift_labels[mask]
        if valid_hidden.numel() == 0:
            return model(**inputs, use_cache=False).loss
        losses = [
            F.cross_entropy(
                causal.lm_head(valid_hidden[i : i + chunk_size]).float(),
                valid_labels[i : i + chunk_size],
                reduction="sum",
            )
            for i in range(0, valid_hidden.size(0), chunk_size)
        ]
        return torch.stack(losses).sum() / valid_hidden.size(0)

    return model(**inputs, use_cache=False).loss


def run_training(
    preset_name: str = "local_6gb",
    model_name_override: str | None = None,
    output_dir_override: str | None = None,
    epochs_override: int | None = None,
    max_train_samples: int | None = None,
    config_path: str | None = None,
    dry_run: bool = False,
    data_dir_override: str | Path | None = None,
    log_path_override: str | Path | None = None,
) -> dict[str, Any]:
    """Run QLoRA training (or dry-run validation) and log compute/loss metrics."""
    settings = load_settings(config_path)
    preset = dict(PRESETS[preset_name])
    if model_name_override:
        model_name = model_name_override
    elif Path(settings.llm.model_name).exists():
        model_name = settings.llm.model_name
    else:
        model_name = preset["model_name"]

    out_dir = Path(output_dir_override or settings.finetune.output_dir)
    epochs = epochs_override or preset["num_epochs"]
    train_limit = max_train_samples if max_train_samples is not None else preset.get("max_train_samples")
    preset_val_limit = preset.get("max_val_samples")
    if max_train_samples is not None:
        val_limit = min(max_train_samples, preset_val_limit or max_train_samples)
    else:
        val_limit = preset_val_limit

    finetune_dir = Path(data_dir_override) if data_dir_override else settings.paths.finetune_dir
    train_file = finetune_dir / "train.jsonl"
    val_file = finetune_dir / "val.jsonl"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            f"SFT dataset not found in {finetune_dir}. Run `python -m src.finetune.prepare_sft_data` first."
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
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "`peft` is required for QLoRA training. Install with `pip install peft bitsandbytes accelerate`."
        ) from exc

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = int(tokenizer.pad_token_id)

    has_cuda = torch.cuda.is_available()
    compute_dtype = torch.bfloat16 if (has_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    quant_config = None
    if has_cuda:
        try:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        except Exception:
            quant_config = None

    if has_cuda:
        device_map: Any = {"": 0} if torch.cuda.device_count() == 1 else "auto"
    else:
        device_map = "cpu"

    load_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
    else:
        load_kwargs["torch_dtype"] = compute_dtype if has_cuda else torch.float32

    def _load_with_optional_sdpa(loader_cls: Any) -> Any:
        try:
            return loader_cls.from_pretrained(model_name, **load_kwargs, attn_implementation="sdpa")
        except TypeError:
            return loader_cls.from_pretrained(model_name, **load_kwargs)

    try:
        base_model = _load_with_optional_sdpa(AutoModelForCausalLM)
    except Exception:
        cls_name = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(
            transformers, "AutoModelForImageTextToText", None
        )
        if cls_name is None:
            raise
        base_model = _load_with_optional_sdpa(cls_name)

    base_model.config.use_cache = False
    try:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=preset["lora_r"],
        lora_alpha=preset["lora_alpha"],
        lora_dropout=settings.finetune.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)

    train_ds = SFTChatDataset(
        train_file, tokenizer, max_seq_len=preset["max_seq_len"], max_samples=train_limit
    )
    val_ds = SFTChatDataset(
        val_file, tokenizer, max_seq_len=preset["max_seq_len"], max_samples=val_limit
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=preset["batch_size"],
        shuffle=True,
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=preset["batch_size"],
        shuffle=False,
        collate_fn=lambda b: collate_sft_batch(b, pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=preset["learning_rate"])
    device = next(model.parameters()).device

    if has_cuda:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    step_history: list[dict[str, float]] = []
    epoch_history: list[dict[str, float]] = []
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        accum_loss = 0.0
        accum_count = 0
        optimizer.zero_grad()

        train_pbar = tqdm(train_loader, desc=f"[QLoRA Train Epoch {ep}/{epochs}]", unit="step")
        for step, batch in enumerate(train_pbar, start=1):
            step_t0 = time.perf_counter()
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = _compute_chunked_causal_lm_loss(model, inputs) / preset["grad_accum"]
            loss.backward()

            raw_loss = float(loss.item() * preset["grad_accum"])
            total_train_loss += raw_loss
            accum_loss += raw_loss
            accum_count += 1

            if step % preset["grad_accum"] == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                step_history.append(
                    {"step": float(global_step), "train_loss": round(accum_loss / accum_count, 4)}
                )
                accum_loss = 0.0
                accum_count = 0

            step_sec = time.perf_counter() - step_t0
            if has_cuda:
                vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
                train_pbar.set_postfix_str(
                    f"loss={raw_loss:.3f} | {step_sec:.2f}s/step | peak={vram_mb:.0f}MB"
                )
            else:
                train_pbar.set_postfix_str(f"loss={raw_loss:.3f} | {step_sec:.2f}s/step")

        avg_train_loss = total_train_loss / max(1, len(train_loader))

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"[QLoRA Val Epoch {ep}/{epochs}]", unit="step"):
                inputs = {k: v.to(device) for k, v in batch.items()}
                total_val_loss += float(_compute_chunked_causal_lm_loss(model, inputs).item())
        avg_val_loss = total_val_loss / max(1, len(val_loader))
        epoch_history.append({"epoch": float(ep), "train_loss": avg_train_loss, "val_loss": avg_val_loss})
        print(f"Epoch {ep}/{epochs} | train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f}")

    elapsed_sec = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if has_cuda else 0.0

    log_payload = {
        "preset": preset_name,
        "model_name": model_name,
        "lora_r": preset["lora_r"],
        "lora_alpha": preset["lora_alpha"],
        "max_seq_len": preset["max_seq_len"],
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": epochs,
        "gpu_name": gpu_name,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_seconds": round(elapsed_sec, 2),
        "steps": step_history,
        "epochs_summary": epoch_history,
        "adapter_dir": str(out_dir),
    }
    log_path = Path(log_path_override) if log_path_override else (settings.paths.results_dir / "train_log.json")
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
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = run_training(
        preset_name=args.preset,
        model_name_override=args.model,
        output_dir_override=args.output_dir,
        epochs_override=args.epochs,
        max_train_samples=args.max_train_samples,
        config_path=args.config,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
