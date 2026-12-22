"""Merge QLoRA adapter weights into base Qwen3.5 model for faster deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora_weights(base_model: str, lora_dir: str | Path, output_dir: str | Path) -> Path:
    from peft import PeftModel  # type: ignore

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, device_map="cpu", trust_remote_code=True
        )
    except Exception:
        cls_name = getattr(transformers, "AutoModelForMultimodalLM", None)
        if cls_name is None:
            raise
        model = cls_name.from_pretrained(
            base_model, torch_dtype=dtype, device_map="cpu", trust_remote_code=True
        )

    peft_model = PeftModel.from_pretrained(model, str(lora_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model.")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--lora-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    out = merge_lora_weights(args.base_model, args.lora_dir, args.output_dir)
    print(f"[Merge] Merged model saved to {out}")


if __name__ == "__main__":
    main()
