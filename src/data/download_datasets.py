"""Download open-source Traditional Chinese Medicine datasets with mirror support.

Supports streaming download from HF-Mirror (default in mainland China),
official HuggingFace, optional `datasets` / `modelscope` packages, and an
offline seed-only mode for air-gapped environments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings
from src.data.tcm_seed_data import build_seed_documents

SHENNONG_MIRROR_URLS = [
    "https://hf-mirror.com/datasets/michaelwzhu/ShenNong_TCM_Dataset/resolve/main/ChatMed_TCM-v0.2.json",
    "https://huggingface.co/datasets/michaelwzhu/ShenNong_TCM_Dataset/resolve/main/ChatMed_TCM-v0.2.json",
]

CMB_EXAM_URLS = [
    "https://hf-mirror.com/datasets/FreedomIntelligence/CMB/resolve/main/CMB-Exam/CMB-val/val.json",
    "https://huggingface.co/datasets/FreedomIntelligence/CMB/resolve/main/CMB-Exam/CMB-val/val.json",
]

TCM_EXAM_KEYWORDS = (
    "中医",
    "中药",
    "方剂",
    "经络",
    "穴位",
    "针灸",
    "伤寒",
    "金匮",
    "温病",
    "证候",
    "辨证",
    "舌苔",
    "脉象",
    "汤",
    "散",
    "丸",
    "气虚",
    "阴虚",
    "阳虚",
    "血瘀",
    "痰湿",
    "十八反",
    "十九畏",
)


def _iter_json_records_from_stream(lines_iter: Any, max_samples: int):
    """Yield JSON dict records from either JSONL or a streamed JSON array."""
    count = 0
    buffer = ""
    in_array = False
    for raw_line in lines_iter:
        line = raw_line.strip()
        if not line:
            continue
        if not in_array and line.startswith("["):
            in_array = True
            line = line[1:].strip()
            if not line:
                continue
        if in_array:
            if line == "]":
                break
            if line.endswith(","):
                line = line[:-1].strip()
            buffer += line
            try:
                obj = json.loads(buffer)
                buffer = ""
                if isinstance(obj, dict):
                    yield obj
                    count += 1
                    if count >= max_samples:
                        return
            except json.JSONDecodeError:
                buffer += "\n"
        else:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
                    count += 1
                    if count >= max_samples:
                        return
            except json.JSONDecodeError:
                continue


def download_shennong_tcm(
    output_path: Path,
    max_samples: int = 10000,
    timeout: float = 60.0,
) -> int:
    """Stream-download up to `max_samples` records from ShenNong_TCM_Dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None

    for url in SHENNONG_MIRROR_URLS:
        try:
            records: list[dict[str, Any]] = []
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    for obj in _iter_json_records_from_stream(resp.iter_lines(), max_samples):
                        query = str(obj.get("query", "")).strip()
                        response = str(obj.get("response", "")).strip()
                        if query and response:
                            records.append({"query": query, "response": response})
            if records:
                with open(output_path, "w", encoding="utf-8") as f:
                    for rec in records:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return len(records)
        except Exception as exc:
            last_err = exc
            continue

    # Fallback: HuggingFace `datasets` library if installed
    try:
        from datasets import load_dataset  # type: ignore

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        ds = load_dataset("michaelwzhu/ShenNong_TCM_Dataset", split="train", streaming=True)
        written = 0
        with open(output_path, "w", encoding="utf-8") as f:
            for item in ds:
                q = str(item.get("query", "")).strip()
                r = str(item.get("response", "")).strip()
                if q and r:
                    f.write(json.dumps({"query": q, "response": r}, ensure_ascii=False) + "\n")
                    written += 1
                    if written >= max_samples:
                        break
        return written
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download ShenNong_TCM_Dataset from mirrors or `datasets`: {last_err or exc}"
        ) from exc


def download_cmb_tcm_subset(
    output_path: Path,
    max_samples: int = 500,
    timeout: float = 30.0,
) -> int:
    """Optionally download TCM exam subset from FreedomIntelligence/CMB."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for url in CMB_EXAM_URLS:
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
            if not isinstance(data, list):
                continue
            filtered: list[dict[str, Any]] = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                exam_type = str(item.get("exam_type", "")) + str(item.get("exam_class", ""))
                question = str(item.get("question", ""))
                is_tcm = ("中医" in exam_type) or any(kw in question for kw in TCM_EXAM_KEYWORDS[:12])
                if is_tcm:
                    filtered.append(item)
                    if len(filtered) >= max_samples:
                        break
            if filtered:
                with open(output_path, "w", encoding="utf-8") as f:
                    for rec in filtered:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return len(filtered)
        except Exception:
            continue
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TCM open-source datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--max-samples", type=int, default=None, help="Max ShenNong samples")
    parser.add_argument("--offline-seed-only", action="store_true", help="Skip network downloads")
    args = parser.parse_args()

    settings = load_settings(args.config)
    raw_dir = settings.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    seed_docs = build_seed_documents()
    seed_path = raw_dir / "tcm_seed_docs.jsonl"
    with open(seed_path, "w", encoding="utf-8") as f:
        for doc in seed_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"[Seed] Saved {len(seed_docs)} authoritative seed docs to {seed_path}")

    if args.offline_seed_only:
        print("[Offline] Skipped external network dataset downloads.")
        return

    max_samples = args.max_samples or settings.data.max_shennong_samples
    shennong_path = raw_dir / "shennong_tcm.jsonl"
    try:
        n_sn = download_shennong_tcm(shennong_path, max_samples=max_samples)
        print(f"[ShenNong] Downloaded {n_sn} QA records to {shennong_path}")
    except Exception as exc:
        print(f"[Warning] ShenNong download failed ({exc}). You can retry with network or use --offline-seed-only.")

    cmb_path = raw_dir / "cmb_tcm_exam.jsonl"
    n_cmb = download_cmb_tcm_subset(cmb_path, max_samples=300)
    if n_cmb > 0:
        print(f"[CMB] Saved {n_cmb} TCM exam records to {cmb_path}")
    else:
        print("[CMB] Skipped or unavailable; built-in benchmark will be used.")


if __name__ == "__main__":
    main()
