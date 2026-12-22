"""Unit and integration tests for Milestone v0.4 (SFT data, ablation runner, plotting)."""

from __future__ import annotations

import json
from pathlib import Path

from src.eval.ablation_runner import run_ablation
from src.eval.plot_results import generate_all_figures
from src.finetune.prepare_sft_data import build_sft_dataset


def test_prepare_sft_dataset_and_formats(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "finetune"

    stats = build_sft_dataset(
        raw_dir=raw_dir,
        output_dir=out_dir,
        max_samples=120,
        noise_ratio=0.25,
        refusal_ratio=0.1,
    )
    assert stats["total_samples"] == 120
    assert stats["train_samples"] > stats["val_samples"]
    assert stats["noise_injected_samples"] > 0
    assert stats["refusal_samples"] > 0

    train_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(train_lines[0])
    assert len(first["messages"]) == 3
    assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]


def test_ablation_and_plotting(tmp_path: Path):
    res_dir = tmp_path / "results"
    summary = run_ablation(
        backend="mock",
        embedder_backend="tfidf",
        reranker_backend="embedding",
        limit=16,
        results_dir=res_dir,
    )
    assert len(summary["configs"]) == 5
    assert (res_dir / "ablation_summary.json").exists()
    assert (res_dir / "ablation_table.md").exists()
    assert (res_dir / "retrieval_recall_curve.json").exists()

    by_mode = {c["mode"]: c["metrics"] for c in summary["configs"]}
    assert by_mode["hybrid_guarded"]["accuracy"] >= by_mode["no_rag"]["accuracy"]

    train_log = {
        "model_name": "Qwen/Qwen3.5-2B",
        "steps": [{"step": 1, "train_loss": 2.4}, {"step": 2, "train_loss": 1.7}, {"step": 3, "train_loss": 1.1}],
        "epochs_summary": [{"epoch": 1, "train_loss": 1.9, "val_loss": 1.6}, {"epoch": 2, "train_loss": 1.1, "val_loss": 1.0}],
    }
    (res_dir / "train_log.json").write_text(json.dumps(train_log), encoding="utf-8")

    figs = generate_all_figures(res_dir)
    assert len(figs) == 4
    for fig_path in figs:
        assert fig_path.exists() and fig_path.stat().st_size > 1024
