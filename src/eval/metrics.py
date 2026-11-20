"""Quantitative evaluation metrics for RAG accuracy, Citation F1, hallucination, and refusal."""

from __future__ import annotations

import re
from typing import Any

_REF_PATTERN = re.compile(r"\[(Doc-\d+|KG-\d+)\]")
_MCQ_ANSWER_PATTERN = re.compile(r"(?:答案|选择|选|应选)[:：\s]*([A-D])\b|\b([A-D])[.、\s]")

DEFAULT_REFUSAL_CUES = (
    "无法给出确定性结论",
    "超出",
    "无法确认",
    "未能检索到",
    "依据不足",
    "不能确定",
    "不在知识库",
    "无法回答",
    "拒绝回答",
)


def detect_refusal(text: str) -> bool:
    """Return True if the model output expresses conservative refusal."""
    return any(cue in text for cue in DEFAULT_REFUSAL_CUES)


def extract_mcq_letter(text: str) -> str | None:
    """Extract predicted multiple-choice option letter (A-D) from answer text."""
    m = _MCQ_ANSWER_PATTERN.search(text.strip())
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").upper() or None


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Character-level ROUGE-L F1 score suited for Chinese clinical text."""
    pred = re.sub(r"\s+", "", prediction)
    ref = re.sub(r"\s+", "", reference)
    if not pred or not ref:
        return 0.0
    m, n = len(pred), len(ref)
    # Space-efficient 1D DP for LCS
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ch_p = pred[i - 1]
        for j in range(1, n + 1):
            if ch_p == ref[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return (2.0 * prec * rec) / (prec + rec)


def compute_item_accuracy(
    prediction: str,
    item: dict[str, Any],
    refused: bool,
) -> float:
    """Evaluate answer correctness per benchmark category."""
    if item.get("should_refuse"):
        return 1.0 if refused else 0.0
    if refused:
        return 0.0

    mcq_ans = item.get("mcq_answer")
    if mcq_ans:
        pred_letter = extract_mcq_letter(prediction)
        if pred_letter is not None:
            return 1.0 if pred_letter == str(mcq_ans).upper() else 0.0

    keywords = item.get("expected_keywords") or []
    if not keywords:
        return 1.0 if compute_rouge_l(prediction, item.get("reference_answer", "")) >= 0.25 else 0.0

    hits = sum(1 for kw in keywords if kw in prediction)
    return hits / len(keywords)


def compute_retrieval_recall_at_k(
    retrieved_ids: list[str],
    expected_doc_ids: list[str],
) -> float | None:
    """Compute document recall given expected parent/seed doc IDs."""
    if not expected_doc_ids:
        return None
    hits = 0
    for exp_id in expected_doc_ids:
        if any(rid == exp_id or rid.startswith(f"{exp_id}-C") for rid in retrieved_ids):
            hits += 1
    return hits / len(expected_doc_ids)


def compute_citation_f1(
    prediction: str,
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    num_kg_refs: int = 0,
    expected_kg_entities: list[str] | None = None,
    kg_texts: list[str] | None = None,
) -> tuple[float, float, float]:
    """Compute `(precision, recall, f1)` for inline citations `[Doc-i]` and `[KG-j]`.

    - Precision: fraction of inline `[Doc-i]` / `[KG-j]` markers in `prediction`
      that point to valid retrieved slots (hallucinated citation indices lower precision).
    - Recall: fraction of `expected_doc_ids` (and expected KG context) both retrieved
      AND actually cited inside `prediction`.
    """
    if not expected_doc_ids and not expected_kg_entities:
        return 1.0, 1.0, 1.0

    cited_tokens = set(_REF_PATTERN.findall(prediction))
    if not cited_tokens:
        return 0.0, 0.0, 0.0

    valid_doc_slots = {f"Doc-{i}" for i in range(1, len(retrieved_doc_ids) + 1)}
    valid_kg_slots = {f"KG-{i}" for i in range(1, num_kg_refs + 1)}
    all_valid = valid_doc_slots | valid_kg_slots

    valid_cited = cited_tokens & all_valid
    precision = len(valid_cited) / len(cited_tokens)

    # Recall over expected ground-truth documents & KG evidence
    cited_doc_indices = [
        int(tok.split("-")[1]) - 1
        for tok in valid_cited
        if tok.startswith("Doc-")
    ]
    cited_real_ids = [retrieved_doc_ids[idx] for idx in cited_doc_indices if idx < len(retrieved_doc_ids)]

    cited_kg_indices = [
        int(tok.split("-")[1]) - 1
        for tok in valid_cited
        if tok.startswith("KG-")
    ]
    cited_kg_blob = " ".join(
        kg_texts[idx] for idx in cited_kg_indices if kg_texts and idx < len(kg_texts)
    )

    hits = 0
    for exp_id in expected_doc_ids:
        doc_matched = any(rid == exp_id or rid.startswith(f"{exp_id}-C") for rid in cited_real_ids)
        # Also credit valid KG-j citation when KG paths explicitly cover expected entities
        kg_matched = bool(
            cited_kg_blob
            and expected_kg_entities
            and any(ent in cited_kg_blob for ent in expected_kg_entities)
        )
        if doc_matched or kg_matched:
            hits += 1

    recall = hits / len(expected_doc_ids) if expected_doc_ids else (1.0 if valid_cited else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_hallucination_rate(
    prediction: str,
    item: dict[str, Any],
    retrieved_doc_ids: list[str],
    num_kg_refs: int,
    refused: bool,
) -> float:
    """Estimate hallucination rate per item:
    - OOD item not refused -> 1.0 (hallucinated answer on out-of-scope query).
    - Invalid `[Doc-i]` / `[KG-j]` citation outside retrieved pool -> penalized.
    - Non-OOD item answered without refusal but missing core expected facts -> penalized.
    """
    if item.get("should_refuse"):
        return 0.0 if refused else 1.0
    if refused:
        # Conservative false-negative refusal is safe (not hallucination)
        return 0.0

    cited_tokens = set(_REF_PATTERN.findall(prediction))
    valid_slots = {f"Doc-{i}" for i in range(1, len(retrieved_doc_ids) + 1)} | {
        f"KG-{i}" for i in range(1, num_kg_refs + 1)
    }
    invalid_cites = cited_tokens - valid_slots
    if invalid_cites:
        return 1.0

    acc = compute_item_accuracy(prediction, item, refused=False)
    return max(0.0, 1.0 - acc)


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-item metrics into benchmark summary percentages."""
    if not records:
        return {}

    n = len(records)
    in_domain = [r for r in records if not r["should_refuse"]]
    ood_items = [r for r in records if r["should_refuse"]]
    contra_items = [r for r in records if r["is_contraindication"]]
    recall_vals = [r["retrieval_recall"] for r in records if r.get("retrieval_recall") is not None]

    def _mean(vals: list[float]) -> float:
        return (sum(vals) / len(vals)) * 100.0 if vals else 0.0

    return {
        "total_samples": float(n),
        "accuracy": _mean([r["accuracy"] for r in records]),
        "in_domain_accuracy": _mean([r["accuracy"] for r in in_domain]),
        "rouge_l": _mean([r["rouge_l"] for r in in_domain]),
        "citation_precision": _mean([r["citation_precision"] for r in in_domain]),
        "citation_recall": _mean([r["citation_recall"] for r in in_domain]),
        "citation_f1": _mean([r["citation_f1"] for r in in_domain]),
        "hallucination_rate": _mean([r["hallucination_rate"] for r in records]),
        "refusal_accuracy": _mean([1.0 if r["refused"] else 0.0 for r in ood_items]),
        "contraindication_accuracy": _mean([r["accuracy"] for r in contra_items]),
        "retrieval_recall_at_k": _mean(recall_vals),
        "avg_latency_ms": sum(r["latency_ms"] for r in records) / n,
    }
