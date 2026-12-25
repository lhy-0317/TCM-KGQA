"""Unit and end-to-end integration tests for Milestone v1.0 (UI, Viz, AutoKG live refresh)."""

from __future__ import annotations

from pathlib import Path

import app as gradio_app
from src.eval.ablation_runner import run_ablation
from src.kg.schema import LinkedEntity
from src.pipeline.citation_guard import RefusalGuard
from src.ui.graph_viz import build_subgraph_figure, render_subgraph_html
from src.ui.service import EXAMPLE_QUESTIONS, TCMAppController


def test_ui_controller_and_plotly_subgraph():
    ctrl = TCMAppController(
        backend_override="mock",
        embedder_override="tfidf",
        reranker_override="embedding",
    )
    assert len(EXAMPLE_QUESTIONS) >= 5

    # Multi-hop contraindication chat + Plotly visualization
    bundle = ctrl.handle_chat(
        "半夏泻心汤和四逆汤同时服用是否存在配伍禁忌？",
        session_id="ui-test",
        include_plotly_fig=True,
    )
    assert "十八反" in bundle["alerts_html"]
    assert bundle["plotly_fig"] is not None
    assert "plotly" in bundle["subgraph_html"].lower()
    assert "[KG-" in bundle["citations_md"] or "[Doc-" in bundle["citations_md"]

    # Empty graph fallback HTML check
    empty_html = render_subgraph_html(ctrl.kg_store, [], [], [])
    assert "未激活知识图谱节点" in empty_html
    assert build_subgraph_figure(ctrl.kg_store, [], [], []) is None

    # Live AutoKG ingestion followed immediately by a query on the newly added formula
    ext_res = ctrl.handle_auto_extract(
        "温胆汤出自《三因极一病证方论》，由半夏、竹茹、枳实、陈皮、甘草、茯苓组成。温胆汤主治胆郁痰扰证。",
        source_name="ui_test_doc",
        save_to_disk=False,
    )
    assert ext_res["report"]["extracted_count"] >= 6

    follow_up = ctrl.handle_chat("温胆汤和四逆汤能同时服用吗？", session_id="ui-test-2")
    assert len(follow_up["result"]["alerts"]) >= 1
    assert "半夏" in follow_up["result"]["answer"]

    # Stream handler check
    stream_events = list(ctrl.handle_stream_chat("生脉散的组成是什么？", session_id="ui-stream"))
    assert any(ev["type"] == "token" for ev in stream_events)
    assert stream_events[-1]["type"] == "final"

    # Verify app.py exposes build_gradio_demo cleanly
    assert callable(gradio_app.build_gradio_demo)


def test_ablation_checkpoint_and_resume(tmp_path: Path):
    res_dir = tmp_path / "ablation_ckpt_test"
    first = run_ablation(
        backend="mock",
        embedder_backend="tfidf",
        reranker_backend="embedding",
        limit=4,
        results_dir=res_dir,
        max_new_tokens=256,
        resume=False,
    )
    assert first["max_new_tokens"] == 256
    assert (res_dir / "ablation_ckpt_no_rag.json").exists()
    assert (res_dir / "ablation_ckpt_hybrid_guarded.json").exists()

    # Delete one checkpoint and verify resume recomputes only the missing mode
    (res_dir / "ablation_ckpt_hybrid.json").unlink()
    second = run_ablation(
        backend="mock",
        embedder_backend="tfidf",
        reranker_backend="embedding",
        limit=4,
        results_dir=res_dir,
        max_new_tokens=256,
        resume=True,
    )
    assert (res_dir / "ablation_ckpt_hybrid.json").exists()
    assert len(second["configs"]) == 5


def test_refusal_guard_ignores_semantic_false_positives():
    guard = RefusalGuard()
    semantic_noise = [
        LinkedEntity(
            surface="语义匹配",
            canonical="密陀僧",
            entity_type="Herb",
            confidence=0.48,
            method="semantic",
        )
    ]

    refuse_ood, reason_ood = guard.evaluate(
        query="火影忍者里旋涡鸣人的师父和最终对手是谁？",
        linked_entities=semantic_noise,
        kg_triplets_count=2,
        docs=[{"title": "密陀僧", "text": "密陀僧性味辛咸，平"}],
        max_relevance_score=0.52,
    )
    assert refuse_ood is True
    assert "域外" in reason_ood

    refuse_fake, reason_fake = guard.evaluate(
        query="小说中传说的“九转还魂草”产自哪座山脉，如何炼丹？",
        linked_entities=semantic_noise,
        kg_triplets_count=2,
        docs=[{"title": "草乌", "text": "草乌辛热，有大毒"}],
        max_relevance_score=0.49,
    )
    assert refuse_fake is True
    assert "九转还魂草" in reason_fake

    syndrome_link = [
        LinkedEntity(
            surface="症状语义",
            canonical="外感风寒表实证",
            entity_type="Syndrome",
            confidence=0.61,
            method="semantic",
        )
    ]
    refuse_sd, _ = guard.evaluate(
        query="患者恶寒发热、无汗而喘，应辨证为何证？",
        linked_entities=syndrome_link,
        kg_triplets_count=3,
        docs=[{"title": "麻黄汤", "text": "麻黄汤主治外感风寒表实证，恶寒发热、无汗而喘。"}],
        max_relevance_score=0.65,
    )
    assert refuse_sd is False
