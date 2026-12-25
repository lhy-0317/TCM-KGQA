"""Zero-extra-dependency Streamlit Web Demo for TCM-GraphRAG (with native Plotly subgraph)."""

from __future__ import annotations

import os

import streamlit as st

from src.ui.service import EXAMPLE_QUESTIONS, TCMAppController

st.set_page_config(
    page_title="TCM-GraphRAG 中医中药智能问答系统",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def get_controller(backend: str, embedder: str, reranker: str) -> TCMAppController:
    return TCMAppController(
        backend_override=backend,
        embedder_override=embedder,
        reranker_override=reranker,
    )


def main() -> None:
    st.title("🌿 TCM-GraphRAG：基于 Qwen3.5 与多跳知识图谱的中医中药问答系统")
    st.caption("支持多轮指代改写 · >32K 长上下文 · 十八反/十九畏跨方剂多跳检测 · [Doc]/[KG] 双源引用 · 自动抽图入库")

    with st.sidebar:
        st.header("⚙️ 运行配置")
        default_backend = os.getenv("TCM_UI_BACKEND", "mock")
        default_emb = os.getenv("TCM_UI_EMBEDDER", "tfidf")
        default_rerank = os.getenv("TCM_UI_RERANKER", "embedding")

        backend = st.selectbox("LLM 后端", ["mock", "local", "openai"], index=["mock", "local", "openai"].index(default_backend))
        embedder = st.selectbox("Embedding 后端", ["tfidf", "qwen", "openai"], index=["tfidf", "qwen", "openai"].index(default_emb))
        reranker = st.selectbox("Reranker 后端", ["embedding", "qwen", "none"], index=["embedding", "qwen", "none"].index(default_rerank))
        mode = st.radio("检索推理模式", ["hybrid_guarded", "hybrid_rerank", "hybrid", "kg_only", "baseline"])
        enable_thinking = st.checkbox("开启 Qwen3.5 Thinking 思维链", value=False)
        extra_ctx = st.text_area("附加长上下文文献（支持 >32K tokens）", height=120)

        controller = get_controller(backend, embedder, reranker)
        st.info(f"图谱规模：{controller.kg_store.stats().get('num_nodes', 0)} 节点 / {controller.kg_store.stats().get('num_edges', 0)} 边\n\n向量库文档数：{len(controller.vector_store)}")

        if st.button("清空当前多轮记忆"):
            controller.pipeline.clear_session("st-session")
            st.session_state["messages"] = []
            st.session_state["last_bundle"] = None

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "last_bundle" not in st.session_state:
        st.session_state["last_bundle"] = None

    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        st.subheader("💬 多轮中医辨证对话")
        ex_cols = st.columns(2)
        for i, q_ex in enumerate(EXAMPLE_QUESTIONS[:4]):
            if ex_cols[i % 2].button(q_ex[:24] + "...", key=f"ex_{i}"):
                st.session_state["pending_q"] = q_ex

        for m in st.session_state["messages"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        user_input = st.chat_input("输入中医问题（如：半夏泻心汤和四逆汤同服有禁忌吗？）")
        active_q = st.session_state.pop("pending_q", None) or user_input

        if active_q:
            st.session_state["messages"].append({"role": "user", "content": active_q})
            with st.chat_message("user"):
                st.markdown(active_q)

            bundle = controller.handle_chat(
                question=active_q,
                session_id="st-session",
                mode=mode,
                enable_thinking=enable_thinking,
                extra_long_context=extra_ctx,
                include_plotly_fig=True,
            )
            ans = bundle["result"]["answer"]
            st.session_state["messages"].append({"role": "assistant", "content": ans})
            st.session_state["last_bundle"] = bundle
            with st.chat_message("assistant"):
                st.markdown(ans)

    with col_right:
        st.subheader("🔍 多跳推理、溯源与在线抽图面板")
        bundle = st.session_state.get("last_bundle")
        if bundle:
            st.markdown(bundle["alerts_html"], unsafe_allow_html=True)

        tab_graph, tab_cite, tab_diag, tab_extract = st.tabs(
            ["🕸️ 交互式知识子图", "📚 双源引用溯源", "🧠 思维链与诊断", "➕ 在线古籍抽图"]
        )
        with tab_graph:
            if bundle and bundle.get("plotly_fig") is not None:
                st.plotly_chart(bundle["plotly_fig"], use_container_width=True)
            else:
                st.info("提问中医方剂、中药或症状后将在此展示动态多跳知识子图。")

        with tab_cite:
            st.markdown(bundle["citations_md"] if bundle else "暂无检索引用。")

        with tab_diag:
            st.markdown(bundle["diagnostics_md"] if bundle else "暂无诊断信息。")

        with tab_extract:
            raw_doc = st.text_area(
                "粘贴中医古籍/医案文本",
                value="温胆汤出自《三因极一病证方论》，由半夏、竹茹、枳实、陈皮、甘草、茯苓组成。温胆汤功用为理气化痰，主治胆郁痰扰证。",
                height=120,
            )
            if st.button("自动抽取三元组并增量入图"):
                rep = controller.handle_auto_extract(raw_doc, source_name="Streamlit在线上传", save_to_disk=False)
                st.json(rep)


if __name__ == "__main__":
    main()
