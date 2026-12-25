"""Primary Gradio Web Demo for TCM-GraphRAG (supports streaming chat, subgraph viz, and live AutoKG)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.ui.service import EXAMPLE_QUESTIONS, TCMAppController


def build_gradio_demo(controller: TCMAppController):
    """Build the Gradio Blocks application backed by `TCMAppController`."""
    try:
        import gradio as gr  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Gradio is not installed in the current environment. "
            "Either run `pip install gradio>=5.0.0` or launch the built-in Streamlit UI: `streamlit run app_streamlit.py`."
        ) from exc

    with gr.Blocks(title="TCM-GraphRAG：中医中药智能问答系统") as demo:
        gr.Markdown(
            "# 🌿 TCM-GraphRAG：基于 Qwen3.5 与多跳知识图谱的中医中药智能问答系统\n"
            "支持 **多轮指代改写 · >32K 长上下文 · 十八反/十九畏跨方剂多跳检测 · `[Doc]`/`[KG]` 双源引用 · 在线自动抽图入库**"
        )

        session_state = gr.State("gradio-session-1")

        with gr.Row():
            with gr.Column(scale=5):
                try:
                    chatbot = gr.Chatbot(label="中医智能辨证与配伍问答", height=430, type="messages")
                    use_messages_fmt = True
                except TypeError:
                    chatbot = gr.Chatbot(label="中医智能辨证与配伍问答", height=430)
                    use_messages_fmt = False

                question_box = gr.Textbox(
                    label="输入中医问题（支持多轮追问）",
                    placeholder="例如：半夏泻心汤和四逆汤同时服用是否存在配伍禁忌？",
                    lines=2,
                )

                with gr.Row():
                    submit_btn = gr.Button("发送提问", variant="primary")
                    clear_btn = gr.Button("清空多轮记忆")

                with gr.Accordion("⚙️ 检索与长上下文配置", open=False):
                    mode_radio = gr.Radio(
                        choices=["hybrid_guarded", "hybrid_rerank", "hybrid", "kg_only", "baseline"],
                        value="hybrid_guarded",
                        label="检索推理模式",
                    )
                    thinking_chk = gr.Checkbox(value=False, label="开启 Qwen3.5 Thinking 思维链")
                    long_ctx_box = gr.Textbox(
                        label="附加长上下文文献（支持 >32K tokens 古籍/医案粘贴）",
                        placeholder="可粘贴长篇古籍或病历记录，系统将自动按预算分段检索融合...",
                        lines=4,
                    )

                gr.Examples(examples=[[q] for q in EXAMPLE_QUESTIONS], inputs=[question_box], label="快速示例")

            with gr.Column(scale=6):
                alerts_banner = gr.HTML(
                    value=controller.format_alerts_html([], False, ""),
                    label="用药安全性校验",
                )
                with gr.Tabs():
                    with gr.Tab("🕸️ 交互式知识子图"):
                        subgraph_panel = gr.HTML(
                            value="<div style='padding:24px;color:#718096;'>提问后将在此动态绘制多跳推理子图（红色虚线表示十八反/十九畏禁忌）。</div>"
                        )
                    with gr.Tab("📚 双源引用溯源 ([Doc] & [KG])"):
                        citations_panel = gr.Markdown("暂无检索引用。")
                    with gr.Tab("🧠 思维链与查询改写诊断"):
                        diag_panel = gr.Markdown("暂无诊断信息。")
                    with gr.Tab("➕ 在线古籍/医案自动抽图"):
                        extract_input = gr.Textbox(
                            label="输入中医古籍/方药文本",
                            value="温胆汤出自《三因极一病证方论》，由半夏、竹茹、枳实、陈皮、甘草、茯苓组成。温胆汤功用为理气化痰，主治胆郁痰扰证。",
                            lines=4,
                        )
                        extract_btn = gr.Button("自动抽取三元组并合入知识图谱", variant="secondary")
                        extract_output = gr.Code(label="抽图与入库变更报告", language="json")

        def _on_submit(history: list[Any], question: str, sess_id: str, mode: str, think: bool, extra_ctx: str):
            history = list(history or [])
            if not question.strip():
                yield history, "", "", "", "", ""
                return

            if use_messages_fmt:
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": ""})
            else:
                history.append([question, ""])

            acc = ""
            final_bundle: dict[str, Any] = {}
            for ev in controller.handle_stream_chat(
                question=question,
                session_id=sess_id,
                mode=mode,
                enable_thinking=think,
                extra_long_context=extra_ctx,
            ):
                if ev["type"] == "token":
                    acc += ev["delta"]
                    if use_messages_fmt:
                        history[-1]["content"] = acc
                    else:
                        history[-1][1] = acc
                    yield history, "", gr.update(), gr.update(), gr.update(), gr.update()
                elif ev["type"] == "final":
                    final_bundle = ev

            if final_bundle:
                final_ans = final_bundle["result"]["answer"]
                if use_messages_fmt:
                    history[-1]["content"] = final_ans
                else:
                    history[-1][1] = final_ans
                yield (
                    history,
                    "",
                    final_bundle["alerts_html"],
                    final_bundle["subgraph_html"],
                    final_bundle["citations_md"],
                    final_bundle["diagnostics_md"],
                )

        def _on_clear(sess_id: str):
            controller.pipeline.clear_session(sess_id)
            return [], controller.format_alerts_html([], False, ""), "", "已清空对话记忆。", "暂无诊断信息。"

        def _on_extract(text: str):
            res = controller.handle_auto_extract(text, source_name="Gradio在线上传", save_to_disk=False)
            return json.dumps(res, ensure_ascii=False, indent=2)

        submit_btn.click(
            fn=_on_submit,
            inputs=[chatbot, question_box, session_state, mode_radio, thinking_chk, long_ctx_box],
            outputs=[chatbot, question_box, alerts_banner, subgraph_panel, citations_panel, diag_panel],
        )
        question_box.submit(
            fn=_on_submit,
            inputs=[chatbot, question_box, session_state, mode_radio, thinking_chk, long_ctx_box],
            outputs=[chatbot, question_box, alerts_banner, subgraph_panel, citations_panel, diag_panel],
        )
        clear_btn.click(
            fn=_on_clear,
            inputs=[session_state],
            outputs=[chatbot, alerts_banner, subgraph_panel, citations_panel, diag_panel],
        )
        extract_btn.click(fn=_on_extract, inputs=[extract_input], outputs=[extract_output])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio Web Demo for TCM-GraphRAG.")
    parser.add_argument("--backend", choices=["local", "openai", "mock"], default=None)
    parser.add_argument("--embedder", choices=["qwen", "tfidf", "openai", "sentence_transformer"], default=None)
    parser.add_argument("--reranker", choices=["qwen", "embedding", "none"], default=None)
    parser.add_argument("--lora-path", type=str, default=None)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    controller = TCMAppController(
        backend_override=args.backend,
        embedder_override=args.embedder,
        reranker_override=args.reranker,
        lora_path=args.lora_path,
    )
    demo = build_gradio_demo(controller)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
