# 🌿 TCM-KGQA：基于 Qwen3.5 与多跳知识图谱的中医中药智能问答系统

仓库地址：[`lhy-0317/TCM-KGQA`](https://github.com/lhy-0317/TCM-KGQA)

本项目基于传统单跳知识图谱问答系统原型全面重构与升级，面向**中医中药（TCM）**垂直领域构建了融合多跳知识图谱、混合检索精排、长上下文对话记忆与领域微调的 **Hybrid GraphRAG** 问答系统。

## 核心技术亮点
- **前沿基座与检索重排栈**：支持 **`Qwen/Qwen3.5-4B / 2B`**（4-bit NF4 量化适配 6GB 显存）及 OpenAI / DashScope 兼容 API 自由切换；检索与精排采用 **`Qwen/Qwen3-Embedding-0.6B`** + 中医词典 BM25 + **`Qwen/Qwen3-Reranker-0.6B`**。
- **跨方剂多跳推理与配伍禁忌检验**：针对传统单跳 KGQA 的推理盲区，自动将方剂按 `COMPOSED_OF` 边展开为组成药材并交叉核查 **十八反、十九畏、妊娠禁忌**（如精准拦截“半夏泻心汤 + 四逆汤”中的 `半夏反附子` 2 跳风险路径）。
- **三层中药实体链接与消歧**：融合炮制品/别名最长匹配归一化（`炙甘草/国老 → 甘草`、`黑顺片 → 附子`、`法半夏 → 半夏`）、可选本地 `BERT_NER` 挂载及基于实体画像向量的语义消歧。
- **双后端图谱存储与自动抽图**：默认零配置 **NetworkX JSON** 嵌入式图谱，同时支持官方 **`neo4j` 驱动**（参数化 Cypher 防注入）；内置 `AutoKGExtractor` 支持从古籍/医案文本自动抽取三元组增量入图。
- **多轮 >32K 长上下文与双源防幻觉护栏**：支持追问指代改写、32K+ 长文本分段预算管理、`[Doc-i]` / `[KG-j]` 行内引用核验与域外/虚构药名保守拒识，并配备 QLoRA 抗噪微调、全量消融实验及 **Gradio / Streamlit** 交互式子图 Web Demo。

## 目录结构
```text
├── configs/config.yaml              # 集中化模型、检索、图谱、长上下文与微调配置
├── data/eval/tcm_eval_benchmark.jsonl  # 52 题五维中医评测基准
├── scripts/                         # 建索引、建图谱、>32K长上下文测试、自动抽图脚本
├── src/
│   ├── data/                        # 85中药/42名方/十八反十九畏种子库、镜像下载与语义分块
│   ├── models/                      # Qwen3.5 本地4bit/API/Mock LLM 与 Qwen3-Embedding
│   ├── kg/                          # 双后端图谱、实体链接消歧、多跳禁忌推理、自动抽图
│   ├── retrieval/                   # FAISS/NumPy 向量库、中医BM25、Reranker、RRF混合检索
│   ├── pipeline/                    # Baseline RAG、Hybrid GraphRAG、>32K记忆管理与引用拒识防护
│   ├── finetune/                    # 五段式抗噪 SFT 数据构造、QLoRA 微调与权重合并
│   ├── eval/                        # 评测指标、6组消融对比与中文图表绘制
│   └── ui/                          # 共享控制层与 Plotly 交互式子图可视化
├── app.py                           # 主推 Gradio 双栏交互式 Web Demo
├── app_streamlit.py                 # 零额外依赖 Streamlit Web Demo
└── tests/                           # 覆盖全模块的单元与集成测试集
```

## 快速开始
```bash
# 1. 安装依赖并配置环境变量
pip install -r requirements.txt
cp .env.example .env

# 2. 下载公开中医数据（ShenNong_TCM_Dataset 5000+ 条）
python src/data/download_datasets.py --max-samples 5000

# 3. 构建向量索引、TCM-BM25 索引与中医知识图谱
python scripts/build_v01_index.py --embedder tfidf
python scripts/build_v02_kg.py

# 4. 运行消融实验、绘制图表与全套测试
python src/eval/ablation_runner.py --backend mock --embedder tfidf --reranker embedding
# 若使用本地 Qwen3.5-4B + Qwen3-Embedding-0.6B（6GB 显存断点续跑）：
# python src/eval/ablation_runner.py --backend local --embedder qwen --reranker embedding --max-new-tokens 512 --resume
python src/eval/plot_results.py
python -m pytest -v

# 5. （可选）6GB 显存 QLoRA 领域微调
python src/finetune/prepare_sft_data.py --max-samples 360
python src/finetune/train_qlora.py --preset local_6gb

# 6. 启动交互式 Web Demo（任选其一）
streamlit run app_streamlit.py
# 或安装 gradio>=5.0.0 后运行：python app.py --backend mock --embedder tfidf --reranker embedding
```

## 核心实验结果（Qwen3.5-4B + Qwen3-Embedding-0.6B）

在 5,543 条中医语料分块、503 节点 / 1,318 边知识图谱与 52 题五维评测基准（`max_new_tokens=512`）上的真实实测结果：

| 配置名称 | Overall Acc (%) | 禁忌多跳 Acc (%) | 拒识 Acc (%) | Citation F1 (%) | 幻觉率 (%) | Recall@5 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| No-RAG (Base LLM) | 67.7 | 83.3 | 0.0 | 0.0 | 32.3 | — |
| Vector-RAG (v0.1) | 88.9 | 83.9 | 100.0 | 91.3 | 9.1 | 89.4 |
| KG-Only (v0.2) | 77.1 | 86.3 | 75.0 | 90.9 | 22.9 | — |
| Hybrid GraphRAG | 96.2 | 100.0 | 87.5 | 99.9 | 5.8 | 100.0 |
| **Hybrid + Reranker + Guard (v0.3)** | **98.1** | **100.0** | **100.0** | **100.0** | **1.9** | **100.0** |
| Hybrid + Domain LoRA (v0.4) | 95.4 | 100.0 | 100.0 | 95.5 | 4.6 | 100.0 |

- **Top-K 检索召回率**：`Hybrid GraphRAG` 在 Recall@1 / @3 / @5 上达到 **`81.8%` → `98.5%` → `100.0%`**（纯向量检索为 `68.2%` → `84.1%` → `89.4%`）。
- **单卡 6GB QLoRA 微调**（RTX 3060 Laptop 6GB）：通过 32-token 分块交叉熵与动态序列长度优化，峰值显存仅 **`3,700.12 MB`**，耗时 **`1,045.82 s`** 完成 2 轮训练，验证集 Loss 由 `0.0233` 降至 `0.0197`，结构化对齐指标 `ROUGE-L` 由 `9.8%` 提升至 `13.1%`（`+33.6%` 相对提升）。
