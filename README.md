# TCM-KGQA / TCM-GraphRAG（v0.4.0 QLoRA & Ablation）

基于 `Qwen3.5` 与多跳中医知识图谱构建的垂直领域智能问答系统。

## 版本特性（v0.4.0）
- **中医领域 SFT 数据工程**：自动构造包含五段式辨证规范、20% 噪声干扰与 10% 拒识监督的 ChatML 训练语料。
- **可复现 QLoRA 微调与合并**：内置 `local_6gb`（RTX 3060 6GB）与 `cloud_24gb` 双配置预设，自动记录显存占用与损失曲线。
- **全量消融评测与科研绘图**：支持对比 6 组消融配置与 Top-K 召回率曲线，并自动生成高分辨率中文评估图表。

## 快速运行微调与全量消融
```bash
# 1. 构建 ChatML SFT 微调数据集
python -m src.finetune.prepare_sft_data --max-samples 2000

# 2. 运行 QLoRA 微调（可选 local_6gb 或 cloud_24gb）
python -m src.finetune.train_qlora --preset local_6gb

# 3. 运行消融实验与图表绘制
python src/eval/ablation_runner.py --backend mock --embedder tfidf --reranker embedding
python src/eval/plot_results.py
python -m pytest -v
```
