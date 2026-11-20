# TCM-KGQA / TCM-GraphRAG（v0.1.0 Baseline）

基于 `Qwen3.5` 与中医中药结构化知识库构建的垂直领域智能问答系统（由早期单跳知识图谱问答原型全面重构升级）。

## 当前版本特性（v0.1.0）
- **模块化工程重构**：采用 `configs/config.yaml` + `.env` + Pydantic `Settings` 管理参数，全面支持本地 4-bit 推理、DashScope/OpenAI 兼容 API 与离线测试后端。
- **中医领域知识与语料管线**：内置 85 味核心中药（含炮制品别名）、42 首经典方剂、完整十八反/十九畏/妊娠禁忌种子库，支持流式下载 `ShenNong_TCM_Dataset` 并进行去重清洗与中文语义分块。
- **Baseline Vector RAG 与五维评测基准**：基于 `Qwen/Qwen3-Embedding-0.6B`（含离线 TF-IDF 回退）与 FAISS/NumPy 向量库实现检索增强生成，并提供 52 题五维评测基准。

## 快速开始
```bash
# 1. 安装依赖并配置环境
pip install -r requirements.txt
cp .env.example .env

# 2. 下载公开中医数据（ShenNong_TCM_Dataset + CMB 中医子集）
python src/data/download_datasets.py --max-samples 5000

# 3. 数据清洗、语义分块并构建向量索引
python scripts/build_v01_index.py --embedder tfidf

# 4. 运行基线评测与单元测试
python src/eval/eval_benchmark.py --mode baseline --backend mock --embedder tfidf
python -m pytest tests/test_v01_baseline.py -v
```
