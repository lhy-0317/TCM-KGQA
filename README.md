# TCM-KGQA / TCM-GraphRAG（v0.2.0 Hybrid GraphRAG）

基于 `Qwen3.5` 与多跳中医知识图谱构建的垂直领域智能问答系统。

## 版本特性（v0.2.0）
- **双后端知识图谱**：支持零配置 `NetworkX` JSON 图谱与官方 `neo4j` 驱动（参数化 Cypher 查询）。
- **三层中药实体链接消歧**：支持炮制品/别名归一化（如 `炙甘草/国老 → 甘草`、`黑顺片 → 附子`、`法半夏 → 半夏`）、可选本地 `BERT_NER` 与语义向量链接。
- **跨方剂多跳配伍禁忌检测**：自动展开方剂组成并交叉检测 **十八反、十九畏与妊娠禁忌**（输出 2 跳多路径告警）。
- **混合检索与精排**：融合 `Qwen3-Embedding` 向量检索、中医专词 `BM25` 与知识图谱召回（RRF），并接入 `Qwen/Qwen3-Reranker-0.6B` 精排。

## 快速开始
```bash
# 1. 构建数据块与向量索引
python scripts/build_v01_index.py --embedder tfidf

# 2. 构建中医多跳知识图谱与 TCM-BM25 索引（加 --export-neo4j 可同步导出至 Neo4j）
python scripts/build_v02_kg.py

# 3. 运行 Hybrid GraphRAG 评测与全套测试
python src/eval/eval_benchmark.py --mode hybrid_rerank --backend mock --embedder tfidf --reranker embedding
python -m pytest -v
```
