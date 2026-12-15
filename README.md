# TCM-KGQA / TCM-GraphRAG（v0.3.0 Multi-turn & Auto-KG）

基于 `Qwen3.5` 与多跳中医知识图谱构建的垂直领域智能问答系统。

## 版本特性（v0.3.0）
- **多轮对话指代改写**：自动解析追问中的代词与省略，恢复实体并联动多跳检索。
- **>32K 长上下文处理**：支持滑动历史摘要与外部长篇古籍/医案的分段预算检索融合（`max_context_tokens=32768`）。
- **引用核验与保守拒识**：实时校验 `[Doc-i]` / `[KG-j]` 行内引用，拦截域外问题及虚构中药名并附安全提示。
- **自动抽图入库**：支持从非结构化中医古籍/医案文本自动抽取三元组，标准化去重后增量合入知识图谱。

## 快速验证
```bash
# 1. 验证 >32K 长上下文处理
python scripts/test_long_context_32k.py

# 2. 验证古籍医案自动抽取三元组入图
python scripts/run_auto_kg_extraction.py

# 3. 运行含引用校验与拒识防护的评测
python src/eval/eval_benchmark.py --mode hybrid_guarded --backend mock --embedder tfidf --reranker embedding
python -m pytest -v
```
