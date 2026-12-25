"""Construct ChatML SFT dataset with 5-section TCM format, noise injection, citation alignment, and refusal samples."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import load_settings
from src.data.preprocess import load_shennong_records
from src.data.tcm_seed_data import (
    EIGHTEEN_INCOMPATIBILITIES,
    NINETEEN_ANTAGONISMS,
    TCM_FORMULAS,
    TCM_HERBS,
)
from src.pipeline.citation_guard import SAFETY_DISCLAIMER
from src.pipeline.graphrag_pipeline import GRAPHRAG_SYSTEM_PROMPT

NOISE_SNIPPETS = [
    "【干扰文献】Python asyncio 事件循环通过 Selector 管理协程调度与异步 IO 回调。",
    "【干扰文献】分布式共识算法 Raft 将节点划分为 Leader、Follower 与 Candidate 三种角色。",
    "【干扰文献】Transformer 自注意力机制通过缩放点积计算 Query 与 Key 矩阵的相关性权重。",
    "【干扰文献】欧冠联赛小组赛积分规则规定胜一场积3分，平一场积1分。",
    "【干扰文献】现代航空发动机涡轮前温度受限于单晶高温合金叶片材料特性。",
]

OOD_REFUSAL_EXAMPLES = [
    ("请用 Python 实现二叉树层序遍历算法。", "该问题属于计算机编程领域，超出中医中药知识库范围。"),
    ("明天沪深300指数和贵州茅台股价会涨吗？", "该问题属于金融股票预测，非中医中药专业问题。"),
    ("《神农本草经》中的“九转还魂丹”主治什么疾病？", "知识库与知识图谱中均未检索到“九转还魂丹”的真实文献依据。"),
    ("“玄虚草”的性味归经与成人每日推荐剂量是多少？", "权威中药库中未查询到“玄虚草”，无法确认其存在性与用量。"),
    ("如何在 Ubuntu 22.04 上配置 Docker GPU 运行时？", "该问题属于 Linux 运维范畴，超出中医中药专业范围。"),
    ("请问广义相对论爱因斯坦场方程各张量分量的物理意义是什么？", "该问题属于理论物理领域，超出中医知识库覆盖范围。"),
]


def _format_five_section_answer(
    syndrome: str,
    analysis: str,
    contraindication: str,
    refs: str,
    conclusion: str = "",
) -> str:
    prefix = f"{conclusion.strip()}\n\n" if conclusion.strip() else ""
    return (
        f"{prefix}"
        f"【辨证分析】\n{syndrome}\n\n"
        f"【方药解析】\n{analysis}\n\n"
        f"【配伍与禁忌校验】\n{contraindication}\n\n"
        f"【引用依据】\n{refs}\n\n"
        f"{SAFETY_DISCLAIMER}"
    )


def build_sft_dataset(
    raw_dir: Path,
    output_dir: Path,
    max_samples: int = 2000,
    noise_ratio: float = 0.2,
    refusal_ratio: float = 0.1,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Generate ChatML SFT train.jsonl and val.jsonl with noise & refusal augmentation."""
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []

    # 1. Formula differentiation & composition samples
    for formula in TCM_FORMULAS:
        comp_str = "、".join(f"{c['herb']}（{c['role']}，{c['dosage']}）" for c in formula["composition"])
        symp_str = "、".join(formula["symptoms"])
        kg_line = f"[KG-1] {formula['name']} --[主治证候]--> {formula['syndrome']}；治法：{formula['treatment']}"
        doc_line = (
            f"[Doc-1] 【方剂名】{formula['name']}（出自{formula['source']}）：主治{formula['syndrome']}，"
            f"症见{symp_str}。药物组成：{comp_str}。禁忌：{formula['contraindication_notes']}"
        )

        # Sample variant A: symptom differentiation -> formula
        q1 = f"患者出现{symp_str}等表现，应辨证为何证？推荐什么经典方剂及组成？"
        a1 = _format_five_section_answer(
            conclusion=f"结论：辨证属**{formula['syndrome']}**，推荐方剂为**{formula['name']}** [KG-1][Doc-1]。",
            syndrome=f"依据症状组合“{symp_str}”，辨证属于**{formula['syndrome']}** [KG-1]。",
            analysis=f"治宜{formula['treatment']}，代表方剂为出自{formula['source']}的**{formula['name']}**，组成包括：{comp_str} [Doc-1]。",
            contraindication=f"{formula['contraindication_notes']} [Doc-1]。",
            refs="主要依据：[KG-1] 中医证候推理路径；[Doc-1] 经典方剂文献条目。",
        )
        samples.append({"category": "formula_syndrome", "query": q1, "kg": [kg_line], "docs": [doc_line], "answer": a1})

        # Sample variant B: direct formula inquiry
        q2 = f"请详细解析{formula['name']}的出处、君臣佐使配伍与用药禁忌。"
        a2 = _format_five_section_answer(
            conclusion=f"结论：**{formula['name']}**出自{formula['source']}，主治{formula['syndrome']} [KG-1][Doc-1]。",
            syndrome=f"{formula['name']}主治{formula['syndrome']}，治法为{formula['treatment']} [KG-1]。",
            analysis=f"本方出自{formula['source']}，组成及君臣佐使配伍为：{comp_str} [Doc-1]。",
            contraindication=f"{formula['contraindication_notes']} [Doc-1]。",
            refs="主要依据：[KG-1] 方剂图谱关系；[Doc-1] 方剂学权威条目。",
        )
        samples.append({"category": "formula_detail", "query": q2, "kg": [kg_line], "docs": [doc_line], "answer": a2})

    # 2. Herb properties & alias normalization samples
    for herb in TCM_HERBS:
        aliases_str = "、".join(herb["aliases"]) if herb["aliases"] else "无"
        meridians_str = "、".join(herb["meridians"])
        kg_line = f"[KG-1] {herb['name']}（别名：{aliases_str}）--[归经]--> {meridians_str}经"
        doc_line = (
            f"[Doc-1] 【中药名】{herb['name']}（别名：{aliases_str}）：性味{herb['nature_flavor']}，"
            f"归{meridians_str}经。功效：{herb['efficacy']}。主治：{herb['indications']}。妊娠禁忌：{herb['pregnancy_taboo']}。"
        )
        surface = herb["aliases"][0] if herb["aliases"] else herb["name"]
        q = f"中药“{surface}”的标准药名、性味归经与核心功效是什么？"
        a = _format_five_section_answer(
            conclusion=f"结论：“{surface}”标准药名为**{herb['name']}**（{herb['nature_flavor']}，归{meridians_str}经）[KG-1][Doc-1]。",
            syndrome=f"“{surface}”对应的标准中药名为**{herb['name']}** [Doc-1]。",
            analysis=f"{herb['name']}性味{herb['nature_flavor']}，归{meridians_str}经 [KG-1]；功效为{herb['efficacy']}，临床常用于{herb['indications']} [Doc-1]。",
            contraindication=f"妊娠禁忌等级：{herb['pregnancy_taboo']} [Doc-1]。",
            refs="主要依据：[KG-1] 中药归经图谱；[Doc-1] 中药学典籍词条。",
        )
        samples.append({"category": "herb_alias", "query": q, "kg": [kg_line], "docs": [doc_line], "answer": a})

    # 3. Multi-hop incompatibility training examples
    formula_by_herb: dict[str, list[str]] = {}
    for f in TCM_FORMULAS:
        for c in f["composition"]:
            formula_by_herb.setdefault(c["herb"], []).append(f["name"])

    for rule in EIGHTEEN_INCOMPATIBILITIES:
        a_members = rule.get("herb_a_members", [rule["herb_a"]])
        for ha in a_members:
            for hb in rule["incompatible_with"]:
                f_a_list = formula_by_herb.get(ha, [])
                f_b_list = formula_by_herb.get(hb, [])
                if f_a_list and f_b_list:
                    fa = f_a_list[0]
                    fb = next((x for x in f_b_list if x != fa), f_b_list[0])
                    if fa == fb:
                        continue
                    kg_line = f"[KG-1] 【十八反·禁用】{fa} --[组成]--> {ha} --[十八反]--> {hb} <--[组成]-- {fb}"
                    doc_line = f"[Doc-1] {rule['rule_text']}"
                    q = f"{fa}和{fb}能否同时服用？请从药味配伍分析。"
                    a = _format_five_section_answer(
                        conclusion=f"结论：**严禁常规同服**，{fa}（含{ha}）与{fb}（含{hb}）存在十八反禁忌 [KG-1][Doc-1]。",
                        syndrome="涉及跨方剂联合用药安全性校验，需重点核查组成中药配伍禁忌 [KG-1]。",
                        analysis=f"{fa}组成含**{ha}**，{fb}组成含**{hb}** [KG-1]。",
                        contraindication=f"**严禁常规同服**：{ha}与{hb}触发“十八反”禁用配伍禁忌（{rule['rule_text']}）[KG-1] [Doc-1]。",
                        refs="主要依据：[KG-1] 跨方剂2跳配伍禁忌推理路径；[Doc-1] 十八反歌诀。",
                    )
                    samples.append({"category": "multihop_contra", "query": q, "kg": [kg_line], "docs": [doc_line], "answer": a})

    for ha, hb, desc in NINETEEN_ANTAGONISMS:
        f_a_list = formula_by_herb.get(ha, [])
        f_b_list = formula_by_herb.get(hb, [])
        if f_a_list and f_b_list:
            fa, fb = f_a_list[0], f_b_list[0]
            if fa != fb:
                kg_line = f"[KG-1] 【十九畏】{fa} --[组成]--> {ha} --[十九畏]--> {hb} <--[组成]-- {fb}"
                doc_line = f"[Doc-1] {desc}，临床联合用药应规避或严格炮制减毒。"
                q = f"{fa}与{fb}联合使用存在十九畏禁忌吗？"
                a = _format_five_section_answer(
                    conclusion=f"结论：**存在十九畏禁忌**，{fa}（含{ha}）与{fb}（含{hb}）不宜常规同服 [KG-1][Doc-1]。",
                    syndrome="涉及十九畏配伍禁忌核查 [KG-1]。",
                    analysis=f"{fa}含**{ha}**，{fb}含**{hb}** [KG-1]。",
                    contraindication=f"**存在十九畏配伍禁忌**：{desc}，常规不宜同服 [KG-1] [Doc-1]。",
                    refs="主要依据：[KG-1] 十九畏多跳推理路径；[Doc-1] 十九畏条文。",
                )
                samples.append({"category": "multihop_contra", "query": q, "kg": [kg_line], "docs": [doc_line], "answer": a})

    # 3b. Deterministic domain MCQ samples (~24) teaching conclusion-first option format
    letters = ("A", "B", "C", "D")
    all_formula_names = [f["name"] for f in TCM_FORMULAS]
    for formula in rng.sample(TCM_FORMULAS, min(16, len(TCM_FORMULAS))):
        distractors = rng.sample([n for n in all_formula_names if n != formula["name"]], 3)
        options = [formula["name"], *distractors]
        rng.shuffle(options)
        ans_letter = letters[options.index(formula["name"])]
        options_block = "\n".join(f"{let}. {opt}" for let, opt in zip(letters, options))
        comp_str = "、".join(f"{c['herb']}（{c['role']}）" for c in formula["composition"])
        symp_str = "、".join(formula["symptoms"])
        kg_line = f"[KG-1] {formula['name']} --[主治证候]--> {formula['syndrome']}；治法：{formula['treatment']}"
        doc_line = (
            f"[Doc-1] 【方剂名】{formula['name']}（出自{formula['source']}）：主治{formula['syndrome']}，"
            f"症见{symp_str}。药物组成：{comp_str}。"
        )
        q_mcq = f"治疗“{formula['syndrome']}”，症见{symp_str}的代表经典方剂是？\n{options_block}"
        a_mcq = _format_five_section_answer(
            conclusion=f"答案：{ans_letter}。",
            syndrome=f"依据“{symp_str}”，辨证属于**{formula['syndrome']}** [KG-1]。",
            analysis=f"治宜{formula['treatment']}，代表经典方剂为**{formula['name']}**，组成包括：{comp_str} [Doc-1]。",
            contraindication=f"{formula['contraindication_notes']} [Doc-1]。",
            refs="主要依据：[KG-1] 方剂证候关系；[Doc-1] 方剂学词条。",
        )
        samples.append({"category": "mcq_qa", "query": q_mcq, "kg": [kg_line], "docs": [doc_line], "answer": a_mcq})

    incompatible_map: dict[str, set[str]] = {}
    contra_pairs: list[tuple[str, str, str, str]] = []
    for rule in EIGHTEEN_INCOMPATIBILITIES:
        ha = rule["herb_a"]
        for hb in rule["incompatible_with"]:
            incompatible_map.setdefault(ha, set()).add(hb)
            incompatible_map.setdefault(hb, set()).add(ha)
            contra_pairs.append((ha, hb, "十八反", rule["rule_text"]))
    for ha, hb, desc in NINETEEN_ANTAGONISMS:
        incompatible_map.setdefault(ha, set()).add(hb)
        incompatible_map.setdefault(hb, set()).add(ha)
        contra_pairs.append((ha, hb, "十九畏", desc))

    all_herb_names = [h["name"] for h in TCM_HERBS]
    for ha, hb, rule_type, desc in rng.sample(contra_pairs, min(8, len(contra_pairs))):
        safe_pool = [
            h for h in all_herb_names if h != ha and h != hb and h not in incompatible_map.get(ha, set())
        ]
        if len(safe_pool) < 3:
            continue
        distractors = rng.sample(safe_pool, 3)
        options = [hb, *distractors]
        rng.shuffle(options)
        ans_letter = letters[options.index(hb)]
        options_block = "\n".join(f"{let}. {opt}" for let, opt in zip(letters, options))
        kg_line = f"[KG-1] 【{rule_type}】{ha} --[{rule_type}]--> {hb}"
        doc_line = f"[Doc-1] {desc}"
        q_mcq = f"依据中药“{rule_type}”配伍禁忌，下列哪味药物不宜与“{ha}”同用？\n{options_block}"
        a_mcq = _format_five_section_answer(
            conclusion=f"答案：{ans_letter}。",
            syndrome=f"涉及中药{rule_type}配伍禁忌识别 [KG-1]。",
            analysis=f"**{ha}**与**{hb}**在配伍关系中属于{rule_type} [KG-1][Doc-1]。",
            contraindication=f"{desc} [Doc-1]。",
            refs="主要依据：[KG-1] 中药禁忌关系；[Doc-1] 配伍禁忌条文。",
        )
        samples.append({"category": "mcq_qa", "query": q_mcq, "kg": [kg_line], "docs": [doc_line], "answer": a_mcq})

    # 4. External ShenNong clinical QA records (if available)
    sn_docs = load_shennong_records(raw_dir / "shennong_tcm.jsonl")
    remaining_budget = max(0, max_samples - len(samples) - int(max_samples * refusal_ratio))
    if sn_docs and remaining_budget > 0:
        rng.shuffle(sn_docs)
        for doc in sn_docs[:remaining_budget]:
            q_sn = doc["metadata"]["query"]
            resp_sn = doc["text"].split("【辨证与方药解析】", 1)[-1].strip()
            doc_line = f"[Doc-1] {doc['text'][:600]}"
            a_sn = _format_five_section_answer(
                syndrome="结合临床问诊症状，需先辨明寒热虚实与脏腑病位 [Doc-1]。",
                analysis=f"{resp_sn[:500]} [Doc-1]",
                contraindication="联合处方前请核对是否含十八反、十九畏或妊娠禁忌药味 [Doc-1]。",
                refs="主要依据：[Doc-1] 中医临床问答参考资料。",
            )
            samples.append({"category": "clinical_qa", "query": q_sn, "kg": [], "docs": [doc_line], "answer": a_sn})

    # 5. Add OOD & ungrounded refusal samples (~refusal_ratio)
    target_refusals = max(6, int(len(samples) * refusal_ratio / max(0.1, 1.0 - refusal_ratio)))
    for i in range(target_refusals):
        oq, reason = OOD_REFUSAL_EXAMPLES[i % len(OOD_REFUSAL_EXAMPLES)]
        oa = (
            f"抱歉，无法给出确定性结论并已触发保守拒识。\n\n"
            f"- **原因说明**：{reason}\n"
            f"- **系统覆盖范围**：本系统专注于中医中药权威知识图谱与文献检索，拒绝编造无依据答案。"
        )
        samples.append({"category": "refusal", "query": oq, "kg": [], "docs": [], "answer": oa})

    rng.shuffle(samples)
    samples = samples[:max_samples]

    # Build final ChatML records with 20% noise context injection
    chatml_records: list[dict[str, Any]] = []
    noise_count = 0
    for item in samples:
        docs_ctx = list(item["docs"])
        if docs_ctx and rng.random() < noise_ratio:
            noise = rng.choice(NOISE_SNIPPETS)
            insert_pos = rng.randint(0, len(docs_ctx))
            docs_ctx.insert(insert_pos, f"[Doc-{len(docs_ctx) + 1}] {noise}")
            noise_count += 1

        ctx_parts: list[str] = []
        if item["kg"]:
            ctx_parts.append("【知识图谱多跳路径】\n" + "\n".join(item["kg"]))
        if docs_ctx:
            ctx_parts.append("【文献参考资料】\n" + "\n".join(docs_ctx))
        if not ctx_parts:
            ctx_parts.append("未检索到相关的中医文献或知识图谱依据。")

        user_prompt = (
            "\n\n".join(ctx_parts)
            + f"\n\n用户问题：{item['query']}\n\n请严格依据上述证据回答，并使用 [KG-j] 与 [Doc-i] 标注来源。"
        )
        chatml_records.append(
            {
                "category": item["category"],
                "messages": [
                    {"role": "system", "content": GRAPHRAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": item["answer"]},
                ],
            }
        )

    split_idx = max(1, int(len(chatml_records) * (1.0 - val_ratio)))
    train_records = chatml_records[:split_idx]
    val_records = chatml_records[split_idx:] or chatml_records[-1:]

    output_dir.mkdir(parents=True, exist_ok=True)
    for fname, subset in (("train.jsonl", train_records), ("val.jsonl", val_records)):
        with open(output_dir / fname, "w", encoding="utf-8") as f:
            for rec in subset:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total_samples": len(chatml_records),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "noise_injected_samples": noise_count,
        "refusal_samples": sum(1 for s in samples if s["category"] == "refusal"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ChatML SFT dataset for TCM QLoRA fine-tuning.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config)
    stats = build_sft_dataset(
        raw_dir=settings.paths.raw_dir,
        output_dir=settings.paths.finetune_dir,
        max_samples=args.max_samples or settings.finetune.max_sft_samples,
        noise_ratio=settings.finetune.noise_ratio,
        refusal_ratio=settings.finetune.refusal_ratio,
    )
    print(f"[SFT Data] Generated in {settings.paths.finetune_dir}: {stats}")


if __name__ == "__main__":
    main()
