"""Interactive Plotly + NetworkX knowledge subgraph renderer highlighting TCM incompatibilities."""

from __future__ import annotations

import html
from typing import Any

import networkx as nx
import plotly.graph_objects as go

from src.kg.graph_store import BaseGraphStore
from src.kg.schema import RELATION_LABELS_ZH, EntityType, RelationType

NODE_COLORS: dict[str, str] = {
    EntityType.FORMULA.value: "#2b6cb0",    # 经典蓝色：方剂
    EntityType.HERB.value: "#2f855a",       # 草本绿色：中药
    EntityType.SYNDROME.value: "#805ad5",   # 紫色：证候
    EntityType.SYMPTOM.value: "#dd6b20",    # 橙色：症状
    EntityType.TREATMENT.value: "#319795",  # 青色：治法
    EntityType.CLASSIC.value: "#718096",    # 灰蓝：典籍
    EntityType.MERIDIAN.value: "#d69e2e",   # 金色：归经
    EntityType.CONCEPT.value: "#c53030",    # 红色：禁忌概念
}

DANGER_RELATIONS = {
    RelationType.INCOMPATIBLE_18_FAN.value,
    RelationType.INCOMPATIBLE_19_WEI.value,
    RelationType.PREGNANCY_FORBIDDEN.value,
}


def build_subgraph_figure(
    graph_store: BaseGraphStore,
    kg_paths: list[dict[str, Any]],
    linked_entities: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> go.Figure | None:
    """Build an interactive Plotly graph visualizing retrieved multi-hop triplets and danger edges."""
    g = nx.DiGraph()
    edge_records: list[tuple[str, str, str, bool]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for gp in kg_paths:
        for t in gp.get("triplets", []):
            h = str(t.get("head", ""))
            r = str(t.get("relation", "RELATED_TO"))
            tail = str(t.get("tail", ""))
            if not h or not tail:
                continue
            sig = (h, r, tail)
            if sig not in seen_edges:
                seen_edges.add(sig)
                is_danger = r in DANGER_RELATIONS
                edge_records.append((h, tail, r, is_danger))
                g.add_edge(h, tail, relation=r, danger=is_danger)

    # Also ensure linked entities appear even if no triplets were expanded
    for le in linked_entities:
        canon = str(le.get("canonical", ""))
        if canon and not g.has_node(canon):
            g.add_node(canon)

    if g.number_of_nodes() == 0:
        return None

    # Compute deterministic spring layout
    pos = nx.spring_layout(g, seed=42, k=1.4 / max(1.0, (g.number_of_nodes() ** 0.5)))

    normal_x, normal_y = [], []
    danger_x, danger_y = [], []
    mid_x, mid_y, mid_text, mid_color = [], [], [], []

    for u, v, rel, is_danger in edge_records:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        rel_zh = RELATION_LABELS_ZH.get(rel, rel)
        if is_danger:
            danger_x.extend([x0, x1, None])
            danger_y.extend([y0, y1, None])
            mid_color.append("#e53e3e")
        else:
            normal_x.extend([x0, x1, None])
            normal_y.extend([y0, y1, None])
            mid_color.append("#4a5568")
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        mid_text.append(f"{u} --[{rel_zh}]--> {v}")

    traces: list[Any] = []
    if normal_x:
        traces.append(
            go.Scatter(
                x=normal_x,
                y=normal_y,
                line={"width": 1.6, "color": "#a0aec0"},
                hoverinfo="none",
                mode="lines",
                name="知识关联边",
            )
        )
    if danger_x:
        traces.append(
            go.Scatter(
                x=danger_x,
                y=danger_y,
                line={"width": 3.5, "color": "#e53e3e", "dash": "dash"},
                hoverinfo="none",
                mode="lines",
                name="十八反/十九畏/禁忌告警边",
            )
        )

    if mid_x:
        traces.append(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker={"size": 7, "color": mid_color, "opacity": 0.65},
                text=mid_text,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # Group nodes by EntityType for clean legend + coloring
    linked_names = {str(le.get("canonical", "")) for le in linked_entities}
    alert_herbs = {str(a.get("herb_a", "")) for a in alerts} | {
        str(a.get("herb_b", "")) for a in alerts if a.get("herb_b")
    }

    nodes_by_type: dict[str, list[str]] = {}
    for node_name in g.nodes():
        ent = graph_store.get_entity(node_name)
        et = ent.entity_type.value if ent else EntityType.CONCEPT.value
        nodes_by_type.setdefault(et, []).append(node_name)

    for et, names in nodes_by_type.items():
        nx_list, ny_list, texts, hovers, sizes, line_colors = [], [], [], [], [], []
        for n in names:
            x, y = pos[n]
            nx_list.append(x)
            ny_list.append(y)
            texts.append(n)
            ent = graph_store.get_entity(n)
            alias_str = "、".join(ent.aliases) if ent and ent.aliases else "无"
            props = ent.properties if ent else {}
            extra = props.get("syndrome") or props.get("efficacy") or props.get("nature_flavor") or ""
            hovers.append(f"<b>{html.escape(n)}</b> ({et})<br>别名：{html.escape(alias_str)}<br>{html.escape(str(extra)[:80])}")
            sizes.append(26 if n in linked_names or n in alert_herbs else 18)
            line_colors.append("#e53e3e" if n in alert_herbs else "#ffffff")

        traces.append(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                text=texts,
                textposition="top center",
                textfont={"size": 11, "color": "#1a202c"},
                hovertext=hovers,
                hoverinfo="text",
                name=et,
                marker={
                    "size": sizes,
                    "color": NODE_COLORS.get(et, "#4a5568"),
                    "line": {"width": 2.2, "color": line_colors},
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title={"text": "中医知识图谱多跳推理子图（红色虚线为十八反/十九畏禁忌）", "font": {"size": 14}},
        showlegend=True,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.15, "x": 0.0},
        hovermode="closest",
        margin={"b": 40, "l": 10, "r": 10, "t": 40},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        plot_bgcolor="#f7fafc",
        height=470,
    )
    return fig


def render_subgraph_html(
    graph_store: BaseGraphStore,
    kg_paths: list[dict[str, Any]],
    linked_entities: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> str:
    """Return embeddable HTML string for Gradio `gr.HTML`."""
    fig = build_subgraph_figure(graph_store, kg_paths, linked_entities, alerts)
    if fig is None:
        return (
            "<div style='padding:24px;border:1px dashed #cbd5e0;border-radius:8px;color:#4a5568;text-align:center;'>"
            "当前对话未激活知识图谱节点（如纯闲聊/拒识场景），输入中医方剂、中药或症状即可查看动态推理子图。"
            "</div>"
        )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")
