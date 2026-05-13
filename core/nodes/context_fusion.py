"""上下文融合节点：将图谱关系上下文 + 向量召回 chunk 融合为统一 prompt

输入 state：
  - retrieved_docs:     向量+BM25 召回的 chunk 列表
  - graph_context:     图谱关系描述列表
  - graph_docs:        图谱扩展召回的 chunk 列表

输出 state：
  - fused_context: str  — 融合后的完整上下文字符串
"""

from utils.logger import logger


def build_fused_context(
    query: str,
    retrieved_docs: list[dict],
    graph_context: list[str],
    graph_docs: list[dict],
) -> str:
    """
    将图谱关系 + chunk 原文融合为统一的上下文字符串。

    格式：
    【图谱关系】
    1. 勾股定理 的公式是 a²+b²=c²
    2. 勾股定理 与 直角三角形判定 相关
    ...

    【教材原文】
    [1] <chunk_text>（来源: <chapter> / <knowledge_point>）
    [2] ...
    """
    parts = []

    # ---- 图谱关系部分 ----
    if graph_context:
        parts.append("【图谱关系】")
        for i, line in enumerate(graph_context, 1):
            parts.append(f"{i}. {line}")
        parts.append("")

    # ---- 教材原文部分 ----
    if retrieved_docs or graph_docs:
        parts.append("【教材原文】")

        # 去重合并（按 text 哈希）
        seen: set[str] = set()
        all_docs = list(retrieved_docs) + list(graph_docs)

        for i, doc in enumerate(all_docs, 1):
            text = doc.get("text", "").strip()
            if not text:
                continue
            # 简单去重（按前50字符）
            short_key = text[:50]
            if short_key in seen:
                continue
            seen.add(short_key)

            chapter = doc.get("chapter", "")
            kp = doc.get("knowledge_point", "")
            source = doc.get("_source", "vector")

            # 来源标注
            src_tag = f"[{source}]" if source != "vector" else ""
            meta = []
            if chapter:
                meta.append(f"章节: {chapter}")
            if kp:
                meta.append(f"知识点: {kp}")
            meta_str = f"（{' / '.join(meta)}）{src_tag}" if meta else src_tag

            parts.append(f"[{i}] {text}{meta_str}")

    # ---- 如果都没有 ----
    if not parts:
        return "（未检索到相关上下文）"

    return "\n".join(parts)


def context_fusion_node(state: dict) -> dict:
    """上下文融合节点"""
    query = state.get("query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    graph_context = state.get("graph_context", [])
    graph_docs = state.get("graph_docs", [])

    logger.info(
        f"[ContextFusion] docs={len(retrieved_docs)}, "
        f"graph_ctx={len(graph_context)}, graph_docs={len(graph_docs)}"
    )

    fused = build_fused_context(
        query=query,
        retrieved_docs=retrieved_docs,
        graph_context=graph_context,
        graph_docs=graph_docs,
    )

    logger.debug(f"[ContextFusion] 融合后上下文长度: {len(fused)} 字符")
    return {"fused_context": fused}
