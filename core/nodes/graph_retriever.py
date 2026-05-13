"""图检索节点：专门从知识图谱中抽取关系上下文

工作流程：
  1. 从 query 中识别知识点名称（实体抽取）
  2. 在 Neo4j 中查找对应 KnowledgePoint 节点
  3. 按意图查邻居（relation/path/summary）
  4. 将图谱中的关系组织为自然语言描述

输出：
  graph_context: list[str]，每条描述一个关系，如
    "勾股定理 的公式是 a²+b²=c²"
    "勾股定理 与 直角三角形判定 相关"
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from utils.logger import logger

if TYPE_CHECKING:
    from services.graph_service import GraphService
    from core.vectorestore import K12VectorStore


GRAPH_EDGE_TYPES_RELEVANT = ["RELATED_TO", "HAS_FORMULA", "HAS_CONCEPT", "TESTED_AS"]


async def do_graph_retrieve(
    query: str,
    intent: str,
    subject: str,
    grade: str,
    graph_service: "GraphService",
    vector_store: "K12VectorStore | None" = None,
    top_k: int = 5,
) -> dict:
    """
    专门的图检索节点。

    Returns:
        {
            "graph_context": [...],   # 自然语言关系描述列表
            "graph_nodes": [...],    # 图中找到的节点（供 context_fusion 用）
            "graph_docs": [...],     # 图扩展召回的 chunk 列表
        }
    """
    if intent == "fact":
        return {"graph_context": [], "graph_nodes": [], "graph_docs": []}

    logger.info(f"[GraphRetrieve] intent={intent}, query='{query[:50]}'")

    # Step 1: 实体识别
    entities = _extract_entities(query)
    if not entities:
        logger.info("[GraphRetrieve] 未识别到实体，尝试从 query 关键词匹配章节")
        entities = _fallback_chapter_match(query)

    if not entities:
        logger.info("[GraphRetrieve] 无可用实体，返回空")
        return {"graph_context": [], "graph_nodes": [], "graph_docs": []}

    logger.info(f"[GraphRetrieve] 识别实体: {entities}")

    # Step 2: 找 KnowledgePoint 节点
    kp_nodes = graph_service.graph_store.find_knowledge_points(entities, subject=subject)
    if not kp_nodes:
        logger.info(f"[GraphRetrieve] 图中未找到节点: {entities}")
        return {"graph_context": [], "graph_nodes": [], "graph_docs": []}

    # Step 3: 按意图查邻居
    context_lines: list[str] = []
    all_graph_docs: list[dict] = []
    all_kp_names: set = set()

    for kp in kp_nodes:
        kp_name = kp["name"]
        all_kp_names.add(kp_name)

        if intent == "relation":
            lines, docs = await _query_relation_neighbors(
                kp_name, kp["uuid"], graph_service, subject, top_k, vector_store
            )
        elif intent == "path":
            lines, docs = await _query_prerequisite_chain(
                kp_name, kp["uuid"], graph_service, subject, top_k, vector_store
            )
        elif intent == "summary":
            lines, docs = await _query_chapter_subgraph(
                kp_name, graph_service, subject, top_k, vector_store
            )
        else:
            lines, docs = [], []

        context_lines.extend(lines)
        all_graph_docs.extend(docs)

    logger.info(f"[GraphRetrieve] 生成 {len(context_lines)} 条关系描述, {len(all_graph_docs)} 个 chunk")
    return {
        "graph_context": context_lines,
        "graph_nodes": list(all_kp_names),
        "graph_docs": all_graph_docs,
    }


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------

def _extract_entities(query: str) -> list[str]:
    """从 query 中提取知识点/章节名称"""
    # 引用格式：《勾股定理》
    quoted = re.findall(r'[《"]([^》"]+)[》"]', query)
    if quoted:
        return quoted

    # 术语后缀模式
    patterns = [
        r'([一-龥]{2,8}定理)',
        r'([一-龥]{2,8}公式)',
        r'([一-龥]{2,8}法则)',
        r'([一-龥]{2,8}概念)',
        r'([一-龥]{2,8}问题)',
        r'([一-龥]{2,8}知识)',
        r'([一-龥]{2,10}(?:章|节))',
    ]
    entities = []
    for pat in patterns:
        found = re.findall(pat, query)
        entities.extend(found)

    seen = set()
    return [e for e in entities if not (e in seen or seen.add(e))]


def _fallback_chapter_match(query: str) -> list[str]:
    """当没有识别到实体时，尝试从 query 中匹配章节名"""
    match = re.search(r'([一-龥]{2,10}(?:章|节))', query)
    return [match.group(1)] if match else []


def _describe_edge(edge_type: str, kp_name: str, target_name: str) -> str:
    """将边类型转化为自然语言描述"""
    descriptions = {
        "BELONGS_TO": f"{kp_name} 属于 {target_name}",
        "HAS_FORMULA": f"{kp_name} 的公式是 {target_name}",
        "HAS_CONCEPT": f"{kp_name} 包含 {target_name} 概念",
        "RELATED_TO": f"{kp_name} 与 {target_name} 相关",
        "PREREQUISITE_OF": f"{kp_name} 是 {target_name} 的前置知识",
        "APPEARS_IN": f"{kp_name} 出现在 {target_name}",
        "TESTED_AS": f"{kp_name} 常见题型为 {target_name}",
    }
    return descriptions.get(edge_type, f"{kp_name} --[{edge_type}]--> {target_name}")


async def _query_relation_neighbors(
    kp_name: str,
    kp_uuid: str,
    graph_service: "GraphService",
    subject: str,
    top_k: int,
    vector_store: "K12VectorStore | None" = None,
) -> tuple[list[str], list[dict]]:
    """relation 意图：查 RELATED_TO / HAS_FORMULA / HAS_CONCEPT 邻居"""
    neighbors = graph_service.graph_store.get_kp_neighbors(
        kp_uuid,
        edge_types=GRAPH_EDGE_TYPES_RELEVANT,
        limit=top_k,
    )
    lines = [_describe_edge(n["edge_type"], kp_name, n["name"]) for n in neighbors]

    docs = await _fetch_chunks_for_neighbors(neighbors, graph_service, subject, vector_store)
    return lines, docs


async def _query_prerequisite_chain(
    kp_name: str,
    kp_uuid: str,
    graph_service: "GraphService",
    subject: str,
    top_k: int,
    vector_store: "K12VectorStore | None" = None,
) -> tuple[list[str], list[dict]]:
    """path 意图：查 PREREQUISITE_OF 依赖链"""
    chains = graph_service.get_prerequisites(kp_uuid, max_depth=5)
    lines = []
    all_docs: list[dict] = []

    for chain in chains:
        chain_nodes = chain.get("chain_nodes", [])
        # 还原链路描述
        for i, node in enumerate(chain_nodes[:-1]):
            next_node = chain_nodes[i + 1]
            lines.append(
                f"学习 {next_node['name']} 之前应先掌握 {node['name']}"
            )
        # 收集链路节点对应的 chunk
        for node in chain_nodes:
            if node.get("node_type") == "KnowledgePoint":
                chunks = graph_service.graph_store.get_chunks_by_kp_name(
                    node["name"], subject=subject, limit=2
                )
                all_docs.extend(await _chunks_to_docs(chunks, graph_service, vector_store))

    return lines, all_docs[:top_k]


async def _query_chapter_subgraph(
    kp_or_chapter_name: str,
    graph_service: "GraphService",
    subject: str,
    top_k: int,
    vector_store: "K12VectorStore | None" = None,
) -> tuple[list[str], list[dict]]:
    """summary 意图：查章节子图"""
    subgraph = graph_service.graph_store.get_chapter_subgraph(
        kp_or_chapter_name, subject=subject
    )
    lines = []
    all_docs: list[dict] = []

    for row in subgraph:
        kp_name = row["kp_name"]
        for rel in row.get("relations", []):
            tgt = rel.get("target", "")
            et = rel.get("edge_type", "")
            if tgt and et:
                lines.append(_describe_edge(et, kp_name, tgt))

        # 收集知识点 chunk
        chunks = graph_service.graph_store.get_chunks_by_kp_name(
            kp_name, subject=subject, limit=2
        )
        all_docs.extend(await _chunks_to_docs(chunks, graph_service, vector_store))

    return lines, all_docs[:top_k]


async def _fetch_chunks_for_neighbors(
    neighbors: list[dict],
    graph_service: "GraphService",
    subject: str,
    vector_store: "K12VectorStore | None" = None,
) -> list[dict]:
    """对邻居列表查询对应的 chunk 原文"""
    docs = []
    for n in neighbors:
        if n.get("node_type") == "DocumentChunk":
            continue
        chunks = graph_service.graph_store.get_chunks_by_kp_name(
            n["name"], subject=subject, limit=2
        )
        docs.extend(await _chunks_to_docs(chunks, graph_service, vector_store))
    return docs


async def _chunks_to_docs(
    chunks: list[dict],
    graph_service: "GraphService",
    vector_store: "K12VectorStore | None" = None,
) -> list[dict]:
    """将 chunk 信息转换为 doc 格式"""
    results = []
    for chunk in chunks:
        uuid = chunk.get("source_chunk_uuid", "")
        if not uuid:
            continue
        try:
            vs = vector_store or K12VectorStore()
            hits = vs.milvus_client.query(
                collection_name="k12_knowledge_base",
                filter=f"doc_id != ''",
                output_fields=["id", "chunk_text", "doc_id", "subject", "grade", "chapter", "knowledge_point"],
                limit=3,
            )
            for hit in hits:
                if hit.get("knowledge_point") == chunk.get("kp_name", ""):
                    results.append({
                        "id": hit.get("id"),
                        "text": hit.get("chunk_text", ""),
                        "score": 0.85,
                        "doc_id": hit.get("doc_id", ""),
                        "subject": hit.get("subject", ""),
                        "grade": hit.get("grade", ""),
                        "chapter": hit.get("chapter", ""),
                        "knowledge_point": hit.get("knowledge_point", ""),
                        "_source": "graph",
                    })
        except Exception:
            pass
    return results
