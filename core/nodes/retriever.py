"""检索节点：根据查询复杂度执行不同深度和广度的混合检索，支持图谱增强"""

from typing import TYPE_CHECKING

from core.vectorestore import K12VectorStore
from utils.logger import logger

if TYPE_CHECKING:
    from services.graph_service import GraphService


def hybrid_retrieve(
    vector_store: K12VectorStore,
    query: str,
    complexity: str,
    subject: str | None = None,
    grade: str | None = None,
    graph_service: "GraphService | None" = None,
) -> list[dict]:
    """
    混合检索节点。

    根据查询复杂度调整检索策略：
    - simple: 只检索 top_k=3，提升速度
    - medium: 标准检索 top_k=5
    - complex: 扩大检索 top_k=8，获取更多上下文

    当 graph_service 提供时，支持图谱增强：
    - 优先通过知识点匹配扩展相关上下文
    - 补充 RELATED_TO / PREREQUISITE_OF 邻居节点的知识
    """
    top_k_map = {"simple": 3, "medium": 5, "complex": 8}
    top_k = top_k_map.get(complexity, 5)
    logger.info(f"检索节点: complexity={complexity}, top_k={top_k}")

    docs = vector_store.hybrid_search(
        query=query,
        subject=subject,
        grade=grade,
        top_k=top_k,
    )
    logger.info(f"检索完成，获取到 {len(docs)} 篇相关文档")
    for i, doc in enumerate(docs):
        logger.debug(f"  结果[{i}]: score={doc['score']:.4f}, source={doc.get('_source', '?')}, "
                     f"text={doc['text'][:60]}...")

    # ---- 图谱增强：当 graph_service 可用时，扩展相关知识上下文 ----
    if graph_service and graph_service.is_enabled() and docs:
        docs = _graph_expand(docs, vector_store, query, subject, grade, graph_service)

    return docs


def _graph_expand(
    initial_docs: list[dict],
    vector_store: K12VectorStore,
    query: str,
    subject: str | None,
    grade: str | None,
    graph_service: "GraphService",
) -> list[dict]:
    """利用知识图谱扩展检索结果

    策略：
    1. 从已检索到的 docs 中提取知识点 UUID（如有）
    2. 通过图谱的 RELATED_TO / PREREQUISITE_OF 边获取相关知识点
    3. 对相关知识点再执行一次向量检索，补充结果
    """
    if len(initial_docs) < 2:
        return initial_docs

    # 收集已有 doc 中的 knowledge_point_uuid（如果有）
    kp_uuids = [
        doc.get("knowledge_point_uuid")
        for doc in initial_docs
        if doc.get("knowledge_point_uuid")
    ]
    if not kp_uuids:
        return initial_docs

    # 从图谱扩展相关知识点
    expanded = graph_service.expand_retrieval(kp_uuids, max_additional=3)
    if not expanded:
        return initial_docs

    logger.info(f"图谱扩展: 从 {len(kp_uuids)} 个知识点扩展到 {len(expanded)} 个相关节点")

    # 对扩展节点中的 KnowledgePoint 再做向量检索
    extra_kp_names = [
        n["name"] for n in expanded
        if n.get("node_type") == "KnowledgePoint"
    ]
    extra_docs = []
    for kp_name in extra_kp_names[:3]:
        results = vector_store.hybrid_search(
            query=kp_name,
            subject=subject or "",
            grade=grade or "",
            top_k=2,
        )
        for r in results:
            r["_from_graph"] = True  # 标记来源
            r["_graph_edge_type"] = next(
                (n["edge_type"] for n in expanded if n["name"] == kp_name), ""
            )
        extra_docs.extend(results)

    # 合并去重（按 text 哈希）
    seen_texts: set[str] = {doc["text"] for doc in initial_docs}
    merged = list(initial_docs)
    for doc in extra_docs:
        if doc["text"] not in seen_texts:
            seen_texts.add(doc["text"])
            merged.append(doc)

    logger.info(f"图谱增强后: {len(initial_docs)} → {len(merged)} 篇文档")
    return merged
