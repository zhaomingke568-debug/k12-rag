"""检索节点：三路融合（dense + sparse + graph）

意图分类决定检索策略：
- fact    : dense + sparse 两路 RRF
- relation: graph（邻居扩展）+ dense + sparse 三路 RRF
- path    : graph（前置依赖链）+ dense + sparse
- summary : graph（章节子图）+ dense + sparse
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from config import settings
from core.vectorestore import K12VectorStore
from utils.logger import logger

if TYPE_CHECKING:
    from services.graph_service import GraphService

GRAPH_EDGE_TYPES_RELEVANT = ["RELATED_TO", "HAS_FORMULA", "HAS_CONCEPT", "TESTED_AS"]


def hybrid_retrieve(
    vector_store: K12VectorStore,
    query: str,
    complexity: str,
    subject: str | None = None,
    grade: str | None = None,
    graph_service: "GraphService | None" = None,
    intent: str = "fact",
    skip_graph: bool = False,
) -> list[dict]:
    """
    三路融合检索节点。

    Args:
        skip_graph: True 时强制跳过图检索，用于 graph_and_hybrid_node 场景
                    （图检索已单独执行，不需要在 hybrid_retrieve 内重复）
    """
    top_k_map = {"simple": 3, "medium": 5, "complex": 8}
    top_k = top_k_map.get(complexity, 5)
    logger.info(f"[检索] complexity={complexity}, intent={intent}, top_k={top_k}, skip_graph={skip_graph}")

    filter_str = vector_store._build_filter_str(subject, grade)

    # 基础两路
    dense_results = vector_store.dense_search(query, filter_str, top_k)
    sparse_results = vector_store.sparse_search(query, filter_str, top_k)
    logger.info(f"[检索] dense={len(dense_results)}, sparse={len(sparse_results)}")

    # 图检索（按意图，skip_graph=True 时跳过）
    graph_results: list[dict] = []
    if graph_service and graph_service.is_enabled() and not skip_graph:
        graph_results = _graph_retrieve(
            query=query,
            intent=intent,
            subject=subject or "",
            grade=grade or "",
            top_k=top_k,
            graph_service=graph_service,
            vector_store=vector_store,
        )
        logger.info(f"[检索] graph={len(graph_results)}")

    # 融合
    all_results = _three_way_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        graph_results=graph_results,
        intent=intent,
        top_k=top_k,
    )
    logger.info(f"[检索] 融合后最终 {len(all_results)} 条结果")
    for i, doc in enumerate(all_results):
        logger.debug(f"  [{i}] score={doc['score']:.4f} src={doc.get('_source','?')} "
                     f"text={doc['text'][:40]}...")
    return all_results


def _graph_retrieve(
    query: str,
    intent: str,
    subject: str,
    grade: str,
    top_k: int,
    graph_service: "GraphService",
    vector_store: K12VectorStore,
) -> list[dict]:
    """根据意图执行图检索"""
    if intent == "fact":
        return []
    if intent == "relation":
        return _graph_relation_search(query, subject, top_k, graph_service, vector_store)
    elif intent == "path":
        return _graph_path_search(query, subject, top_k, graph_service, vector_store)
    elif intent == "summary":
        return _graph_summary_search(query, subject, top_k, graph_service, vector_store)
    return []


def _extract_entities_from_query(query: str) -> list[str]:
    """从 query 中提取知识点/章节名称"""
    # 识别《》或""引用的完整名称
    quoted = re.findall(r'[《"]([^》"]+)[》"]', query)
    if quoted:
        return quoted

    # 识别学科术语模式
    patterns = [
        r'([一-龥]{2,8}定理)',
        r'([一-龥]{2,8}公式)',
        r'([一-龥]{2,8}法则)',
        r'([一-龥]{2,8}概念)',
        r'([一-龥]{2,8}问题)',
        r'([一-龥]{2,8}知识)',
        r'([一-龥]{2,8}(?:章|节))',
    ]
    entities = []
    for pat in patterns:
        found = re.findall(pat, query)
        entities.extend(found)

    seen = set()
    return [e for e in entities if not (e in seen or seen.add(e))]


def _graph_relation_search(
    query: str,
    subject: str,
    top_k: int,
    graph_service: "GraphService",
    vector_store: K12VectorStore,
) -> list[dict]:
    """关系型：实体识别 → 图邻居扩展 → chunk 补充"""
    entities = _extract_entities_from_query(query)
    if not entities:
        logger.debug(f"[GraphRelation] 未识别实体: {query[:30]}")
        return []

    logger.info(f"[GraphRelation] 识别实体: {entities}")
    kp_nodes = graph_service.graph_store.find_knowledge_points(entities, subject=subject)
    if not kp_nodes:
        return []

    results = []
    seen_ids: set = set()

    for kp in kp_nodes:
        neighbors = graph_service.graph_store.get_kp_neighbors(
            kp["uuid"],
            edge_types=GRAPH_EDGE_TYPES_RELEVANT,
            limit=5,
        )
        for neighbor in neighbors:
            if neighbor.get("node_type") == "DocumentChunk":
                continue
            chunks = graph_service.graph_store.get_chunks_by_kp_name(
                neighbor["name"], subject=subject, limit=2
            )
            for chunk_info in chunks:
                results.extend(_fetch_chunks_from_milvus(
                    chunk_info.get("source_chunk_uuid", ""),
                    neighbor["name"],
                    neighbor.get("edge_type", ""),
                    kp["name"],
                    seen_ids,
                    vector_store,
                ))

    return _dedup_and_truncate(results, top_k)


def _graph_path_search(
    query: str,
    subject: str,
    top_k: int,
    graph_service: "GraphService",
    vector_store: K12VectorStore,
) -> list[dict]:
    """路径型：查 PREREQUISITE_OF 依赖链 → chunk 补充"""
    entities = _extract_entities_from_query(query)
    if not entities:
        return []

    kp_nodes = graph_service.graph_store.find_knowledge_points(entities, subject=subject)
    if not kp_nodes:
        return []

    results = []
    seen_ids: set = set()

    for kp in kp_nodes:
        chains = graph_service.get_prerequisites(kp["uuid"], max_depth=5)
        for chain in chains:
            for chain_node in chain.get("chain_nodes", []):
                if chain_node.get("node_type") != "KnowledgePoint":
                    continue
                chunks = graph_service.graph_store.get_chunks_by_kp_name(
                    chain_node["name"], subject=subject, limit=2
                )
                for chunk_info in chunks:
                    results.extend(_fetch_chunks_from_milvus(
                        chunk_info.get("source_chunk_uuid", ""),
                        chain_node["name"],
                        "PREREQUISITE_OF",
                        kp["name"],
                        seen_ids,
                        vector_store,
                    ))

    return _dedup_and_truncate(results, top_k)


def _graph_summary_search(
    query: str,
    subject: str,
    top_k: int,
    graph_service: "GraphService",
    vector_store: K12VectorStore,
) -> list[dict]:
    """总结型：章节子图 → 收集所有知识点 chunk"""
    chapter_match = re.search(r'([一-龥]{2,10}(?:章|节))', query)
    if not chapter_match:
        logger.debug(f"[GraphSummary] 未识别章节: {query[:30]}")
        return []

    chapter_name = chapter_match.group(1)
    subgraph = graph_service.graph_store.get_chapter_subgraph(chapter_name, subject=subject)
    if not subgraph:
        return []

    kp_names: set = set()
    for row in subgraph:
        kp_names.add(row["kp_name"])
        for rel in row.get("relations", []):
            tgt = rel.get("target", "")
            if tgt:
                kp_names.add(tgt)

    results = []
    seen_ids: set = set()
    for kp_name in kp_names:
        chunks = graph_service.graph_store.get_chunks_by_kp_name(kp_name, subject=subject, limit=2)
        for chunk_info in chunks:
            results.extend(_fetch_chunks_from_milvus(
                chunk_info.get("source_chunk_uuid", ""),
                kp_name,
                "BELONGS_TO",
                chapter_name,
                seen_ids,
                vector_store,
            ))

    return _dedup_and_truncate(results, top_k)


def _fetch_chunks_from_milvus(
    source_uuid: str,
    kp_name: str,
    edge_type: str,
    source_kp: str,
    seen_ids: set,
    vector_store: K12VectorStore,
) -> list[dict]:
    """从 Milvus 查询 chunk 原文"""
    if not source_uuid:
        return []
    try:
        hits = vector_store.milvus_client.query(
            collection_name="k12_knowledge_base",
            filter=f"doc_id != ''",
            output_fields=["id", "chunk_text", "doc_id", "subject", "grade", "chapter", "knowledge_point"],
            limit=3,
        )
        results = []
        for hit in hits:
            hit_id = hit.get("id")
            if hit_id and hit_id not in seen_ids and hit.get("knowledge_point") == kp_name:
                seen_ids.add(hit_id)
                results.append({
                    "id": hit_id,
                    "text": hit.get("chunk_text", ""),
                    "score": 0.9,
                    "doc_id": hit.get("doc_id", ""),
                    "subject": hit.get("subject", ""),
                    "grade": hit.get("grade", ""),
                    "chapter": hit.get("chapter", ""),
                    "knowledge_point": hit.get("knowledge_point", ""),
                    "_source": "graph",
                    "_graph_edge_type": edge_type,
                    "_graph_kp": source_kp,
                })
        return results
    except Exception as e:
        logger.debug(f"[Graph] Milvus 查询失败: {e}")
        return []


def _dedup_and_truncate(results: list[dict], top_k: int) -> list[dict]:
    """去重 + 截断"""
    seen = set()
    deduped = []
    for r in results:
        if r["id"] not in seen:
            seen.add(r["id"])
            deduped.append(r)
    return deduped[:top_k]


def _three_way_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    graph_results: list[dict],
    intent: str,
    top_k: int,
) -> list[dict]:
    """加权 RRF 融合"""
    if not graph_results:
        return _rrf_fuse_two(dense_results, sparse_results, top_k)

    w = {"dense": 0.4, "sparse": 0.2, "graph": 0.4} if intent != "fact" else {"dense": 0.7, "sparse": 0.3, "graph": 0.0}

    from collections import defaultdict
    k = getattr(settings, "RRF_K", 60)
    score_map: dict = defaultdict(float)
    data_map: dict = {}

    for rank, doc in enumerate(dense_results):
        doc_id = doc["id"]
        score_map[doc_id] += w["dense"] * 1.0 / (k + rank + 1)
        data_map[doc_id] = doc

    for rank, doc in enumerate(sparse_results):
        doc_id = doc["id"]
        score_map[doc_id] += w["sparse"] * 1.0 / (k + rank + 1)
        if doc_id not in data_map:
            data_map[doc_id] = doc

    for rank, doc in enumerate(graph_results):
        doc_id = doc["id"]
        score_map[doc_id] += w["graph"] * 1.0 / (k + rank + 1)
        if doc_id not in data_map:
            data_map[doc_id] = doc

    scored = [(s, data_map[did]) for did, s in score_map.items() if did in data_map]
    scored.sort(key=lambda x: x[0], reverse=True)
    max_score = scored[0][0] if scored else 1

    return [{**doc, "score": round(s / max_score, 4)} for s, doc in scored[:top_k]]


def _rrf_fuse_two(
    dense_results: list[dict],
    sparse_results: list[dict],
    top_k: int,
) -> list[dict]:
    """两路 RRF 融合"""
    if not dense_results:
        return sparse_results[:top_k]
    if not sparse_results:
        return dense_results[:top_k]

    from collections import defaultdict
    k = getattr(settings, "RRF_K", 60)
    score_map: dict = defaultdict(float)
    data_map: dict = {}

    for rank, doc in enumerate(dense_results):
        score_map[doc["id"]] += 1.0 / (k + rank + 1)
        data_map[doc["id"]] = doc

    for rank, doc in enumerate(sparse_results):
        score_map[doc["id"]] += 1.0 / (k + rank + 1)
        if doc["id"] not in data_map:
            data_map[doc["id"]] = doc

    scored = [(s, data_map[did]) for did, s in score_map.items() if did in data_map]
    scored.sort(key=lambda x: x[0], reverse=True)
    max_score = scored[0][0] if scored else 1
    return [{**doc, "score": round(s / max_score, 4)} for s, doc in scored[:top_k]]
