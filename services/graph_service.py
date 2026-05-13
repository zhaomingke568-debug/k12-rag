"""知识图谱服务 — 图谱构建和查询

职责：
  1. build_from_chunks(): 文档入仓时调用，批量抽取 + 插入 Neo4j
  2. query_subgraph(): 按学科/年级查询子图
  3. get_prerequisites(): 获取知识点前置依赖链
  4. get_related(): 获取相关知识点
  5. find_path(): 两节点间路径查询
  6. expand_retrieval(): 图谱增强检索（给 RAG 用）
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from config import settings
from core.graph_store import GraphStore, get_graph_manager
from ingestion.graph_builder import GraphBuilder
from models.graph_schemas import (
    ChunkExtractionResult,
    EdgeType,
    ExtractedEdge,
    ExtractedNode,
    NodeType,
)
from utils.logger import logger

logger = logging.getLogger(__name__)


class GraphService:
    """知识图谱业务服务"""

    def __init__(self):
        self._graph_store: GraphStore | None = None
        self._builder: GraphBuilder | None = None
        self._enabled = getattr(settings, "NEO4J_ENABLED", False)

    @property
    def graph_store(self) -> GraphStore:
        if self._graph_store is None:
            self._graph_store = GraphStore()
        return self._graph_store

    @property
    def builder(self) -> GraphBuilder:
        if self._builder is None:
            # 传入 graph_store 以支持跨 chunk 全局去重
            self._builder = GraphBuilder(graph_store=self.graph_store)
        return self._builder

    def is_enabled(self) -> bool:
        return self._enabled

    # ==================================================================
    # 图谱构建（文档入仓时调用）
    # ==================================================================

    async def build_from_chunks(
        self,
        chunks: list[dict],
        subject: str = "",
        grade: str = "",
    ) -> dict:
        """从 chunk 列表构建图谱

        完整流程（由 GraphBuilder.extract_and_insert 执行）：
          1. 批量 LLM 抽取（并发）
          2. 全局标准化 + 跨 chunk 去重
          3. 查询已存在节点（合并而非重建）
          4. 插入新节点和边

        Args:
            chunks: list of dict，每项包含 text, uuid, chunk_index, doc_id
            subject: 学科
            grade: 年级

        Returns:
            {"nodes_created": N, "nodes_merged": P, "edges_created": M,
             "chunks_processed": K, "total_entities": T}
        """
        if not self._enabled:
            logger.info("Neo4j 未启用，跳过图谱构建")
            return {"nodes_created": 0, "nodes_merged": 0, "edges_created": 0,
                    "chunks_processed": 0, "total_entities": 0}

        # 收集 doc_id
        doc_ids = list({c.get("doc_id", "") for c in chunks if c.get("doc_id")})
        doc_id = doc_ids[0] if doc_ids else ""

        try:
            return await self.builder.extract_and_insert(
                chunks=chunks,
                subject=subject,
                grade=grade,
                doc_id=doc_id,
            )
        except Exception as e:
            logger.error(f"图谱构建失败: {e}", exc_info=True)
            return {"nodes_created": 0, "nodes_merged": 0, "edges_created": 0,
                    "chunks_processed": 0, "total_entities": 0, "error": str(e)}

    # ==================================================================
    # 图谱查询
    # ==================================================================

    def query_subgraph(
        self,
        subject: str,
        node_types: list[str] | None = None,
        edge_types: list[str] | None = None,
        limit: int = 200,
    ) -> dict:
        """获取指定学科的子图（用于可视化）"""
        return self.graph_store.get_subgraph(
            subject=subject,
            node_types=node_types,
            edge_types=edge_types,
            limit=limit,
        )

    def query_by_subject_grade(
        self,
        subject: str,
        grade: str = "",
        node_type: str = "KnowledgePoint",
        limit: int = 50,
    ) -> list[dict]:
        """按学科/年级查询节点"""
        return self.graph_store.find_nodes(
            node_type=node_type,
            subject=subject,
            grade=grade,
            limit=limit,
        )

    def get_neighbors(
        self,
        node_uuid: str,
        edge_types: list[str] | None = None,
        direction: str = "both",
    ) -> list[dict]:
        """获取节点的邻居"""
        return self.graph_store.get_neighbors(
            uuid=node_uuid,
            edge_types=edge_types,
            direction=direction,
        )

    def get_prerequisites(
        self,
        kp_uuid: str,
        max_depth: int = 5,
    ) -> list[dict]:
        """获取知识点的完整前置依赖链"""
        return self.graph_store.get_prerequisites(kp_uuid, max_depth=max_depth)

    def find_path(
        self,
        source_uuid: str,
        target_uuid: str,
        edge_types: list[str] | None = None,
        max_depth: int = 4,
    ) -> list[dict]:
        """查询两节点间的所有路径"""
        return self.graph_store.find_paths(
            source_uuid=source_uuid,
            target_uuid=target_uuid,
            edge_types=edge_types,
            max_depth=max_depth,
        )

    # ==================================================================
    # RAG 检索增强
    # ==================================================================

    def expand_retrieval(
        self,
        kp_uuids: list[str],
        max_additional: int = 5,
    ) -> list[dict]:
        """根据已有知识点，扩展召回更多相关知识点（供 RAG retriever 使用）

        策略：通过 RELATED_TO 和 PREREQUISITE_OF 边，召回关联知识点
        """
        expanded = []
        for kp_uuid in kp_uuids:
            # 出边（related + prerequisite_of）
            neighbors = self.graph_store.get_neighbors(kp_uuid, direction="out")
            for n in neighbors[:max_additional]:
                n["source_uuid"] = kp_uuid
                expanded.append(n)
        return expanded

    def get_knowledge_context(
        self,
        kp_uuid: str,
    ) -> dict[str, Any]:
        """获取知识点的完整上下文（供 LLM 生成时使用）

        包含：知识点本身 + 前置依赖 + 相关概念 + 公式 + 常见题型
        """
        neighbors = self.graph_store.get_neighbors(kp_uuid)

        context = {
            "knowledge_point": None,
            "prerequisites": [],
            "related_kps": [],
            "concepts": [],
            "formulas": [],
            "question_types": [],
            "raw_neighbors": neighbors,
        }

        for n in neighbors:
            node_type = n.get("node_type", "")
            edge_type = n.get("edge_type", "")
            if node_type == "KnowledgePoint":
                if edge_type == "PREREQUISITE_OF":
                    context["prerequisites"].append(n)
                elif edge_type == "RELATED_TO":
                    context["related_kps"].append(n)
            elif node_type == "Concept":
                context["concepts"].append(n)
            elif node_type == "Formula":
                context["formulas"].append(n)
            elif node_type == "QuestionType":
                context["question_types"].append(n)

        return context

    # ==================================================================
    # 节点管理
    # ==================================================================

    def create_node(
        self,
        name: str,
        node_type: str,
        subject: str = "",
        grade: str = "",
        properties: dict | None = None,
    ) -> dict | None:
        """手动创建一个节点"""
        if not self._enabled:
            return None
        return self.graph_store.create_node(
            uuid=str(uuid.uuid4()),
            name=name,
            node_type=node_type,
            subject=subject,
            grade=grade,
            properties=properties,
        )

    def create_edge(
        self,
        source_uuid: str,
        target_uuid: str,
        edge_type: str,
        weight: float = 1.0,
    ) -> dict | None:
        """手动创建一条边"""
        if not self._enabled:
            return None
        return self.graph_store.create_edge(
            source_uuid=source_uuid,
            target_uuid=target_uuid,
            edge_type=edge_type,
            weight=weight,
        )

    def get_node(self, uuid: str) -> dict | None:
        """获取单个节点"""
        return self.graph_store.get_node(uuid)

    def delete_node(self, uuid: str) -> bool:
        """删除节点"""
        return self.graph_store.delete_node(uuid)
