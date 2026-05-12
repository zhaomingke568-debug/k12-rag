"""知识图谱 Pydantic Schemas — 节点和边的类型定义"""

from __future__ import annotations

from enum import Enum
from typing import Annotated
from pydantic import BaseModel, Field, ConfigDict


# ======================================================================
# 节点类型枚举
# ======================================================================

class NodeType(str, Enum):
    SUBJECT = "Subject"           # 学科，如数学、语文、英语
    CHAPTER = "Chapter"           # 章节
    KNOWLEDGE_POINT = "KnowledgePoint"  # 知识点
    CONCEPT = "Concept"           # 概念
    FORMULA = "Formula"           # 公式
    QUESTION_TYPE = "QuestionType"  # 题型
    DOCUMENT_CHUNK = "DocumentChunk"  # 原始文本片段


# ======================================================================
# 边类型枚举
# ======================================================================

class EdgeType(str, Enum):
    BELONGS_TO = "BELONGS_TO"       # 知识点属于章节
    HAS_CONCEPT = "HAS_CONCEPT"    # 知识点包含某概念
    HAS_FORMULA = "HAS_FORMULA"    # 知识点对应某公式
    PREREQUISITE_OF = "PREREQUISITE_OF"  # 前置知识
    RELATED_TO = "RELATED_TO"       # 相关知识点
    APPEARS_IN = "APPEARS_IN"      # 知识点出现在某 chunk
    TESTED_AS = "TESTED_AS"        # 知识点常见题型


# ======================================================================
# 基础节点模型
# ======================================================================

class GraphNode(BaseModel):
    """图谱节点基类"""
    model_config = ConfigDict(populate_by_name=True)

    id: str | None = Field(None, description="Neo4j 内部 ID（创建后返回）")
    uuid: str = Field(default_factory=lambda: __import__("uuid").struuid()),
    name: str = Field(..., description="节点名称，如「勾股定理」「七年级上册」")
    node_type: NodeType = Field(..., description="节点类型")
    subject: str = Field(default="", description="所属学科")
    grade: str = Field(default="", description="适用年级")
    properties: dict = Field(default_factory=dict, description="额外属性（JSON）")

    def to_cypher_params(self) -> dict:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "node_type": self.node_type.value,
            "subject": self.subject,
            "grade": self.grade,
            "properties": self.properties,
        }


# ======================================================================
# 各类节点模型（带类型特定字段）
# ======================================================================

class SubjectNode(GraphNode):
    node_type: NodeType = NodeType.SUBJECT
    properties: dict = Field(default_factory=dict)


class ChapterNode(GraphNode):
    node_type: NodeType = NodeType.CHAPTER
    chapter_index: int = Field(default=0, description="章节顺序编号")


class KnowledgePointNode(GraphNode):
    node_type: NodeType = NodeType.KNOWLEDGE_POINT
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0, description="难度系数 0~1")
    importance: float = Field(default=0.5, ge=0.0, le=1.0, description="重要程度 0~1")
    description: str = Field(default="", description="知识点简述")


class ConceptNode(GraphNode):
    node_type: NodeType = NodeType.CONCEPT
    definition: str = Field(default="", description="概念定义")


class FormulaNode(GraphNode):
    node_type: NodeType = NodeType.FORMULA
    latex: str = Field(default="", description="LaTeX 公式")
    description: str = Field(default="", description="公式说明")


class QuestionTypeNode(GraphNode):
    node_type: NodeType = NodeType.QUESTION_TYPE
    typical_examples: list[str] = Field(default_factory=list, description="典型例题")


class DocumentChunkNode(GraphNode):
    node_type: NodeType = NodeType.DOCUMENT_CHUNK
    chunk_index: int = Field(default=0, description="在文档中的顺序")
    doc_id: str = Field(default="", description="所属文档 ID")


# ======================================================================
# 边模型
# ======================================================================

class GraphEdge(BaseModel):
    """图谱边（关系）"""
    model_config = ConfigDict(populate_by_name=True)

    id: str | None = Field(None, description="Neo4j 内部 ID")
    source_uuid: str = Field(..., description="源节点 UUID")
    target_uuid: str = Field(..., description="目标节点 UUID")
    edge_type: EdgeType = Field(..., description="关系类型")
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="关系权重")
    properties: dict = Field(default_factory=dict, description="额外属性")

    def to_cypher_params(self) -> dict:
        return {
            "source_uuid": self.source_uuid,
            "target_uuid": self.source_uuid,
            "edge_type": self.edge_type.value,
            "weight": self.weight,
            "properties": self.properties,
        }


# ======================================================================
# LLM 抽取结果（入仓时由 LLM 生成）
# ======================================================================

class ExtractedNode(BaseModel):
    """LLM 从 chunk 中抽取的单个节点"""
    name: str
    node_type: NodeType
    properties: dict = Field(default_factory=dict)


class ExtractedEdge(BaseModel):
    """LLM 从 chunk 中抽取的单个关系"""
    source_name: str  # 源节点名称（待匹配）
    target_name: str  # 目标节点名称（待匹配）
    edge_type: EdgeType
    weight: float = 1.0


class ChunkExtractionResult(BaseModel):
    """LLM 对单个 chunk 的抽取结果"""
    nodes: list[ExtractedNode] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="抽取置信度")


# ======================================================================
# 图谱查询结果
# ======================================================================

class SubgraphResult(BaseModel):
    """子树查询结果"""
    nodes: list[dict] = Field(default_factory=list)
    edges: list[dict] = Field(default_factory=list)


class PathResult(BaseModel):
    """路径查询结果"""
    paths: list[list[dict]] = Field(default_factory=list)
    total: int = 0
