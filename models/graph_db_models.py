"""知识图谱 Neo4j 数据模型 — 节点表、边表结构定义"""

from sqlalchemy import (
    Column, String, Integer, Float, Text, JSON, DateTime, Index, UniqueConstraint,
    Enum as SAEnum,
)
from sqlalchemy.orm import DeclarativeBase

from models.graph_schemas import NodeType, EdgeType


class Base(DeclarativeBase):
    pass


# ======================================================================
# 节点表（作为 Neo4j 的旁路备份/索引，也可独立使用）
# 注意：Neo4j 是主库，这里仅作索引加速和旁路查询用
# ======================================================================

class GraphNodeRecord(Base):
    """图谱节点记录（Neo4j 备份 + SQLite 索引）"""
    __tablename__ = "graph_nodes"

    uuid = Column(String(64), primary_key=True)
    name = Column(String(256), nullable=False, index=True)
    node_type = Column(SAEnum(NodeType), nullable=False, index=True)
    subject = Column(String(32), default="", index=True)
    grade = Column(String(32), default="", index=True)
    properties = Column(JSON, default=dict)

    # 冗余字段（便于 SQL 查询）
    difficulty = Column(Float, default=0.5)
    importance = Column(Float, default=0.5)

    created_at = Column(DateTime, default=None)
    updated_at = Column(DateTime, default=None)

    __table_args__ = (
        Index("idx_node_type_subject", "node_type", "subject"),
        Index("idx_node_subject_grade", "subject", "grade"),
    )


# ======================================================================
# 边表（作为 Neo4j 的旁路备份/索引）
# ======================================================================

class GraphEdgeRecord(Base):
    """图谱边记录（Neo4j 备份 + SQLite 索引）"""
    __tablename__ = "graph_edges"

    id = Column(String(64), primary_key=True)  # source_uuid + edge_type + target_uuid 的 hash
    source_uuid = Column(String(64), nullable=False, index=True)
    target_uuid = Column(String(64), nullable=False, index=True)
    edge_type = Column(SAEnum(EdgeType), nullable=False, index=True)
    weight = Column(Float, default=1.0)
    properties = Column(JSON, default=dict)

    created_at = Column(DateTime, default=None)

    __table_args__ = (
        Index("idx_edge_type", "edge_type"),
        UniqueConstraint("source_uuid", "edge_type", "target_uuid", name="uq_edge"),
    )


# ======================================================================
# Neo4j Cypher 查询模板
# ======================================================================

class CypherTemplates:
    """常用 Cypher 查询模板"""

    # 创建节点（MERGE 带唯一约束）
    CREATE_NODE = """
    MERGE (n:$node_type {uuid: $uuid})
    SET n.name = $name,
        n.subject = $subject,
        n.grade = $grade,
        n += $properties
    RETURN n
    """

    # 创建边
    CREATE_EDGE = """
    MATCH (s {uuid: $source_uuid})
    MATCH (t {uuid: $target_uuid})
    MERGE (s)-[r:$edge_type]->(t)
    SET r.weight = $weight,
        r += $properties
    RETURN r
    """

    # 按类型和属性查询节点
    FIND_NODES = """
    MATCH (n:$node_type)
    WHERE n.subject = $subject
      AND ($grade = '' OR n.grade = $grade)
    RETURN n.uuid, n.name, n.grade, n.properties
    LIMIT $limit
    """

    # 获取节点的所有邻居
    GET_NEIGHBORS = """
    MATCH (n {uuid: $uuid})-[r]-(m)
    RETURN m.uuid, m.name, m.node_type, type(r) as edge_type,
           r.weight, r.properties
    """

    # 获取知识点的前置依赖链（递归）
    GET_PREREQUISITES = """
    MATCH path = (kp {uuid: $uuid})-[:PREREQUISITE_OF*1..5]->(dep)
    RETURN [n IN nodes(path) | {uuid: n.uuid, name: n.name, node_type: n.node_type}] as chain,
           length(path) as depth
    ORDER BY depth
    """

    # 两节点间路径（限深）
    FIND_PATHS = """
    MATCH path = (s {uuid: $source_uuid})-[:$edge_types*1..$max_depth]-(t {uuid: $target_uuid})
    RETURN path,
           [n IN nodes(path) | n.uuid] as node_uuids,
           [r IN rels(path) | type(r)] as edge_types,
           length(path) as path_length
    ORDER BY path_length
    LIMIT 10
    """

    # 按学科获取子图（限定范围）
    GET_SUBGRAPH_BY_SUBJECT = """
    MATCH (n)-[r]-(m)
    WHERE n.subject = $subject AND n.node_type = $node_type
    RETURN n, r, m
    LIMIT $limit
    """
