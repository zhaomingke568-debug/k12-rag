"""Neo4j 图数据库连接管理

提供连接池、Session 工厂和基础 CRUD 操作。
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from config import settings
from utils.logger import logger

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Neo4j 驱动延迟导入（避免未安装时炸裂）
# ---------------------------------------------------------------------------
_neo4j = None
_driver = None


def _get_neo4j():
    global _neo4j
    if _neo4j is None:
        try:
            from neo4j import GraphDatabase as _neo4j
        except ImportError:
            raise ImportError(
                "neo4j 驱动未安装，请运行: pip install neo4j"
            )
    return _neo4j


# ---------------------------------------------------------------------------
# 连接管理
# ---------------------------------------------------------------------------

class Neo4jConnectionManager:
    """Neo4j 连接管理器（单例）"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        uri = getattr(settings, "NEO4J_URI", "bolt://localhost:7687")
        user = getattr(settings, "NEO4J_USER", "neo4j")
        password = getattr(settings, "NEO4J_PASSWORD", "password")
        database = getattr(settings, "NEO4J_DATABASE", "neo4j")

        logger.info(f"初始化 Neo4j 连接: {uri} @ {database}")
        neo4j = _get_neo4j()
        self._driver = neo4j.driver(uri, auth=(user, password))
        self._database = database
        self._initialized = True
        logger.info("Neo4j 连接就绪")

    def close(self):
        if self._driver:
            self._driver.close()
            logger.info("Neo4j 连接已关闭")

    # ------------------------------------------------------------------
    # Session 上下文管理器
    # ------------------------------------------------------------------
    def session(self, **kwargs):
        """返回 Neo4j Session（上下文管理器，自动关闭）"""
        return self._driver.session(database=self._database, **kwargs)

    def execute_query(
        self,
        cypher: str,
        params: dict | None = None,
        write: bool = False,
    ) -> list[dict]:
        """执行 Cypher 查询，返回记录列表

        Args:
            cypher: Cypher 查询语句
            params: 查询参数
            write: True = 写事务, False = 读事务
        """
        params = params or {}
        logger.debug(f"Cypher [{'W' if write else 'R'}]: {cypher[:100]}...")
        with self.session() as session:
            if write:
                result = session.run(cypher, parameters=params)
            else:
                result = session.run(cypher, parameters=params)
            return [dict(record) for record in result]

    def execute_write(
        self,
        cypher: str,
        params: dict | None = None,
    ) -> list[dict]:
        return self.execute_query(cypher, params=params, write=True)


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------
_graph_manager: Neo4jConnectionManager | None = None


def get_graph_manager() -> Neo4jConnectionManager:
    global _graph_manager
    if _graph_manager is None:
        _graph_manager = Neo4jConnectionManager()
    return _graph_manager


def close_graph_manager():
    global _graph_manager
    if _graph_manager:
        _graph_manager.close()
        _graph_manager = None


# ---------------------------------------------------------------------------
# 图谱基础操作
# ---------------------------------------------------------------------------

def _make_edge_id(source_uuid: str, edge_type: str, target_uuid: str) -> str:
    """生成边的唯一 ID（hash）"""
    raw = f"{source_uuid}:{edge_type}:{target_uuid}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class GraphStore:
    """图谱存储操作类"""

    def __init__(self, manager: Neo4jConnectionManager | None = None):
        self._manager = manager or get_graph_manager()

    # ------------------------------------------------------------------
    # 节点操作
    # ------------------------------------------------------------------
    def create_node(
        self,
        uuid: str,
        name: str,
        node_type: str,
        subject: str = "",
        grade: str = "",
        properties: dict | None = None,
    ) -> dict | None:
        """创建或更新节点（MERGE）"""
        cypher = f"""
        MERGE (n:{node_type} {{uuid: $uuid}})
        SET n.name = $name,
            n.subject = $subject,
            n.grade = $grade,
            n += $properties
        RETURN n.uuid as uuid, n.name as name, n.node_type as node_type
        """
        params = {
            "uuid": uuid,
            "name": name,
            "subject": subject,
            "grade": grade,
            "properties": properties or {},
        }
        results = self._manager.execute_write(cypher, params)
        return results[0] if results else None

    def get_node(self, uuid: str) -> dict | None:
        """按 UUID 获取节点"""
        cypher = """
        MATCH (n) WHERE n.uuid = $uuid
        RETURN n.uuid as uuid, n.name as name, labels(n)[0] as node_type,
               n.subject as subject, n.grade as grade, n
        """
        results = self._manager.execute_query(cypher, {"uuid": uuid})
        return results[0] if results else None

    def find_by_name(
        self,
        name: str,
        node_type: str,
        subject: str = "",
    ) -> dict | None:
        """按标准化名称和类型查找节点（用于跨 chunk 去重）

        使用 name 前缀匹配（允许 LLM 输出名称有细微差异）
        """
        cypher = f"""
        MATCH (n:{node_type})
        WHERE n.name = $name
          AND ($subject = '' OR n.subject = $subject)
        RETURN n.uuid as uuid, n.name as name, labels(n)[0] as node_type,
               n.subject as subject, n.grade as grade
        LIMIT 1
        """
        results = self._manager.execute_query(cypher, {"name": name, "subject": subject})
        return results[0] if results else None

    def find_nodes(
        self,
        node_type: str,
        subject: str = "",
        grade: str = "",
        limit: int = 50,
    ) -> list[dict]:
        """按类型/学科/年级查找节点"""
        cypher = f"""
        MATCH (n:{node_type})
        WHERE n.subject = $subject
          AND ($grade = '' OR n.grade = $grade)
        RETURN n.uuid as uuid, n.name as name, n.subject as subject,
               n.grade as grade, n
        LIMIT $limit
        """
        params = {"subject": subject, "grade": grade, "limit": limit}
        return self._manager.execute_query(cypher, params)

    def delete_node(self, uuid: str) -> bool:
        """删除节点及其所有关系"""
        cypher = """
        MATCH (n {uuid: $uuid})
        DETACH DELETE n
        """
        self._manager.execute_write(cypher, {"uuid": uuid})
        return True

    # ------------------------------------------------------------------
    # 边操作
    # ------------------------------------------------------------------
    def create_edge(
        self,
        source_uuid: str,
        target_uuid: str,
        edge_type: str,
        weight: float = 1.0,
        properties: dict | None = None,
    ) -> dict | None:
        """创建或更新边（MERGE）"""
        edge_id = _make_edge_id(source_uuid, edge_type, target_uuid)
        cypher = f"""
        MATCH (s) WHERE s.uuid = $source_uuid
        MATCH (t) WHERE t.uuid = $target_uuid
        MERGE (s)-[r:{edge_type}]->(t)
        SET r.weight = $weight,
            r.uuid = $edge_id,
            r += $properties
        RETURN r.uuid as id, s.uuid as source_uuid, t.uuid as target_uuid,
               type(r) as edge_type, r.weight as weight
        """
        params = {
            "source_uuid": source_uuid,
            "target_uuid": target_uuid,
            "weight": weight,
            "edge_id": edge_id,
            "properties": properties or {},
        }
        results = self._manager.execute_write(cypher, params)
        return results[0] if results else None

    def delete_edge(
        self,
        source_uuid: str,
        edge_type: str,
        target_uuid: str,
    ) -> bool:
        """删除指定边"""
        cypher = f"""
        MATCH (s {{uuid: $source_uuid}})-[r:{edge_type}]->(t {{uuid: $target_uuid}})
        DELETE r
        """
        self._manager.execute_write(cypher, {
            "source_uuid": source_uuid,
            "target_uuid": target_uuid,
        })
        return True

    # ------------------------------------------------------------------
    # 图谱查询
    # ------------------------------------------------------------------
    def get_neighbors(
        self,
        uuid: str,
        edge_types: list[str] | None = None,
        direction: str = "both",
    ) -> list[dict]:
        """获取节点的所有邻居

        Args:
            uuid: 节点 UUID
            edge_types: 过滤的关系类型（如 ["HAS_FORMULA", "RELATED_TO"]）
            direction: "out"=出边, "in"=入边, "both"=双向
        """
        if direction == "out":
            pattern = f"(n {{uuid: $uuid}})-[r{'{'+','.join(edge_types)+'}' if edge_types else ''}]->(m)"
        elif direction == "in":
            pattern = f"(m)-[r{'{'+','.join(edge_types)+'}' if edge_types else ''}]->(n {{uuid: $uuid}})"
        else:
            pattern = f"(n {{uuid: $uuid}})-[r{'{'+','.join(edge_types)+'}' if edge_types else ''}]-(m)"

        cypher = f"""
        MATCH (n {{uuid: $uuid}})-[r]-(m)
        RETURN m.uuid as uuid, m.name as name, labels(m)[0] as node_type,
               type(r) as edge_type, r.weight as weight, r.properties as properties
        """
        params = {"uuid": uuid}
        return self._manager.execute_query(cypher, params)

    def get_prerequisites(self, kp_uuid: str, max_depth: int = 5) -> list[dict]:
        """获取知识点的所有前置依赖（递归）"""
        cypher = f"""
        MATCH path = (kp {{uuid: $uuid}})-[:PREREQUISITE_OF*1..{max_depth}]->(dep)
        WITH path, [n IN nodes(path) | {{
            uuid: n.uuid,
            name: n.name,
            node_type: labels(n)[0],
            subject: n.subject,
            grade: n.grade
        }}] as chain_nodes,
        [r IN rels(path) | type(r)] as edge_types
        RETURN chain_nodes, edge_types, length(path) as depth
        ORDER BY depth
        """
        params = {"uuid": kp_uuid}
        return self._manager.execute_query(cypher, params)

    def get_subgraph(
        self,
        subject: str,
        node_types: list[str] | None = None,
        edge_types: list[str] | None = None,
        limit: int = 200,
    ) -> dict:
        """获取指定学科的子图（用于可视化）"""
        type_filter = (
            f"WHERE n.node_type IN {node_types}"
            if node_types
            else ""
        )
        cypher = f"""
        MATCH (n)-[r]-(m)
        WHERE n.subject = $subject {type_filter}
        RETURN n.uuid as source_uuid, n.name as source_name,
               labels(n)[0] as source_type,
               type(r) as edge_type,
               m.uuid as target_uuid, m.name as target_name,
               labels(m)[0] as target_type,
               r.weight as weight
        LIMIT $limit
        """
        params = {"subject": subject, "limit": limit}
        edges = self._manager.execute_query(cypher, params)

        # 去重构建节点列表
        node_map = {}
        for e in edges:
            for node_key in ["source", "target"]:
                key = f"{node_key}_uuid"
                if e[key] not in node_map:
                    node_map[e[key]] = {
                        "uuid": e[key],
                        "name": e[f"{node_key}_name"],
                        "node_type": e[f"{node_key}_type"],
                    }

        return {
            "nodes": list(node_map.values()),
            "edges": [
                {
                    "source": e["source_uuid"],
                    "target": e["target_uuid"],
                    "edge_type": e["edge_type"],
                    "weight": e.get("weight", 1.0),
                }
                for e in edges
            ],
        }

    def find_paths(
        self,
        source_uuid: str,
        target_uuid: str,
        edge_types: list[str] | None = None,
        max_depth: int = 4,
    ) -> list[dict]:
        """查询两节点间的所有路径"""
        rel_pattern = (
            f"[r:{':|:'.join(edge_types)}]"
            if edge_types
            else "[r]"
        )
        cypher = f"""
        MATCH path = (s {{uuid: $source_uuid}})-{rel_pattern}*1..{max_depth}-(t {{uuid: $target_uuid}})
        RETURN [n IN nodes(path) | {{
            uuid: n.uuid,
            name: n.name,
            node_type: labels(n)[0]
        }}] as path_nodes,
        [r IN rels(path) | type(r)] as path_edge_types,
        length(path) as path_length
        ORDER BY path_length
        LIMIT 20
        """
        params = {"source_uuid": source_uuid, "target_uuid": target_uuid}
        return self._manager.execute_query(cypher, params)

    # ------------------------------------------------------------------
    # 图检索方法（供三路融合使用）
    # ------------------------------------------------------------------

    def find_knowledge_points(self, names: list[str], subject: str = "") -> list[dict]:
        """根据名称列表查找 KnowledgePoint 节点（实体识别）

        用于：从 query 中识别实体 → 找到图中对应节点

        Returns:
            list of {"uuid", "name", "node_type", "subject", "grade"}
        """
        if not names:
            return []
        cypher = """
        MATCH (n:KnowledgePoint)
        WHERE n.name IN $names
          AND ($subject = '' OR n.subject = $subject)
        RETURN n.uuid as uuid, n.name as name, labels(n)[0] as node_type,
               n.subject as subject, n.grade as grade
        """
        params = {"names": names, "subject": subject}
        return self._manager.execute_query(cypher, params)

    def get_kp_neighbors(
        self,
        kp_uuid: str,
        edge_types: list[str],
        limit: int = 5,
    ) -> list[dict]:
        """获取知识点的指定类型邻居（出边）

        用于 relation/path 查询：获取 RELATED_TO、PREREQUISITE_OF、HAS_FORMULA 等邻居
        """
        rel_pattern = ":|:".join(edge_types)
        cypher = f"""
        MATCH (kp {{uuid: $uuid}})-[r:{rel_pattern}]->(neighbor)
        RETURN neighbor.uuid as uuid, neighbor.name as name,
               labels(neighbor)[0] as node_type,
               type(r) as edge_type, r.weight as weight,
               neighbor.properties as properties
        LIMIT $limit
        """
        params = {"uuid": kp_uuid, "limit": limit}
        return self._manager.execute_query(cypher, params)

    def get_chunks_by_kp_name(
        self,
        kp_name: str,
        subject: str = "",
        limit: int = 3,
    ) -> list[dict]:
        """根据知识点名称查找关联的 DocumentChunk 节点及其 APPEARS_IN 边

        用于：找到知识点对应的原始 chunk 文本
        """
        cypher = """
        MATCH (kp:KnowledgePoint {name: $kp_name})-[:APPEARS_IN]->(chunk:DocumentChunk)
        WHERE $subject = '' OR chunk.subject = $subject
        RETURN chunk.uuid as chunk_uuid, chunk.name as chunk_name,
               chunk.properties.chunk_uuid as source_chunk_uuid,
               $kp_name as kp_name
        LIMIT $limit
        """
        params = {"kp_name": kp_name, "subject": subject, "limit": limit}
        return self._manager.execute_query(cypher, params)

    def get_chapter_subgraph(
        self,
        chapter_name: str,
        subject: str = "",
        limit: int = 50,
    ) -> dict:
        """获取章节下所有知识点及其关系（用于 summary 查询）

        1. 找到 Chapter 节点
        2. 通过 BELONGS_TO 找到所有知识点
        3. 查每条知识点的 RELATED_TO/PREREQUISITE_OF/HAS_FORMULA 边
        """
        cypher = """
        MATCH (ch:Chapter {name: $chapter_name})
        WHERE $subject = '' OR ch.subject = $subject
        MATCH (kp:KnowledgePoint)-[:BELONGS_TO]->(ch)
        OPTIONAL MATCH (kp)-[r]->(related)
        WHERE labels(related)[0] IN ['KnowledgePoint', 'Concept', 'Formula', 'QuestionType']
        RETURN kp.uuid as kp_uuid, kp.name as kp_name,
               [r IN collect(r) | {edge_type: type(r), target: related.name, target_type: labels(related)[0]}] as relations
        LIMIT $limit
        """
        params = {"chapter_name": chapter_name, "subject": subject, "limit": limit}
        return self._manager.execute_query(cypher, params)
