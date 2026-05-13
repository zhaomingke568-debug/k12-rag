"""知识点管理服务：知识点层级树的 CRUD"""

from models.db_models import KnowledgePoint, get_session_maker
from services.graph_service import GraphService
from sqlalchemy import select
from utils.logger import logger


class KnowledgeService:
    """知识点管理服务"""

    async def create_knowledge_point(self, data: dict) -> dict:
        """创建知识点"""
        session_maker = get_session_maker()
        async with session_maker() as session:
            # 计算层级
            level = 0
            if data.get("parent_id"):
                parent = await session.get(KnowledgePoint, data["parent_id"])
                if parent:
                    level = parent.level + 1

            kp = KnowledgePoint(
                name=data["name"],
                subject=data["subject"],
                parent_id=data.get("parent_id"),
                level=level,
                description=data.get("description", ""),
                sort_order=data.get("sort_order", 0),
            )
            session.add(kp)
            await session.commit()
            await session.refresh(kp)
            logger.info(f"知识点已创建: {kp.name} (subject={kp.subject}, level={kp.level})")
            return {
                "id": kp.id,
                "name": kp.name,
                "subject": kp.subject,
                "parent_id": kp.parent_id,
                "level": kp.level,
                "description": kp.description,
            }

    async def get_knowledge_tree(self, subject: str | None = None) -> list[dict]:
        """获取知识点树（支持按学科过滤）"""
        session_maker = get_session_maker()
        async with session_maker() as session:
            query = select(KnowledgePoint).order_by(KnowledgePoint.sort_order)
            if subject:
                query = query.where(KnowledgePoint.subject == subject)
            result = await session.execute(query)
            all_kps = result.scalars().all()

        # 构建树形结构
        kp_map = {}
        for kp in all_kps:
            kp_map[kp.id] = {
                "id": kp.id,
                "name": kp.name,
                "subject": kp.subject,
                "parent_id": kp.parent_id,
                "level": kp.level,
                "description": kp.description,
                "children": [],
            }

        tree = []
        for kp_id, node in kp_map.items():
            if node["parent_id"] and node["parent_id"] in kp_map:
                kp_map[node["parent_id"]]["children"].append(node)
            else:
                tree.append(node)

        return tree

    async def delete_knowledge_point(self, kp_id: str) -> bool:
        """删除知识点"""
        session_maker = get_session_maker()
        async with session_maker() as session:
            kp = await session.get(KnowledgePoint, kp_id)
            if not kp:
                return False
            await session.delete(kp)
            await session.commit()
            logger.info(f"知识点已删除: {kp_id}")
            return True

    async def get_knowledge_point_graph_context(self, kp_id: str) -> dict:
        """获取知识点的图谱上下文（前置依赖链、相关知识点、公式、概念、题型）

        通过 name + subject 在 Neo4j 中匹配对应节点（名称匹配，非 UUID）。
        Neo4j 不可用时优雅降级，返回 found_in_graph=False。
        """
        session_maker = get_session_maker()
        async with session_maker() as session:
            kp = await session.get(KnowledgePoint, kp_id)
            if not kp:
                return {"code": 1, "message": "知识点不存在"}

        try:
            graph_service = GraphService()
            if not graph_service.is_enabled():
                return {
                    "code": 0,
                    "data": {
                        "kp_id": kp_id,
                        "kp_name": kp.name,
                        "found_in_graph": False,
                        "prerequisites": [],
                        "related_kps": [],
                        "concepts": [],
                        "formulas": [],
                        "question_types": [],
                    }
                }

            # 通过名称在 Neo4j 中查找对应节点
            neo4j_node = graph_service.graph_store.find_by_name(
                kp.name, "KnowledgePoint", kp.subject
            )
            if not neo4j_node:
                return {
                    "code": 0,
                    "data": {
                        "kp_id": kp_id,
                        "kp_name": kp.name,
                        "found_in_graph": False,
                        "prerequisites": [],
                        "related_kps": [],
                        "concepts": [],
                        "formulas": [],
                        "question_types": [],
                    }
                }

            # 获取完整上下文
            context = graph_service.get_knowledge_context(neo4j_node["uuid"])
            return {
                "code": 0,
                "data": {
                    "kp_id": kp_id,
                    "kp_name": kp.name,
                    "neo4j_uuid": neo4j_node["uuid"],
                    "found_in_graph": True,
                    "prerequisites": context.get("prerequisites", []),
                    "related_kps": context.get("related_kps", []),
                    "concepts": context.get("concepts", []),
                    "formulas": context.get("formulas", []),
                    "question_types": context.get("question_types", []),
                }
            }
        except Exception as e:
            logger.warning(f"获取图谱上下文失败: {e}")
            return {
                "code": 0,
                "data": {
                    "kp_id": kp_id,
                    "kp_name": kp.name,
                    "found_in_graph": False,
                    "prerequisites": [],
                    "related_kps": [],
                    "concepts": [],
                    "formulas": [],
                    "question_types": [],
                }
            }

    async def get_knowledge_point_hints(self, kp_id: str) -> dict:
        """获取单个知识点的图谱提示信息（轻量级探测）"""
        session_maker = get_session_maker()
        async with session_maker() as session:
            kp = await session.get(KnowledgePoint, kp_id)
            if not kp:
                return {"code": 1, "message": "知识点不存在"}

        try:
            graph_service = GraphService()
            if not graph_service.is_enabled():
                return {
                    "code": 0,
                    "data": {
                        "kp_id": kp_id,
                        "found_in_graph": False,
                        "has_prerequisites": False,
                        "has_related": False,
                        "has_concepts": False,
                        "has_formulas": False,
                        "has_question_types": False,
                    }
                }

            # 通过名称在 Neo4j 中查找对应节点
            neo4j_node = graph_service.graph_store.find_by_name(
                kp.name, "KnowledgePoint", kp.subject
            )
            if not neo4j_node:
                return {
                    "code": 0,
                    "data": {
                        "kp_id": kp_id,
                        "found_in_graph": False,
                        "has_prerequisites": False,
                        "has_related": False,
                        "has_concepts": False,
                        "has_formulas": False,
                        "has_question_types": False,
                    }
                }

            # 轻量探测：检查各类型邻居是否存在
            neighbors = graph_service.graph_store.get_neighbors(
                neo4j_node["uuid"], direction="out"
            )
            hints = {
                "kp_id": kp_id,
                "found_in_graph": True,
                "has_prerequisites": False,
                "has_related": False,
                "has_concepts": False,
                "has_formulas": False,
                "has_question_types": False,
            }
            for n in neighbors:
                edge_type = n.get("edge_type", "")
                node_type = n.get("node_type", "")
                if edge_type == "PREREQUISITE_OF":
                    hints["has_prerequisites"] = True
                elif edge_type == "RELATED_TO":
                    hints["has_related"] = True
                if node_type == "Concept":
                    hints["has_concepts"] = True
                elif node_type == "Formula":
                    hints["has_formulas"] = True
                elif node_type == "QuestionType":
                    hints["has_question_types"] = True

            return {"code": 0, "data": hints}
        except Exception as e:
            logger.warning(f"获取图谱提示失败: {e}")
            return {
                "code": 0,
                "data": {
                    "kp_id": kp_id,
                    "found_in_graph": False,
                    "has_prerequisites": False,
                    "has_related": False,
                    "has_concepts": False,
                    "has_formulas": False,
                    "has_question_types": False,
                }
            }
