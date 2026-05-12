"""图谱管理 API 路由"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Depends

from models.graph_schemas import NodeType, EdgeType, GraphNode, GraphEdge
from services.graph_service import GraphService
from utils.logger import logger

router = APIRouter(prefix="/api/v1/graph", tags=["图谱管理"])


# ---------------------------------------------------------------------------
# 依赖注入
# ---------------------------------------------------------------------------

_graph_service: GraphService | None = None


def get_graph_service() -> GraphService:
    global _graph_service
    if _graph_service is None:
        _graph_service = GraphService()
    return _graph_service


# ---------------------------------------------------------------------------
# 查询类接口
# ---------------------------------------------------------------------------

@router.get("/subject/{subject}")
async def get_subgraph_by_subject(
    subject: str,
    node_types: Annotated[str | None, Query(description="节点类型，逗号分隔")] = None,
    edge_types: Annotated[str | None, Query(description="边类型，逗号分隔")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    gs: GraphService = Depends(get_graph_service),
):
    """获取指定学科的子图（用于可视化）"""
    result = gs.query_subgraph(
        subject=subject,
        node_types=[t.strip() for t in node_types.split(",") if t.strip()] if node_types else None,
        edge_types=[t.strip() for t in edge_types.split(",") if t.strip()] if edge_types else None,
        limit=limit,
    )
    return {"code": 0, "data": result}


@router.get("/nodes")
async def list_nodes(
    subject: Annotated[str, Query(description="学科")],
    node_type: Annotated[str, Query(description="节点类型")],
    grade: Annotated[str, Query(description="年级")] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    gs: GraphService = Depends(get_graph_service),
):
    """按学科/年级查询节点"""
    nodes = gs.query_by_subject_grade(
        subject=subject,
        grade=grade,
        node_type=node_type,
        limit=limit,
    )
    return {"code": 0, "data": {"nodes": nodes, "count": len(nodes)}}


@router.get("/node/{uuid}")
async def get_node(
    uuid: str,
    gs: GraphService = Depends(get_graph_service),
):
    """根据 UUID 获取节点详情"""
    node = gs.get_node(uuid)
    if not node:
        raise HTTPException(404, "节点不存在")
    return {"code": 0, "data": node}


@router.get("/node/{uuid}/neighbors")
async def get_node_neighbors(
    uuid: str,
    edge_types: Annotated[str | None, Query(description="边类型过滤，逗号分隔")] = None,
    direction: Annotated[str, Query(description="方向: out/in/both")] = "both",
    gs: GraphService = Depends(get_graph_service),
):
    """获取节点的所有邻居"""
    neighbors = gs.get_neighbors(
        uuid=uuid,
        edge_types=[t.strip() for t in edge_types.split(",") if t.strip()] if edge_types else None,
        direction=direction,
    )
    return {"code": 0, "data": {"neighbors": neighbors, "count": len(neighbors)}}


@router.get("/prerequisites/{kp_uuid}")
async def get_kp_prerequisites(
    kp_uuid: str,
    max_depth: Annotated[int, Query(ge=1, le=10)] = 5,
    gs: GraphService = Depends(get_graph_service),
):
    """获取知识点的完整前置依赖链（递归）"""
    chains = gs.get_prerequisites(kp_uuid, max_depth=max_depth)
    return {"code": 0, "data": {"chains": chains, "count": len(chains)}}


@router.get("/path")
async def find_path(
    source_uuid: Annotated[str, Query(description="源节点 UUID")],
    target_uuid: Annotated[str, Query(description="目标节点 UUID")],
    edge_types: Annotated[str | None, Query(description="边类型过滤，逗号分隔")] = None,
    max_depth: Annotated[int, Query(ge=1, le=6)] = 4,
    gs: GraphService = Depends(get_graph_service),
):
    """查询两节点间的所有路径"""
    paths = gs.find_path(
        source_uuid=source_uuid,
        target_uuid=target_uuid,
        edge_types=[t.strip() for t in edge_types.split(",") if t.strip()] if edge_types else None,
        max_depth=max_depth,
    )
    return {"code": 0, "data": {"paths": paths, "count": len(paths)}}


@router.get("/expand-retrieval")
async def expand_retrieval(
    kp_uuids: Annotated[str, Query(description="知识点 UUID，逗号分隔")],
    max_additional: Annotated[int, Query(ge=1, le=20)] = 5,
    gs: GraphService = Depends(get_graph_service),
):
    """扩展检索：根据已有知识点召回相关知识点（供 RAG 使用）"""
    uuids = [u.strip() for u in kp_uuids.split(",") if u.strip()]
    expanded = gs.expand_retrieval(uuids, max_additional=max_additional)
    return {"code": 0, "data": {"expanded": expanded, "count": len(expanded)}}


@router.get("/knowledge-context/{kp_uuid}")
async def get_knowledge_context(
    kp_uuid: str,
    gs: GraphService = Depends(get_graph_service),
):
    """获取知识点的完整上下文（供 LLM 生成时增强使用）"""
    context = gs.get_knowledge_context(kp_uuid)
    return {"code": 0, "data": context}


# ---------------------------------------------------------------------------
# 管理类接口
# ---------------------------------------------------------------------------

@router.post("/node")
async def create_node(
    node: GraphNode,
    gs: GraphService = Depends(get_graph_service),
):
    """手动创建一个图谱节点"""
    created = gs.create_node(
        name=node.name,
        node_type=node.node_type.value,
        subject=node.subject,
        grade=node.grade,
        properties=node.properties,
    )
    if not created:
        raise HTTPException(500, "节点创建失败（Neo4j 未启用或连接失败）")
    return {"code": 0, "data": created}


@router.post("/edge")
async def create_edge(
    edge: GraphEdge,
    gs: GraphService = Depends(get_graph_service),
):
    """手动创建一条图谱边"""
    created = gs.create_edge(
        source_uuid=edge.source_uuid,
        target_uuid=edge.target_uuid,
        edge_type=edge.edge_type.value,
        weight=edge.weight,
    )
    if not created:
        raise HTTPException(500, "边创建失败（Neo4j 未启用或节点不存在）")
    return {"code": 0, "data": created}


@router.delete("/node/{uuid}")
async def delete_node(
    uuid: str,
    gs: GraphService = Depends(get_graph_service),
):
    """删除节点（同时删除所有关联边）"""
    gs.delete_node(uuid)
    return {"code": 0, "message": "节点已删除"}


def init_router(graph_service: GraphService):
    """外部注入 GraphService 实例"""
    global _graph_service
    _graph_service = graph_service
