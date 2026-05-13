"""
LangGraph RAG 工作流（含 GraphRAG 分支）

新工作流：
  classify → route（条件边）
              ├── intent=fact        → hybrid_retrieve  ─────────────────┐
              ├── intent=relation    → [graph_retrieve + hybrid_retrieve] ─┤
              ├── intent=path        → [graph_retrieve + hybrid_retrieve] ─┤
              └── intent=summary     → [graph_retrieve + hybrid_retrieve] ─┘
                                                                     ↓
                                                              context_fusion
                                                                     ↓
                                                                   generate
                                                                     ↓
                                                                  evaluate
                                                                     ↓
                                                        retry ←── accept / give_up

关键词：
  - route_node     : 读取 intent，写入 route_target 决定下一步节点
  - hybrid_retrieve: dense + sparse 两路检索
  - graph_retrieve : 专门查 Neo4j 图谱，输出 graph_context + graph_docs
  - context_fusion : 将 graph_context + graph_docs + retrieved_docs 融合为 fused_context
  - generate       : 优先使用 fused_context，降级使用 retrieved_docs
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from core.nodes.context_fusion import context_fusion_node, build_fused_context
from core.nodes.evaluator import evaluate_quality
from core.nodes.generator import llm_generate
from core.nodes.graph_retriever import do_graph_retrieve
from core.nodes.query_classifier import classify_query, classify_intent
from core.nodes.retriever import hybrid_retrieve
from core.vectorestore import K12VectorStore
from utils.logger import logger
from langgraph.graph import StateGraph, END

if TYPE_CHECKING:
    from services.graph_service import GraphService


# ==================== 状态定义 ====================
class RAGState(dict):
    """RAG 流程的全局状态（兼容 LangGraph TypedDict）"""
    query: str
    subject: str | None
    grade: str | None
    complexity: str
    intent: str
    route_target: str                    # 路由目标：hybrid / graph_hybrid
    retrieved_docs: list[dict]           # 向量检索结果
    graph_context: list[str]           # 图谱关系描述列表
    graph_docs: list[dict]              # 图谱扩展召回的 chunk
    fused_context: str                   # 融合后的完整上下文
    answer: str
    evaluation_reason: str
    evaluation_decision: str
    retry_count: int
    max_retries: int


# ==================== 节点函数 ====================

async def classify_node(state: RAGState) -> dict:
    """查询分类节点：复杂度 + 意图双重分类"""
    query = state["query"]
    logger.info(f"[节点] classify: '{query[:50]}'")
    complexity = classify_query(query)
    intent = classify_intent(query)
    logger.info(f"[节点] classify → complexity={complexity}, intent={intent}")
    return {"complexity": complexity, "intent": intent}


async def hybrid_retrieve_node(state: RAGState) -> dict:
    """混合检索节点（向量 + BM25，不走图检索）"""
    vs: K12VectorStore = state.get("_vector_store")
    gs = state.get("_graph_service")
    complexity = state.get("complexity", "medium")
    top_k_map = {"simple": 3, "medium": 5, "complex": 8}
    top_k = top_k_map.get(complexity, 5)

    logger.info(f"[节点] hybrid_retrieve: top_k={top_k}")
    docs = hybrid_retrieve(
        vector_store=vs,
        query=state["query"],
        complexity=complexity,
        intent="fact",  # 纯向量检索，不启用图检索
        subject=state.get("subject"),
        grade=state.get("grade"),
        graph_service=gs,
    )
    logger.info(f"[节点] hybrid_retrieve → {len(docs)} docs")
    return {"retrieved_docs": docs}


async def graph_retrieve_node(state: RAGState) -> dict:
    """图检索节点：查 Neo4j，输出图谱关系上下文"""
    gs = state.get("_graph_service")
    vs: K12VectorStore = state.get("_vector_store")
    top_k_map = {"simple": 3, "medium": 5, "complex": 8}
    top_k = top_k_map.get(state.get("complexity", "medium"), 5)

    logger.info(f"[节点] graph_retrieve: intent={state.get('intent')}")
    if not gs or not gs.is_enabled():
        logger.info("[节点] graph_retrieve → Neo4j 未启用，返回空")
        return {"graph_context": [], "graph_docs": []}

    result = await graph_retrieve_node_fn(
        query=state["query"],
        intent=state.get("intent", "fact"),
        subject=state.get("subject") or "",
        grade=state.get("grade") or "",
        graph_service=gs,
        vector_store=vs,
        top_k=top_k,
    )
    logger.info(
        f"[节点] graph_retrieve → {len(result.get('graph_context', []))} 条关系, "
        f"{len(result.get('graph_docs', []))} 个 chunk"
    )
    return result


async def graph_and_hybrid_node(state: RAGState) -> dict:
    """
    并行执行图检索 + 混合检索（用于 relation/path/summary 意图）。
    两者独立执行，结果合并。
    """
    vs: K12VectorStore = state.get("_vector_store")
    gs = state.get("_graph_service")
    complexity = state.get("complexity", "medium")
    top_k_map = {"simple": 3, "medium": 5, "complex": 8}
    top_k = top_k_map.get(complexity, 5)

    logger.info(f"[节点] graph_hybrid_retrieve: 并行执行")

    # 并发执行图检索 + 混合检索
    graph_task = graph_retrieve_node_fn(
        query=state["query"],
        intent=state.get("intent", "fact"),
        subject=state.get("subject") or "",
        grade=state.get("grade") or "",
        graph_service=gs,
        vector_store=vs,
        top_k=top_k,
    )
    hybrid_task = _do_hybrid_retrieve(vs, gs, state, top_k)

    graph_result, hybrid_docs = await asyncio.gather(graph_task, hybrid_task)

    logger.info(
        f"[节点] graph_hybrid_retrieve → "
        f"graph_ctx={len(graph_result.get('graph_context', []))}, "
        f"hybrid_docs={len(hybrid_docs)}"
    )
    return {
        **graph_result,
        "retrieved_docs": hybrid_docs,
    }


async def _do_hybrid_retrieve(
    vs: K12VectorStore,
    gs,
    state: RAGState,
    top_k: int,
) -> list[dict]:
    """执行混合检索的内部函数（跳过图检索，因为图在 graph_and_hybrid_node 中单独执行）"""
    return hybrid_retrieve(
        vector_store=vs,
        query=state["query"],
        complexity=state.get("complexity", "medium"),
        intent=state.get("intent", "fact"),
        subject=state.get("subject"),
        grade=state.get("grade"),
        graph_service=gs,
        skip_graph=True,  # 图检索在 graph_and_hybrid_node 中单独做
    )


# 单独暴露给 graph_retrieve_node 调用（避免循环引用）
async def graph_retrieve_node_fn(
    query: str,
    intent: str,
    subject: str,
    grade: str,
    graph_service: "GraphService",
    vector_store: "K12VectorStore | None" = None,
    top_k: int = 5,
) -> dict:
    """图检索节点的核心逻辑（独立函数，避免 LangGraph 闭包问题）"""
    if intent == "fact" or not graph_service or not graph_service.is_enabled():
        return {"graph_context": [], "graph_docs": []}
    return await do_graph_retrieve(
        query=query,
        intent=intent,
        subject=subject,
        grade=grade,
        graph_service=graph_service,
        vector_store=vector_store,
        top_k=top_k,
    )


def fusion_node(state: RAGState) -> dict:
    """上下文融合节点"""
    result = context_fusion_node({
        "query": state.get("query", ""),
        "retrieved_docs": state.get("retrieved_docs", []),
        "graph_context": state.get("graph_context", []),
        "graph_docs": state.get("graph_docs", []),
    })
    logger.info(f"[节点] context_fusion → fused_context 长度={len(result.get('fused_context', ''))}")
    return result


async def generate_node(state: RAGState) -> dict:
    """生成节点"""
    fused = state.get("fused_context")
    docs = state.get("retrieved_docs", [])
    has_graph = bool(state.get("graph_context"))

    logger.info(
        f"[节点] generate: fused={fused is not None}, "
        f"docs={len(docs)}, has_graph={has_graph}"
    )
    answer = await llm_generate(
        query=state["query"],
        context_docs=docs,
        fused_context=fused,
    )
    return {"answer": answer}


async def evaluate_node(state: RAGState) -> dict:
    """质量评估节点"""
    decision, reason = evaluate_quality(
        query=state["query"],
        answer=state.get("answer", ""),
        retrieved_docs=state.get("retrieved_docs", []),
        retry_count=state.get("retry_count", 0),
        max_retries=state.get("max_retries", 2),
    )
    return {"evaluation_reason": reason, "evaluation_decision": decision}


# 重新检索（纠正时使用，始终走 graph_hybrid 获取更全上下文）
async def re_retrieve_node(state: RAGState) -> dict:
    """重新检索节点"""
    vs: K12VectorStore = state.get("_vector_store")
    gs = state.get("_graph_service")
    logger.info(f"[节点] re_retrieve: 第 {state.get('retry_count', 0) + 1} 次重试")
    result = await graph_and_hybrid_node({
        **state,
        "complexity": "complex",  # 重试强制用 complex
        "intent": state.get("intent", "fact"),
    })
    return {
        **result,
        "retry_count": state.get("retry_count", 0) + 1,
    }


# ==================== 条件边路由函数 ====================

def route_decision(state: RAGState) -> Literal["hybrid_retrieve", "graph_hybrid_retrieve"]:
    """classify → retrieve 的条件边路由"""
    intent = state.get("intent", "fact")
    if intent in ("relation", "path", "summary"):
        return "graph_hybrid_retrieve"
    return "hybrid_retrieve"


def continue_from_fusion(state: RAGState) -> Literal["generate"]:
    """context_fusion → generate"""
    return "generate"


def evaluate_route(state: RAGState) -> Literal["accept", "retry", "give_up"]:
    """evaluate → retry / END"""
    decision = state.get("evaluation_decision", "give_up")
    if decision == "accept":
        logger.info("[条件边] evaluate → accept（结束）")
        return "accept"
    elif decision == "retry" and state.get("retry_count", 0) < state.get("max_retries", 2):
        logger.info(f"[条件边] evaluate → retry（第 {state.get('retry_count', 0) + 1} 次）")
        return "retry"
    else:
        logger.info("[条件边] evaluate → give_up（结束）")
        return "give_up"


# ==================== 图构建 ====================

def build_rag_graph(
    vector_store: K12VectorStore,
    graph_service: "GraphService | None" = None,
):
    """
    构建 LangGraph RAG 工作流（含 GraphRAG 分支）。

    流程：classify → route → (hybrid | graph_hybrid) → context_fusion → generate → evaluate
    """
    logger.info("正在构建 LangGraph RAG 工作流（GraphRAG 分支版）...")

    def _inject_vs(state: RAGState) -> dict:
        state["_vector_store"] = vector_store
        state["_graph_service"] = graph_service
        return state

    # ---- 节点 ----
    workflow = StateGraph(RAGState)

    workflow.add_node("classify", classify_node)
    workflow.add_node("hybrid_retrieve", _wrap_async(hybrid_retrieve_node, vector_store, graph_service))
    workflow.add_node("graph_hybrid_retrieve", _wrap_async(graph_and_hybrid_node, vector_store, graph_service))
    workflow.add_node("context_fusion", _wrap_fusion(fusion_node))
    workflow.add_node("generate", _wrap_async(generate_node, vector_store, graph_service))
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("re_retrieve", _wrap_async(re_retrieve_node, vector_store, graph_service))

    # ---- 边 ----
    workflow.set_entry_point("classify")

    # classify → route（条件边）
    workflow.add_conditional_edges(
        "classify",
        route_decision,
        {
            "hybrid_retrieve": "hybrid_retrieve",
            "graph_hybrid_retrieve": "graph_hybrid_retrieve",
        },
    )

    # retrieve → context_fusion
    workflow.add_edge("hybrid_retrieve", "context_fusion")
    workflow.add_edge("graph_hybrid_retrieve", "context_fusion")

    # context_fusion → generate
    workflow.add_edge("context_fusion", "generate")

    # generate → evaluate
    workflow.add_edge("generate", "evaluate")

    # evaluate → retry / END（条件边）
    workflow.add_conditional_edges(
        "evaluate",
        evaluate_route,
        {
            "accept": END,
            "retry": "re_retrieve",
            "give_up": END,
        },
    )

    # retry → context_fusion（重新融合）
    workflow.add_edge("re_retrieve", "context_fusion")

    app = workflow.compile()
    logger.info("LangGraph RAG 工作流构建完成（GraphRAG 分支版）")
    return app


# ---------------------------------------------------------------------------
# LangGraph 节点必须是同步函数或返回 dict 的协程
# 由于 Python 闭包无法在运行时修改 state dict，
# 使用 wrapper 函数注入 _vector_store / _graph_service
# ---------------------------------------------------------------------------

def _wrap_async(fn, vector_store, graph_service):
    """将 async 节点函数包装为接收完整 state 的 LangGraph 节点"""
    async def wrapped(state: RAGState) -> dict:
        state["_vector_store"] = vector_store
        state["_graph_service"] = graph_service
        return await fn(state)
    return wrapped


def _wrap_fusion(fn):
    """包装 context_fusion 节点（同步函数）"""
    def wrapped(state: RAGState) -> dict:
        return fn(state)
    return wrapped
