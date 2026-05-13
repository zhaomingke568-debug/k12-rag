"""Adaptive RAG 查询分类节点

双重分类：
1. 复杂度分类 (complexity)：simple / medium / complex → 决定 top_k
2. 意图分类 (intent)：fact / relation / path / summary → 决定检索策略
"""

from __future__ import annotations

from typing import Literal

from utils.logger import logger

# ==================== 复杂度分类 ====================

# 简单查询关键词：以事实性、定义类问题为主
_SIMPLE_KEYWORDS = [
    "是什么", "什么是", "定义", "公式", "定理", "等于", "多少",
    "谁", "哪一年", "在哪里", "什么时候",
]

# 复杂查询关键词：需要比较、分析、综合
_COMPLEX_KEYWORDS = [
    "比较", "对比", "区别", "异同", "关系", "分析", "为什么",
    "如何影响", "原理", "推导", "证明", "总结",
]


def classify_query(query: str) -> Literal["simple", "medium", "complex"]:
    """
    基于规则对查询进行复杂度分类。

    规则：
    - simple: 事实性、定义类查询，长度短且包含简单关键词
    - complex: 需要比较、分析、推理的查询
    - medium: 介于两者之间
    """
    query_lower = query.strip().lower()
    query_len = len(query_lower)
    logger.info(f"复杂度分类: query='{query[:50]}', 长度={query_len}")

    has_complex = any(kw in query_lower for kw in _COMPLEX_KEYWORDS)
    if has_complex and query_len > 15:
        logger.info(f"复杂度分类结果: complex")
        return "complex"

    has_simple = any(kw in query_lower for kw in _SIMPLE_KEYWORDS)
    if has_simple or query_len < 10:
        logger.info(f"复杂度分类结果: simple")
        return "simple"

    logger.info(f"复杂度分类结果: medium")
    return "medium"


# ==================== 意图分类 ====================

# 关系型问题关键词
_RELATION_KEYWORDS = [
    "关系", "联系", "区别", "异同", "有什么区别",
    "和", "与", "之间", "相关",
]

# 路径/依赖型问题关键词
_PATH_KEYWORDS = [
    "前置", "基础", "前提", "需要掌握", "要先学",
    "学习之前", "之前要", "需要先", "依赖",
    "知识体系", "学习路径", "知识点", "体系结构",
]

# 总结型问题关键词
_SUMMARY_KEYWORDS = [
    "总结", "概括", "梳理", "整理", "本章",
    "这一章", "全章", "重点", "核心",
]

# 事实型（默认）
_FACT_KEYWORDS = [
    "是什么", "什么是", "定义", "公式", "定理",
    "等于", "多少", "求", "计算", "如何",
]


def classify_intent(query: str) -> Literal["fact", "relation", "path", "summary"]:
    """
    对查询进行意图分类，决定检索策略。

    - fact: 事实型问题 → 混合检索
    - relation: 关系型问题 → 图检索优先
    - path: 路径/依赖型问题 → 图检索 + 路径查询
    - summary: 总结型问题 → 图谱子图 + chunk 增强
    """
    query_lower = query.strip().lower()
    logger.info(f"意图分类: query='{query[:50]}'")

    # 优先检测 path（因为它有明确的"前置"类关键词）
    if any(kw in query_lower for kw in _PATH_KEYWORDS):
        logger.info("意图分类结果: path")
        return "path"

    # 关系型
    if any(kw in query_lower for kw in _RELATION_KEYWORDS):
        # 需要排除"是什么"这种 fact 型里也有"是"的情况
        is_fact = any(kw in query_lower for kw in _FACT_KEYWORDS)
        if not is_fact:
            logger.info("意图分类结果: relation")
            return "relation"

    # 总结型
    if any(kw in query_lower for kw in _SUMMARY_KEYWORDS):
        logger.info("意图分类结果: summary")
        return "summary"

    logger.info("意图分类结果: fact")
    return "fact"


# ==================== 快捷组合分类 ====================

def classify(query: str) -> tuple[Literal["simple", "medium", "complex"], Literal["fact", "relation", "path", "summary"]]:
    """一次性返回复杂度和意图分类"""
    return classify_query(query), classify_intent(query)
