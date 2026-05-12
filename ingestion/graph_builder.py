"""知识图谱自动构建 — LLM 从文档 chunk 中抽取节点和边

工作流程：
  1. 文档入仓时，chunk 文本传入 extract_from_chunk()
  2. 构建 Prompt，调用 LLM 识别文本中的实体和关系
  3. 解析 LLM 输出为 ChunkExtractionResult 结构
  4. 节点/边插入 Neo4j（已存在则 MERGE）
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator

from config import settings
from models.graph_schemas import (
    ChunkExtractionResult,
    EdgeType,
    ExtractedEdge,
    ExtractedNode,
    NodeType,
)
from utils.logger import logger

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt 模板
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = """你是一个K12教育知识图谱构建助手。你的任务是从给定的教材文本片段中，识别出其中的知识实体和关系，构建知识图谱。

## 节点类型（必须严格按此分类）

| 类型 | 说明 | 示例 |
|------|------|------|
| Subject | 学科 | 数学、语文、英语、物理 |
| Chapter | 章节 | 一元一次方程、三角形、浮力 |
| KnowledgePoint | 知识点 | 勾股定理、三角形面积公式 |
| Concept | 概念 | 直角三角形、无理数、动能 |
| Formula | 公式（必须含LaTeX） | $a^2+b^2=c^2$、$S=\\frac{1}{2}ah$ |
| QuestionType | 题型 | 计算题、证明题、应用题 |

## 关系类型

| 关系 | 说明 | 示例 |
|------|------|------|
| BELONGS_TO | 知识点属于章节 | 勾股定理 BELONGS_TO 三角形 |
| HAS_CONCEPT | 知识点包含某概念 | 三角形面积 HAS_CONCEPT 底和高 |
| HAS_FORMULA | 知识点对应某公式 | 勾股定理 HAS_FORMULA a²+b²=c² |
| PREREQUISITE_OF | 前置知识 | 三角函数 PREREQUISITE_OF 三角恒等式 |
| RELATED_TO | 相关知识点 | 勾股定理 RELATED_TO 相似三角形 |
| TESTED_AS | 知识点常见题型 | 勾股定理 TESTED_AS 计算题 |

## 输出格式要求

你必须输出一个**严格合法**的JSON对象，不要输出任何其他文字说明：

```json
{{
  "nodes": [
    {{"name": "实体名称", "node_type": "节点类型", "properties": {{}}}},
    ...
  ],
  "edges": [
    {{"source_name": "源实体名", "target_name": "目标实体名", "edge_type": "关系类型", "weight": 1.0}},
    ...
  ],
  "confidence": 0.85
}}
```

**重要规则**：
1. 同一实体只在 nodes 中出现一次（去重）
2. edge 中的 source_name 和 target_name 必须能在 nodes 中找到
3. 公式必须包含 LaTeX 表达式（如 $a^2+b^2=c^2$）
4. 只抽取与K12学科直接相关的实体，忽略无关信息
5. 如果文本中没有有意义的实体，nodes 和 edges 均返回空列表

## 待分析文本

{chunk_text}

---

请分析以上文本，输出JSON：
"""


# ---------------------------------------------------------------------------
# 核心抽取类
# ---------------------------------------------------------------------------

class GraphBuilder:
    """从文档 chunk 自动构建知识图谱"""

    def __init__(self, llm_api_key: str | None = None, llm_base_url: str | None = None):
        import httpx
        self._api_key = llm_api_key or settings.LLM_API_KEY
        self._base_url = (llm_base_url or settings.LLM_BASE_URL).rstrip("/")
        self._model = settings.LLM_MODEL
        self._client = httpx.AsyncClient(timeout=60.0)

    async def close(self):
        await self._client.aclose()

    # ------------------------------------------------------------------
    # 核心抽取方法
    # ------------------------------------------------------------------
    async def extract_from_chunk(
        self,
        chunk_text: str,
        subject: str = "",
        grade: str = "",
        doc_chunk_uuid: str | None = None,
    ) -> ChunkExtractionResult:
        """从单个 chunk 文本抽取节点和边

        Args:
            chunk_text: chunk 的原文内容
            subject: 学科（作为节点默认属性）
            grade: 年级（作为节点默认属性）
            doc_chunk_uuid: 该 chunk 在图谱中的 UUID（用于 APPEARS_IN 边）

        Returns:
            ChunkExtractionResult: 包含抽取的节点列表、边列表和置信度
        """
        prompt = EXTRACTION_PROMPT.format(chunk_text=chunk_text)

        try:
            response = await self._call_llm(prompt)
            result = self._parse_response(response)
            result = self._post_process(result, subject, grade, doc_chunk_uuid)
            logger.debug(
                f"GraphBuilder: 抽取到 {len(result.nodes)} 个节点, "
                f"{len(result.edges)} 条边, 置信度={result.confidence:.2f}"
            )
            return result
        except Exception as e:
            logger.warning(f"GraphBuilder 抽取失败: {e}，返回空结果")
            return ChunkExtractionResult()

    async def extract_batch(
        self,
        chunks: list[dict],
        subject: str = "",
        grade: str = "",
    ) -> list[ChunkExtractionResult]:
        """批量抽取多个 chunk

        Args:
            chunks: list of dict，每项包含 text, chunk_index, doc_id, uuid 等
            subject: 学科
            grade: 年级

        Returns:
            list[ChunkExtractionResult]，与输入顺序对应
        """
        results = []
        for chunk in chunks:
            result = await self.extract_from_chunk(
                chunk_text=chunk.get("text", ""),
                subject=subject or chunk.get("subject", ""),
                grade=grade or chunk.get("grade", ""),
                doc_chunk_uuid=chunk.get("uuid"),
            )
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # LLM 调用
    # ------------------------------------------------------------------
    async def _call_llm(self, prompt: str) -> str:
        """调用 OpenAI 兼容 API"""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,  # 低温度保证抽取一致性
            "max_tokens": 2048,
        }
        resp = await self._client.post(
            f"{self._base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # ------------------------------------------------------------------
    # 响应解析
    # ------------------------------------------------------------------
    def _parse_response(self, raw: str) -> ChunkExtractionResult:
        """解析 LLM 返回的 JSON 文本"""
        # 尝试提取 JSON 块
        raw = raw.strip()
        # 去掉 markdown 代码块包装
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])

        data = json.loads(raw)
        nodes = [
            ExtractedNode(
                name=n["name"],
                node_type=NodeType(n["node_type"]),
                properties=n.get("properties", {}),
            )
            for n in data.get("nodes", [])
            if self._validate_node(n)
        ]
        edges = [
            ExtractedEdge(
                source_name=e["source_name"],
                target_name=e["target_name"],
                edge_type=EdgeType(e["edge_type"]),
                weight=float(e.get("weight", 1.0)),
            )
            for e in data.get("edges", [])
            if self._validate_edge(e)
        ]
        confidence = float(data.get("confidence", 1.0))
        return ChunkExtractionResult(
            nodes=nodes,
            edges=edges,
            confidence=confidence,
        )

    def _validate_node(self, n: dict) -> bool:
        try:
            NodeType(n["node_type"])
            return bool(n.get("name", "").strip())
        except (KeyError, ValueError):
            return False

    def _validate_edge(self, e: dict) -> bool:
        try:
            EdgeType(e["edge_type"])
            return bool(e.get("source_name", "").strip()) and bool(
                e.get("target_name", "").strip()
            )
        except ValueError:
            return False

    # ------------------------------------------------------------------
    # 后处理：补充属性和 APPEARS_IN 边
    # ------------------------------------------------------------------
    def _post_process(
        self,
        result: ChunkExtractionResult,
        subject: str,
        grade: str,
        doc_chunk_uuid: str | None,
    ) -> ChunkExtractionResult:
        """补充节点的 subject/grade 属性，并为 chunk 节点建边"""
        # 去重（按 name + node_type）
        seen: set[tuple] = set()
        deduped_nodes = []
        for node in result.nodes:
            key = (node.name, node.node_type)
            if key not in seen:
                seen.add(key)
                # 补充学科年级
                node.properties.setdefault("subject", subject)
                node.properties.setdefault("grade", grade)
                deduped_nodes.append(node)

        result.nodes = deduped_nodes

        # 如果提供了 doc_chunk_uuid，为每个知识点节点添加 APPEARS_IN 边
        if doc_chunk_uuid:
            chunk_node = ExtractedNode(
                name=f"Chunk_{doc_chunk_uuid[:8]}",
                node_type=NodeType.DOCUMENT_CHUNK,
                properties={"chunk_uuid": doc_chunk_uuid, "subject": subject, "grade": grade},
            )
            for node in result.nodes:
                result.edges.append(
                    ExtractedEdge(
                        source_name=node.name,
                        target_name=chunk_node.name,
                        edge_type=EdgeType.APPEARS_IN,
                        weight=1.0,
                    )
                )
            # 加入 chunk 节点本身
            if chunk_node.name not in {n.name for n in result.nodes}:
                result.nodes.append(chunk_node)

        return result


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------

async def extract_and_build(
    chunk_text: str,
    subject: str = "",
    grade: str = "",
    doc_chunk_uuid: str | None = None,
) -> ChunkExtractionResult:
    """单次抽取快捷函数"""
    builder = GraphBuilder()
    try:
        return await builder.extract_from_chunk(chunk_text, subject, grade, doc_chunk_uuid)
    finally:
        await builder.close()
