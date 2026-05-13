"""知识图谱自动构建 — LLM 从文档 chunk 中抽取节点和边

工作流程：
  1. 文档入仓时，chunk 文本传入 extract_and_insert()
  2. 构建 Prompt，调用 LLM 识别文本中的实体和关系
  3. 实体名称标准化 + 全局去重（跨 chunk 归并同名实体）
  4. 节点/边插入 Neo4j（MERGE by uuid + name 双重匹配）
"""

from __future__ import annotations

import json
import logging
import re
import uuid as _uuid
from typing import TYPE_CHECKING

from config import settings
from models.graph_schemas import (
    ChunkExtractionResult,
    EdgeType,
    ExtractedEdge,
    ExtractedNode,
    NodeType,
)
from utils.logger import logger

if TYPE_CHECKING:
    from core.graph_store import GraphStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 实体名称标准化
# ---------------------------------------------------------------------------

def normalize_name(name: str) -> str:
    """标准化实体名称：去空格、统一大小写、去除括号内容

    例如：
      "勾股定理" → "勾股定理"
      "勾股定理（Pythagorean theorem）" → "勾股定理"
      "三角形面积公式" → "三角形面积公式"
      "a²+b²=c²（勾股定理）" → "a²+b²=c²"
    """
    name = name.strip()
    name = re.sub(r"[（(][^)）]*[)）]", "", name)
    name = name.strip()
    return name


def build_normalized_key(name: str, node_type: str) -> str:
    """构建实体标准化的唯一键，用于跨 chunk 去重"""
    norm = normalize_name(name)
    return f"{node_type}::{norm}"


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
6. 实体名称要完整准确，不要添加括号说明（如"勾股定理"而非"勾股定理(定理)"）

## 待分析文本

{chunk_text}

---

请分析以上文本，输出JSON：
"""


# ---------------------------------------------------------------------------
# 核心抽取类
# ---------------------------------------------------------------------------

class GraphBuilder:
    """从文档 chunk 自动构建知识图谱，支持全局去重和标准化"""

    def __init__(
        self,
        graph_store: "GraphStore | None" = None,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
    ):
        """
        Args:
            graph_store: 图存储实例（用于查询已有节点做跨 chunk 去重）
            llm_api_key: LLM API Key（默认使用 settings）
            llm_base_url: LLM API Base URL
        """
        import httpx
        self._api_key = llm_api_key or settings.LLM_API_KEY
        self._base_url = (llm_base_url or settings.LLM_BASE_URL).rstrip("/")
        self._model = settings.LLM_MODEL
        self._client = httpx.AsyncClient(timeout=60.0)
        self._graph_store = graph_store

    async def close(self):
        await self._client.aclose()

    # ------------------------------------------------------------------
    # 核心批量抽取 + 入库
    # ------------------------------------------------------------------
    async def extract_and_insert(
        self,
        chunks: list[dict],
        subject: str = "",
        grade: str = "",
        doc_id: str = "",
    ) -> dict:
        """从 chunk 列表抽取实体和关系并插入 Neo4j

        完整流程：
          1. 批量 LLM 抽取（各 chunk 独立）
          2. 全局标准化 + 去重（跨 chunk 归并同名实体）
          3. 查询已有节点避免重复创建
          4. 插入新节点（MERGE by uuid）
          5. 插入边（MERGE by source+type+target）

        Returns:
            {"nodes_created": N, "edges_created": M, "chunks_processed": K,
             "nodes_merged": P}
        """
        # Step 1: 批量抽取（并发）
        logger.info(f"[GraphBuilder] 开始抽取: {len(chunks)} 个 chunks, subject={subject}")
        extraction_results = await self.extract_batch(chunks, subject, grade)

        # Step 2: 全局标准化 + 去重，构建 normalized_key → ExtractedNode 映射
        name_to_node: dict[str, ExtractedNode] = {}
        for chunk, result in zip(chunks, extraction_results):
            chunk_uuid = chunk.get("uuid") or str(_uuid.uuid4())
            for node in result.nodes:
                key = build_normalized_key(node.name, node.node_type.value)
                if key not in name_to_node:
                    node.properties.setdefault("subject", subject or chunk.get("subject", ""))
                    node.properties.setdefault("grade", grade or chunk.get("grade", ""))
                    node.properties.setdefault("chunk_uuid", chunk_uuid)
                    node.properties.setdefault("doc_id", doc_id or chunk.get("doc_id", ""))
                    name_to_node[key] = node

        # Step 3: 查询 Neo4j 中已存在的节点（按标准化名称匹配同类型）
        existing_map: dict[str, str] = {}  # normalized_key → uuid
        if self._graph_store:
            for norm_key, node in name_to_node.items():
                existing = self._graph_store.find_by_name(
                    name=normalize_name(node.name),
                    node_type=node.node_type.value,
                    subject=subject,
                )
                if existing:
                    existing_map[norm_key] = existing["uuid"]
                    logger.debug(f"[GraphBuilder] 节点已存在，合并: {norm_key} → {existing['uuid']}")

        # Step 4: 创建节点（已存在则跳过）
        total_created = 0
        total_merged = len(existing_map)
        node_uuid_map: dict[str, str] = dict(existing_map)  # normalized_key → uuid

        for norm_key, node in name_to_node.items():
            if norm_key in existing_map:
                continue  # 已在 Neo4j 中存在
            new_uuid = str(_uuid.uuid4())
            self._graph_store.create_node(
                uuid=new_uuid,
                name=normalize_name(node.name),
                node_type=node.node_type.value,
                subject=subject,
                grade=grade,
                properties=node.properties,
            )
            node_uuid_map[norm_key] = new_uuid
            total_created += 1

        # Step 5: 创建边
        total_edges = 0
        edge_seen: set = set()
        for chunk, result in zip(chunks, extraction_results):
            chunk_uuid = chunk.get("uuid") or str(_uuid.uuid4())
            chunk_name = f"Chunk_{chunk_uuid[:8]}"
            chunk_node_key = f"DocumentChunk::{chunk_name}"

            # 确保 Chunk 节点存在
            if chunk_node_key not in node_uuid_map:
                chunk_node_uuid = str(_uuid.uuid4())
                self._graph_store.create_node(
                    uuid=chunk_node_uuid,
                    name=chunk_name,
                    node_type=NodeType.DOCUMENT_CHUNK.value,
                    subject=subject,
                    grade=grade,
                    properties={"chunk_uuid": chunk_uuid, "doc_id": doc_id},
                )
                node_uuid_map[chunk_node_key] = chunk_node_uuid

            for edge in result.edges:
                src_norm = build_normalized_key(edge.source_name, self._infer_node_type(edge.edge_type, "source"))
                tgt_norm = build_normalized_key(edge.target_name, self._infer_node_type(edge.edge_type, "target"))

                src_uuid = node_uuid_map.get(src_norm)
                tgt_uuid = node_uuid_map.get(tgt_norm)
                if not src_uuid or not tgt_uuid:
                    logger.debug(f"[GraphBuilder] 边创建跳过（节点不存在）: {src_norm}→{tgt_norm}")
                    continue

                edge_key = f"{src_uuid}:{edge.edge_type.value}:{tgt_uuid}"
                if edge_key in edge_seen:
                    continue
                edge_seen.add(edge_key)

                self._graph_store.create_edge(
                    source_uuid=src_uuid,
                    target_uuid=tgt_uuid,
                    edge_type=edge.edge_type.value,
                    weight=edge.weight,
                    properties={},
                )
                total_edges += 1

        stats = {
            "nodes_created": total_created,
            "nodes_merged": total_merged,
            "edges_created": total_edges,
            "chunks_processed": len(chunks),
            "total_entities": len(name_to_node),
        }
        logger.info(f"[GraphBuilder] 完成: {stats}")
        return stats

    # ------------------------------------------------------------------
    # 批量抽取（并发）
    # ------------------------------------------------------------------
    async def extract_batch(
        self,
        chunks: list[dict],
        subject: str = "",
        grade: str = "",
    ) -> list[ChunkExtractionResult]:
        """对多个 chunk 并发调用 LLM 抽取"""
        import asyncio
        tasks = [
            self.extract_from_chunk(
                chunk_text=chunk.get("text", ""),
                subject=subject or chunk.get("subject", ""),
                grade=grade or chunk.get("grade", ""),
                doc_chunk_uuid=chunk.get("uuid"),
            )
            for chunk in chunks
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        valid_results = []
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                logger.warning(f"[GraphBuilder] chunk[{i}] 抽取失败: {r}")
                valid_results.append(ChunkExtractionResult())
            else:
                valid_results.append(r)
        return valid_results

    async def extract_from_chunk(
        self,
        chunk_text: str,
        subject: str = "",
        grade: str = "",
        doc_chunk_uuid: str | None = None,
    ) -> ChunkExtractionResult:
        """从单个 chunk 文本抽取节点和边"""
        if not chunk_text.strip():
            return ChunkExtractionResult()
        prompt = EXTRACTION_PROMPT.format(chunk_text=chunk_text)
        try:
            response = await self._call_llm(prompt)
            result = self._parse_response(response)
            result = self._post_process(result, subject, grade, doc_chunk_uuid)
            logger.debug(
                f"[GraphBuilder] 抽取: {len(result.nodes)} 节点, "
                f"{len(result.edges)} 边, 置信度={result.confidence:.2f}"
            )
            return result
        except Exception as e:
            logger.warning(f"[GraphBuilder] 抽取失败: {e}，返回空结果")
            return ChunkExtractionResult()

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
            "temperature": 0.1,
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
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        data = json.loads(raw)
        nodes = [
            ExtractedNode(
                name=normalize_name(n["name"]),
                node_type=NodeType(n["node_type"]),
                properties=n.get("properties", {}),
            )
            for n in data.get("nodes", [])
            if self._validate_node(n)
        ]
        edges = [
            ExtractedEdge(
                source_name=normalize_name(e["source_name"]),
                target_name=normalize_name(e["target_name"]),
                edge_type=EdgeType(e["edge_type"]),
                weight=float(e.get("weight", 1.0)),
            )
            for e in data.get("edges", [])
            if self._validate_edge(e)
        ]
        confidence = float(data.get("confidence", 1.0))
        return ChunkExtractionResult(nodes=nodes, edges=edges, confidence=confidence)

    def _validate_node(self, n: dict) -> bool:
        try:
            NodeType(n["node_type"])
            return bool(n.get("name", "").strip())
        except (KeyError, ValueError):
            return False

    def _validate_edge(self, e: dict) -> bool:
        try:
            EdgeType(e["edge_type"])
            return bool(e.get("source_name", "").strip()) and bool(e.get("target_name", "").strip())
        except ValueError:
            return False

    # ------------------------------------------------------------------
    # 后处理
    # ------------------------------------------------------------------
    def _post_process(
        self,
        result: ChunkExtractionResult,
        subject: str,
        grade: str,
        doc_chunk_uuid: str | None,
    ) -> ChunkExtractionResult:
        """chunk 内去重 + 补充 APPEARS_IN 边"""
        seen: set[tuple] = set()
        deduped = []
        for node in result.nodes:
            key = (normalize_name(node.name), node.node_type)
            if key not in seen:
                seen.add(key)
                node.properties.setdefault("subject", subject)
                node.properties.setdefault("grade", grade)
                deduped.append(node)
        result.nodes = deduped

        if doc_chunk_uuid:
            chunk_name = f"Chunk_{doc_chunk_uuid[:8]}"
            chunk_node = ExtractedNode(
                name=chunk_name,
                node_type=NodeType.DOCUMENT_CHUNK,
                properties={"chunk_uuid": doc_chunk_uuid, "subject": subject, "grade": grade},
            )
            if chunk_node not in result.nodes:
                result.nodes.append(chunk_node)
            for node in deduped:
                result.edges.append(ExtractedEdge(
                    source_name=normalize_name(node.name),
                    target_name=chunk_name,
                    edge_type=EdgeType.APPEARS_IN,
                    weight=1.0,
                ))
        return result

    def _infer_node_type(self, edge_type: EdgeType, end: str) -> str:
        """根据边类型推断端点节点类型"""
        type_map: dict[EdgeType, tuple[str, str]] = {
            EdgeType.BELONGS_TO: ("KnowledgePoint", "Chapter"),
            EdgeType.HAS_CONCEPT: ("KnowledgePoint", "Concept"),
            EdgeType.HAS_FORMULA: ("KnowledgePoint", "Formula"),
            EdgeType.PREREQUISITE_OF: ("KnowledgePoint", "KnowledgePoint"),
            EdgeType.RELATED_TO: ("KnowledgePoint", "KnowledgePoint"),
            EdgeType.APPEARS_IN: ("KnowledgePoint", "DocumentChunk"),
            EdgeType.TESTED_AS: ("KnowledgePoint", "QuestionType"),
        }
        idx = 0 if end == "source" else 1
        return type_map.get(edge_type, ("KnowledgePoint", "KnowledgePoint"))[idx]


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
