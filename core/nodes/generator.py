"""生成节点：基于检索结果，调用 LLM 生成回答

支持两种上下文来源：
1. fused_context: str（优先）- 来自 context_fusion_node 的融合上下文字符串
2. context_docs: list[dict]（降级）- 直接传入 chunk 列表
"""

from typing import AsyncGenerator

import httpx
import json

from config import Settings, settings
from utils.logger import logger

# 系统 Prompt 模板
SYSTEM_PROMPT_TEMPLATE = """你是一个专业的 K12 教育助手，名叫"知学助手"。
请根据以下提供的参考资料，回答学生的问题。

## 要求
1. 仅基于参考资料中的内容回答，不要编造事实
2. 如果参考资料不足以回答问题，请明确说明"参考资料中未找到相关信息"
3. 回答要简明易懂，适合 K12 学生的认知水平
4. 适当举例说明，帮助理解
5. 在回答末尾标注引用的参考来源序号（如 [1][2]）

## 参考资料
{context}

## 问题
{query}
"""


async def llm_generate(
    query: str,
    context_docs: list[dict],
    fused_context: str | None = None,
) -> str:
    """
    调用 LLM 生成回答。

    优先使用 fused_context（已融合图谱关系+chunk），
    如果没有则降级使用 context_docs 直接拼接。
    """
    if fused_context:
        context = fused_context
        prompt_template = SYSTEM_PROMPT_TEMPLATE
        has_graph = "【图谱关系】" in fused_context
    elif not settings.LLM_API_KEY:
        return _mock_answer(query, context_docs)
    else:
        context = _docs_to_context(context_docs)
        prompt_template = SYSTEM_PROMPT_TEMPLATE
        has_graph = False

    if not settings.LLM_API_KEY:
        return _mock_answer(query, context_docs)

    messages = [
        {
            "role": "system",
            "content": prompt_template.format(context=context, query=query),
        },
        {"role": "user", "content": query},
    ]
    logger.info(
        f"调用 LLM: model={settings.LLM_MODEL}, "
        f"context_chars={len(context)}, has_graph={has_graph}"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{settings.LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.LLM_MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 2048,
                },
            )
            response.raise_for_status()
            result = response.json()
            answer = result["choices"][0]["message"]["content"]
            logger.info(f"LLM 回答生成完成，长度: {len(answer)} 字符")
            return answer
    except httpx.HTTPStatusError as e:
        logger.error(f"LLM API 返回错误: {e.response.status_code} {e.response.text[:200]}")
        return _mock_answer(query, context_docs)
    except Exception as e:
        logger.error(f"LLM 调用异常: {e}")
        return _mock_answer(query, context_docs)


async def llm_generate_stream(
    query: str,
    context_docs: list[dict],
    fused_context: str | None = None,
) -> AsyncGenerator[str, None]:
    """流式调用 LLM，逐个 token 产出回答内容。"""
    if fused_context:
        context = fused_context
    elif not settings.LLM_API_KEY:
        yield _mock_answer(query, context_docs)
        return
    else:
        context = _docs_to_context(context_docs)

    if not settings.LLM_API_KEY:
        yield _mock_answer(query, context_docs)
        return

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT_TEMPLATE.format(context=context, query=query),
        },
        {"role": "user", "content": query},
    ]

    logger.info(f"流式调用 LLM: model={settings.LLM_MODEL}, context_chars={len(context)}")

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{settings.LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.LLM_MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 2048,
                    "stream": True,
                },
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue
    except httpx.HTTPStatusError as e:
        logger.error(f"LLM API 流式调用返回错误: {e.response.status_code}")
        yield f"\n[LLM API 错误: {e.response.status_code}]"
        yield _mock_answer(query, context_docs)
    except Exception as e:
        logger.error(f"LLM 流式调用异常: {e}")
        yield f"\n[LLM 调用异常: {e}]"
        yield _mock_answer(query, context_docs)


def _docs_to_context(context_docs: list[dict]) -> str:
    """将 chunk 列表转换为上下文字符串"""
    if not context_docs:
        return "（未检索到相关上下文）"
    parts = []
    for i, doc in enumerate(context_docs, 1):
        text = doc.get("text", "").strip()
        if not text:
            continue
        chapter = doc.get("chapter", "")
        kp = doc.get("knowledge_point", "")
        meta = f"（{chapter} / {kp}）" if chapter or kp else ""
        parts.append(f"[{i}] {text}{meta}")
    return "\n\n".join(parts) if parts else "（未检索到相关上下文）"


def _mock_answer(query: str, context_docs: list[dict]) -> str:
    """模拟回答（未配置 API Key 时使用）"""
    if not context_docs:
        return "抱歉，未找到与该问题相关的参考资料。请尝试换个问法，或联系老师添加相关知识库内容。"
    parts = [f"根据检索到的资料，以下是与「{query}」相关的信息：\n"]
    for i, doc in enumerate(context_docs[:3]):
        text = doc["text"][:200]
        parts.append(f"[{i+1}] {text}")
    parts.append(f"\n（共检索到 {len(context_docs)} 条相关记录，请配置 LLM_API_KEY 以启用智能生成）")
    return "\n\n".join(parts)
