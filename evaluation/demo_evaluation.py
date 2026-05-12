#!/usr/bin/env python
"""RAGAS 评估模块演示脚本

展示评估模块的两种工作模式：
1. 离线评估 (offline): 给定 question/answer/contexts，直接评测回答质量
2. 实时评估 (live): 给定问题，先用 RAG 系统回答，再用 RAGAS 评估

用法:
    python evaluation/demo_evaluation.py [--offline] [--live] [--limit N]
"""

import argparse
import asyncio
import sys
import os

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 绕过代理（如果有的话）
for k in list(os.environ.keys()):
    if "proxy" in k.lower():
        del os.environ[k]

from datasets import Dataset

from evaluation.ragas_evaluator import RAGASEvaluator
from evaluation.dataset_builder import EvalDatasetBuilder
from evaluation.pipeline import run_live_evaluation
from evaluation.schemas import eval_result_to_dict


# ---------------------------------------------------------------------------
# 示例数据集（数学问题 + 标准答案 + 上下文）
# ---------------------------------------------------------------------------
SAMPLE_DATASET = [
    {
        "question": "什么是一元一次方程？",
        "answer": "一元一次方程是只含有一个未知数，且未知数的最高次数为1的等式。例如 x+3=7 就是一元一次方程。",
        "contexts": [
            "一元一次方程是方程的一种基本形式，它只有一个未知数（通常记为 x），且未知数的指数为1。一般形式为 ax+b=0（其中 a≠0）。",
            "方程是指含有未知数的等式。一元一次方程是只含有一个未知数，并且未知数的最高次数为1次的整式方程。",
        ],
        "ground_truth": "一元一次方程是只含有一个未知数，且未知数的最高次数为1的等式，一般形式为 ax+b=0（a≠0）。",
    },
    {
        "question": "如何解 x+5=12 这个方程？",
        "answer": "将等式两边同时减去5，得到 x=12-5=7。所以方程的解是 x=7。",
        "contexts": [
            "解一元一次方程的基本思路是移项：将含有未知数的项移到一边，常数项移到另一边。然后合并同类项，最后两边同时除以未知数的系数。",
            "对于 x+5=12，移项得 x=12-5，计算得 x=7。验证：代入原方程，7+5=12，等式成立。",
        ],
        "ground_truth": "解 x+5=12，将两边同时减去5得 x=7。",
    },
    {
        "question": "一元一次方程和二元一次方程有什么区别？",
        "answer": "一元一次方程只有一个未知数，而二元一次方程有两个未知数。例如 x+2y=8 含有 x 和 y 两个未知数，是二元方程。",
        "contexts": [
            "一元一次方程：未知数个数为1，最高次数为1。形式：ax+b=0",
            "二元一次方程：未知数个数为2，最高次数为1。形式：ax+by+c=0，需要两个方程才能求解。",
        ],
        "ground_truth": "一元一次方程只有1个未知数，二元一次方程有2个未知数。",
    },
]


# ---------------------------------------------------------------------------
# 离线评估演示
# ---------------------------------------------------------------------------
async def demo_offline():
    """离线评估：直接用 RAGAS 评测已有的 question/answer/contexts"""
    print("\n" + "=" * 60)
    print("  模式 1: 离线评估 (Offline Evaluation)")
    print("=" * 60)
    print("""
原理: 给定 question + answer + contexts（不需要调用 RAG 系统），
      RAGAS 通过 LLM 判断回答质量。

评测指标:
  - faithfulness     : 回答是否忠实于检索上下文（无幻觉）
  - answer_relevancy: 回答与问题的相关程度
  - context_precision: 检索上下文是否精确（无无关信息）
  - context_recall   : 上下文是否覆盖了答案所需信息（需 ground_truth）
""")

    # 构建数据集
    dataset = EvalDatasetBuilder.from_dicts(SAMPLE_DATASET)
    print(f"[数据] 已加载 {dataset.length} 条评估样本")

    for i, row in enumerate(dataset):
        print(f"\n[样本 {i+1}]")
        print(f"  Q: {row['question']}")
        print(f"  A: {row['answer'][:80]}...")
        print(f"  C: {len(row['contexts'])} 个上下文片段")

    # 执行评估
    print("\n[评估] 启动 RAGASEvaluator（使用阿里百炼 LLM）...")
    evaluator = RAGASEvaluator()
    result = await evaluator.evaluate_dataset(
        dataset,
        metrics=["faithfulness", "answer_relevancy", "context_precision", "context_recall"],
    )

    # 打印结果
    print(f"\n{'='*60}")
    print("  评估结果")
    print(f"{'='*60}")
    print(f"  {'指标':<25} {'得分':>8}")
    print(f"  {'-'*40}")
    for metric, score in sorted(result.scores.items()):
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"  {metric:<25} {score:.4f}  {bar}")

    print(f"\n  样本详情:")
    for i, sample in enumerate(result.samples):
        print(f"\n  [样本 {i+1}] {sample.question[:40]}...")
        for m, s in sample.scores.items():
            print(f"    {m}: {s:.4f}")

    return result


# ---------------------------------------------------------------------------
# 实时评估演示
# ---------------------------------------------------------------------------
async def demo_live(limit: int = 2):
    """实时评估：先用 RAG 系统回答问题，再评测"""
    print("\n" + "=" * 60)
    print("  模式 2: 实时评估 (Live Evaluation)")
    print("=" * 60)
    print("""
原理: 给定问题列表，先调用 RAG 系统得到 answer + retrieved_contexts，
      再用 RAGAS 对生成的回答进行质量评估。

流程:
  问题 → RAG系统(分类→检索→生成→评估) → 回答+上下文 → RAGAS评估
""")

    questions = [d["question"] for d in SAMPLE_DATASET[:limit]]
    ground_truths = [d["ground_truth"] for d in SAMPLE_DATASET[:limit]]

    print(f"[数据] 准备 {len(questions)} 个问题进行实时评估")
    for i, q in enumerate(questions):
        print(f"  Q{i+1}: {q}")

    # 初始化向量存储和 RAG 图
    from core.vectorestore import K12VectorStore
    from core.graph import build_rag_graph

    print("\n[初始化] 加载向量存储和 RAG 工作流...")
    vector_store = K12VectorStore()
    stats = vector_store.collection_stats
    print(f"  Milvus 集合: {stats.get('row_count', 0)} 条向量")
    print(f"  Embedding: {os.path.basename(sys.executable)}/{os.environ.get('EMBEDDING_MODEL', 'BAAI/bge-small-zh-v1.5')}")

    if stats.get("row_count", 0) == 0:
        print("\n  [警告] 向量库为空！实时评估需要先有文档入仓。")
        print("  请先通过 /api/v1/documents/upload 上传教材文档。")
        print("  跳过实时评估。")
        return None

    # 执行实时评估
    print("\n[评估] 调用 RAG 系统 + RAGAS 评估...")
    result = await run_live_evaluation(
        questions=questions,
        vector_store=vector_store,
        metrics=["faithfulness", "answer_relevancy", "context_precision"],
        ground_truths=ground_truths,
        name="demo_live_eval",
    )

    return result


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------
async def main():
    parser = argparse.ArgumentParser(description="RAGAS 评估演示")
    parser.add_argument("--offline", action="store_true", help="仅运行离线评估")
    parser.add_argument("--live", action="store_true", help="仅运行实时评估")
    parser.add_argument("--limit", type=int, default=2, help="实时评估的问题数量")
    args = parser.parse_args()

    # 默认两种都跑
    run_offline = args.offline or not args.live
    run_live = args.live or not args.offline

    if run_offline:
        await demo_offline()

    if run_live:
        result = await demo_live(limit=args.limit)
        if result is None:
            print("\n[跳过] 实时评估因向量库为空而跳过")

    print("\n[完成] 演示结束")


if __name__ == "__main__":
    asyncio.run(main())
