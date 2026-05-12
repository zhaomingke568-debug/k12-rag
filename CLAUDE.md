# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

K12 Education Knowledge Base Q&A System using RAG (Retrieval-Augmented Generation) with LangGraph + Milvus Lite + BGE Embeddings + Alibaba Bailian LLM. Supports hybrid search (dense vectors + BM25 with RRF fusion), Adaptive RAG (complexity-based routing), and Corrective RAG (quality evaluation with retry).

## Development Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run development server
uvicorn main:app --reload

# Run production
python main.py

# Docker (full Milvus stack instead of Lite)
docker-compose up -d
```

## Architecture

```
Client → FastAPI (main.py) → Services (rag_service, document_service, graph_service)
                              ↓
                         LangGraph Workflow
                         classify → retrieve → generate → evaluate
                             ↑                        ↓
                         re_retrieve ←─────── accept/retry/give_up
                              ↓
                    Hybrid Search (Milvus + BM25 + RRF)
                              ↓
                    Knowledge Graph (Neo4j) ← 文档入仓时 LLM 自动抽取
```

**LangGraph Nodes** (`core/nodes/`):
- `query_classifier.py` — Adaptive RAG: classifies query complexity (simple/medium/complex) to determine retrieval top_k
- `retriever.py` — Hybrid search using `K12VectorStore.hybrid_search()` with complexity-based top_k; supports graph-enhanced expansion via `GraphService`
- `generator.py` — LLM generation via Alibaba Bailian API (qwen-plus)
- `evaluator.py` — Corrective RAG: checks answer quality (has docs, non-empty, relevance >= 0.5), retries up to 2 times with expanded retrieval

**Hybrid Search** (`core/vectorstore.py`): `K12VectorStore` combines Milvus Lite dense vectors + BM25 sparse vectors using Reciprocal Rank Fusion (RRF).

**Ingestion Pipeline** (`ingestion/`): `loader` (PDF/MD/TXT) → `chunker` (recursive/semantic/markdown) → Milvus + SQLite insert → `graph_builder.py` (LLM auto-extraction to Neo4j).

**Knowledge Graph** (`core/graph_store.py` + `services/graph_service.py`):
- Neo4j 作为主图数据库，SQLite 作为旁路索引备份
- 文档入仓时 LLM 自动从 chunk 抽取节点（Subject/Chapter/KnowledgePoint/Concept/Formula/QuestionType/DocumentChunk）和边（BELONGS_TO/HAS_CONCEPT/HAS_FORMULA/PREREQUISITE_OF/RELATED_TO/APPEARS_IN/TESTED_AS）
- 图谱查询 API：子树、按学科/年级检索、前置依赖链、节点路径查询
- RAG 检索增强：通过 RELATED_TO/PREREQUISITE_OF 边扩展召回相关知识点

**Data Models**: Pydantic schemas in `models/schemas.py`, SQLAlchemy ORM in `models/db_models.py` (Document, KnowledgePoint, QARecord, EvaluationRecord).

## Key Configuration

Environment variables via `config.py`:
- `LLM_API_KEY`, `LLM_API_BASE` — Alibaba Bailian API
- `EMBEDDING_MODEL_PATH` — BGE embedding model location
- `MILVUS_DB_PATH` — Milvus Lite database path
- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` — Neo4j connection (optional, `NEO4J_ENABLED=false` by default)
- `NEO4J_ENABLED` — set to `true` to enable knowledge graph features

## Important Notes

- Uses `SQLite` (`k12_business.db`) for structured data and `Milvus Lite` for vector storage
- The `static/index.html` is a single-page admin UI for the system
- Evaluation scripts in `evaluation/` use RAGAS for metrics (faithfulness, answer_relevancy, context_recall, context_precision)
- No formal test suite exists — testing is done via evaluation pipeline
- Knowledge graph is optional — requires Neo4j running and `NEO4J_ENABLED=true` in `.env`
- Graph extraction runs automatically on document ingestion when Neo4j is enabled
