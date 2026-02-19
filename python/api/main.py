"""
FastAPI 入口 — 企业知识管理系统 REST API

提供三组接口:
  1. /api/ingest   — 文档上传 & 入库
  2. /api/qa       — 智能问答
  3. /api/admin    — 管理（统计、更新触发）
  4. /api/health   — 健康检查 & 监控指标
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.doc_parser_agent import DocumentChunk
from agents.knowledge_extract_agent import KnowledgeExtractAgent
from agents.knowledge_update_agent import ChangeType, DocumentChange, KnowledgeUpdateAgent
from agents.qa_agent import QAAgent
from config import settings, validate_settings
from orchestrator.graph import build_knowledge_graph_workflow
from services.knowledge_graph import KnowledgeGraphService
from services.vector_store import VectorStoreService
from utils import (
    RateLimitError,
    configure_logging,
    get_logger,
    log_metrics,
    register_exception_handlers,
)

# ── Logger ──────────────────────────────────────────────────────
logger = get_logger(__name__)

# ── Rate Limiting ──────────────────────────────────────────────
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

# ── Metrics ────────────────────────────────────────────────────
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

REQUEST_COUNTER = Counter(
    "api_requests_total",
    "Total API requests",
    ["endpoint", "method", "status_code"],
)
REQUEST_DURATION = Histogram(
    "api_request_duration_seconds",
    "API request duration",
    ["endpoint", "method"],
)

# ── Global Services ────────────────────────────────────────────
vector_store = VectorStoreService()
knowledge_graph = KnowledgeGraphService()
workflows: dict[str, Any] = {}


# ── Lifespan ───────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize logging
    configure_logging()
    
    # Validate settings
    validate_settings()
    logger.info("Configuration validated successfully")
    
    # Create upload directory
    os.makedirs(settings.upload_dir, exist_ok=True)
    
    # Initialize services
    try:
        await vector_store.init()
        logger.info("Vector store initialized")
    except Exception as e:
        logger.warning(f"Failed to initialize vector store: {e}")
    
    try:
        await knowledge_graph.init()
        logger.info("Knowledge graph initialized")
    except Exception as e:
        logger.warning(f"Failed to initialize knowledge graph: {e}")
    
    # Build workflows
    workflows.update(
        build_knowledge_graph_workflow(
            vector_store=vector_store,
            knowledge_graph=knowledge_graph,
        )
    )
    logger.info(f"Workflows built: {list(workflows.keys())}")
    
    # Instrument with Prometheus
    Instrumentator().instrument(app).expose(app)
    
    yield
    
    # Cleanup
    await knowledge_graph.close()
    logger.info("Application shutdown complete")


# ── App Initialization ─────────────────────────────────────────

app = FastAPI(
    title="AgentKnowledgeHub — 多Agent企业知识管理系统",
    description="支持多模态RAG、知识图谱、增量更新的企业级知识管理 API",
    version="2.0.0",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Custom exception handlers
register_exception_handlers(app)


# ── Request ID Middleware ──────────────────────────────────────

@app.middleware("http")
async def add_request_context(request: Request, call_next: Callable):
    """Add request ID and timing to all requests"""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.timestamp = time.time()
    
    start_time = time.time()
    try:
        response = await call_next(request)
    finally:
        duration = time.time() - start_time
        REQUEST_DURATION.labels(
            endpoint=request.url.path,
            method=request.method,
        ).observe(duration)
    
    response.headers["X-Request-ID"] = request_id
    return response


# ── Request / Response Models ──────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 5
    enable_graph_search: bool = True


class QuestionResponse(BaseModel):
    question: str
    answer: str
    confidence: float
    intent: str
    sources: list[dict[str, Any]]
    reasoning_steps: list[str]
    processing_time_ms: float


class IngestResponse(BaseModel):
    file_name: str
    chunks_count: int
    entities_count: int
    relations_count: int
    status: str
    processing_time_ms: float


class StatsResponse(BaseModel):
    vector_store: dict[str, Any]
    knowledge_graph: dict[str, Any]
    uptime_seconds: float


class UpdateRequest(BaseModel):
    file_path: str
    change_type: str = "modified"


class UpdateResponse(BaseModel):
    file_path: str
    vectors_added: int
    vectors_deleted: int
    entities_added: int
    relations_added: int
    success: bool
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: str
    uptime_seconds: float
    components: dict[str, str]


# ── Helper Functions ───────────────────────────────────────────

def record_request_metrics(endpoint: str, method: str, status_code: int):
    """Record request metrics"""
    REQUEST_COUNTER.labels(
        endpoint=endpoint,
        method=method,
        status_code=status_code,
    ).inc()


# ── Ingest Endpoints ──────────────────────────────────────────

@app.post("/api/ingest/upload", response_model=IngestResponse, tags=["文档入库"])
@limiter.limit(f"{settings.rate_limit_requests}/{settings.rate_limit_window_seconds}seconds")
async def upload_document(file: UploadFile = File(...), request: Request = None):
    """上传并解析文档，自动入库到向量库和知识图谱"""
    start_time = time.time()
    
    save_path = os.path.join(settings.upload_dir, file.filename or "unknown")
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ingest_wf = workflows.get("ingest")
    if not ingest_wf:
        record_request_metrics("/api/ingest/upload", "POST", 503)
        raise HTTPException(status_code=503, detail="Ingest workflow not initialized")

    result = await ingest_wf.ainvoke({"file_paths": [save_path]})
    chunks = result.get("chunks", [])
    extractions = result.get("extractions", [])
    total_entities = sum(len(e.entities) for e in extractions)
    total_relations = sum(len(e.relations) for e in extractions)
    
    duration_ms = (time.time() - start_time) * 1000
    record_request_metrics("/api/ingest/upload", "POST", 200)
    
    return IngestResponse(
        file_name=file.filename or "unknown",
        chunks_count=len(chunks),
        entities_count=total_entities,
        relations_count=total_relations,
        status="success",
        processing_time_ms=duration_ms,
    )


@app.post("/api/ingest/batch", response_model=list[IngestResponse], tags=["文档入库"])
@limiter.limit(f"{settings.rate_limit_requests * 2}/{settings.rate_limit_window_seconds}seconds")
async def upload_batch(files: list[UploadFile] = File(...)):
    """批量上传文档"""
    results = []
    for file in files:
        resp = await upload_document(file)
        results.append(resp)
    return results


# ── QA Endpoints ──────────────────────────────────────────────

@app.post("/api/qa/ask", response_model=QuestionResponse, tags=["智能问答"])
@limiter.limit(f"{settings.rate_limit_requests}/{settings.rate_limit_window_seconds}seconds")
async def ask_question(req: QuestionRequest, request: Request = None):
    """智能问答 — 混合检索 + 知识图谱推理"""
    start_time = time.time()
    
    qa_wf = workflows.get("qa")
    if not qa_wf:
        record_request_metrics("/api/qa/ask", "POST", 503)
        raise HTTPException(status_code=503, detail="QA workflow not initialized")

    result = await qa_wf.ainvoke({"question": req.question})
    qa_result = result.get("result")
    if not qa_result:
        record_request_metrics("/api/qa/ask", "POST", 500)
        raise HTTPException(status_code=500, detail="QA failed")

    duration_ms = (time.time() - start_time) * 1000
    record_request_metrics("/api/qa/ask", "POST", 200)
    
    return QuestionResponse(
        question=qa_result.question,
        answer=qa_result.answer,
        confidence=qa_result.confidence,
        intent=qa_result.intent.value,
        sources=[
            {
                "content": c.content[:200],
                "source": c.source,
                "score": c.score,
                "type": c.retrieval_type,
            }
            for c in qa_result.contexts
        ],
        reasoning_steps=qa_result.reasoning_steps,
        processing_time_ms=duration_ms,
    )


# ── Admin Endpoints ──────────────────────────────────────────

@app.get("/api/admin/stats", response_model=StatsResponse, tags=["系统管理"])
async def get_stats(request: Request = None):
    """获取系统统计信息"""
    vs_stats = await vector_store.get_stats()
    kg_stats = await knowledge_graph.get_stats()
    
    record_request_metrics("/api/admin/stats", "GET", 200)
    
    return StatsResponse(
        vector_store=vs_stats,
        knowledge_graph=kg_stats,
        uptime_seconds=time.time() - request.app.state.start_time if hasattr(request.app.state, "start_time") else 0,
    )


@app.post("/api/admin/update", response_model=UpdateResponse, tags=["系统管理"])
@limiter.limit(f"{settings.rate_limit_requests}/{settings.rate_limit_window_seconds}seconds")
async def trigger_update(req: UpdateRequest, request: Request = None):
    """手动触发知识更新"""
    start_time = time.time()
    
    update_wf = workflows.get("update")
    if not update_wf:
        record_request_metrics("/api/admin/update", "POST", 503)
        raise HTTPException(status_code=503, detail="Update workflow not initialized")

    change = DocumentChange(
        file_path=req.file_path,
        change_type=ChangeType(req.change_type),
    )
    result = await update_wf.ainvoke({"changes": [change]})
    results = result.get("results", [])
    if not results:
        record_request_metrics("/api/admin/update", "POST", 500)
        raise HTTPException(status_code=500, detail="Update failed")

    r = results[0]
    duration_ms = (time.time() - start_time) * 1000
    record_request_metrics("/api/admin/update", "POST", 200 if r.success else 500)
    
    return UpdateResponse(
        file_path=r.change.file_path,
        vectors_added=r.vectors_added,
        vectors_deleted=r.vectors_deleted,
        entities_added=r.entities_added,
        relations_added=r.relations_added,
        success=r.success,
        processing_time_ms=duration_ms,
    )


# ── Health & Monitoring ───────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse, tags=["系统管理"])
async def health(request: Request = None):
    """健康检查 — 返回系统状态"""
    uptime = time.time() - request.app.state.start_time if hasattr(request.app.state, "start_time") else 0
    
    record_request_metrics("/api/health", "GET", 200)
    
    return HealthResponse(
        status="ok",
        service="AgentKnowledgeHub",
        version="2.0.0",
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        uptime_seconds=uptime,
        components={
            "vector_store": "ready" if vector_store._store else "unavailable",
            "knowledge_graph": "ready" if knowledge_graph._driver else "unavailable",
            "workflows": "ready" if workflows else "unavailable",
        },
    )


# ── Startup Time Recording ────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    app.state.start_time = time.time()
    logger.info("Application startup complete", extra={"version": "2.0.0"})


# ── Entry Point ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.is_development,
        workers=settings.api_workers if settings.is_production else 1,
        timeout_keep_alive=settings.api_timeout,
    )
