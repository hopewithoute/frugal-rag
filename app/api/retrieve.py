from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from app.api.auth import verify_api_key
from app.storage.db import get_db_session
from sqlalchemy.ext.asyncio import AsyncSession
from app.storage.search_repository import SearchRepository
from app.retrieval.retriever import retrieve
from app.retrieval.packer import pack_contexts
from app.embedding.factory import create_embedding_runtime
from app.settings import get_settings
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = Field(default=12, le=1000)
    mode: str = Field(default="hybrid_ppr", description="hybrid_ppr, hybrid_bfs, hybrid, vector_only, bm25_only")
    filters: Optional[Dict[str, Any]] = None


class ContextItem(BaseModel):
    chunk_id: int
    document_id: Optional[int] = None
    score: float
    text: str
    evidence_path: List[str] = []
    rerank_boost: Optional[float] = None


class RetrieveResponse(BaseModel):
    query: str
    retrieval_mode: str
    snapshot_id: Optional[int] = None
    contexts: List[ContextItem]
    debug: Dict[str, Any]


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_context(
    request: RetrieveRequest,
    _: None = Depends(verify_api_key),
    session: AsyncSession = Depends(get_db_session),
):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    settings = get_settings()

    try:
        query_embedding = None
        if request.mode in ("hybrid_ppr", "hybrid_bfs", "hybrid", "vector_only"):
            try:
                embedder = create_embedding_runtime(settings)
                embeddings = embedder.create_embeddings([request.query])
                if embeddings:
                    query_embedding = embeddings[0]
            except Exception as e:
                logger.warning(f"Embedding failed, falling back to BM25: {e}")

        repo = SearchRepository(session)
        result = await retrieve(
            repo=repo,
            query=request.query,
            top_k=request.top_k,
            retrieval_mode=request.mode,
            query_embedding=query_embedding,
        )

        packed = pack_contexts(result.contexts, top_k=request.top_k)

        try:
            from app.storage.models import RetrievalAudit
            audit = RetrievalAudit(
                query=request.query,
                chunk_ids=[c["chunk_id"] for c in packed],
                scores=[c["score"] for c in packed],
                latency_ms=result.debug.get("latency_ms", {}).get("total", 0),
                snapshot_id=result.snapshot_id,
            )
            session.add(audit)
            await session.commit()
        except Exception:
            pass

        return RetrieveResponse(
            query=result.query,
            retrieval_mode=result.retrieval_mode,
            snapshot_id=result.snapshot_id,
            contexts=[ContextItem(**c) for c in packed],
            debug=result.debug,
        )

    except Exception as e:
        logger.exception(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
