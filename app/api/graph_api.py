from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from app.api.auth import verify_api_key
from app.storage.db import get_db_session
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete
from app.storage.models import Chunk, Entity, Mention, GraphSnapshot, Document
from app.graph.coo_log import COOLog
from app.graph.compiler import compile_snapshot
from app.graph.snapshot import GraphSnapshot as GSSnapshot, save_snapshot, set_active_snapshot, get_active_snapshot
from app.storage.search_repository import SearchRepository
from app.settings import get_settings
import numpy as np
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


class CompileRequest(BaseModel):
    mode: str = "full"
    publish_on_success: bool = True


class CompileResponse(BaseModel):
    status: str
    snapshot_id: Optional[int] = None
    num_chunk_nodes: int = 0
    num_entity_nodes: int = 0
    num_directed_edges: int = 0
    tombstones_removed: int = 0


class SnapshotInfo(BaseModel):
    snapshot_id: int
    version: str
    num_chunk_nodes: int
    num_entity_nodes: int
    num_directed_edges: int
    active: bool


@router.post("/graph/compile", response_model=CompileResponse)
async def compile_graph(
    request: CompileRequest,
    _: None = Depends(verify_api_key),
    session: AsyncSession = Depends(get_db_session),
):
    settings = get_settings()

    try:
        repo = SearchRepository(session)

        total_chunks = await repo.get_total_chunks()
        total_entities = await repo.get_total_entities()

        if total_chunks == 0:
            return CompileResponse(status="empty", num_chunk_nodes=0, num_entity_nodes=0, num_directed_edges=0)

        # Check tombstone ratio for auto-compaction
        tombstones_removed = 0
        if request.mode in ("full", "compact"):
            inactive_count = await session.execute(
                select(func.count(Chunk.chunk_id)).where(Chunk.active == False)
            )
            inactive = inactive_count.scalar() or 0
            total_all = await session.execute(select(func.count(Chunk.chunk_id)))
            total_all_count = total_all.scalar() or 1

            tombstone_ratio = inactive / total_all_count
            if tombstone_ratio > settings.TOMBSTONE_COMPACTION_THRESHOLD or request.mode == "compact":
                tombstones_removed = await _compact_mentions(session, inactive)

        # Build COO log from active mentions only
        coo = COOLog()

        # Join with active chunks to filter deleted ones
        mentions_stmt = (
            select(Mention.chunk_id, Mention.entity_id, Mention.confidence)
            .join(Chunk, Chunk.chunk_id == Mention.chunk_id)
            .where(Chunk.active == True)
        )
        result = await session.execute(mentions_stmt)
        rows = result.all()

        if not rows:
            return CompileResponse(status="empty", num_chunk_nodes=0, num_entity_nodes=0, num_directed_edges=0)

        all_chunk_ids = sorted({row.chunk_id for row in rows})
        chunk_id_map = {cid: idx for idx, cid in enumerate(all_chunk_ids)}

        all_entity_ids = sorted({row.entity_id for row in rows})
        entity_id_map = {eid: idx for idx, eid in enumerate(all_entity_ids)}

        for row in rows:
            chunk_node = chunk_id_map[row.chunk_id]
            entity_node = len(all_chunk_ids) + entity_id_map[row.entity_id]
            coo.append_bidirectional(chunk_node, entity_node, row.confidence)

        entity_doc_freq = await repo.get_entity_doc_freq()
        entity_degree = await repo.get_entity_degree()
        active_mask = np.ones(len(all_chunk_ids), dtype=bool)

        # Get entity names for stop-entity filtering
        entity_names_result = await session.execute(
            select(Entity.entity_id, Entity.canonical_name).where(Entity.entity_id.in_(all_entity_ids))
        )
        entity_names = {row.entity_id: row.canonical_name for row in entity_names_result.all()}

        matrix = compile_snapshot(
            coo_log=coo,
            chunk_count=len(all_chunk_ids),
            entity_count=len(all_entity_ids),
            entity_doc_freq=entity_doc_freq,
            entity_degree=entity_degree,
            active_chunks_mask=active_mask,
            entity_names=entity_names,
        )

        snapshot_entry = GraphSnapshot(
            version=f"v{len(all_chunk_ids)}_{len(all_entity_ids)}",
            num_chunk_nodes=len(all_chunk_ids),
            num_entity_nodes=len(all_entity_ids),
            num_directed_edges=len(coo),
            format="csr",
            active=False,
        )
        session.add(snapshot_entry)
        await session.flush()

        gs = GSSnapshot(
            snapshot_id=snapshot_entry.snapshot_id,
            version=snapshot_entry.version,
            matrix=matrix,
            chunk_count=len(all_chunk_ids),
            entity_count=len(all_entity_ids),
            active_mask=active_mask,
            chunk_id_map=chunk_id_map,
        )

        save_snapshot(gs, settings.SNAPSHOT_DIR)

        if request.publish_on_success:
            prev = await session.execute(
                select(GraphSnapshot).where(GraphSnapshot.active == True)
            )
            for old in prev.scalars().all():
                old.active = False

            snapshot_entry.active = True
            set_active_snapshot(gs)

        await session.commit()

        return CompileResponse(
            status="compiled",
            snapshot_id=snapshot_entry.snapshot_id,
            num_chunk_nodes=len(all_chunk_ids),
            num_entity_nodes=len(all_entity_ids),
            num_directed_edges=len(coo),
            tombstones_removed=tombstones_removed,
        )

    except Exception as e:
        await session.rollback()
        logger.exception(f"Graph compile failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def _compact_mentions(session: AsyncSession, inactive_count: int) -> int:
    """Remove mentions for inactive chunks and update entity stats."""
    # Delete mentions for inactive chunks
    delete_stmt = delete(Mention).where(
        Mention.chunk_id.in_(
            select(Chunk.chunk_id).where(Chunk.active == False)
        )
    )
    result = await session.execute(delete_stmt)
    deleted = result.rowcount

    # Update entity degree and doc frequency
    entities = await session.execute(select(Entity.entity_id))
    for (eid,) in entities.all():
        df_result = await session.execute(
            select(func.count(func.distinct(Mention.chunk_id))).where(Mention.entity_id == eid)
        )
        df = df_result.scalar() or 0

        degree_result = await session.execute(
            select(func.count(Mention.mention_id)).where(Mention.entity_id == eid)
        )
        degree = degree_result.scalar() or 0

        entity = await session.get(Entity, eid)
        if entity:
            entity.document_frequency = df
            entity.degree = degree

    logger.info(f"Compaction: removed {deleted} mentions for {inactive_count} inactive chunks")
    return deleted


@router.get("/graph/snapshot/active", response_model=Optional[SnapshotInfo])
async def get_active_snapshot_info(
    _: None = Depends(verify_api_key),
    session: AsyncSession = Depends(get_db_session),
):
    gs = get_active_snapshot()
    if gs is None:
        stmt = select(GraphSnapshot).where(GraphSnapshot.active == True).order_by(GraphSnapshot.snapshot_id.desc()).limit(1)
        result = await session.execute(stmt)
        entry = result.scalar_one_or_none()
        if entry is None:
            return None
        return SnapshotInfo(
            snapshot_id=entry.snapshot_id,
            version=entry.version,
            num_chunk_nodes=entry.num_chunk_nodes,
            num_entity_nodes=entry.num_entity_nodes,
            num_directed_edges=entry.num_directed_edges,
            active=entry.active,
        )

    return SnapshotInfo(
        snapshot_id=gs.snapshot_id,
        version=gs.version,
        num_chunk_nodes=gs.chunk_count,
        num_entity_nodes=gs.entity_count,
        num_directed_edges=0,
        active=True,
    )
