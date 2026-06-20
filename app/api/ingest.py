from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from app.api.auth import verify_api_key
from app.storage.db import get_db_session
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from app.storage.models import Document, Chunk, Mention, Entity
from app.chunking.factory import create_chunker
from app.chunking.contracts import ChunkDocumentInput, ChunkingOptions
from app.extraction.factory import create_term_extractor
from app.extraction.contracts import Chunk as ExtractionChunk
from app.extraction.canonicalizer import normalize_entity, canonical_entity, fuzzy_match_entity
from app.embedding.factory import create_embedding_runtime
from app.graph.coo_log import COOLog
from app.settings import get_settings
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    document_id: Optional[str] = None
    source_uri: Optional[str] = None
    text: str
    metadata: Optional[Dict[str, Any]] = None


class IngestResponse(BaseModel):
    status: str
    document_id: str
    chunks_created: int
    entities_extracted: int
    edges_created: int


@router.post("/ingest/document", response_model=IngestResponse)
async def ingest_document(
    request: IngestRequest,
    _: None = Depends(verify_api_key),
    session: AsyncSession = Depends(get_db_session),
):
    settings = get_settings()

    try:
        doc = Document(
            tenant_id="",
            source_uri=request.source_uri,
            metadata_=request.metadata,
        )
        session.add(doc)
        await session.flush()
        doc_id = doc.id

        chunker = create_chunker(settings)
        chunks = chunker.chunk_document(
            ChunkDocumentInput(content=request.text, source_type="text"),
            ChunkingOptions(
                target_tokens=settings.CHUNK_SIZE_TOKENS,
                overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
            ),
        )

        extractor = create_term_extractor(settings)
        ext_chunks = [ExtractionChunk(chunk_id=str(i), content=c.content) for i, c in enumerate(chunks)]
        from app.extraction.factory import get_gliner_labels
        labels = get_gliner_labels()
        entities = extractor.extract_terms(ext_chunks, labels, threshold=settings.TERM_EXTRACTOR_THRESHOLD)

        chunk_ids = []
        for c in chunks:
            chunk = Chunk(
                document_id=doc_id,
                text=c.content,
                start_offset=c.start_offset,
                end_offset=c.end_offset,
            )
            session.add(chunk)
            await session.flush()
            chunk_ids.append(chunk.chunk_id)

        if settings.EMBEDDING_BASE_URL:
            try:
                embedder = create_embedding_runtime(settings)
                texts = [c.content for c in chunks]
                embeddings = embedder.create_embeddings(texts)
                for i, emb in enumerate(embeddings):
                    if i < len(chunk_ids) and len(emb) == settings.EMBEDDING_DIMENSIONS:
                        chunk_obj = await session.get(Chunk, chunk_ids[i])
                        if chunk_obj:
                            chunk_obj.embedding = emb
            except Exception as e:
                logger.warning(f"Embedding failed: {e}")

        entity_map: Dict[str, int] = {}
        for ent in entities:
            norm = normalize_entity(ent.text)
            if norm in entity_map:
                continue
            if len(entity_map) >= settings.MAX_ENTITIES_PER_CHUNK:
                break

            # Try exact match first
            existing = await session.execute(
                select(Entity).where(Entity.canonical_name == norm, Entity.active == True)
            )
            existing_entity = existing.scalar_one_or_none()

            if existing_entity:
                entity_map[norm] = existing_entity.entity_id
                continue

            # Try fuzzy match against existing entities
            all_entities_result = await session.execute(
                select(Entity.canonical_name).where(Entity.active == True)
            )
            existing_names = [row[0] for row in all_entities_result.all()]
            fuzzy_match = fuzzy_match_entity(ent.text, existing_names, threshold=0.85)

            if fuzzy_match:
                matched_entity = await session.execute(
                    select(Entity).where(Entity.canonical_name == fuzzy_match, Entity.active == True)
                )
                matched = matched_entity.scalar_one_or_none()
                if matched:
                    entity_map[norm] = matched.entity_id
                    # Add alias (skip if exists)
                    from app.storage.models import EntityAlias
                    try:
                        alias = EntityAlias(alias=norm, entity_id=matched.entity_id, confidence=0.9)
                        session.add(alias)
                    except Exception:
                        pass  # Alias already exists
                    continue

            # Create new entity
            new_entity = Entity(canonical_name=norm, entity_type=ent.label)
            session.add(new_entity)
            await session.flush()
            entity_map[norm] = new_entity.entity_id

        edges_created = 0
        for ent in entities:
            norm = normalize_entity(ent.text)
            if norm not in entity_map:
                continue
            eid = entity_map[norm]
            cid_idx = int(ent.chunk_id)
            if cid_idx < len(chunk_ids):
                cid = chunk_ids[cid_idx]
                existing_mention = await session.execute(
                    select(Mention).where(Mention.chunk_id == cid, Mention.entity_id == eid)
                )
                if not existing_mention.scalar_one_or_none():
                    mention = Mention(
                        chunk_id=cid,
                        entity_id=eid,
                        surface_text=ent.text,
                        confidence=ent.confidence,
                    )
                    session.add(mention)
                    edges_created += 1

        for eid in entity_map.values():
            entity_obj = await session.get(Entity, eid)
            if entity_obj:
                df_result = await session.execute(
                    select(func.count(func.distinct(Mention.chunk_id))).where(Mention.entity_id == eid)
                )
                entity_obj.document_frequency = df_result.scalar() or 0
                degree_result = await session.execute(
                    select(func.count(Mention.mention_id)).where(Mention.entity_id == eid)
                )
                entity_obj.degree = degree_result.scalar() or 0

        await session.commit()

        return IngestResponse(
            status="accepted",
            document_id=request.document_id or f"doc_{doc_id}",
            chunks_created=len(chunk_ids),
            entities_extracted=len(entity_map),
            edges_created=edges_created,
        )

    except Exception as e:
        await session.rollback()
        logger.exception(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
