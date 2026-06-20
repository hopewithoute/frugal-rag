from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.reranker import rerank_contexts, RerankerConfig
from app.graph.frontier import expand_frontier
from app.graph.ppr import run_ppr
from app.graph.bfs import bfs_with_rerank
from app.graph.adaptive import compute_adaptive_params
from app.graph.snapshot import get_active_snapshot, GraphSnapshot
from app.storage.search_repository import SearchRepository
from app.settings import get_settings


@dataclass
class RetrievalResult:
    query: str
    retrieval_mode: str
    snapshot_id: Optional[int]
    contexts: List[Dict[str, Any]]
    debug: Dict[str, Any]


async def retrieve(
    repo: SearchRepository,
    query: str,
    top_k: int = 12,
    retrieval_mode: str = "hybrid_ppr",
    query_embedding: Optional[List[float]] = None,
) -> RetrievalResult:
    settings = get_settings()
    import time
    timings: Dict[str, float] = {}

    snapshot = get_active_snapshot()
    if snapshot is None:
        try:
            from app.graph.snapshot import load_snapshot, set_active_snapshot
            from app.storage.models import GraphSnapshot
            from sqlalchemy import select as sel
            stmt = sel(GraphSnapshot).where(GraphSnapshot.active == True).order_by(GraphSnapshot.snapshot_id.desc()).limit(1)
            result = await repo.session.execute(stmt)
            entry = result.scalar_one_or_none()
            if entry:
                gs = load_snapshot(entry.snapshot_id, settings.SNAPSHOT_DIR)
                if gs:
                    set_active_snapshot(gs)
                    snapshot = gs
        except Exception:
            pass

    dense_hits: List[Dict[str, Any]] = []
    bm25_hits: List[Dict[str, Any]] = []

    if retrieval_mode in ("hybrid_ppr", "hybrid_bfs", "hybrid", "vector_only"):
        t0 = time.monotonic()
        dense_hits = await repo.vector_search(query_embedding, top_k=settings.VECTOR_TOP_K) if query_embedding else []
        timings["vector"] = round((time.monotonic() - t0) * 1000)

    if retrieval_mode in ("hybrid_ppr", "hybrid_bfs", "hybrid", "bm25_only"):
        t0 = time.monotonic()
        bm25_hits = await repo.bm25_search(query, top_k=settings.BM25_TOP_K)
        timings["bm25"] = round((time.monotonic() - t0) * 1000)

    if retrieval_mode == "vector_only":
        seed_scores = {h["chunk_id"]: h["score"] for h in dense_hits[:top_k]}
    elif retrieval_mode == "bm25_only":
        seed_scores = {h["chunk_id"]: h["score"] for h in bm25_hits[:top_k]}
    else:
        seed_scores = reciprocal_rank_fusion(
            dense_hits, bm25_hits,
            w_dense=settings.DENSE_WEIGHT, w_bm25=settings.BM25_WEIGHT, k=settings.RRF_K,
        )

    seed_chunk_ids = set(seed_scores.keys())
    evidence_paths: Dict[int, List[str]] = {}

    # BFS mode (inspired by LinearRAG)
    if retrieval_mode == "hybrid_bfs" and seed_chunk_ids:
        t0 = time.monotonic()

        chunk_to_entities_map, entity_to_chunks_map = {}, {}
        for cid in seed_chunk_ids:
            ents = await repo.get_mentions_for_chunks([cid])
            for e_list in ents.values():
                for e in e_list:
                    chunk_to_entities_map.setdefault(cid, []).append(e)
                    entity_to_chunks_map.setdefault(e, []).append(cid)

        if chunk_to_entities_map:
            all_ents = list(set(e for el in chunk_to_entities_map.values() for e in el))
            ent_chunks = await repo.get_chunks_for_entities(all_ents)
            for e, cs in ent_chunks.items():
                entity_to_chunks_map.setdefault(e, [])
                for c in cs:
                    if c not in seed_chunk_ids:
                        entity_to_chunks_map[e].append(c)

        # Get chunk texts for BFS reranking
        all_chunk_ids = list(set(list(seed_chunk_ids) + [c for cs in entity_to_chunks_map.values() for c in cs]))
        chunk_data = await repo.get_chunks_by_ids(all_chunk_ids)
        chunk_texts = {cid: data.get("text", "") for cid, data in chunk_data.items()}

        bfs_result = bfs_with_rerank(
            seed_scores=seed_scores,
            chunk_to_entities=chunk_to_entities_map,
            entity_to_chunks=entity_to_chunks_map,
            query=query,
            chunk_texts=chunk_texts,
            max_iterations=3,
            iteration_threshold=0.4,
            max_chunks=top_k * 2,
            max_entity_degree=settings.MAX_ENTITY_DEGREE_PER_QUERY,
        )

        timings["bfs"] = round((time.monotonic() - t0) * 1000)

        # Build evidence paths
        for cid in bfs_result.chunk_ids:
            if cid in bfs_result.evidence_paths:
                evidence_paths[cid] = bfs_result.evidence_paths[cid]

        final_scores = bfs_result.scores
        ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_chunk_ids = [cid for cid, _ in ranked]
        chunk_scores = {cid: s for cid, s in ranked}

    # PPR mode
    elif snapshot is not None and retrieval_mode == "hybrid_ppr" and seed_chunk_ids and snapshot.chunk_id_map:
        t0 = time.monotonic()

        chunk_to_entities_map, entity_to_chunks_map = {}, {}
        for cid in seed_chunk_ids:
            ents = await repo.get_mentions_for_chunks([cid])
            for e_list in ents.values():
                for e in e_list:
                    chunk_to_entities_map.setdefault(cid, []).append(e)
                    entity_to_chunks_map.setdefault(e, []).append(cid)

        if chunk_to_entities_map:
            all_ents = list(set(e for el in chunk_to_entities_map.values() for e in el))
            ent_chunks = await repo.get_chunks_for_entities(all_ents)
            for e, cs in ent_chunks.items():
                entity_to_chunks_map.setdefault(e, [])
                for c in cs:
                    if c not in seed_chunk_ids:
                        entity_to_chunks_map[e].append(c)

        mapped_seed = {snapshot.chunk_id_map[cid]: score for cid, score in seed_scores.items() if cid in snapshot.chunk_id_map}

        # Compute adaptive parameters
        adaptive = compute_adaptive_params(
            query=query,
            seed_scores=mapped_seed,
            corpus_size=snapshot.chunk_count,
            base_alpha=settings.PPR_ALPHA,
            base_max_iter=settings.PPR_MAX_ITER,
            base_max_nodes=settings.PPR_MAX_FRONTIER_NODES,
            base_max_edges=settings.PPR_MAX_FRONTIER_EDGES,
            base_max_hops=settings.PPR_MAX_HOPS,
        )

        frontier = expand_frontier(
            seed_chunk_ids=set(mapped_seed.keys()),
            entity_to_chunks={e: [snapshot.chunk_id_map.get(c, c) for c in cs] for e, cs in entity_to_chunks_map.items()},
            chunk_to_entities={snapshot.chunk_id_map.get(c, c): es for c, es in chunk_to_entities_map.items() if c in snapshot.chunk_id_map},
            max_nodes=adaptive.max_nodes,
            max_edges=adaptive.max_edges,
            max_hops=adaptive.max_hops,
            max_entity_degree=settings.MAX_ENTITY_DEGREE_PER_QUERY,
        )

        timings["frontier"] = round((time.monotonic() - t0) * 1000)

        chunk_nodes = frontier.chunk_ids

        p_seed = {nid: score for nid, score in mapped_seed.items() if nid in frontier.node_ids}
        if not p_seed:
            chunk_frontier = [n for n in frontier.node_ids if n < snapshot.chunk_count]
            p_seed = {nid: 1.0 / len(chunk_frontier) for nid in chunk_frontier} if chunk_frontier else {}

        t0 = time.monotonic()
        ppr_scores, ppr_paths = run_ppr(
            matrix=snapshot.matrix,
            seed_scores=p_seed,
            chunk_nodes=chunk_nodes,
            active_mask=snapshot.active_mask,
            alpha=adaptive.alpha,
            max_iter=adaptive.max_iter,
        )
        timings["ppr"] = round((time.monotonic() - t0) * 1000)

        reverse_map = {v: k for k, v in snapshot.chunk_id_map.items()}
        
        # Build evidence paths from PPR traversal
        evidence_paths: Dict[int, List[str]] = {}
        for matrix_idx, parents in ppr_paths.items():
            orig_cid = reverse_map.get(matrix_idx, matrix_idx)
            path = [f"query -> chunk_{orig_cid}"]
            
            # Trace back through entities
            for parent_idx in parents[:3]:  # limit depth
                orig_parent = reverse_map.get(parent_idx, parent_idx)
                if orig_parent != orig_cid:
                    # Check if parent is entity or chunk
                    if parent_idx >= snapshot.chunk_count:
                        entity_id = parent_idx - snapshot.chunk_count
                        path.append(f"entity_{entity_id}")
                    else:
                        path.append(f"chunk_{orig_parent}")
            
            evidence_paths[orig_cid] = path

        # Use PPR scores directly (not mixed with seed scores)
        final_scores: Dict[int, float] = {}
        for matrix_idx, ppr_s in ppr_scores.items():
            orig_cid = reverse_map.get(matrix_idx, matrix_idx)
            final_scores[orig_cid] = ppr_s

        ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_chunk_ids = [cid for cid, _ in ranked]
        chunk_scores = {cid: s for cid, s in ranked}
    else:
        ranked = sorted(seed_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_chunk_ids = [cid for cid, _ in ranked]
        chunk_scores = {cid: s for cid, s in ranked}

    chunk_data = await repo.get_chunks_by_ids(top_chunk_ids)

    contexts = []
    for cid in top_chunk_ids:
        data = chunk_data.get(cid, {})
        if not data:
            continue
        
        # Use evidence path from PPR if available, otherwise default
        path = evidence_paths.get(cid, [f"query -> chunk_{cid}"])
        
        contexts.append({
            "chunk_id": cid,
            "document_id": data.get("document_id"),
            "score": round(chunk_scores.get(cid, 0), 4),
            "text": data.get("text", ""),
            "evidence_path": path,
            "rerank_boost": None,
        })

    # Apply reranker AFTER PPR
    if contexts and retrieval_mode in ("hybrid_ppr", "hybrid"):
        t0 = time.monotonic()
        reranker_cfg = RerankerConfig(
            mode=settings.RERANKER_MODE,
            cross_encoder_model=settings.RERANKER_CROSS_ENCODER_MODEL,
            boost_exact_match=settings.RERANKER_BOOST_EXACT_MATCH,
            boost_short_chunk=settings.RERANKER_BOOST_SHORT_CHUNK,
            penalize_long_chunk=settings.RERANKER_PENALIZE_LONG_CHUNK,
        )
        contexts = rerank_contexts(contexts, query, reranker_cfg)
        timings["rerank"] = round((time.monotonic() - t0) * 1000)

    timings["total"] = sum(timings.values())

    frontier_nodes = 0
    frontier_edges = 0
    ppr_iters = 0
    if snapshot and retrieval_mode == "hybrid_ppr" and seed_chunk_ids:
        frontier_nodes = len(frontier.chunk_ids) + len(frontier.entity_ids)
        frontier_edges = frontier.num_edges
        ppr_iters = settings.PPR_MAX_ITER

    return RetrievalResult(
        query=query,
        retrieval_mode=retrieval_mode,
        snapshot_id=snapshot.snapshot_id if snapshot else None,
        contexts=contexts,
        debug={
            "vector_hits": len(dense_hits),
            "bm25_hits": len(bm25_hits),
            "frontier_nodes": frontier_nodes,
            "frontier_edges": frontier_edges,
            "ppr_iter": ppr_iters,
            "latency_ms": timings,
        },
    )
