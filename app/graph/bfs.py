"""BFS retrieval mode inspired by LinearRAG.
Uses BFS with semantic bridging for multi-hop reasoning.
"""
import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BFSResult:
    chunk_ids: List[int]
    scores: Dict[int, float]
    evidence_paths: Dict[int, List[str]]
    iterations: int


def bfs_retrieve(
    seed_scores: Dict[int, float],
    chunk_to_entities: Dict[int, List[int]],
    entity_to_chunks: Dict[int, List[int]],
    query_embedding: Optional[np.ndarray] = None,
    chunk_embeddings: Optional[Dict[int, np.ndarray]] = None,
    max_iterations: int = 3,
    iteration_threshold: float = 0.4,
    max_chunks: int = 1000,
    max_entity_degree: int = 500,
) -> BFSResult:
    """BFS retrieval with semantic bridging.
    
    Unlike PPR which propagates scores through entity graph,
    BFS follows entity connections and re-ranks by query similarity.
    
    Args:
        seed_scores: Initial chunk scores from RRF fusion
        chunk_to_entities: Mapping chunk_id -> [entity_ids]
        entity_to_chunks: Mapping entity_id -> [chunk_ids]
        query_embedding: Query embedding for semantic similarity
        chunk_embeddings: Mapping chunk_id -> embedding vector
        max_iterations: Maximum BFS iterations
        iteration_threshold: Stop if no new chunks above this similarity
        max_chunks: Maximum chunks to collect
        max_entity_degree: Skip entities with degree > threshold
    """
    visited_chunks: Set[int] = set(seed_scores.keys())
    visited_entities: Set[int] = set()
    
    current_chunks = set(seed_scores.keys())
    all_scores: Dict[int, float] = dict(seed_scores)
    evidence_paths: Dict[int, List[str]] = {
        cid: [f"query -> chunk_{cid}"] for cid in seed_scores
    }
    
    iterations = 0
    
    for iteration in range(max_iterations):
        iterations = iteration + 1
        
        # Find entities from current chunks
        next_entities: Set[int] = set()
        for chunk_id in current_chunks:
            entities = chunk_to_entities.get(chunk_id, [])
            for e in entities:
                if e not in visited_entities:
                    degree = len(entity_to_chunks.get(e, []))
                    if degree <= max_entity_degree:
                        next_entities.add(e)
                        visited_entities.add(e)
        
        if not next_entities:
            break
        
        # Find connected chunks via entities
        next_chunks: Set[int] = set()
        for e in next_entities:
            for c in entity_to_chunks.get(e, []):
                if c not in visited_chunks:
                    next_chunks.add(c)
                    visited_chunks.add(c)
                    # Track evidence path
                    evidence_paths[c] = [f"query -> chunk_{c} (via entity_{e})"]
        
        if not next_chunks:
            break
        
        # Score new chunks by semantic similarity to query
        if query_embedding is not None and chunk_embeddings:
            new_scores = _compute_similarity_scores(
                list(next_chunks), query_embedding, chunk_embeddings
            )
            
            # Check iteration threshold
            max_new_score = max(new_scores.values()) if new_scores else 0
            if max_new_score < iteration_threshold:
                break
            
            all_scores.update(new_scores)
        else:
            # Without embeddings, use uniform scores
            for c in next_chunks:
                all_scores[c] = 0.1  # Low score for discovered chunks
        
        current_chunks = next_chunks
        
        # Check max chunks limit
        if len(all_scores) >= max_chunks:
            break
    
    # Sort by score and return top chunks
    ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    chunk_ids = [cid for cid, _ in ranked[:max_chunks]]
    
    return BFSResult(
        chunk_ids=chunk_ids,
        scores=all_scores,
        evidence_paths=evidence_paths,
        iterations=iterations,
    )


def _compute_similarity_scores(
    chunk_ids: List[int],
    query_embedding: np.ndarray,
    chunk_embeddings: Dict[int, np.ndarray],
) -> Dict[int, float]:
    """Compute cosine similarity between query and chunks."""
    scores = {}
    query_norm = np.linalg.norm(query_embedding)
    
    for cid in chunk_ids:
        emb = chunk_embeddings.get(cid)
        if emb is None:
            continue
        
        # Cosine similarity
        dot = np.dot(query_embedding, emb)
        norm = query_norm * np.linalg.norm(emb)
        if norm > 0:
            scores[cid] = float(dot / norm)
        else:
            scores[cid] = 0.0
    
    return scores


def bfs_with_rerank(
    seed_scores: Dict[int, float],
    chunk_to_entities: Dict[int, List[int]],
    entity_to_chunks: Dict[int, List[int]],
    query: str,
    chunk_texts: Dict[int, str],
    max_iterations: int = 3,
    iteration_threshold: float = 0.4,
    max_chunks: int = 1000,
    max_entity_degree: int = 500,
) -> BFSResult:
    """BFS retrieval with text-based reranking.
    
    Alternative to BFS with embeddings - uses text similarity
    instead of embedding similarity for scoring new chunks.
    """
    visited_chunks: Set[int] = set(seed_scores.keys())
    visited_entities: Set[int] = set()
    
    current_chunks = set(seed_scores.keys())
    all_scores: Dict[int, float] = dict(seed_scores)
    evidence_paths: Dict[int, List[str]] = {
        cid: [f"query -> chunk_{cid}"] for cid in seed_scores
    }
    
    iterations = 0
    query_words = set(query.lower().split())
    
    for iteration in range(max_iterations):
        iterations = iteration + 1
        
        # Find entities from current chunks
        next_entities: Set[int] = set()
        for chunk_id in current_chunks:
            entities = chunk_to_entities.get(chunk_id, [])
            for e in entities:
                if e not in visited_entities:
                    degree = len(entity_to_chunks.get(e, []))
                    if degree <= max_entity_degree:
                        next_entities.add(e)
                        visited_entities.add(e)
        
        if not next_entities:
            break
        
        # Find connected chunks via entities
        next_chunks: Set[int] = set()
        for e in next_entities:
            for c in entity_to_chunks.get(e, []):
                if c not in visited_chunks:
                    next_chunks.add(c)
                    visited_chunks.add(c)
                    evidence_paths[c] = [f"query -> chunk_{c} (via entity_{e})"]
        
        if not next_chunks:
            break
        
        # Score new chunks by text similarity
        new_scores = _compute_text_scores(
            list(next_chunks), query_words, chunk_texts
        )
        
        # Check iteration threshold
        max_new_score = max(new_scores.values()) if new_scores else 0
        if max_new_score < iteration_threshold:
            break
        
        all_scores.update(new_scores)
        current_chunks = next_chunks
        
        if len(all_scores) >= max_chunks:
            break
    
    # Sort by score and return top chunks
    ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    chunk_ids = [cid for cid, _ in ranked[:max_chunks]]
    
    return BFSResult(
        chunk_ids=chunk_ids,
        scores=all_scores,
        evidence_paths=evidence_paths,
        iterations=iterations,
    )


def _compute_text_scores(
    chunk_ids: List[int],
    query_words: Set[str],
    chunk_texts: Dict[int, str],
) -> Dict[int, float]:
    """Compute text-based similarity scores."""
    scores = {}
    
    for cid in chunk_ids:
        text = chunk_texts.get(cid, "").lower()
        if not text:
            scores[cid] = 0.0
            continue
        
        # Word overlap
        text_words = set(text.split())
        overlap = len(query_words & text_words)
        
        # Normalize by query length
        if len(query_words) > 0:
            scores[cid] = overlap / len(query_words)
        else:
            scores[cid] = 0.0
    
    return scores
