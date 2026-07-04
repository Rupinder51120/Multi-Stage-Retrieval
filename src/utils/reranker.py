"""
Polished version of the cross-encoder rerank built in 5-rerank.py.
6-evaluate.py imports from here so the eval script can focus on the metric.
"""

import pandas as pd
from sentence_transformers import CrossEncoder
from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever

# CHANGE 1: no Cohere client / API key / dotenv. CrossEncoder loads once,
# locally, same lifecycle as the SentenceTransformer in DenseRetriever.
#
# CHANGE 2: model choice. bge-reranker-base pairs naturally with the
# bge-small-en-v1.5 dense retriever - same model family, both tuned on
# similar retrieval data. ms-marco-MiniLM-L-6-v2 is a faster fallback if
# this is too slow on CPU for your candidate_k.
RERANK_MODEL = "BAAI/bge-reranker-base"
DEVICE = "cpu"  # same reasoning as retrievers.py - avoid MPS memory pressure
_reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)


def rerank_with_cross_encoder(
    query: str,
    candidate_ids: list[str],
    corpus_by_id: pd.DataFrame,
    k: int = 10,
) -> list[tuple[str, float]]:
    """
    CHANGE 3: cross-encoders score (query, document) pairs directly, rather
    than returning a sorted response object - so we build the pairs, score,
    then sort ourselves. This replaces co.rerank() and its
    response.results[i].index / .relevance_score fields.
    """
    documents = [corpus_by_id.loc[d, "text"] for d in candidate_ids]
    pairs = [(query, doc) for doc in documents]
    scores = _reranker.predict(pairs)

    ranked = sorted(zip(candidate_ids, scores), key=lambda x: -x[1])
    return [(doc_id, float(score)) for doc_id, score in ranked[:k]]


def search_reranked(
    query: str,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    corpus_by_id: pd.DataFrame,
    k: int = 10,
    candidate_k: int = 50,
) -> list[tuple[str, float]]:
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    return rerank_with_cross_encoder(query, candidate_ids, corpus_by_id, k=k)