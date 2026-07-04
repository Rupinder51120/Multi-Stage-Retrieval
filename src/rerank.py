"""
Reranking: take the top-50 candidates from RRF and reorder them with a
cross-encoder. Return the top-10.

A bi-encoder (the dense retriever from 3-embed.py) embeds the query and the
document separately, then compares with cosine. A cross-encoder feeds the
query and document INTO the same model and returns a single relevance score.
Cross-encoders are slower, but the joint attention catches subtleties that
two independent embeddings miss.

We use a local cross-encoder, bge-reranker-base, instead of a hosted API -
same reasoning as the switch to bge-small-en-v1.5 for dense retrieval: no
API key, no rate limits, no per-call cost.

More info: https://www.sbert.net/examples/applications/cross-encoder/README.html
"""

from sentence_transformers import CrossEncoder
from utils.fusion import hybrid_candidates
from utils.retrievers import BM25Retriever, DenseRetriever, load_corpus

# CHANGE 1: no cohere client / API key / dotenv.
# CHANGE 2: bge-reranker-base - pairs with bge-small-en-v1.5 dense retriever.
RERANK_MODEL = "BAAI/bge-reranker-base"
DEVICE = "cpu"  # avoid MPS memory pressure, same as retrievers.py
_reranker = CrossEncoder(RERANK_MODEL, device=DEVICE)


# --------------------------------------------------------------
# Step 1: Load retrievers and corpus
# --------------------------------------------------------------

bm25 = BM25Retriever()
dense = DenseRetriever()
corpus_by_id = load_corpus().set_index("_id")


# --------------------------------------------------------------
# Step 2: Rerank with a cross-encoder
# --------------------------------------------------------------


def search_reranked(
    query: str, k: int = 10, candidate_k: int = 50
) -> list[tuple[str, float]]:
    candidates = hybrid_candidates(query, bm25, dense, candidate_k=candidate_k)
    candidate_ids = [doc_id for doc_id, _ in candidates]
    candidate_texts = [corpus_by_id.loc[d, "text"] for d in candidate_ids]

    # CHANGE 3: build (query, doc) pairs and call .predict() directly,
    # instead of co.rerank(...). CrossEncoder returns raw scores in input
    # order, not pre-sorted, so we sort ourselves.
    pairs = [(query, text) for text in candidate_texts]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(candidate_ids, scores), key=lambda x: -x[1])
    return [(doc_id, float(score)) for doc_id, score in ranked[:k]]


# --------------------------------------------------------------
# Step 3: Compare hybrid vs hybrid + rerank
# --------------------------------------------------------------


def show(label: str, results: list[tuple[str, float]]) -> None:
    print(f"\n{label}")
    for i, (doc_id, score) in enumerate(results[:5], 1):
        text = corpus_by_id.loc[doc_id, "text"]
        print(f"  {i}. [{score:.4f}] {doc_id}  {text[:70]}")


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"Query: {query}")

    show("Hybrid (RRF) only", hybrid_candidates(query, bm25, dense, candidate_k=50)[:5])
    show("Hybrid + bge-reranker-base", search_reranked(query, k=5))