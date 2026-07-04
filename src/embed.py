"""
Dense retrieval. Embed every document once with a local sentence-transformers
model, cache the matrix as numpy, then answer queries by cosine similarity.

Dense embeddings catch paraphrase. A query that says 'park my emergency fund'
matches a document that says 'safe place for short-term savings', even though
no word overlaps. They lose on exact symbols and rare terms (the BM25 win
condition: ticker symbols, tax form codes, regulation names).

More info: https://www.sbert.net/docs/pretrained_models.html
Model used: https://huggingface.co/BAAI/bge-small-en-v1.5
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# --------------------------------------------------------------
# CHANGE 1: no OpenAI client / API key / dotenv needed at all.
# Model runs locally, so nothing to authenticate.
# --------------------------------------------------------------
# FIX (freeze): forcing CPU. MPS shares unified memory with the rest of
# the system, and on a MacBook running the Anthology Docker stack
# (postgres, redis, ollama) alongside this, loading torch + the model
# on "mps" pushed memory pressure high enough to swap-lock the machine.
# bge-small is only 384-dim, so CPU encoding is fast enough that MPS
# isn't worth the risk. Only switch back to MPS after closing Docker
# and confirming Activity Monitor shows real memory headroom:
# device = "mps" if torch.backends.mps.is_available() else "cpu"
device = "cpu"

# CHANGE 2: model swap. bge-small-en-v1.5 is 384-dim, fast, and strong on
# BEIR-style retrieval benchmarks (FiQA is a BEIR dataset), so it's a fair
# like-for-like swap for text-embedding-3-small in this eval.
MODEL_NAME = "BAAI/bge-small-en-v1.5"
model = SentenceTransformer(MODEL_NAME, device=device)

# BGE models are trained with an asymmetric query instruction: queries get
# a prefix, documents don't. Skipping this measurably hurts recall because
# the model was fine-tuned to expect it at query time only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DATA_DIR = Path(__file__).parent.parent / "data"

# CHANGE 3: separate cache dir. The old cache was 1536-dim (OpenAI). This
# model outputs 384-dim. Reusing the old .npy path would silently load a
# wrong-shaped array and crash (or worse, silently misalign) downstream.
INDEX_DIR = Path(__file__).parent.parent / "indexes" / "dense-bge-small"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------
# Step 1: Embed the corpus in batches
# --------------------------------------------------------------
def build_index(doc_texts: list[str], batch_size: int = 32) -> np.ndarray:
    """
    Embed the full corpus.

    CHANGE 4: no manual batching loop / tqdm wrapper needed - encode()
    batches internally and has its own progress bar. This collapses what
    used to be embed_batch() + build_index() into one call.

    CHANGE 5: normalize_embeddings=True does the cosine-prep step for us,
    so we don't need a separate "doc_embeddings_normed = ..." line later.

    FIX (freeze): batch_size dropped from 256 to 32. 256 was sized for a
    remote API call (network-bound, no local memory cost per batch). On
    CPU/MPS, each batch's activations live in your own RAM/VRAM - a batch
    of 256 longer FiQA passages was a big, sudden allocation that likely
    contributed to the freeze. 32 is slower but much gentler on memory;
    let it run rather than raising batch_size back up.
    """
    return model.encode(
        doc_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)


# --------------------------------------------------------------
# Step 2: Build or load the cached embedding matrix
# --------------------------------------------------------------
corpus = pd.read_parquet(DATA_DIR / "corpus.parquet")
doc_ids = corpus["_id"].tolist()

# Same reasoning as before: OpenAI's endpoint rejected empty strings, and
# local models don't strictly need this, but we keep it anyway so the
# corpus text is 1:1 aligned with your BM25 index for fair comparison.
doc_texts = [t.strip() or "[empty document]" for t in corpus["text"].tolist()]

embeddings_path = INDEX_DIR / "embeddings.npy"
if embeddings_path.exists():
    print(f"Loading cached embeddings from {embeddings_path}")
    doc_embeddings = np.load(embeddings_path)
else:
    # CHANGE 6: no cost estimate print - embedding is free and local now.
    print(f"Embedding {len(doc_texts)} docs locally with {MODEL_NAME} on {device}")
    doc_embeddings = build_index(doc_texts)
    np.save(embeddings_path, doc_embeddings)

# Already normalized at encode time (normalize_embeddings=True), so no
# separate normalization step here - doc_embeddings is ready to dot-product.

# --------------------------------------------------------------
# Step 3: Query by cosine similarity
# --------------------------------------------------------------
def search_dense(query: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the top-k (doc_id, similarity) pairs for a query."""
    # CHANGE 7: query gets the BGE query prefix; documents did not.
    query_vec = model.encode(
        [QUERY_PREFIX + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    scores = doc_embeddings @ query_vec
    top_k = np.argsort(-scores)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top_k]


if __name__ == "__main__":
    query = "Where should I park my rainy-day fund?"
    print(f"\nQuery: {query}\n")
    for i, (doc_id, score) in enumerate(search_dense(query, k=5), 1):
        text = corpus.loc[corpus["_id"] == doc_id, "text"].iloc[0]
        print(f"{i}. [{score:.3f}] {doc_id} {text}\n")