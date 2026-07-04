"""
Polished versions of the BM25 and dense retrievers built in 2-bm25.py and
3-embed.py. The later files import from here so each one can focus on the new
idea it introduces (fusion, reranking, evaluation) instead of re-loading state.

This is the same pattern Dave uses in agents/agentic-search: numbered files
teach the construction, then the cleaned-up version graduates to a helper.
"""

from pathlib import Path
import bm25s
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# FIX: this file lives at src/utils/retrievers.py - one directory deeper
# than bm25.py, embed.py, etc, which live at src/*.py. Those use
# parent.parent to reach Hybrid/ (where data/ and indexes/ actually are).
# Being one level deeper here means this needs parent.parent.parent to
# land on the SAME root - not the same expression, the same folder.
ROOT = Path(__file__).parent.parent.parent
DATA_DIR = ROOT / "data"
BM25_DIR = ROOT / "indexes" / "bm25"

# CHANGE 1: point at the local-model cache, not the old OpenAI one.
# This must match INDEX_DIR in embed.py exactly, or you'll silently load
# 1536-dim OpenAI vectors that don't match a 384-dim bge-small query
# embedding (shape mismatch on the @ below).
DENSE_DIR = ROOT / "indexes" / "dense-bge-small"

# CHANGE 2: same model + device choice as embed.py. Kept as CPU here
# for the same reason - MPS + your Docker stack running at the same
# time is what froze the Mac last time.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEVICE = "cpu"
# device = "mps" if torch.backends.mps.is_available() else "cpu"  # only after closing Docker

# CHANGE 3: BGE's query-side instruction prefix. Required for the model
# to retrieve well - it was trained with this asymmetry (queries get a
# prefix, documents don't).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_corpus() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "corpus.parquet")


# --------------------------------------------------------------
# BM25
# --------------------------------------------------------------


class BM25Retriever:
    def __init__(self) -> None:
        self._retriever = bm25s.BM25.load(str(BM25_DIR))
        self._doc_ids = (BM25_DIR / "doc_ids.txt").read_text().splitlines()

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        tokens = bm25s.tokenize([query], stopwords="en")
        indices, scores = self._retriever.retrieve(tokens, k=k)
        return [(self._doc_ids[i], float(scores[0][j])) for j, i in enumerate(indices[0].tolist())]


# --------------------------------------------------------------
# Dense
# --------------------------------------------------------------


class DenseRetriever:
    def __init__(self) -> None:
        # CHANGE 4: no OpenAI client / API key. Model loads once here,
        # locally, and is reused for every query - no network round trip.
        self._model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)

        corpus = load_corpus()
        self._doc_ids = corpus["_id"].tolist()
        raw = np.load(DENSE_DIR / "embeddings.npy")

        # CHANGE 5: embed.py already saves normalized vectors
        # (normalize_embeddings=True at encode time), so this re-norm is
        # redundant but harmless - kept for safety in case the cache was
        # produced by something that didn't normalize.
        self._embeddings = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def _embed_query(self, query: str) -> np.ndarray:
        # CHANGE 6: local encode() with the query prefix, instead of an
        # OpenAI API call. normalize_embeddings=True replaces the manual
        # np.linalg.norm division that was here before.
        vec = self._model.encode(
            [QUERY_PREFIX + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        return vec.astype(np.float32)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self._embeddings @ self._embed_query(query)
        top_k = np.argsort(-scores)[:k]
        return [(self._doc_ids[i], float(scores[i])) for i in top_k]