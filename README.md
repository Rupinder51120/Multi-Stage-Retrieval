# Building Hybrid Retrieval From Scratch (BM25 + Dense + Reranker)

## The stack

```mermaid
graph LR
    Q[Query] --> BM25[BM25<br/>bm25s]
    Q --> DENSE[Dense<br/>text-embedding-3-small]
    BM25 --> RRF[Reciprocal<br/>Rank Fusion]
    DENSE --> RRF
    RRF --> RR[Cross-encoder<br/>rerank-v4.0-fast]
    RR --> TOP[Top-10]
```


Four stages, four jobs:

1. **BM25** is sparse retrieval. It scores by keyword overlap with TF-IDF style weighting. Catches exact terms, identifiers, rare words. Misses paraphrase.
2. **Dense embeddings** is the inverse. The same query and a paraphrased document end up close in vector space even with zero shared words. Misses exact symbols and rare terms.
3. **RRF** fuses the two rankings. The trick: combine ranks, not scores. BM25 scores are unbounded, cosine similarities are in [0, 1], and naive averaging breaks. RRF sidesteps the whole problem.
4. **The reranker** is a cross-encoder. The bi-encoder dense retriever embeds query and document separately; a cross-encoder feeds both into one model and returns a relevance score with full joint attention. Slower per call, much higher accuracy. So we run it only on the top-50 candidates.

![How a BEIR dataset is structured](./assets/beir-dataset.png)
![How BM25 ranks documents](../assets/bm25.png)
![How dense retrieval ranks documents](../assets/embeddings.png)
![How Reciprocal Rank Fusion combines two rankings](../assets/rrf.png)
![How a cross-encoder rerank works](../assets/reranking.png)

## The two-stage retrieval pipeline

```mermaid
graph LR
    C[57,638 docs] --> BM25[BM25<br/>top 50]
    C --> DENSE[Dense<br/>top 50]
    BM25 --> RRF[Reciprocal<br/>Rank Fusion]
    DENSE --> RRF
    RRF --> FUSED[50 fused<br/>candidates]
    FUSED --> RR[Cross-encoder<br/>rerank]
    RR --> TOP[Top 10]
```
![How NDCG@10 measures retrieval quality](../assets/ndcg.png)