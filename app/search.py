"""Гибридный поиск: dense + BM25, RRF. Флаг --dense-only для сравнения"""
import argparse
import os

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Fusion, FusionQuery, Prefetch, SearchParams, SparseVector,
)
from sentence_transformers import SentenceTransformer

QDRANT_URL = os.getenv("QDRANT_URL", "http://rag-qdrant:6333")
COLLECTION = "docs"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SPARSE_MODEL = "Qdrant/bm25"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--dense-only", action="store_true")
    args = ap.parse_args()

    dense_model = SentenceTransformer(DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    dq = dense_model.encode(args.question, normalize_embeddings=True).tolist()
    qdrant = QdrantClient(url=QDRANT_URL)

    if args.dense_only:
        hits = qdrant.query_points(
            collection_name=COLLECTION, query=[round(x, 6) for x in dq],
            using="dense", limit=args.k,
            search_params=SearchParams(hnsw_ef=128),
        ).points
    else:
        sq = list(sparse_model.query_embed(args.question))[0]
        hits = qdrant.query_points(
            collection_name=COLLECTION,
            prefetch=[
                Prefetch(query=[round(x, 6) for x in dq], using="dense", limit=20,
                         params=SearchParams(hnsw_ef=128)),
                Prefetch(query=SparseVector(
                    indices=sq.indices.tolist(), values=sq.values.tolist(),
                ), using="sparse", limit=20),
            ],
            query=FusionQuery(fusion=Fusion.RRF), limit=args.k,
        ).points

    print(f"Вопрос: {args.question}\n")
    for h in hits:
        p = h.payload
        print(f"doc_id={p['doc_id']}  chunk_id={h.id}  score={h.score:.4f}  {p['source']}")
        print("  " + p["text"][:180].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()