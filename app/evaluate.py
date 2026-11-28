"""Оценка retrieval: recall@3 + MRR. Сравниваю здесь dense-only и hybrid"""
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

GOLD = [
    ("какой минимальный пароль по длине?",               "security.md"),
    ("что делать при обнаружении возгорания?",           "safety.md"),
    ("сколько дней составляет ежегодный отпуск?",        "hr_policy.md"),
    ("как подключиться к офисному вай-фаю?",             "it_support.md"),
    ("какой размер суточных в командировке?",            "finance.md"),
]


def main():
    dense_model = SentenceTransformer(DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    qdrant = QdrantClient(url=QDRANT_URL)

    for mode in ("dense-only", "hybrid"):
        ok, mrr_sum = 0, 0.0
        print(f"\n=== {mode} ===")
        print(f"{'вопрос':<45} {'gold':<14} {'rank':>4}")
        print("-" * 68)
        for q, gold in GOLD:
            dq = dense_model.encode(q, normalize_embeddings=True).tolist()

            if mode == "dense-only":
                hits = qdrant.query_points(
                    collection_name=COLLECTION, query=[round(x, 6) for x in dq],
                    using="dense", limit=3,
                    search_params=SearchParams(hnsw_ef=128),
                ).points
            else:
                sq = list(sparse_model.query_embed(q))[0]
                hits = qdrant.query_points(
                    collection_name=COLLECTION,
                    prefetch=[
                        Prefetch(query=[round(x, 6) for x in dq], using="dense", limit=20,
                                 params=SearchParams(hnsw_ef=128)),
                        Prefetch(query=SparseVector(
                            indices=sq.indices.tolist(), values=sq.values.tolist(),
                        ), using="sparse", limit=20),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF), limit=3,
                ).points

            sources = [h.payload["source"] for h in hits]
            rank = sources.index(gold) + 1 if gold in sources else 0
            ok += int(rank > 0)
            mrr_sum += (1.0 / rank) if rank else 0.0
            print(f"{q:<45} {gold:<14} {rank or '-':>4}")

        n = len(GOLD)
        print(f"recall@3 = {ok}/{n} = {ok/n:.2f}    MRR = {mrr_sum/n:.2f}")


if __name__ == "__main__":
    main()