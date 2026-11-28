"""Retrieval (hybrid) -> промпт -> ответ локальной LLM."""
import argparse
import os

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Fusion, FusionQuery, Prefetch, SearchParams, SparseVector,
)
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

QDRANT_URL = os.getenv("QDRANT_URL", "http://rag-qdrant:6333")
COLLECTION = "docs"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SPARSE_MODEL = "Qdrant/bm25"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    dense_model = SentenceTransformer(DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    dq = dense_model.encode(args.question, normalize_embeddings=True).tolist()
    sq = list(sparse_model.query_embed(args.question))[0]

    qdrant = QdrantClient(url=QDRANT_URL)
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

    context = "\n\n".join(f"[{h.payload['source']}] {h.payload['text']}" for h in hits)
    prompt = (
        "Отвечай ТОЛЬКО по контексту. Если ответа нет — так и скажи. "
        "В конце укажи источник в квадратных скобках.\n\n"
        f"Контекст:\n{context}\n\nВопрос: {args.question}\nОтвет:"
    )

    print(f"Вопрос: {args.question}\n")
    print("--- контекст ---")
    for h in hits:
        print(f"[{h.payload['source']}] {h.payload['text'][:120].replace(chr(10), ' ')}")
    print("--- ответ ---\n")

    tok = AutoTokenizer.from_pretrained(LLM_MODEL)
    llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
    msgs = [{"role": "user", "content": prompt}]
    inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    out = llm.generate(
        input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
        max_new_tokens=250, do_sample=False,
    )
    print(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()