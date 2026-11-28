"""Ingestion (.md/.pdf/.docx) + chunking + embedding (dense+sparse) -> Qdrant"""
import argparse
import os
import pathlib

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, HnswConfigDiff, PointStruct, SparseVector,
    SparseVectorParams, VectorParams,
)
from sentence_transformers import SentenceTransformer
import fitz
from docx import Document

QDRANT_URL = os.getenv("QDRANT_URL", "http://rag-qdrant:6333")
COLLECTION = "docs"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DENSE_DIM = 384
SPARSE_MODEL = "Qdrant/bm25"
DOCS_DIR = "/app/documents"


def chunk(text, size, overlap):
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def read_doc(path):
    if path.endswith(".md"):
        return pathlib.Path(path).read_text(encoding="utf-8")
    if path.endswith(".pdf"):
        return "\n".join(p.get_text() for p in fitz.open(path))
    if path.endswith(".docx"):
        return "\n".join(p.text for p in Document(path).paragraphs)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    args = ap.parse_args()

    print("[chunk] загружаю модели...")
    dense_model = SentenceTransformer(DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    qdrant = QdrantClient(url=QDRANT_URL)
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config={"dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams()},
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )

    files = sorted(f for f in os.listdir(DOCS_DIR)
                   if f.lower().endswith((".md", ".pdf", ".docx")))
    print(f"[chunk] документов: {len(files)}")

    points, chunk_id = [], 1
    for doc_id, name in enumerate(files, start=1):
        text = read_doc(os.path.join(DOCS_DIR, name))
        for i, piece in enumerate(chunk(text, args.chunk_size, args.overlap)):
            dense_vec = dense_model.encode(piece, normalize_embeddings=True).tolist()
            sp = list(sparse_model.embed([piece]))[0]
            points.append(PointStruct(
                id=chunk_id,
                vector={
                    "dense": [round(x, 6) for x in dense_vec],
                    "sparse": SparseVector(
                        indices=sp.indices.tolist(),
                        values=sp.values.tolist(),
                    ),
                },
                payload={"doc_id": doc_id, "chunk_index": i,
                         "text": piece, "source": name},
            ))
            chunk_id += 1

    qdrant.upsert(collection_name=COLLECTION, points=points)
    print(f"[chunk] готово: {chunk_id - 1} чанков -> Qdrant ({COLLECTION})")


if __name__ == "__main__":
    main()