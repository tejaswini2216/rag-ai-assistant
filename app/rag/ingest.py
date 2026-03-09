import os
import json
from typing import List

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        text.append(page.extract_text() or "")
    return "\n".join(text)


def load_file(path: str) -> str:
    if path.lower().endswith(".pdf"):
        return load_pdf(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def ingest_documents(raw_dir: str, index_dir: str, embedding_model: str):
    model = SentenceTransformer(embedding_model)
    os.makedirs(index_dir, exist_ok=True)

    docs = []

    for filename in os.listdir(raw_dir):
        if not filename.lower().endswith((".pdf", ".txt", ".md")):
            continue

        path = os.path.join(raw_dir, filename)
        text = load_file(path)
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            docs.append(
                {
                    "id": f"{filename}_chunk_{i}",
                    "source": filename,
                    "text": chunk,
                }
            )

    if not docs:
        raise ValueError("No valid files found in data/raw")

    texts = [doc["text"] for doc in docs]
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(index_dir, "faiss.index"))

    with open(os.path.join(index_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2)

    return {"message": "Ingestion complete", "chunks": len(docs)}