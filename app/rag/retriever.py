import os
import json

import faiss
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, index_dir: str, embedding_model: str):
        self.model = SentenceTransformer(embedding_model)
        self.index = faiss.read_index(os.path.join(index_dir, "faiss.index"))

        with open(os.path.join(index_dir, "metadata.json"), "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def search(self, query: str, top_k: int = 4):
        query_embedding = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            item = self.metadata[idx]
            results.append(
                {
                    "id": item["id"],
                    "source": item["source"],
                    "text": item["text"],
                    "score": float(score),
                }
            )
        return results