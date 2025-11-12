import faiss, json
import numpy as np
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, index_path="data/index.faiss", docs_path="data/docs.jsonl", model_name="all-MiniLM-L6-V2"):
        self.index = faiss.read_index(index_path)
        self.docs = [json.loads(l) for l in open(docs_path, encoding="utf=8")]
        self.model = SentenceTransformer(model_name)

    def search(self, query, k=5):
        qv = self.model.encode([query], normalize_embeddings=True).astype('float32')
        D, I = self.index.search(qv, k)
        results = []
        for rank, (idx, dist) in enumerate(zip(I[0], D[0]), start=1):
            doc = self.docs[idx]
            results.append({
                "rank": rank,
                "dist": float(dist),
                "id": doc["id"],
                "title": doc["title"],
                "url": doc["url"],
                "category": doc["category"],
                "text": doc["text"][:500] + ("..." if len(doc["text"]) > 500 else "") 
            })
        return results