from fastapi import FastAPI, Query
from sentence_transformers import SentenceTransformer
import faiss, numpy as np, json

app = FastAPI()
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("data/index.faiss")
docs = [json.loads(l) for l in open("data/docs.jsonl")]

@app.get("/search")
def search(q: str=Query(...), k: int=Query(5)):
    v = model.encode([q], normalize_embeddings=True)
    D, I = index.search(np.array(v, np.float32), k)
    results = [{"rank": r+1, "score": float(s), "text": docs[i]["text"]}
               for r, (i, s) in enumerate(zip(I[0], D[0]))]
    return {"query": q, "results": results}