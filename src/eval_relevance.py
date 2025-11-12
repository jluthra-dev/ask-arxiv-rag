import json, numpy as np, faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("data/index.faiss")
docs = [json.loads(l) for l in open("data/docs.jsonl")]
tests = [json.loads(l) for l in open("data/manual_queries.jsonl")]

def norm(s):
    return "".join((s or "").lower().strip().split())

def get_text(d):
    return d.get('text') or d.get('title', '')

def retrieve_ids(query, k=5):
    q = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(q, dtype=np.float32), k)
    return list(map(int, I[0])), list(map(float, D[0]))

K = 5
ok = 0
mrr_sum = 0.0
for t in tests:
    ids, scores = retrieve_ids(t['query'], k=K)
    expected_kwd = norm(t['expected_keyword'])
    first_hit_rank = None
    for rank, i in enumerate(ids):
        if expected_kwd in norm(get_text(docs[i])):
            first_hit_rank = rank
            break
    #hit = any(t['expected_keyword'].lower() in get_text(docs[i]).lower() for i in ids)
    hit = first_hit_rank is not None
    ok += 1 if hit else 0
    mrr = (mrr_sum/len(tests)) if tests else 0.0
    print(f"MRR: {mrr:.4f}")
    #print(f"Q: {t['query']}\n Top-{K} ids: {ids}\n Hit? {hit}\n")

pct = (ok/len(tests)*100) if tests else 0
print(f"Relevance@{K}: {pct:.1f}% ({ok}/{len(tests)})")