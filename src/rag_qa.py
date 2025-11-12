from transformers import pipeline
import numpy as np
import faiss, json
from sentence_transformers import SentenceTransformer

generator = pipeline("text2text-generation", model="google/flan-t5-base")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("data/index.faiss")
docs = [json.loads(line) for line in open("data/docs.jsonl")]

def get_doc_text(d):
    if 'text' in d and d['text']:
        return f"{d.get('title', 'Untitled')}\n{d['text']}"
    if 'summary' in d and d['summary']:
        return f"{d.get('title', 'Untitled')}\n{d['summary']}"
    
    return "".join(str(v) for v in d.values() if isinstance(v, str))


def retrieve(query, k=3):
    q = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(q, dtype=np.float32), k)
    return [get_doc_text(docs[i])[:500] for i in I[0]]

def llm_generate(prompt):
    result = generator(
        prompt[:2000], 
        max_new_tokens=180,
        num_beams=1,
        clean_up_tokenizatioxn_spaces=False
        )
    return result[0]["generated_text"]

def answer_question(query, k=3):
    retrieved = retrieve(query, k)
    context = "\n".join(retrieved)[:2000]
    prompt = (
        f"Context:\n{context}\n\n"
        f"Question:\n {query}\n"
        "Give a short, clear answer based on context only"
    )
    return llm_generate(prompt)

if __name__ == "__main__":
    while True:
        q = input("Ask something about AI papers: ")
        if not q.strip(): break
        print(answer_question(q))