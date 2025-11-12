import streamlit as st, json, numpy as np, faiss
from sentence_transformers import SentenceTransformer

SIM_THRESHOLD = 0.25

@st.cache_resource
def load_assets():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("data/index.faiss")
    docs = [json.loads(l) for l in open("data/docs.jsonl", "r", encoding="utf-8")]
    return model, index, docs

model, index, docs = load_assets()

def get_text(d):
    return d.get('text') or d.get('title', '')

def retrieve(query, k=5):
    q = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(q, dtype=np.float32), k)
    return I[0].tolist(), D[0].tolist()

st.title('Mini Retriever Demo')

query = st.text_input("Type your query:")
K = st.sidebar.number_input("Top-K", min_value=1, max_value=10, value=5, step=1)

if query:
    ids, scores = retrieve(query, k=K)
    idk = all(s > 1.0 for s in scores)
    
    if idk:
        st.warning("Not confident about these results (low similarity).")
    for rank, (i, s) in enumerate(zip(ids, scores), start=1):
        st.markdown(f"**#{rank} - Score is {s:.3f}**")
        st.write(get_text(docs[i])[:400])
        st.divider()
    expected_kw = st.text_input("Expected keyword (optional, for quality check)")
    if expected_kw:
        norm = lambda s: " ".join((s or "").lower().strip().split())
        hits = [i for i in ids if norm(expected_kw) in norm(get_text(docs[i]))]
        st.info(f"Keyword match in top-{K}: {bool(hits)} | ids: {hits}")
        st.markdown(f"**#{rank} - id {i} - Score {s:.3f}**")

    with st.expander("Debug"):
        st.json({"ids": ids, "scores": [round(float(s), 4) for s in scores]})