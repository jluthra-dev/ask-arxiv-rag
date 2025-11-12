from fastapi import FastAPI, Query
from sentence_transformers import SentenceTransformer
import faiss, numpy as np, json
from transformers import pipeline

model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("data/index.faiss")
docs = [json.loads(line) for line in open("data/docs.jsonl", "r", encoding="utf-8")]

generator = pipeline("text2text-generation", model="google/flan-t5-base")

app = FastAPI()