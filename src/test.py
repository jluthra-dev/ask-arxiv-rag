from retrieve import Retriever
ret = Retriever()

for q in [
    "Explain transformers simply",
    "What is LoRA fine-tuning?",
    "How do diffusion models work?"
]:
    print("\nQ:", q)
    hits = ret.search(q, k=3)
    for h in hits:
        print(f"  {h['rank']}. {h['title']}  (dist={h['dist']:.4f})")