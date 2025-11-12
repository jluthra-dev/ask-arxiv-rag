from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import faiss, numpy as np, json, random, re, time
from pathlib import Path
import arxiv
import datetime as dt
from math import ceil

def clean(s):
    return re.sub(r'\s+', ' ', s or '').strip()

# def fetch_arxiv(max_docs=5000, per_page=200, categories=("cs.AI","cs.CL","cs.LG")):
#     #query = "(cat:cs:AI OR cat:cs:CL or cat:cs:LG)"
#     query = "(" + " OR ".join([f"cat:{c}" for c in categories]) + ")"
#     records = []
#     page_size = 10
#     delay = 1.8


#     pbar = tqdm(total=max_docs, desc="Fetching arXiv")
#     client = arxiv.Client(page_size=page_size, delay_seconds=delay, num_retries=3)

#     search = arxiv.Search(
#         query=query,
#         max_results=max_docs,
#         sort_by=arxiv.SortCriterion.SubmittedDate
#     )

#     records, seen = [], set()
#     attempts, max_attempts = 0, 6
        
#     while len(records) < max_docs and attempts < max_attempts:
#         try:
#             for r in client.results(search):
#                 pid = str(getattr(r, "entry_id", "")).split("/")[-1]
#                 if pid in seen:
#                     continue
#                 seen.add(pid)

#                 title = clean(getattr(r, "title", ""))

#                 abstract = clean(getattr(r, "summary", ""))
#                 if not abstract and not title:
#                     continue

#                 text = f"{title}. {abstract}".strip(". ")
#                 if len(text.split()) < 25:
#                     continue

#                 categories = getattr(r, "categories", [])
#                 if isinstance(categories, (list,tuple)):
#                     categories = ",".join(map(str, categories))
#                 else:
#                     categories = str(categories or "")
#                 url = str(getattr(r, "entry_id", ""))

#                 records.append({
#                     "id": id or f"arx_{len(seen)}",
#                     "title": r.title or "Untitled",
#                     "category": categories,
#                     "url": url,
#                     "text": text
#                 })
#                 pbar.update(1)
#                 if len(records) >= max_docs:
#                     break

#                 time.sleep(0.05)
#             break

#         except arxiv.UnexpectedEmptyPageError:
#             attempts += 1
#             pbar.set_postfix_str(f"Empty page #{attempts}, retrying...")
#             page_size = max(10, page_size // 2)
#             delay = min(3.0, delay + 0.5)
#             client = arxiv.Client(page_size=page_size, delay_seconds=delay, num_retries=5)
#             time.sleep(delay)
#             continue

#         except Exception as e:
#             attempts += 1
#             pbar.set_postfix_str(f"Empty page #{attempts}, retrying...")
#             delay = min(3.0, delay + 0.5)
#             client = arxiv.Client(page_size=page_size, delay_seconds=delay, num_retries=5)
#             time.sleep(delay)
#             continue

#     pbar.close()
#     random.seed(42)
#     random.shuffle(records)
#     return records

# def fetch_arxiv_split_by_category(total_max=1000, categories=("cs.AI","cs.CL","cs.LG")):
#     per_cat_target = ceil(total_max / max(1, len(categories)))
#     page_size = 20
#     base_delay = 1.2
#     max_attempts = 6

#     client = arxiv.Client(page_size=page_size, delay_seconds=base_delay, num_retries=5)

#     records, seen = [], set()
#     pbar = tqdm(total=total_max, desc="Fetching arXiv (per category)")

#     for cat in categories:
#         if len(records) >= total_max:
#             break

#         collected_per_cat = 0
#         attempts = 0

#         while collected_per_cat < per_cat_target and attempts < max_attempts and len(records) < total_max:
#             try:
#                 search = arxiv.Search(
#                 query=f"cat:{cat}",
#                 max_results=per_cat_target * 2,
#                 sort_by=arxiv.SortCriterion.SubmittedDate
#                 )
            
#                 for r in client.results(search):
#                     pid = str(getattr(r, "entry_id", "")).split("/")[-1]
#                     if pid in seen:
#                         continue

#                     title = clean(getattr(r, "title", ""))

#                     abstract = clean(getattr(r, "summary", ""))
#                     if not abstract and not title:
#                         continue

#                     text = f"{title}. {abstract}".strip(". ")
#                     if len(text.split()) < 25:
#                         continue

#                     categories = getattr(r, "categories", [])
#                     if isinstance(categories, (list,tuple)):
#                         categories = ",".join(map(str, categories))
#                     else:
#                         categories = str(categories or "")
#                     url = str(getattr(r, "entry_id", ""))

#                     records.append({
#                         "id": id or f"arx_{len(records)+1}",
#                         "title": r.title or "Untitled",
#                         "category": categories,
#                         "url": url,
#                         "text": text
#                     })
#                     pbar.update(1)
#                     seen.add(pid)
#                     collected_per_cat += 1
#                     if len(records) >= total_max or collected_per_cat >= per_cat_target:
#                         break

#                     time.sleep(0.5)

#                 attempts = 0

#             except arxiv.UnexpectedEmptyPageError:
#                 attempts += 1
#                 pbar.set_postfix_str(f"Empty page #{attempts}, retrying...")
#                 page_size = max(10, page_size // 2)
#                 delay = min(3.0, base_delay + 0.5 * attempts)
#                 client = arxiv.Client(page_size=page_size, delay_seconds=delay, num_retries=5)
#                 pbar.set_postfix_str(f"{cat}: empty page, retry {attempts}")
#                 time.sleep(delay)
#                 continue

#             except Exception as e:
#                 attempts += 1
#                 pbar.set_postfix_str(f"Empty page #{attempts}, retrying...")
#                 delay = min(3.0, base_delay + 0.5 * attempts)
#                 client = arxiv.Client(page_size=page_size, delay_seconds=delay, num_retries=5)
#                 pbar.set_postfix_str(f"{cat}: empty page, retry {attempts}")
#                 time.sleep(delay)
#                 continue
        
#         pbar.close()
#         random.seed(42)
#         random.shuffle(records)
#         return records

def month_slices(months_back=12):
    """Yield [from,to] windows like 202401010000 TO 202401312359 (most recent first)."""
    today = dt.date.today().replace(day=1)
    for m in range(months_back):
        #start = (today - dt.timedelta(days=1)).replace(day=1)
        # compute first day of (today - m months)
        ym = (today.year * 12 + today.month - 1) - m
        y, mo = divmod(ym, 12); mo += 1
        first = dt.date(y, mo, 1)
        # compute last day of that month
        if mo == 12:
            last = dt.date(y+1, 1, 1) - dt.timedelta(days=1)
        else:
            last = dt.date(y, mo+1, 1) - dt.timedelta(days=1)
        yield f"{first:%Y%m%d}0000", f"{last:%Y%m%d}2359"

def fetch_arxiv_timesliced(total_max=1000, categories=("cs.AI","cs.CL","cs.LG"), months_back=12):
    """
    Robust: pull per-category, per-month to dodge empty-page hiccups.
    """
    client = arxiv.Client(page_size=20, delay_seconds=1.2, num_retries=6)
    records, seen = [], set()
    pbar = tqdm(total=total_max, desc="Fetching arXiv (time-sliced)")

    for cat in categories:
        if len(records) >= total_max:
            break
        for start, end in month_slices(months_back):
            if len(records) >= total_max:
                break
            # arXiv advanced query: submittedDate range + category
            # (Supported by the API’s fielded search)
            query = f"(cat:{cat} AND submittedDate:[{start} TO {end}])"
            search = arxiv.Search(
                query=query,
                max_results=200,  # cap per slice
                sort_by=arxiv.SortCriterion.SubmittedDate
            )
            try:
                for r in client.results(search):
                    pid = str(getattr(r, "entry_id", "")).split("/")[-1]
                    if pid in seen:
                        continue
                    title = clean(getattr(r, "title", ""))
                    abstract = clean(getattr(r, "summary", ""))
                    if not (title or abstract):
                        continue
                    text = f"{title}. {abstract}".strip(". ")
                    if len(text.split()) < 25:
                        continue
                    cats = getattr(r, "categories", [])
                    cat_str = ",".join(map(str, cats)) if isinstance(cats, (list,tuple)) else str(cats or "")
                    records.append({
                        "id": pid or f"arx_{len(records)+1}",
                        "title": title or "Untitled",
                        "category": cat_str,
                        "url": str(getattr(r, "entry_id", "")),
                        "text": text
                    })
                    seen.add(pid)
                    pbar.update(1)
                    if len(records) >= total_max:
                        break
                    time.sleep(0.05)
            except arxiv.UnexpectedEmptyPageError:
                # slow down and retry this slice once
                time.sleep(2.0)
                continue
    pbar.close()
    random.seed(42); random.shuffle(records)
    return records            

def build_corpus(max_docs=5000):
    ds = load_dataset("paperswithcode/ai-papers", split="train")
    corpus = []
    for i, r in enumerate(tqdm(ds, desc="Loading dataset")):
        title = clean(r.get("title", ""))
        abstract = clean(r.get("abstract", ""))
        if not abstract and not title:
            continue
        text = (f"{title}. {abstract}").strip(". ")
        if len(text.split()) < 25:
            continue
        corpus.append({
            "id": f"pwc_{i}",
            "title": title or "Untitled",
            "category": r.get("task", "") or r.get("area", ""),
            "url": r.get("url", ""),
            "text": text
        })
        random.seed(42)
        if len(corpus) > max_docs:
            corpus = random.sample(corpus, max_docs)
        
        return corpus

def embed_texts(texts, model_name="all-MiniLM-L6-V2", batch_size=256):
    model = SentenceTransformer(model_name)
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = model.encode(batch, normalize_embeddings=True).astype('float32')
        vecs.extend(enc)
    emb = np.vstack(vecs)
    return emb

def main():
    Path("data").mkdir(exist_ok=True)
    #corpus = build_corpus(max_docs=5000)
    #corpus = fetch_arxiv(max_docs=5000, per_page=200)
    #corpus = fetch_arxiv_split_by_category(total_max=1000, categories=("cs.AI","cs.CL","cs.LG"))
    corpus = fetch_arxiv_timesliced(total_max=2000, categories=("cs.AI","cs.CL","cs.LG","cs.CV","stat.ML"), months_back=18)
    bad = 0
    if not corpus:
        raise SystemExit("No records fetched from arXiv")
    texts = [c["text"] for c in corpus]

    print(f"Encoding {len(texts)} docs...")

    emb = embed_texts(texts)
    dim = emb.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(emb)
    print(f"Indexed vectors: {index.ntotal}")

    faiss.write_index(index, "data/index.faiss")
    with open("data/docs.jsonl", "w", encoding="utf-8") as fp:
        for c in corpus:
            try:
                fp.write(json.dumps(c, ensure_ascii=False) + "\n")
            except TypeError:
                bad += 1
    
    print(f"Saved data/index.faiss and data/docs.jsonl")

if __name__ == "__main__":
    main()