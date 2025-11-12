import arxiv, sys

print("python:", sys.version)
print("arxiv lib version:", getattr(arxiv, "__version__", "unknown"))

# absolutely minimal search
search = arxiv.Search(
    query="cat:cs.AI",
    max_results=5,
    sort_by=arxiv.SortCriterion.SubmittedDate
)

client = arxiv.Client(page_size=5, delay_seconds=0.5, num_retries=3)

results = list(client.results(search))
print("results count:", len(results))

for r in results[:3]:
    print("-", r.title, "|", r.entry_id)