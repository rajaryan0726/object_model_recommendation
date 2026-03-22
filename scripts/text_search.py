# scripts/text_search.py

from app.clip_embedder import get_text_embedding
from app.clip_faiss import search, load_index, load_metadata

# Load saved index from disk
load_index()
load_metadata()

query = input("Enter search text: ")

vec = get_text_embedding(query)

results = search(vec, k=5)

print("\nSimilar Images:")
for r in results:
    print(r)
