from app.embedder import get_embedding
from app.faiss_index import search, load_index, load_metadata

# -----------------------------
# Load FAISS index + metadata
# -----------------------------
load_index()
load_metadata()

# -----------------------------
# Query image
# -----------------------------
query_image = r"C:\collegemajor\obejct_model\data\images\4.jpg"

# Generate embedding
vec = get_embedding(query_image)

# Search similar images
results = search(vec, k=5)

# -----------------------------
# Output results
# -----------------------------
print("\nSimilar Images:")
for r in results:
    print(r)