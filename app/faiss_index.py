import faiss
import numpy as np
import pickle
import os

# Dimension of DINOv2 embeddings
DIM = 768

# Create FAISS index (L2 distance)
index = faiss.IndexFlatL2(DIM)

# Store image paths (mapping)
image_paths = []


# -----------------------------
# Add vector to index
# -----------------------------
def add_vector(vector, image_path):
    vector = np.array([vector]).astype("float32")
    index.add(vector)
    image_paths.append(image_path)


# -----------------------------
# Search similar vectors
# -----------------------------
def search(query_vector, k=5):
    if len(image_paths) == 0:
        return []

    query_vector = np.array([query_vector]).astype("float32")

    # Prevent k > available data
    k = min(k, len(image_paths))

    distances, indices = index.search(query_vector, k)

    results = []
    for i in indices[0]:
        if i != -1 and i < len(image_paths):
            results.append(image_paths[i])

    return results


# -----------------------------
# Save FAISS index
# -----------------------------
def save_index(path="faiss.index"):
    faiss.write_index(index, path)


# -----------------------------
# Load FAISS index
# -----------------------------
def load_index(path="faiss.index"):
    global index
    if os.path.exists(path):
        index = faiss.read_index(path)


# -----------------------------
# Save image paths metadata
# -----------------------------
def save_metadata(path="paths.pkl"):
    with open(path, "wb") as f:
        pickle.dump(image_paths, f)


# -----------------------------
# Load image paths metadata
# -----------------------------
def load_metadata(path="paths.pkl"):
    global image_paths
    if os.path.exists(path):
        with open(path, "rb") as f:
            image_paths = pickle.load(f)