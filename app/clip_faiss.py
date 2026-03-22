import faiss
import numpy as np
import pickle
import os

DIM = 512

index = faiss.IndexFlatIP(DIM)  # cosine similarity

image_paths = []

def add_vector(vector, image_path):
    vector = np.array([vector]).astype("float32")
    index.add(vector)
    image_paths.append(image_path)

def search(query_vector, k=5):
    if len(image_paths) == 0:
        return []

    # Ensure correct shape (1, DIM)
    query_vector = np.array(query_vector).astype("float32")

    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    k = min(k, len(image_paths))

    distances, indices = index.search(query_vector, k)

    results = []
    for i in indices[0]:
        if i != -1 and i < len(image_paths):
            results.append(image_paths[i])

    return results


# -----------------------------
# SAVE / LOAD
# -----------------------------
def save_index(path="clip.index"):
    faiss.write_index(index, path)

def load_index(path="clip.index"):
    global index
    if os.path.exists(path):
        index = faiss.read_index(path)

def save_metadata(path="clip_paths.pkl"):
    with open(path, "wb") as f:
        pickle.dump(image_paths, f)

def load_metadata(path="clip_paths.pkl"):
    global image_paths
    if os.path.exists(path):
        with open(path, "rb") as f:
            image_paths = pickle.load(f)




