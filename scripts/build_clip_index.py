import os
from app.clip_embedder import get_image_embedding
from app.clip_faiss import add_vector, save_index, save_metadata

folder = "data/images/"

for img in os.listdir(folder):
    path = os.path.join(folder, img)

    try:
        vec = get_image_embedding(path)
        add_vector(vec, path)
        print("Added:", img)
    except Exception as e:
        print("Error:", img, e)

# Save index + metadata to disk
save_index()
save_metadata()

print("CLIP index saved ✅")
