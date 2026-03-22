import os
from app.embedder import get_embedding

image_folder = "data/images/"
vectors = {}

for img in os.listdir(image_folder):
    path = os.path.join(image_folder, img)

    try:
        vectors[img] = get_embedding(path)
    except:
        print("Skipped:", img)

print("Done:", len(vectors))