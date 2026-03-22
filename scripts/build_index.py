import os
from app.embedder import get_embedding
from app.faiss_index import add_vector, save_index, save_metadata

# Folder containing images
IMAGE_FOLDER = "data/images/"


def build_index():
    if not os.path.exists(IMAGE_FOLDER):
        print(f"❌ Folder not found: {IMAGE_FOLDER}")
        return

    files = os.listdir(IMAGE_FOLDER)

    if len(files) == 0:
        print("⚠️ No images found in folder")
        return

    print("🚀 Building FAISS index...\n")

    for img in files:
        path = os.path.join(IMAGE_FOLDER, img)

        try:
            vec = get_embedding(path)
            add_vector(vec, path)
            print(f"✅ Added: {img}")

        except Exception as e:
            print(f"❌ Skipped: {img} | Error: {e}")

    # Save index and metadata
    save_index()
    save_metadata()

    print("\n💾 Index and metadata saved successfully")
    print("🎯 Index built successfully!")


if __name__ == "__main__":
    build_index()



