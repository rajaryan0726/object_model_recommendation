from app.embedder import get_embedding

vec = get_embedding("C:\collegemajor\obejct_model\data\images\cat.jpg")

print("Vector length:", len(vec))
print(vec[:10])