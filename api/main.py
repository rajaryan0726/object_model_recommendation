from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
from app.embedder import get_embedding_from_pil

app = FastAPI()

@app.get("/")
def home():
    return {"message": "DINOv2 API is running 🚀"}

@app.post("/embed/")
async def embed_image(file: UploadFile = File(...)):
    contents = await file.read()

    image = Image.open(io.BytesIO(contents)).convert("RGB")

    vector = get_embedding_from_pil(image)

    return {
        "vector_length": len(vector),
        "vector_sample": vector[:10].tolist()
    }