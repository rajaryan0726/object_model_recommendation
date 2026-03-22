# DINOv2 Image Embedding App

This project converts images into high-quality semantic representations (embeddings) using Facebook's DINOv2 vision transformer models.

## Project Structure
- `app/`: Core application logic using PyTorch and DINOv2.
- `scripts/`: Utility scripts e.g. batch-processing files into vectors.
- `api/`: An optional FastAPI wrapper to embed items dynamically over HTTP.
- `tests/`: Unit tests for ensuring reliability.

## Getting Started

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Quick Test**
   Run the test script to verify that the model correctly loads and processes an image:
   ```bash
   python run.py
   ```
   (If no image is provided, it creates a sample dummy image to test on.)

3. **Running the API Server**
   Start the FastAPI app using Uvicorn:
   ```bash
   uvicorn api.main:app --reload
   ```
   Visit `http://localhost:8000/docs` to test endpoints via Swagger.

4. **Batch Processing**
   Deposit images into `data/images/` and run:
   ```bash
   python scripts/generate_vectors.py
   ```
   Vectors will be saved as numpy files in `data/vectors/`.
