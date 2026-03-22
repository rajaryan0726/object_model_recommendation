from transformers import AutoImageProcessor, AutoModel
import torch

# Select device (GPU if available, else CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load processor (fixed: explicitly using fast processor)
processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-base",
    use_fast=True
)

# Load model
model = AutoModel.from_pretrained("facebook/dinov2-base").to(device)

# Set model to evaluation mode
model.eval()