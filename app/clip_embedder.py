# import torch
# import numpy as np
# from PIL import Image
# from .clip_model import model, processor, device

# # Normalize
# def normalize(vec):
#     return vec / np.linalg.norm(vec)

# # Image → vector
# def get_image_embedding(image_path):
#     image = Image.open(image_path).convert("RGB")
#     inputs = processor(images=image, return_tensors="pt").to(device)

#     with torch.no_grad():
#         features = model.get_image_features(**inputs)

#     vec = features[0].cpu().numpy()
#     return normalize(vec)

# # Text → vector
# def get_text_embedding(text):
#     inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)

#     with torch.no_grad():
#         features = model.get_text_features(**inputs)

#     vec = features[0].cpu().numpy()
#     return normalize(vec)


import torch
import numpy as np
from PIL import Image
from .clip_model import model, processor, device

# Normalize vector
def normalize(vec):
    return vec / np.linalg.norm(vec)

# -----------------------------
# Image → vector
# -----------------------------
def get_image_embedding(image_path):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        features = model.get_image_features(**inputs)

    # Handle both raw tensor and BaseModelOutputWithPooling
    if hasattr(features, 'image_embeds'):
        features = features.image_embeds
    elif hasattr(features, 'pooler_output'):
        features = features.pooler_output

    vec = features.squeeze().cpu().numpy()
    return normalize(vec)


# -----------------------------
# Text → vector
# -----------------------------
def get_text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        features = model.get_text_features(**inputs)

    # Handle both raw tensor and BaseModelOutputWithPooling
    if hasattr(features, 'text_embeds'):
        features = features.text_embeds
    elif hasattr(features, 'pooler_output'):
        features = features.pooler_output

    vec = features.squeeze().cpu().numpy()
    return normalize(vec)