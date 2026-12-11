"""
Shared helper: turns card images into embedding vectors (DINOv2-small).
pip install torch torchvision transformers
"""
import numpy as np
import torch
from torchvision import transforms as T
from transformers import AutoModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()

# Squash the whole card to 224x224 (no center crop, which would cut off the card)
_prep = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def embed(pil_images):
    """list of PIL images -> (N, D) L2-normalized numpy array"""
    x = torch.stack([_prep(im.convert("RGB")) for im in pil_images]).to(DEVICE)
    out = _model(pixel_values=x).last_hidden_state[:, 0]  # CLS token
    out = torch.nn.functional.normalize(out, dim=-1)
    return out.cpu().numpy().astype(np.float32)
