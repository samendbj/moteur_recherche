import pickle, os
import numpy as np
import open_clip
import torch

EMBED_DIR = "embeddings"
IMAGE_DIR = "dataset\\mini_cifar_100"
TOP_K     = 9

# Chargement
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
tokenizer   = open_clip.get_tokenizer("ViT-B-32")
model.eval()

with open(os.path.join(EMBED_DIR, "image_embeddings.pkl"), "rb") as f:
    data = pickle.load(f)

img_paths   = data["paths"]
img_embeddings = data["embeddings"]   # shape: (n, 512)

def search_images(query: str, top_k: int = TOP_K):
    tokens = tokenizer([query])
    with torch.no_grad():
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    text_vec = text_emb.squeeze().numpy()
    scores   = img_embeddings @ text_vec   # cosine similarity
    top_idx  = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "rank":     int(i + 1),
            "path":     img_paths[idx],
            "score":    round(float(scores[idx]), 4),
            "full_path": os.path.join(IMAGE_DIR, img_paths[idx])
        }
        for i, idx in enumerate(top_idx)
    ]