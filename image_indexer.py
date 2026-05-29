import os, pickle
import numpy as np
from PIL import Image
import open_clip
import torch

IMAGE_DIR  = "dataset\\mini_cifar_100"  # change si ton dossier images est différent
EMBED_DIR  = "embeddings"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

os.makedirs(EMBED_DIR, exist_ok=True)

print("[CLIP] Chargement du modèle...")
model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
model.eval()

image_paths = []
embeddings  = []

for root, dirs, files in os.walk(IMAGE_DIR):
    for fname in files:
        ext = os.path.splitext(fname)[1].lower()
        if ext in EXTENSIONS:
            path = os.path.join(root, fname)
            rel  = os.path.relpath(path, IMAGE_DIR)
            try:
                img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
                with torch.no_grad():
                    emb = model.encode_image(img)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                image_paths.append(rel)
                embeddings.append(emb.squeeze().numpy())
                print(f"  OK  {rel}")
            except Exception as e:
                print(f"  ERR {rel} — {e}")

if embeddings:
    embeddings = np.array(embeddings)
    with open(os.path.join(EMBED_DIR, "image_embeddings.pkl"), "wb") as f:
        pickle.dump({"paths": image_paths, "embeddings": embeddings}, f)
    print(f"\n[CLIP] {len(image_paths)} images indexées.")
else:
    print("\n[CLIP] Aucune image trouvée. Vérifie IMAGE_DIR.")
