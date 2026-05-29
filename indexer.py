import os
import pickle
import numpy as np
from whoosh import index
from whoosh.fields import Schema, TEXT, ID
from sentence_transformers import SentenceTransformer

DATASET_DIR = "dataset\\categories_articles_v2"
WHOOSH_DIR = "whoosh_index"
EMBED_DIR = "embeddings"

os.makedirs(WHOOSH_DIR, exist_ok=True)
os.makedirs(EMBED_DIR, exist_ok=True)

# ── 1. Index Whoosh (syntaxique) ──────────────────────────────────────────────
schema = Schema(
    filename=ID(stored=True),
    content=TEXT(stored=True)
)
ix = index.create_in(WHOOSH_DIR, schema)
writer = ix.writer()

docs = []  # réutilisé pour les embeddings

# Nouveau code — parcours récursif
for root, dirs, files in os.walk(DATASET_DIR):
    for fname in files:
        if fname.endswith(".txt"):
            path = os.path.join(root, fname)
            # Garde le chemin relatif ex: finance/article1.txt
            rel_path = os.path.relpath(path, DATASET_DIR)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            writer.add_document(filename=rel_path, content=text)
            docs.append({"filename": rel_path, "content": text})

writer.commit()
print(f"[Whoosh] {len(docs)} fichiers indexés.")




# ── 2. Embeddings (sémantique) ────────────────────────────────────────────────
model = SentenceTransformer("all-MiniLM-L6-v2")  # léger et rapide
texts = [d["content"] for d in docs]
filenames = [d["filename"] for d in docs]

print("[Semantic] Calcul des embeddings...")
embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

with open(os.path.join(EMBED_DIR, "embeddings.pkl"), "wb") as f:
    pickle.dump({"filenames": filenames, "embeddings": embeddings}, f)

print("[Semantic] Embeddings sauvegardés.")