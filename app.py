from flask import Flask, request, jsonify, render_template, send_file
import os, pickle
import numpy as np
from whoosh import index
from whoosh.qparser import MultifieldParser
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

WHOOSH_DIR = "whoosh_index"
EMBED_DIR  = "embeddings"
TEXT_DIR   = "dataset\\categories_articles_v2"
IMAGE_DIR  = "dataset\\mini_cifar_100"
AUDIO_DIR  = "dataset\\audios"
TOP_K      = 8

# ── Texte : Whoosh + sentence-transformers ────────────────────────────────────
ix = index.open_dir(WHOOSH_DIR)

with open(os.path.join(EMBED_DIR, "embeddings.pkl"), "rb") as f:
    data = pickle.load(f)
sem_filenames  = data["filenames"]
sem_embeddings = data["embeddings"]

text_model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Images : CLIP ─────────────────────────────────────────────────────────────
img_paths      = []
img_embeddings = None
clip_model     = None
clip_tokenizer = None

img_embed_path = os.path.join(EMBED_DIR, "image_embeddings.pkl")
if os.path.exists(img_embed_path):
    try:
        import open_clip, torch
        with open(img_embed_path, "rb") as f:
            img_data = pickle.load(f)
        img_paths      = img_data["paths"]
        img_embeddings = img_data["embeddings"]
        clip_model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")  # ✅ corrigé
        clip_tokenizer   = open_clip.get_tokenizer("ViT-L-14")                                      # ✅ corrigé
        clip_model.eval()
        print(f"[CLIP]  {len(img_paths)} images chargées.")
        print(f"[CLIP]  Embeddings shape: {img_embeddings.shape}")  # doit afficher (N, 768)
    except Exception as e:
        print(f"[CLIP]  Erreur : {e}")
else:
    print("[CLIP]  Pas d'index images. Lance image_indexer.py d'abord.")

# ── Audio : CLAP ──────────────────────────────────────────────────────────────
audio_paths      = []
audio_embeddings = None
audio_labels     = []
clap_model       = None
clap_processor   = None

audio_embed_path = os.path.join(EMBED_DIR, "audio_embeddings.pkl")
if os.path.exists(audio_embed_path):
    try:
        import torch
        from transformers import ClapModel, ClapProcessor

        with open(audio_embed_path, "rb") as f:
            aud_data = pickle.load(f)
        audio_paths      = aud_data["paths"]
        audio_embeddings = aud_data["embeddings"]   # shape (N, 512), L2-normalised
        audio_labels     = aud_data["labels"]

        clap_model     = ClapModel.from_pretrained("laion/clap-htsat-unfused")
        clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        clap_model.eval()
        print(f"[CLAP]  {len(audio_paths)} audios chargés.")
    except Exception as e:
        print(f"[CLAP]  Erreur : {e}")
else:
    print("[Audio] Pas d'index audio. Lance audio_indexer.py d'abord.")


# ── Fonctions de recherche ────────────────────────────────────────────────────

def search_syntactic(query, top_k=TOP_K):
    with ix.searcher() as searcher:
        parser = MultifieldParser(["content", "filename"], ix.schema)
        try:
            q = parser.parse(query)
        except Exception:
            return []
        results = searcher.search(q, limit=top_k)
        return [
            {
                "rank":     i + 1,
                "filename": r["filename"],
                "score":    round(r.score, 4),
                "snippet":  r["content"][:300].replace("\n", " ") + "…",
                "filepath": r["filename"].replace("\\", "/")
            }
            for i, r in enumerate(results)
        ]

def search_semantic(query, top_k=TOP_K):
    q_emb   = text_model.encode(query, convert_to_numpy=True)
    scores  = util.cos_sim(q_emb, sem_embeddings)[0].numpy()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "rank":     i + 1,
            "filename": sem_filenames[idx],
            "score":    round(float(scores[idx]), 4),
            "snippet":  "",
            "filepath": sem_filenames[idx].replace("\\", "/")
        }
        for i, idx in enumerate(top_idx)
    ]

def search_hybrid(query, top_k=TOP_K):
    syn_scores = {}
    with ix.searcher() as searcher:
        parser = MultifieldParser(["content", "filename"], ix.schema)
        try:
            q = parser.parse(query)
            results = searcher.search(q, limit=None)
            max_score = results[0].score if len(results) > 0 else 1
            for r in results:
                syn_scores[r["filename"]] = r.score / max_score
        except Exception:
            pass

    sem_scores = {}
    q_emb  = text_model.encode(query, convert_to_numpy=True)
    scores = util.cos_sim(q_emb, sem_embeddings)[0].numpy()
    for i, filename in enumerate(sem_filenames):
        sem_scores[filename] = float(scores[i])

    all_files = set(syn_scores.keys()) | set(sem_scores.keys())
    combined  = []
    for filename in all_files:
        s_syn = syn_scores.get(filename, 0.0)
        s_sem = sem_scores.get(filename, 0.0)
        score_final = 0.5 * s_syn + 0.5 * s_sem
        combined.append((filename, score_final, s_syn, s_sem))

    combined.sort(key=lambda x: x[1], reverse=True)

    return [
        {
            "rank":      i + 1,
            "filename":  filename,
            "score":     round(score_final, 4),
            "score_syn": round(s_syn, 4),
            "score_sem": round(s_sem, 4),
            "filepath":  filename.replace("\\", "/")
        }
        for i, (filename, score_final, s_syn, s_sem) in enumerate(combined[:top_k])
    ]

def search_images(query, top_k=9):
    if clip_model is None or img_embeddings is None:
        return []
    import torch
    tokens = clip_tokenizer([query])
    with torch.no_grad():
        text_emb = clip_model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    text_vec = text_emb.squeeze().numpy()
    scores   = img_embeddings @ text_vec
    top_idx  = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "rank":  int(i + 1),
            "path":  img_paths[idx],
            "score": round(float(scores[idx]), 4)
        }
        for i, idx in enumerate(top_idx)
    ]

def search_audio(query, top_k=TOP_K):
    """
    CLAP-based text-to-audio semantic search.
    Encodes the text query with CLAP, then computes cosine similarity
    against the pre-indexed (L2-normalised) audio embeddings.
    """
    if clap_model is None or audio_embeddings is None or len(audio_paths) == 0:
        return []

    import torch

    # Encode the text query with CLAP
    inputs = clap_processor(text=[query], return_tensors="pt", padding=True)
    with torch.no_grad():
        output = clap_model.get_text_features(**inputs)
        text_emb = output if isinstance(output, torch.Tensor) else output.pooler_output
        text_emb = torch.nn.functional.normalize(text_emb, dim=-1)

    text_vec = text_emb.squeeze().numpy()          # shape (512,)
    scores   = audio_embeddings @ text_vec         # shape (N,)

    top_idx = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "rank":  int(i + 1),
            "path":  audio_paths[idx],
            "score": round(float(scores[idx]), 4),
            "label": audio_labels[idx]
        }
        for i, idx in enumerate(top_idx)
    ]


# ── Routes Flask ──────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    mode  = request.args.get("mode", "both")
    if not query:
        return jsonify({"error": "Requête vide"}), 400
    results = {}
    if mode in ("syntactic", "both"):
        results["syntactic"] = search_syntactic(query)
    if mode in ("semantic", "both"):
        results["semantic"]  = search_semantic(query)
    return jsonify({"query": query, "mode": mode, "results": results})

@app.route("/search_hybrid")
def search_hybrid_route():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Requête vide"}), 400
    return jsonify({"query": query, "results": search_hybrid(query)})

@app.route("/search_images")
def search_images_route():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Requête vide"}), 400
    return jsonify({"query": query, "results": search_images(query)})

@app.route("/search_audio")
def search_audio_route():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Requête vide"}), 400
    return jsonify({"query": query, "results": search_audio(query)})

@app.route("/text_file")
def text_file():
    path = request.args.get("path", "")
    full = os.path.join(TEXT_DIR, path)
    if os.path.exists(full):
        return send_file(full, mimetype="text/plain; charset=utf-8", as_attachment=False)
    return "Fichier introuvable", 404

@app.route("/image_file")
def image_file():
    path = request.args.get("path", "")
    full = os.path.join(IMAGE_DIR, path)
    if os.path.exists(full):
        return send_file(full)
    return "Fichier introuvable", 404

@app.route("/audio_file")
def audio_file():
    path = request.args.get("path", "")
    full = os.path.join(AUDIO_DIR, path)
    if os.path.exists(full):
        return send_file(full)
    return "Fichier introuvable", 404

if __name__ == "__main__":
    app.run(debug=True, port=5000)
