import os
import pickle
import numpy as np
from whoosh import index
from whoosh.qparser import MultifieldParser
from sentence_transformers import SentenceTransformer, util

WHOOSH_DIR = "whoosh_index"
EMBED_DIR  = "embeddings"
TOP_K = 5

# ── Chargement ────────────────────────────────────────────────────────────────
ix = index.open_dir(WHOOSH_DIR)

with open(os.path.join(EMBED_DIR, "embeddings.pkl"), "rb") as f:
    data = pickle.load(f)
sem_filenames  = data["filenames"]
sem_embeddings = data["embeddings"]   # shape: (n_docs, 384)

model = SentenceTransformer("all-MiniLM-L6-v2")

# ── Recherche syntaxique ──────────────────────────────────────────────────────
def search_syntactic(query: str, top_k: int = TOP_K):
    with ix.searcher() as searcher:
        parser = MultifieldParser(["content", "filename"], ix.schema)
        q = parser.parse(query)
        results = searcher.search(q, limit=top_k)
        return [
            {
                "rank": i + 1,
                "filename": r["filename"],
                "score": round(r.score, 4),
                "snippet": r["content"][:200].replace("\n", " ") + "..."
            }
            for i, r in enumerate(results)
        ]

# ── Recherche sémantique ──────────────────────────────────────────────────────
def search_semantic(query: str, top_k: int = TOP_K):
    q_emb = model.encode(query, convert_to_numpy=True)
    scores = util.cos_sim(q_emb, sem_embeddings)[0].numpy()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "rank": i + 1,
            "filename": sem_filenames[idx],
            "score": round(float(scores[idx]), 4),
        }
        for i, idx in enumerate(top_indices)
    ]

# ── Affichage ─────────────────────────────────────────────────────────────────
def display_results(results, mode):
    print(f"\n{'─'*55}")
    print(f"  Résultats [{mode}]")
    print(f"{'─'*55}")
    if not results:
        print("  Aucun résultat trouvé.")
        return
    for r in results:
        print(f"\n  #{r['rank']}  {r['filename']}  (score: {r['score']})")
        if "snippet" in r:
            print(f"      {r['snippet']}")

# ── Interface ─────────────────────────────────────────────────────────────────
def main():
    print("\n═══════════════════════════════════")
    print("   Moteur de recherche sur fichiers")
    print("═══════════════════════════════════")

    while True:
        query = input("\nRequête (ou 'q' pour quitter) : ").strip()
        if query.lower() == "q":
            break
        if not query:
            continue

        print("\nMode de recherche :")
        print("  [1] Syntaxique (Whoosh — mots-clés exacts)")
        print("  [2] Sémantique (sentence-transformers — sens)")
        print("  [3] Les deux")
        choice = input("Choix : ").strip()

        if choice == "1":
            display_results(search_syntactic(query), "Syntaxique")
        elif choice == "2":
            display_results(search_semantic(query), "Sémantique")
        elif choice == "3":
            display_results(search_syntactic(query), "Syntaxique")
            display_results(search_semantic(query), "Sémantique")
        else:
            print("Choix invalide.")

if __name__ == "__main__":
    main()