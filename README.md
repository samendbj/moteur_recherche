# 🔍 Multimodal Search Engine

A Python-based search engine that retrieves **text, images, and audio** from natural language queries, powered by state-of-the-art AI models.

---

## ✨ Features

| Modality | Technology | Model |
|----------|-----------|-------|
| 📄 Text (syntactic) | Whoosh | Keyword-based BM25 |
| 📄 Text (semantic) | sentence-transformers | `all-MiniLM-L6-v2` |
| 📄 Text (hybrid) | Whoosh + sentence-transformers | Score fusion (0.5/0.5) |
| 🖼️ Images | OpenCLIP | `ViT-L-14` (OpenAI) |
| 🔊 Audio | Hugging Face Transformers | `laion/clap-htsat-unfused` |

---

## 📁 Project Structure

```
├── app.py               # Flask REST API
├── indexer.py           # Text indexer (Whoosh + embeddings)
├── image_indexer.py     # Image indexer (CLIP)
├── audio_indexer.py     # Audio indexer (CLAP)
├── search.py            # Text search CLI
├── image_search.py      # Image search module
├── articles.py          # Download AG News dataset
├── images.py            # Download CIFAR-10 mini dataset
├── audios.py            # Download ESC-50 mini dataset
├── templates/           # Flask HTML templates
├── dataset/             # (not tracked) data files
│   ├── categories_articles_v2/
│   ├── mini_cifar_100/
│   └── audios/
├── embeddings/          # (not tracked) pre-computed embeddings
└── whoosh_index/        # (not tracked) Whoosh index
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/multimodal-search-engine.git
cd multimodal-search-engine
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the datasets

```bash
python articles.py     # AG News text articles
python images.py       # CIFAR-10 mini images
python audios.py       # ESC-50 mini audio clips
```

### 4. Build the indexes

```bash
python indexer.py        # Text index (Whoosh + semantic embeddings)
python image_indexer.py  # Image embeddings (CLIP)
python audio_indexer.py  # Audio embeddings (CLAP)
```

### 5. Run the app

```bash
python app.py
```

The API will be available at `http://localhost:5000`.

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/search?q=...&mode=syntactic` | GET | Keyword-based text search |
| `/search?q=...&mode=semantic` | GET | Semantic text search |
| `/search?q=...&mode=both` | GET | Both text search modes |
| `/search_hybrid?q=...` | GET | Hybrid text search |
| `/search_images?q=...` | GET | Image search via CLIP |
| `/search_audio?q=...` | GET | Audio search via CLAP |

### Example

```bash
curl "http://localhost:5000/search_images?q=a dog running on grass"
curl "http://localhost:5000/search_audio?q=rain and thunder"
curl "http://localhost:5000/search?q=artificial intelligence&mode=hybrid"
```

---

## 🧠 How It Works

### Text Search
- **Syntactic**: uses Whoosh to match exact keywords across indexed `.txt` files
- **Semantic**: encodes the query with `all-MiniLM-L6-v2` and computes cosine similarity against pre-indexed document embeddings
- **Hybrid**: combines both scores with equal weighting (0.5 syntactic + 0.5 semantic)

### Image Search
- Images are pre-encoded with **OpenCLIP ViT-L-14**
- At query time, the text query is encoded with the same model and compared via cosine similarity

### Audio Search
- Audio clips are pre-encoded with **CLAP** (`laion/clap-htsat-unfused`)
- Text queries are encoded with CLAP's text encoder and matched against audio embeddings

---

## 📦 Requirements

```
flask
whoosh
sentence-transformers
open-clip-torch
transformers
torch
librosa
numpy
Pillow
torchvision
pandas
requests
```

Generate the full requirements file with:

```bash
pip freeze > requirements.txt
```

---

## 📊 Datasets Used

| Dataset | Type | Size used |
|---------|------|-----------|
| [AG News](https://github.com/mhjabreel/CharCnn_Keras) | Text (news articles) | 100 articles |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | Images | 100 images (10 per class) |
| [ESC-50](https://github.com/karoldvl/ESC-50) | Audio | ~150 clips (3 per category) |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
