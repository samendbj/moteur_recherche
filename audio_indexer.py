import os, pickle
import numpy as np
import torch
import librosa
from transformers import ClapModel, ClapProcessor

AUDIO_DIR  = "dataset\\audios"
EMBED_DIR  = "embeddings"

# Catégories ESC-50 (numéro → nom)
ESC50_LABELS = {
    0:"dog", 1:"rooster", 2:"pig", 3:"cow", 4:"frog",
    5:"cat", 6:"hen", 7:"insects", 8:"sheep", 9:"crow",
    10:"rain", 11:"sea_waves", 12:"crackling_fire", 13:"crickets", 14:"chirping_birds",
    15:"water_drops", 16:"wind", 17:"pouring_water", 18:"toilet_flush", 19:"thunderstorm",
    20:"crying_baby", 21:"sneezing", 22:"clapping", 23:"breathing", 24:"coughing",
    25:"footsteps", 26:"laughing", 27:"brushing_teeth", 28:"snoring", 29:"drinking_sipping",
    30:"door_knock", 31:"mouse_click", 32:"keyboard_typing", 33:"door_wood_creaks", 34:"can_opening",
    35:"washing_machine", 36:"vacuum_cleaner", 37:"clock_alarm", 38:"clock_tick", 39:"glass_breaking",
    40:"helicopter", 41:"chainsaw", 42:"siren", 43:"car_horn", 44:"engine",
    45:"train", 46:"church_bells", 47:"airplane", 48:"fireworks", 49:"hand_saw"
}

os.makedirs(EMBED_DIR, exist_ok=True)

# ── Load CLAP model ────────────────────────────────────────────────────────────
print("[CLAP] Loading model (laion/clap-htsat-unfused)…")
model     = ClapModel.from_pretrained("laion/clap-htsat-unfused")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
model.eval()
print("[CLAP] Model loaded.")

# ── Index audio files ──────────────────────────────────────────────────────────
audio_paths = []
labels      = []
embeddings  = []

for fname in sorted(os.listdir(AUDIO_DIR)):
    if not fname.lower().endswith(".wav"):
        continue
    path = os.path.join(AUDIO_DIR, fname)

    # Derive label from ESC-50 filename convention  e.g. 1-100032-A-0.wav → category 0
    try:
        cat_num = int(fname.split("-")[-1].replace(".wav", ""))
        label   = ESC50_LABELS.get(cat_num, f"category_{cat_num}")
    except Exception:
        label = "unknown"

    try:
        # Load audio at 48 kHz (CLAP's expected sample rate)
        y, sr = librosa.load(path, sr=48000, mono=True, duration=10.0)

        inputs = processor(audio=y, sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            output = model.get_audio_features(**inputs)
            # Depending on transformers version, output may be a tensor or an object
            audio_emb = output if isinstance(output, torch.Tensor) else output.pooler_output
            # L2-normalise so cosine sim = dot product
            audio_emb = torch.nn.functional.normalize(audio_emb, dim=-1)

        audio_paths.append(fname)
        labels.append(label)
        embeddings.append(audio_emb.squeeze().numpy())
        print(f"  OK  {fname}  [{label}]")

    except Exception as e:
        print(f"  ERR {fname} — {e}")

if embeddings:
    out_path = os.path.join(EMBED_DIR, "audio_embeddings.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({
            "paths":      audio_paths,
            "embeddings": np.array(embeddings),   # shape (N, 512)
            "labels":     labels
        }, f)
    print(f"\n[CLAP] {len(audio_paths)} audios indexed → {out_path}")
else:
    print("\n[CLAP] No audio files found.")