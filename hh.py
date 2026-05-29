import os
AUDIO_DIR = "dataset\\audios"
print("Absolute path:", os.path.abspath(AUDIO_DIR))
print("Exists:", os.path.exists(AUDIO_DIR))
print("Files found:", os.listdir(AUDIO_DIR) if os.path.exists(AUDIO_DIR) else "N/A")