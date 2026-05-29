import os
import pandas as pd
import requests
from zipfile import ZipFile
from io import BytesIO
import random

# Télécharger le zip complet en mémoire
url = "https://github.com/karoldvl/ESC-50/archive/master.zip"
r = requests.get(url)
zip_file = ZipFile(BytesIO(r.content))

# Lire le CSV de métadonnées
csv_file = zip_file.open('ESC-50-master/meta/esc50.csv')
df = pd.read_csv(csv_file)

# Créer un dossier pour le mini dataset
os.makedirs('./ESC-50-mini', exist_ok=True)

# Choisir 3 fichiers aléatoires par catégorie
for category in df['category'].unique():
    files = df[df['category']==category]['filename'].tolist()
    selected_files = random.sample(files, min(3, len(files)))  # 3 fichiers max
    for f in selected_files:
        # Extraire le fichier sélectionné
        zip_file.extract(f'ESC-50-master/audio/{f}', path='./ESC-50-mini')