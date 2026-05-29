import pandas as pd
import random
import requests
import io

# Télécharger le dataset AG News directement depuis GitHub
url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
response = requests.get(url)

# Lire le CSV depuis le contenu téléchargé
df = pd.read_csv(io.StringIO(response.text), header=None, names=["label", "title", "description"])

# Sélection aléatoire : 25 articles par catégorie (4 catégories) pour un total de 100 articles
sample_texts = []
sample_labels = []

for label in df['label'].unique():
    cat_articles = df[df['label'] == label]
    chosen = cat_articles.sample(25, random_state=42)
    sample_texts.extend(chosen['description'].tolist())
    sample_labels.extend(chosen['label'].tolist())

# Sauvegarder dans un CSV local
output_df = pd.DataFrame({
    "label": sample_labels,
    "text": sample_texts
})
output_df.to_csv("sample_100_articles.csv", index=False)

print("✅ 100 articles courts et factuels sauvegardés dans sample_100_articles.csv")