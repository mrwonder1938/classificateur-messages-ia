# Classificateur de messages clients (Python & Machine Learning)

Mini-projet d'initiation au traitement du langage naturel (NLP) et au Machine Learning en Python. Le script apprend à partir d'exemples de messages clients pour prédire automatiquement la catégorie d'un nouveau message (`Livraison`, `Facturation`, `Support technique`).

## Fonctionnement
- **Vectorisation** : transformation des textes en représentations numériques avec `TfidfVectorizer`.
- **Classification** : entraînement d'un modèle de régression logistique (`LogisticRegression`) via `scikit-learn`.
- **Prédiction** : test du modèle sur de nouveaux messages clients.

## Installation et lancement
```bash
py -m pip install -r requirements.txt
py classifier.py