from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Jeu de données d'entraînement (exemples de messages clients)
messages = [
    # Livraison
    "Mon colis n'est toujours pas arrivé",
    "Où en est ma livraison ?",
    "Le transporteur n'a pas sonné",
    "Je n'ai pas encore reçu ma commande",
    "Suivi de mon paquet en retard",
    "Quand vais-je recevoir mon colis ?",
    # Facturation
    "Je souhaite obtenir ma facture",
    "J'ai été débité deux fois sur ma carte",
    "Comment modifier mon moyen de paiement ?",
    "Pouvez-vous m'envoyer un justificatif de paiement ?",
    "Problème de facturation sur mon dernier achat",
    "Demande de remboursement après mon achat",
    # Support technique
    "L'application plante quand je me connecte",
    "Je n'arrive pas à réinitialiser mon mot de passe",
    "Erreur 500 sur la page de commande",
    "Le site ne fonctionne plus sur mon navigateur",
    "Un bouton ne répond pas quand je clique",
    "Impossible de valider mon panier, ça bloque",
]

categories = [
    "Livraison", "Livraison", "Livraison", "Livraison", "Livraison", "Livraison",
    "Facturation", "Facturation", "Facturation", "Facturation", "Facturation", "Facturation",
    "Support technique", "Support technique", "Support technique", "Support technique", "Support technique", "Support technique",
]

# 2. Transformation du texte en vecteurs numériques (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(messages)

# 3. Entraînement du modèle de classification
model = LogisticRegression()
model.fit(X, categories)

# 4. Test sur de nouveaux messages jamais vus par le modèle
nouveaux_messages = [
    "Je n'ai pas reçu mon paquet",
    "Pouvez-vous m'envoyer le reçu de mon achat ?",
    "Le bouton valider ne fonctionne pas sur le site",
]

predictions = model.predict(vectorizer.transform(nouveaux_messages))

for msg, cat in zip(nouveaux_messages, predictions):
    print(f"Message : '{msg}' -> Catégorie prédite : {cat}")