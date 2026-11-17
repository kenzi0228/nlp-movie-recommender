"""
Configuration centralisée du moteur de recommandation.

Tous les paramètres "métier" du scoring sont ici pour être facilement
justifiés dans la documentation (docs/methodologie.md) et modifiés
sans toucher au code du pipeline.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MOVIES_CSV = DATA_DIR / "movies.csv"
CACHE_DIR = DATA_DIR / "cache"  # embeddings pré-calculés (ignoré par git)

# Modèle SBERT multilingue : le dataset et le questionnaire sont en français,
# et ce modèle a été entraîné sur des paires de paraphrases dans 50+ langues.
# Il produit des vecteurs de dimension 384 adaptés à la similarité cosinus.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Poids des champs textuels dans le score sémantique d'un film.
# Formule : S_sem = sum(W_i * S_i) / sum(W_i)
# Le synopsis porte l'essentiel du "sens" du film, d'où son poids dominant.
FIELD_WEIGHTS = {
    "synopsis": 0.40,
    "themes": 0.25,
    "mood": 0.20,
    "keywords": 0.15,
}

# Bornes de calibrage (low, high) des cosinus SBERT par champ, mesurées
# empiriquement sur 8 requêtes variées (dont une hors sujet) contre les 60 films :
#   low  ~ médiane des cosinus (un film "quelconque" vaut 0 après calibrage)
#   high ~ meilleur cosinus observé sur une requête bien ciblée (vaut 1)
# Les textes courts (thèmes, atmosphère) produisent des cosinus naturellement
# plus élevés que les synopsis : une borne unique saturerait ces champs.
FIELD_CALIBRATION = {
    "synopsis": (0.05, 0.55),
    "themes": (0.20, 0.75),
    "mood": (0.25, 0.90),
    "keywords": (0.10, 0.65),
}
# Bornes pour un thème individuel (phrase très courte), utilisées pour les
# thèmes cochés dans le questionnaire.
THEME_CALIBRATION = (0.10, 0.60)

# Pondération finale entre la partie sémantique (texte libre) et la partie
# structurée du questionnaire (genres cochés, période, Likert).
SEMANTIC_WEIGHT = 0.70
STRUCTURED_WEIGHT = 0.30

# Seuil de similarité au-dessus duquel un thème du film est considéré
# comme "évoqué" par l'utilisateur (sert aux explications).
THEME_MATCH_THRESHOLD = 0.35

# Nombre de recommandations renvoyées.
TOP_K = 3

# Catégories du jeu de données (blocs thématiques), dans l'ordre d'affichage.
CATEGORIES = [
    "Science-fiction", "Drame", "Thriller", "Comédie", "Animation",
    "Horreur", "Action", "Aventure", "Romance", "Historique",
]

# Périodes proposées dans le questionnaire -> valeurs du champ Era du dataset.
ERA_GROUPS = {
    "futur": ["Futur", "Futur proche", "Futur lointain"],
    "contemporain": ["Contemporain"],
    "historique": ["Historique", "Antiquité", "XVIIIe siècle",
                   "Première Guerre mondiale", "Seconde Guerre mondiale"],
    "intemporel": ["Intemporel"],
}
