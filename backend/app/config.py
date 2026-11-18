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
# Formule : S_sem = sum(W_i * cal_i(S_i)) / sum(W_i)
# Les synopsis TMDB sont courts et factuels (l'intrigue), alors que les
# mots-clés éditoriaux décrivent les thèmes : une demande formulée en termes
# de thèmes ("l'IA et les relations humaines") est mieux captée par le champ
# thèmes, d'où son poids légèrement supérieur au synopsis.
FIELD_WEIGHTS = {
    "synopsis": 0.30,
    "themes": 0.35,
    "mood": 0.15,
    "keywords": 0.20,
}

# Bornes de calibrage (low, high) des cosinus SBERT par champ, mesurées
# empiriquement sur 8 requêtes variées (dont une hors sujet) contre les
# 14 008 films du catalogue :
#   low  ~ médiane des cosinus (un film "quelconque" vaut 0 après calibrage)
#   high ~ 99,9e centile / meilleur cosinus d'une requête bien ciblée (vaut 1)
# Les textes courts (thèmes, atmosphère) produisent des cosinus naturellement
# plus élevés que les synopsis : une borne unique saturerait ces champs.
FIELD_CALIBRATION = {
    "synopsis": (0.05, 0.65),
    "themes": (0.20, 0.80),
    "mood": (0.25, 0.90),
    "keywords": (0.10, 0.75),
}
# Bornes pour un thème individuel (phrase très courte), utilisées pour les
# thèmes cochés dans le questionnaire.
THEME_CALIBRATION = (0.15, 0.70)

# Pondération finale entre la partie sémantique (texte libre), la partie
# structurée du questionnaire (genres cochés, période, Likert) et un prior de
# popularité / qualité TMDB, indépendant de la requête, qui départage les films
# de sens proche sur un catalogue de 14 000 titres.
SEMANTIC_WEIGHT = 0.55
STRUCTURED_WEIGHT = 0.25
POPULARITY_WEIGHT = 0.20

# Seuil de similarité au-dessus duquel un thème du film est considéré
# comme "évoqué" par l'utilisateur (sert aux explications). Avec ~17 000
# thèmes uniques, le 99e centile des cosinus est à 0,48 : 0,40 limite les
# rapprochements fortuits.
THEME_MATCH_THRESHOLD = 0.40

# Nombre de recommandations renvoyées.
TOP_K = 3

# Les catégories (blocs thématiques) sont dérivées du catalogue au chargement :
# genre principal TMDB de chaque film (voir data/prepare_dataset.py).

# Nombre de thèmes proposés en cases à cocher (les plus fréquents du catalogue).
OPTION_THEMES = 30

# Mots-clés TMDB fréquents mais inappropriés comme "thèmes qui vous attirent"
# dans un questionnaire (contenu sexuel explicite). Ils restent dans le
# catalogue pour la comparaison sémantique, mais ne sont pas proposés.
OPTION_THEMES_EXCLUDED = {
    "sex", "nudity", "female nudity", "male nudity", "rape", "prostitute",
    "prostitution", "sexuality", "sex scene", "erotica", "erotic", "sexual abuse",
    "pornography", "softcore", "incest", "pedophilia", "child abuse",
}

# Taille du classement complet renvoyé par l'API (le catalogue en compte ~14 000).
RANKING_SIZE = 50

# Périodes proposées dans le questionnaire -> valeurs du champ Era du dataset.
ERA_GROUPS = {
    "futur": ["Futur"],
    "contemporain": ["Contemporain"],
    "historique": ["Historique"],
    "intemporel": ["Intemporel"],
}
