"""
Mécanisme de scoring sémantique (exigence 4 du sujet).

Pour chaque film du catalogue on calcule :

1. Un score sémantique S_sem, moyenne pondérée de similarités cosinus
   calibrées entre les embeddings SBERT des réponses libres de
   l'utilisateur et quatre vues textuelles du film :

        S_sem = sum_i(W_i * cal_i(S_i)) / sum_i(W_i)
        i in {synopsis, themes, mood, keywords}

   cal_i recale linéairement le cosinus brut S_i vers [0, 1] avec des
   bornes propres à chaque champ (`config.FIELD_CALIBRATION`) : un texte
   court comme « Une atmosphère sombre, tendue » obtient naturellement des
   cosinus plus élevés qu'un synopsis de trois phrases, et une borne
   unique ferait saturer ces champs à 100 %.

   Les poids W_i viennent de `config.FIELD_WEIGHTS` ; le poids de
   l'atmosphère est modulé par la réponse Likert "importance de
   l'atmosphère" (plus l'utilisateur y tient, plus le champ Mood pèse).

2. Un score structuré S_str (0-1) issu des réponses fermées :
   genres cochés, thèmes cochés (comparés sémantiquement aux thèmes du
   film), période souhaitée, rythme (Likert) et tolérance aux contenus
   sombres (Likert).

3. Un prior de popularité / qualité S_pop (0-1), indépendant de la requête :
   log(1+votes) normalisé et note moyenne TMDB. Sur 14 000 films, la
   similarité seule fait remonter des titres obscurs dont le synopsis colle
   par hasard ; ce prior départage les films de sens proche.

4. Le score final :

        S_final = 0.55 * S_sem + 0.25 * S_str + 0.20 * S_pop

   Les trois composantes sont dans [0, 1] et donc comparables.

Des filtres durs (genres exclus, refus de l'animation) retirent un film du
classement au lieu de le pénaliser : ce sont des contraintes, pas des
préférences.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import (
    ERA_GROUPS, FIELD_CALIBRATION, FIELD_WEIGHTS, POPULARITY_WEIGHT,
    SEMANTIC_WEIGHT, STRUCTURED_WEIGHT, THEME_CALIBRATION,
)
from app.nlp.embeddings import cosine_similarity_matrix
from app.services.catalog import Catalog, Movie

# Affinité "rythme / action" de chaque catégorie (0 = contemplatif, 1 = frénétique).
# Catégorie absente -> 0.5 (neutre).
RHYTHM_AFFINITY = {
    "Action": 1.0, "Aventure": 0.8, "Thriller": 0.75, "Policier": 0.7, "Guerre": 0.7,
    "Science-fiction": 0.6, "Horreur": 0.6, "Western": 0.6, "Fantastique": 0.55,
    "Animation": 0.5, "Mystère": 0.5, "Comédie": 0.45, "Famille": 0.4, "Musique": 0.4,
    "Historique": 0.4, "Drame": 0.3, "Romance": 0.25, "Documentaire": 0.2,
}

# Noirceur typique de chaque catégorie (sert à la tolérance aux contenus sombres).
DARKNESS = {
    "Horreur": 1.0, "Thriller": 0.8, "Policier": 0.75, "Guerre": 0.75, "Mystère": 0.6,
    "Historique": 0.5, "Science-fiction": 0.5, "Drame": 0.5, "Action": 0.5, "Western": 0.5,
    "Documentaire": 0.4, "Aventure": 0.3, "Fantastique": 0.3, "Romance": 0.2,
    "Musique": 0.2, "Comédie": 0.1, "Animation": 0.1, "Famille": 0.05,
}

STRUCTURED_WEIGHTS = {
    "genres": 0.35, "themes": 0.25, "era": 0.15, "rhythm": 0.15, "dark": 0.10,
}

# Normalisation de la popularité : log(1 + votes) rapporté au film le plus voté.
# Le log évite qu'un blockbuster à 10 000 votes écrase un film à 500 votes.
POPULARITY_VOTE_SHARE = 0.6   # part des votes (notoriété)
POPULARITY_RATING_SHARE = 0.4  # part de la note moyenne (qualité perçue)


@dataclass
class UserVectors:
    """Embeddings SBERT des différentes facettes de la demande utilisateur."""
    description: np.ndarray  # description du film recherché (+ souvenir marquant)
    profile: np.ndarray      # profil complet (toutes les réponses libres enrichies)
    feeling: np.ndarray      # ressenti / atmosphère souhaitée
    checked_themes: np.ndarray  # (n_themes_cochés, dim) ou (0, dim)


@dataclass
class StructuredPrefs:
    genres: list[str]
    excluded_genres: list[str]
    era: str
    importance_rhythm: int
    importance_atmosphere: int
    openness_dark: int
    open_to_animation: bool


def calibrate(cosine: np.ndarray | float, bounds: tuple[float, float] = THEME_CALIBRATION) -> np.ndarray | float:
    """Recale linéairement un cosinus SBERT de [low, high] vers [0, 1] (avec clip)."""
    low, high = bounds
    return np.clip((cosine - low) / (high - low), 0.0, 1.0)


def calibrate_field(cosine: np.ndarray | float, field: str) -> np.ndarray | float:
    """Calibrage avec les bornes propres au champ (synopsis, themes, mood, keywords)."""
    return calibrate(cosine, FIELD_CALIBRATION[field])


def field_weights(prefs: StructuredPrefs) -> dict[str, float]:
    """Poids des champs, l'atmosphère étant modulée par la réponse Likert."""
    weights = dict(FIELD_WEIGHTS)
    weights["mood"] = FIELD_WEIGHTS["mood"] * (prefs.importance_atmosphere / 3.0)
    return weights


def semantic_field_scores(catalog: Catalog, user: UserVectors) -> dict[str, np.ndarray]:
    """Similarité cosinus (n_movies,) entre la demande et chaque champ du film."""
    return {
        "synopsis": cosine_similarity_matrix(user.description, catalog.embeddings["synopsis"])[0],
        "themes": cosine_similarity_matrix(user.profile, catalog.embeddings["themes"])[0],
        "mood": cosine_similarity_matrix(user.feeling, catalog.embeddings["mood"])[0],
        "keywords": cosine_similarity_matrix(user.description, catalog.embeddings["keywords"])[0],
    }


def calibrated_field_scores(field_scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Applique le calibrage propre à chaque champ (cosinus brut -> [0, 1])."""
    return {f: calibrate_field(s, f) for f, s in field_scores.items()}


def semantic_scores(field_scores_cal: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """S_sem = sum(W_i * cal_i(S_i)) / sum(W_i), vectorisé sur tous les films ; résultat dans [0, 1]."""
    total = sum(weights.values())
    return sum(weights[f] * field_scores_cal[f] for f in weights) / total


def _genre_score(movie: Movie, prefs: StructuredPrefs) -> float:
    if not prefs.genres:
        return 0.5  # neutre : l'utilisateur n'a rien coché
    movie_genres = {g.lower() for g in movie.genres} | {movie.category.lower()}
    wanted = {g.lower() for g in prefs.genres}
    return len(movie_genres & wanted) / len(wanted)


def _era_score(movie: Movie, prefs: StructuredPrefs) -> float:
    if prefs.era == "indifferent":
        return 0.5
    return 1.0 if movie.era in ERA_GROUPS.get(prefs.era, []) else 0.3


def _rhythm_score(movie: Movie, prefs: StructuredPrefs) -> float:
    wanted = prefs.importance_rhythm / 5.0
    return 1.0 - abs(wanted - RHYTHM_AFFINITY.get(movie.category, 0.5))


def _dark_score(movie: Movie, prefs: StructuredPrefs) -> float:
    tolerance = prefs.openness_dark / 5.0
    excess = max(0.0, DARKNESS.get(movie.category, 0.5) - tolerance)
    return 1.0 - excess


def popularity_scores(catalog: Catalog) -> np.ndarray:
    """
    Prior de popularité / qualité (0-1), indépendant de la requête.

    Sur un catalogue de 14 000 films, la similarité seule fait remonter des
    titres obscurs dont le synopsis colle par hasard ; ce prior favorise, à
    sens égal, les films connus et bien notés (20 % du score final).
    """
    votes = np.array([m.vote_count for m in catalog.movies], dtype=float)
    ratings = np.array([m.vote_average for m in catalog.movies], dtype=float)
    log_votes = np.log1p(votes)
    votes_norm = log_votes / max(float(log_votes.max()), 1e-9)
    ratings_norm = np.clip(ratings / 10.0, 0.0, 1.0)
    return POPULARITY_VOTE_SHARE * votes_norm + POPULARITY_RATING_SHARE * ratings_norm


def checked_theme_scores(catalog: Catalog, user: UserVectors) -> np.ndarray:
    """
    Pour chaque film : moyenne, sur les thèmes cochés par l'utilisateur, de la
    meilleure similarité avec un thème du film. Neutre (0.5) si rien n'est coché.
    """
    n = len(catalog)
    if user.checked_themes.shape[0] == 0:
        return np.full(n, 0.5)
    sims = cosine_similarity_matrix(user.checked_themes, catalog.theme_embeddings)  # (k, n_vocab)
    best = np.zeros((user.checked_themes.shape[0], n))
    for movie_idx, theme_ids in enumerate(catalog.movie_theme_ids):
        if theme_ids:
            best[:, movie_idx] = sims[:, theme_ids].max(axis=1)
    return calibrate(best.mean(axis=0))


def structured_scores(catalog: Catalog, user: UserVectors, prefs: StructuredPrefs) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Score structuré (n_movies,) et détail par critère."""
    theme_scores = checked_theme_scores(catalog, user)
    detail = {
        "genres": np.array([_genre_score(m, prefs) for m in catalog.movies]),
        "themes": theme_scores,
        "era": np.array([_era_score(m, prefs) for m in catalog.movies]),
        "rhythm": np.array([_rhythm_score(m, prefs) for m in catalog.movies]),
        "dark": np.array([_dark_score(m, prefs) for m in catalog.movies]),
    }
    total = sum(STRUCTURED_WEIGHTS.values())
    score = sum(STRUCTURED_WEIGHTS[k] * detail[k] for k in STRUCTURED_WEIGHTS) / total
    return score, detail


def hard_filter_mask(catalog: Catalog, prefs: StructuredPrefs) -> np.ndarray:
    """True pour les films autorisés (pas de genre exclu, animation acceptée)."""
    excluded = {g.lower() for g in prefs.excluded_genres}
    mask = []
    for m in catalog.movies:
        movie_genres = {g.lower() for g in m.genres} | {m.category.lower()}
        banned = bool(movie_genres & excluded)
        if not prefs.open_to_animation and m.category == "Animation":
            banned = True
        mask.append(not banned)
    return np.array(mask)


def final_scores(sem: np.ndarray, struct: np.ndarray, pop: np.ndarray) -> np.ndarray:
    """S_final = 0.55 * S_sem + 0.25 * S_str + 0.20 * S_pop (composantes dans [0, 1])."""
    return SEMANTIC_WEIGHT * sem + STRUCTURED_WEIGHT * struct + POPULARITY_WEIGHT * pop


def lexical_baseline(catalog: Catalog, normalized_user_text: str) -> np.ndarray:
    """Cosinus TF-IDF (matching de mots) : baseline de comparaison, hors scoring."""
    vec = catalog.tfidf.transform([normalized_user_text])
    sims = (catalog.tfidf_matrix @ vec.T).toarray().ravel()
    return sims


def category_coverage(catalog: Catalog, sem: np.ndarray, top_n: int = 3) -> dict[str, float]:
    """
    Score de couverture par catégorie (bloc thématique) : moyenne des `top_n`
    meilleurs scores sémantiques (déjà calibrés) des films de la catégorie.
    Mesure "à quel point la demande est couverte par ce bloc".
    """
    coverage: dict[str, float] = {}
    for cat in catalog.categories:
        idx = [i for i, m in enumerate(catalog.movies) if m.category == cat]
        best = np.sort(sem[idx])[::-1][:top_n]
        coverage[cat] = float(best.mean()) if len(best) else 0.0
    return coverage


_CAL_TEXT = ", ".join(f"{f} [{lo}, {hi}]" for f, (lo, hi) in FIELD_CALIBRATION.items())
SCORING_FORMULA = (
    "S_sem = Σ W_i·cal_i(S_i) / Σ W_i  (i ∈ {synopsis 0.30, thèmes 0.35, atmosphère 0.15×(Likert/3), mots-clés 0.20}), "
    f"cal_i(x) = clip((x − low_i) / (high_i − low_i), 0, 1) avec [low, high] par champ : {_CAL_TEXT} ; "
    "S_str = 0.35·genres + 0.25·thèmes cochés + 0.15·période + 0.15·rythme + 0.10·tolérance sombre ; "
    "S_pop = 0.6·log(1+votes)/log(1+votes_max) + 0.4·note/10 ; "
    f"S_final = {SEMANTIC_WEIGHT}·S_sem + {STRUCTURED_WEIGHT}·S_str + {POPULARITY_WEIGHT}·S_pop"
)
