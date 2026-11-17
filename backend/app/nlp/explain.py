"""
Génération d'explications transparentes, fondées sur des règles et des
gabarits de texte (exigence 5 : pas d'IA générative nécessaire).

Chaque explication est construite exclusivement à partir des résultats du
moteur sémantique : scores par champ, thèmes du film reconnus dans la
demande, genres en commun, correspondance de période et d'atmosphère.
"""
from __future__ import annotations

import numpy as np

from app.config import THEME_MATCH_THRESHOLD
from app.nlp.embeddings import cosine_similarity_matrix
from app.services.catalog import Catalog, Movie

FIELD_LABELS = {
    "synopsis": "l'histoire",
    "themes": "les thèmes",
    "mood": "l'atmosphère",
    "keywords": "les mots-clés",
}

STRUCTURED_LABELS = {
    "genres": "genres cochés",
    "themes": "thèmes cochés",
    "era": "période souhaitée",
    "rhythm": "rythme attendu",
    "dark": "tolérance aux contenus sombres",
    "popularity": "notoriété et note TMDB",
}


def matched_themes_for_movie(
    catalog: Catalog, movie_index: int, user_description: np.ndarray,
    threshold: float = THEME_MATCH_THRESHOLD,
) -> list[tuple[str, float]]:
    """Thèmes du film dont l'embedding est proche de la description utilisateur."""
    ids = catalog.movie_theme_ids[movie_index]
    if not ids:
        return []
    sims = cosine_similarity_matrix(user_description, catalog.theme_embeddings[ids])[0]
    matched = [
        (catalog.theme_vocab[ids[k]], float(sims[k]))
        for k in range(len(ids)) if sims[k] >= threshold
    ]
    return sorted(matched, key=lambda x: -x[1])


def matched_genres(movie: Movie, wanted: list[str]) -> list[str]:
    movie_genres = {g.lower(): g for g in movie.genres}
    movie_genres.setdefault(movie.category.lower(), movie.category)
    return [movie_genres[g.lower()] for g in wanted if g.lower() in movie_genres]


def _level(score: float) -> str:
    """Qualifie un score calibré 0-1 en langage naturel."""
    if score >= 0.75:
        return "très forte"
    if score >= 0.55:
        return "forte"
    if score >= 0.35:
        return "modérée"
    return "faible"


def build_explanation(
    movie: Movie,
    rank: int,
    field_scores_cal: dict[str, float],
    structured_detail: dict[str, float],
    themes: list[tuple[str, float]],
    genres: list[str],
    era_wanted: str,
    final_score: float,
) -> str:
    """Assemble une explication à partir de gabarits conditionnels."""
    best_field = max(field_scores_cal, key=field_scores_cal.get)
    sentences: list[str] = []

    sentences.append(
        f"« {movie.title} » ({movie.year}) arrive en position {rank} avec une "
        f"correspondance globale {_level(final_score)} ({final_score:.0%})."
    )
    sentences.append(
        f"Le rapprochement sémantique le plus net porte sur {FIELD_LABELS[best_field]} "
        f"(similarité {field_scores_cal[best_field]:.0%})."
    )
    if themes:
        listed = ", ".join(f"« {t} »" for t, _ in themes[:3])
        sentences.append(f"Votre description évoque les thèmes {listed} présents dans le film.")
    if genres:
        sentences.append(f"Il correspond aux genres que vous avez cochés : {', '.join(genres)}.")
    if era_wanted != "indifferent" and structured_detail.get("era", 0) >= 1.0:
        sentences.append(f"Son cadre ({movie.era}) correspond à la période que vous souhaitez.")
    if field_scores_cal.get("mood", 0) >= 0.55:
        sentences.append(
            f"Son atmosphère ({', '.join(movie.moods)}) est proche de ce que vous voulez ressentir."
        )
    if structured_detail.get("popularity", 0) >= 0.75:
        sentences.append("C'est aussi un film largement vu et bien noté sur TMDB.")
    if structured_detail.get("dark", 1.0) < 0.7:
        sentences.append(
            "Attention : le film est plus sombre que votre tolérance déclarée, ce qui a été pénalisé."
        )
    return " ".join(sentences)


def build_profile_summary(
    description: str,
    dominant_categories: list[str],
    global_themes: list[str],
    genres: list[str],
    mood: str,
    era: str,
) -> tuple[str, list[str]]:
    """Synthèse textuelle du profil utilisateur + liste d'attentes clés."""
    expectations: list[str] = []
    if global_themes:
        expectations.append("Thèmes évoqués : " + ", ".join(global_themes[:5]))
    if genres:
        expectations.append("Genres cochés : " + ", ".join(genres))
    if mood != "indifferent":
        expectations.append(f"Atmosphère souhaitée : {mood}")
    if era != "indifferent":
        expectations.append(f"Période souhaitée : {era}")

    cats = " et ".join(dominant_categories[:2]) if dominant_categories else "aucune catégorie dominante"
    summary = (
        f"Votre demande se rapproche surtout des catégories {cats}. "
        + (f"Elle évoque notamment {', '.join(global_themes[:3])}. " if global_themes else "")
        + "Les recommandations ci-dessous combinent cette analyse sémantique de vos réponses "
          "libres avec vos préférences structurées."
    )
    return summary, expectations
