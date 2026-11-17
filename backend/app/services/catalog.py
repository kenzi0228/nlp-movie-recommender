"""
Chargement du jeu de données de référence et pré-calcul des embeddings.

Le catalogue est chargé une seule fois au démarrage de l'API. Pour chaque
film, on encode séparément quatre "vues" textuelles (synopsis, thèmes,
humeur, mots-clés) afin de pouvoir pondérer leur contribution au score
et d'expliquer quelle facette du film a été reconnue dans la demande.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import MOVIES_CSV
from app.nlp.embeddings import EmbeddingModel
from app.nlp.preprocessing import clean_text, normalize_for_lexical, split_list_field

logger = logging.getLogger(__name__)


@dataclass
class Movie:
    movie_id: str
    title: str
    year: int
    category: str
    genres: list[str]
    era: str
    synopsis: str
    themes: list[str]
    moods: list[str]
    keywords: list[str]

    def to_dict(self) -> dict:
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "year": self.year,
            "category": self.category,
            "genres": self.genres,
            "era": self.era,
            "synopsis": self.synopsis,
            "themes": self.themes,
            "moods": self.moods,
            "keywords": self.keywords,
        }


@dataclass
class Catalog:
    """Catalogue de films + matrices d'embeddings alignées sur `movies`."""

    movies: list[Movie]
    embeddings: dict[str, np.ndarray]  # champ -> (n_movies, dim)
    theme_embeddings: np.ndarray  # (n_theme_phrases, dim), thèmes individuels
    theme_index: list[tuple[int, str]]  # (index film, thème) aligné sur theme_embeddings
    tfidf: TfidfVectorizer
    tfidf_matrix: object  # matrice creuse (n_movies, vocab)
    categories: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.movies)


def load_movies(path=MOVIES_CSV) -> list[Movie]:
    df = pd.read_csv(path, encoding="utf-8")
    movies: list[Movie] = []
    for row in df.itertuples(index=False):
        movies.append(
            Movie(
                movie_id=str(row.MovieID),
                title=clean_text(row.Title),
                year=int(row.Year),
                category=clean_text(row.Category),
                genres=split_list_field(row.Genre),
                era=clean_text(row.Era),
                synopsis=clean_text(row.Synopsis),
                themes=split_list_field(row.Themes),
                moods=split_list_field(row.Mood),
                keywords=split_list_field(row.Keywords),
            )
        )
    logger.info("%d films chargés depuis %s", len(movies), path)
    return movies


def _field_texts(movies: list[Movie]) -> dict[str, list[str]]:
    """Construit, pour chaque champ, la liste des textes à encoder."""
    return {
        # Synopsis brut : SBERT travaille mieux sur une phrase complète.
        "synopsis": [m.synopsis for m in movies],
        # Listes -> phrase en langage naturel pour rester dans le domaine
        # d'entraînement du modèle (phrases plutôt que listes de tokens).
        "themes": [f"Un film sur {', '.join(m.themes)}." for m in movies],
        "mood": [f"Une atmosphère {', '.join(m.moods)}." for m in movies],
        "keywords": [", ".join(m.keywords) for m in movies],
    }


def build_catalog(embedder: EmbeddingModel) -> Catalog:
    movies = load_movies()
    texts = _field_texts(movies)

    embeddings = {
        name: embedder.encode_cached(values, cache_key=f"movies_{name}")
        for name, values in texts.items()
    }

    # Thèmes individuels (une phrase par thème) pour les explications :
    # on pourra dire "votre demande évoque le thème 'solitude' du film X".
    theme_index: list[tuple[int, str]] = []
    theme_phrases: list[str] = []
    for i, movie in enumerate(movies):
        for theme in movie.themes:
            theme_index.append((i, theme))
            theme_phrases.append(theme)
    theme_embeddings = embedder.encode_cached(theme_phrases, cache_key="movie_themes")

    # Baseline lexicale TF-IDF : sert uniquement à montrer la différence
    # entre matching de mots-clés et similarité sémantique.
    lexical_docs = [
        normalize_for_lexical(" ".join([m.synopsis, " ".join(m.themes),
                                        " ".join(m.moods), " ".join(m.keywords)]))
        for m in movies
    ]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf_matrix = tfidf.fit_transform(lexical_docs)

    categories = sorted({m.category for m in movies})
    return Catalog(
        movies=movies,
        embeddings=embeddings,
        theme_embeddings=theme_embeddings,
        theme_index=theme_index,
        tfidf=tfidf,
        tfidf_matrix=tfidf_matrix,
        categories=categories,
    )
