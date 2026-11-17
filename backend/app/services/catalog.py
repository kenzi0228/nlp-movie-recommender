"""
Chargement du jeu de données de référence et pré-calcul des embeddings.

Le catalogue (≈14 000 films TMDB préparés par `data/prepare_dataset.py`) est
chargé une seule fois au démarrage de l'API. Pour chaque film, on encode
séparément quatre "vues" textuelles (synopsis, thèmes, atmosphère, mots-clés)
afin de pondérer leur contribution au score et d'expliquer quelle facette du
film a été reconnue dans la demande.

Les thèmes (mots-clés TMDB) forment un vocabulaire partagé : chaque thème
unique n'est encodé qu'une fois, et chaque film référence ses thèmes par
indice. Cela divise par ~5 le nombre d'encodages et permet des explications
du type « votre demande évoque le thème "dystopia" du film X ».
"""
from __future__ import annotations

import logging
from collections import Counter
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
    vote_count: int = 0
    vote_average: float = 0.0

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
            "vote_count": self.vote_count,
            "vote_average": self.vote_average,
        }


@dataclass
class Catalog:
    """Catalogue de films + matrices d'embeddings alignées sur `movies`."""

    movies: list[Movie]
    embeddings: dict[str, np.ndarray]      # champ -> (n_movies, dim)
    theme_vocab: list[str]                 # thèmes uniques
    theme_embeddings: np.ndarray           # (n_themes_uniques, dim)
    movie_theme_ids: list[list[int]]       # film -> indices dans theme_vocab
    tfidf: TfidfVectorizer
    tfidf_matrix: object                   # matrice creuse (n_movies, vocab)
    categories: list[str] = field(default_factory=list)   # triées par fréquence
    genres: list[str] = field(default_factory=list)       # tous les genres, triés
    theme_counts: Counter = field(default_factory=Counter)

    def __len__(self) -> int:
        return len(self.movies)


def load_movies(path=MOVIES_CSV) -> list[Movie]:
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    movies: list[Movie] = []
    for row in df.itertuples(index=False):
        movies.append(
            Movie(
                movie_id=str(row.MovieID),
                title=clean_text(row.Title),
                year=int(row.Year or 0),
                category=clean_text(row.Category),
                genres=split_list_field(row.Genre),
                era=clean_text(row.Era),
                synopsis=clean_text(row.Synopsis),
                themes=split_list_field(row.Themes),
                moods=split_list_field(row.Mood),
                keywords=split_list_field(row.Keywords),
                vote_count=int(getattr(row, "VoteCount", 0) or 0),
                vote_average=float(getattr(row, "VoteAverage", 0) or 0.0),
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
        # Les thèmes TMDB sont en anglais, la phrase porteuse aussi.
        "themes": [f"A film about {', '.join(m.themes)}." if m.themes else f"A {', '.join(m.genres)} film."
                   for m in movies],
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

    # Vocabulaire de thèmes uniques + index film -> thèmes.
    theme_counts: Counter = Counter(t for m in movies for t in m.themes)
    theme_vocab = sorted(theme_counts)
    theme_pos = {t: i for i, t in enumerate(theme_vocab)}
    movie_theme_ids = [[theme_pos[t] for t in m.themes] for m in movies]
    theme_embeddings = embedder.encode_cached(theme_vocab, cache_key="theme_vocab")

    # Baseline lexicale TF-IDF : sert uniquement à montrer la différence
    # entre matching de mots-clés et similarité sémantique.
    lexical_docs = [
        normalize_for_lexical(" ".join([m.synopsis, " ".join(m.themes),
                                        " ".join(m.moods), " ".join(m.keywords)]))
        for m in movies
    ]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000)
    tfidf_matrix = tfidf.fit_transform(lexical_docs)

    category_counts = Counter(m.category for m in movies)
    categories = [c for c, _ in category_counts.most_common()]
    genres = sorted({g for m in movies for g in m.genres})
    logger.info("Catalogue : %d films, %d catégories, %d thèmes uniques",
                len(movies), len(categories), len(theme_vocab))
    return Catalog(
        movies=movies,
        embeddings=embeddings,
        theme_vocab=theme_vocab,
        theme_embeddings=theme_embeddings,
        movie_theme_ids=movie_theme_ids,
        tfidf=tfidf,
        tfidf_matrix=tfidf_matrix,
        categories=categories,
        genres=genres,
        theme_counts=theme_counts,
    )
