"""
Exploration du catalogue : carte de similarité et films similaires.

Endpoints :
  GET /map                     -> contenu de data/projection.json (carte 2D
                                  des 3 000 films les plus votés + clusters),
                                  généré hors ligne par data/build_projection.py
  GET /similar/{movie_id}?k=10 -> les k films dont le synopsis est le plus
                                  proche (similarité cosinus SBERT), avec score

Le routeur est autonome : il ne touche pas au pipeline de recommandation et
réutilise simplement le catalogue (et ses embeddings) déjà chargé au démarrage.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import DATA_DIR
from app.services.catalog import Catalog

router = APIRouter(tags=["exploration"])

PROJECTION_PATH = DATA_DIR / "projection.json"
# Champ dont les embeddings servent à mesurer la proximité entre films :
# le synopsis est le texte le plus riche et le plus spécifique à chaque film
# (les thèmes et l'atmosphère sont plus génériques), c'est aussi celui de la carte.
SIMILARITY_FIELD = "synopsis"
MAX_K = 50


def get_catalog() -> Catalog:
    """
    Dépendance FastAPI : catalogue chargé par le lifespan de app.main.

    Import différé pour éviter un import circulaire (main importe ce module).
    Les tests remplacent cette dépendance par un petit catalogue factice.
    """
    from app.main import get_recommender

    return get_recommender().catalog


@lru_cache(maxsize=4)
def _load_projection(path: str, mtime: float) -> dict:
    """Lecture mise en cache ; `mtime` invalide le cache si le fichier est régénéré."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_projection(path: Path = PROJECTION_PATH) -> dict:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Carte absente : lancer `python data/build_projection.py` depuis backend/.",
        )
    return _load_projection(str(path), path.stat().st_mtime)


@router.get("/map")
def similarity_map() -> dict:
    """Carte de similarité : coordonnées 2D, cluster de chaque film et liste des clusters."""
    return load_projection(PROJECTION_PATH)


def _index_of(catalog: Catalog, movie_id: str) -> int:
    """Position du film dans le catalogue (index construit une fois puis mémorisé)."""
    index = getattr(catalog, "_id_index", None)
    if index is None or len(index) != len(catalog.movies):
        index = {m.movie_id: i for i, m in enumerate(catalog.movies)}
        catalog._id_index = index  # type: ignore[attr-defined]  # cache léger, hors dataclass
    if movie_id not in index:
        raise HTTPException(status_code=404, detail=f"Film inconnu : {movie_id}")
    return index[movie_id]


def most_similar(catalog: Catalog, movie_id: str, k: int = 10) -> list[tuple[int, float]]:
    """
    Les k films les plus proches de `movie_id` au sens du cosinus SBERT.

    Les embeddings sont normalisés (norme 1) : le cosinus avec tout le
    catalogue est un simple produit matrice-vecteur (14 008 × 384), quelques
    millisecondes. argpartition évite de trier les 14 008 scores.
    """
    i = _index_of(catalog, movie_id)
    emb = catalog.embeddings[SIMILARITY_FIELD]
    scores = emb @ emb[i]
    scores[i] = -np.inf  # le film lui-même n'est pas son propre voisin
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(j), float(scores[j])) for j in top]


def _summary(movie) -> dict:
    """Fiche courte d'un film pour l'affichage."""
    return {
        "movie_id": movie.movie_id,
        "title": movie.title,
        "year": movie.year,
        "category": movie.category,
        "genres": movie.genres,
    }


@router.get("/similar/{movie_id}")
def similar_movies(
    movie_id: str,
    k: int = Query(10, ge=1, le=MAX_K, description="Nombre de films similaires."),
    catalog: Catalog = Depends(get_catalog),
) -> dict:
    """Films au synopsis le plus proche, triés par similarité cosinus décroissante."""
    neighbours = most_similar(catalog, movie_id, k)
    source = catalog.movies[_index_of(catalog, movie_id)]
    return {
        "movie": {**_summary(source), "synopsis": source.synopsis},
        "field": SIMILARITY_FIELD,
        "similar": [
            {**_summary(catalog.movies[j]), "score": round(score, 4)}
            for j, score in neighbours
        ],
    }
