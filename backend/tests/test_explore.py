"""
Tests des routes d'exploration (/map, /similar).

Ils n'ont pas besoin du modèle SBERT : le routeur est monté sur une petite
application de test et la dépendance `get_catalog` est remplacée par un
catalogue factice de 5 films aux embeddings choisis à la main. On contrôle
ainsi exactement les similarités attendues. Un dernier test vérifie le
fichier projection.json réellement versionné.
"""
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import explore
from app.services.catalog import Movie


def _movie(mid: str, title: str, category: str = "Drame") -> Movie:
    return Movie(movie_id=mid, title=title, year=2000, category=category, genres=[category],
                 era="Contemporain", synopsis=f"Synopsis de {title}.", themes=[], moods=[],
                 keywords=[])


class FakeCatalog:
    """Ce dont le routeur a besoin : `movies` et `embeddings["synopsis"]`."""

    def __init__(self):
        self.movies = [
            _movie("A", "Alpha"), _movie("B", "Bravo"), _movie("C", "Charlie"),
            _movie("D", "Delta", "Comédie"), _movie("E", "Echo", "Comédie"),
        ]
        # Vecteurs 2D normalisés : B est le plus proche de A, puis C, puis D ;
        # E est à l'opposé de A (cosinus négatif).
        angles = np.radians([0, 10, 30, 80, 180])
        self.embeddings = {"synopsis": np.stack([np.cos(angles), np.sin(angles)], axis=1)}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(explore.router)
    app.dependency_overrides[explore.get_catalog] = FakeCatalog
    # Carte factice : /map doit renvoyer le fichier tel quel.
    projection = {"meta": {"k": 2}, "clusters": [{"id": 0, "name": "x", "size": 1}],
                  "movies": [{"movie_id": "A", "title": "Alpha", "year": 2000,
                              "category": "Drame", "x": 0.1, "y": 0.2, "cluster": 0}]}
    path = tmp_path / "projection.json"
    path.write_text(json.dumps(projection), encoding="utf-8")
    monkeypatch.setattr(explore, "PROJECTION_PATH", path)
    return TestClient(app)


def test_similar_order_and_scores(client):
    r = client.get("/similar/A", params={"k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["movie"]["movie_id"] == "A"
    ids = [m["movie_id"] for m in data["similar"]]
    # Ordre décroissant de cosinus, et le film source est exclu.
    assert ids == ["B", "C", "D"]
    assert data["similar"][0]["score"] == pytest.approx(np.cos(np.radians(10)), abs=1e-4)
    scores = [m["score"] for m in data["similar"]]
    assert scores == sorted(scores, reverse=True)


def test_similar_k_capped_by_catalog(client):
    # k plus grand que le catalogue : on renvoie tous les autres films (4).
    data = client.get("/similar/A", params={"k": 50}).json()
    assert len(data["similar"]) == 4
    assert data["similar"][-1]["movie_id"] == "E"
    assert data["similar"][-1]["score"] < 0


def test_similar_unknown_movie(client):
    assert client.get("/similar/ZZZ").status_code == 404


def test_similar_invalid_k(client):
    assert client.get("/similar/A", params={"k": 0}).status_code == 422
    assert client.get("/similar/A", params={"k": 500}).status_code == 422


def test_map_returns_file(client):
    data = client.get("/map").json()
    assert data["movies"][0]["movie_id"] == "A"
    assert data["clusters"][0]["name"] == "x"


def test_map_missing_file(client, tmp_path, monkeypatch):
    monkeypatch.setattr(explore, "PROJECTION_PATH", tmp_path / "absent.json")
    assert client.get("/map").status_code == 404


def test_routes_mounted_on_main_app():
    from app.main import app

    # Le schéma OpenAPI liste toutes les routes, y compris celles des routeurs inclus.
    paths = set(app.openapi()["paths"])
    assert {"/map", "/similar/{movie_id}"} <= paths


def test_versioned_projection_is_consistent():
    """Le projection.json versionné est cohérent (tailles, clusters, coordonnées)."""
    if not explore.PROJECTION_PATH.exists():
        pytest.skip("projection.json non généré")
    data = json.loads(explore.PROJECTION_PATH.read_text(encoding="utf-8"))
    movies, clusters = data["movies"], data["clusters"]
    assert len(movies) == data["meta"]["n_movies"]
    assert len(clusters) == data["meta"]["k"]
    assert sum(c["size"] for c in clusters) == len(movies)
    ids = {c["id"] for c in clusters}
    assert all(m["cluster"] in ids for m in movies)
    assert all(0 <= m["x"] <= 1 and 0 <= m["y"] <= 1 for m in movies)
    assert len({m["movie_id"] for m in movies}) == len(movies)
