"""
Tests d'intégration du moteur (nécessitent le modèle SBERT, téléchargé au
premier lancement). Lancer : `pytest` depuis `backend/`.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["movies"] >= 10_000


def test_options(client):
    data = client.get("/options").json()
    assert "Science-fiction" in data["genres"]
    assert len(data["themes"]) == 30
    assert data["categories"][0] in {"Drame", "Comédie"}
    # Les mots-clés à caractère sexuel ne sont pas proposés comme thèmes.
    assert not {"sex", "nudity", "female nudity", "rape", "prostitute"} & set(data["themes"])
    assert "friendship" in data["themes"] and "magic" in data["themes"]


def test_recommend_sci_fi_ai(client):
    payload = {
        "description": "Un film de science-fiction émouvant qui explore les relations humaines, "
                       "l'intelligence artificielle et l'avenir de la société.",
        "desired_feeling": "Être touché et réfléchir à la condition humaine.",
        "genres": ["Science-fiction"],
        "mood": "emouvant",
        "importance_emotion": 5,
    }
    r = client.post("/recommend", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert len(data["recommendations"]) == 3
    # Le top 3 doit être composé de films de science-fiction.
    for rec in data["recommendations"]:
        assert "Science-fiction" in rec["movie"]["genres"]
        assert rec["explanation"]
        assert 0.0 <= rec["final_score"] <= 1.0
    assert "Science-fiction" in [c["category"] for c in data["category_scores"][:3]]
    assert len(data["ranking"]) <= 50


def test_hard_filters(client):
    payload = {
        "description": "Une histoire terrifiante de maison hantée et de possession démoniaque.",
        "excluded_genres": ["Horreur"],
    }
    r = client.post("/recommend", json=payload)
    assert r.status_code == 200
    for rec in r.json()["recommendations"]:
        assert rec["movie"]["category"] != "Horreur"
        assert "Horreur" not in rec["movie"]["genres"]


def test_validation(client):
    r = client.post("/recommend", json={"description": "court"})
    assert r.status_code == 422
