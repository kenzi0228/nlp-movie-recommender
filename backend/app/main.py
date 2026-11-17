"""
API FastAPI du recommandeur sémantique de films.

Endpoints :
  GET  /health      -> état du service et taille du catalogue
  GET  /movies      -> catalogue complet (pour l'exploration côté front)
  GET  /options     -> listes de choix du questionnaire (genres, thèmes...)
  POST /recommend   -> réponses du questionnaire -> top 3 + scores + explications
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import CATEGORIES
from app.nlp.embeddings import EmbeddingModel
from app.schemas import QuestionnaireAnswers, RecommendationResponse
from app.services.catalog import build_catalog
from app.services.recommender import Recommender

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Charge le modèle et pré-calcule les embeddings du catalogue au démarrage."""
    embedder = EmbeddingModel()
    catalog = build_catalog(embedder)
    state["recommender"] = Recommender(catalog, embedder)
    logger.info("Moteur prêt : %d films, modèle %s", len(catalog), embedder.model_name)
    yield
    state.clear()


app = FastAPI(
    title="NLP Movie Recommender",
    description="Recommandation sémantique de films (ECE ING5, projet NLP).",
    version="0.1.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"],
)


def get_recommender() -> Recommender:
    rec = state.get("recommender")
    if rec is None:
        raise HTTPException(status_code=503, detail="Moteur en cours d'initialisation.")
    return rec


@app.get("/health")
def health() -> dict:
    rec = get_recommender()
    return {"status": "ok", "movies": len(rec.catalog), "model": rec.embedder.model_name}


@app.get("/movies")
def list_movies() -> list[dict]:
    return [m.to_dict() for m in get_recommender().catalog.movies]


@app.get("/options")
def questionnaire_options() -> dict:
    """Valeurs proposées dans le questionnaire, dérivées du catalogue."""
    catalog = get_recommender().catalog
    genres = sorted({g for m in catalog.movies for g in m.genres} | set(CATEGORIES))
    theme_counts: dict[str, int] = {}
    for m in catalog.movies:
        for t in m.themes:
            theme_counts[t] = theme_counts.get(t, 0) + 1
    # Thèmes proposés en cases à cocher : les plus fréquents du catalogue.
    themes = [t for t, _ in sorted(theme_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:24]]
    return {"genres": genres, "themes": sorted(themes), "categories": CATEGORIES}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(answers: QuestionnaireAnswers) -> RecommendationResponse:
    try:
        return get_recommender().recommend(answers)
    except Exception:  # noqa: BLE001 - on masque l'erreur technique au client
        logger.exception("Échec de la recommandation")
        raise HTTPException(status_code=500, detail="Impossible de calculer les recommandations.")
