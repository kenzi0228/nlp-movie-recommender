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

from app.config import OPTION_THEMES, OPTION_THEMES_EXCLUDED
from app.nlp import llm_explain
from app.nlp.embeddings import EmbeddingModel
from app.routers.chat import router as chat_router
from app.schemas import LLMExplainRequest, LLMExplainResponse, QuestionnaireAnswers, RecommendationResponse
from app.services.catalog import build_catalog
from app.services.llm import LLMClient, LLMError
from app.services.recommender import Recommender
from app.routers import explore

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
    state["llm"] = LLMClient()  # bonus facultatif, "none" par défaut
    logger.info("Moteur prêt : %d films, modèle %s, LLM %s",
                len(catalog), embedder.model_name, state["llm"].describe())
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
app.include_router(explore.router)  # carte de similarité et films similaires (/map, /similar)


def get_recommender() -> Recommender:
    rec = state.get("recommender")
    if rec is None:
        raise HTTPException(status_code=503, detail="Moteur en cours d'initialisation.")
    return rec


def get_llm() -> LLMClient:
    return state.get("llm") or LLMClient()


@app.get("/health")
def health() -> dict:
    rec = get_recommender()
    llm = get_llm()
    return {
        "status": "ok", "movies": len(rec.catalog), "model": rec.embedder.model_name,
        "llm": {**llm.describe(), "available": llm.available()},
    }


@app.get("/movies")
def list_movies() -> list[dict]:
    return [m.to_dict() for m in get_recommender().catalog.movies]


@app.get("/options")
def questionnaire_options() -> dict:
    """Valeurs proposées dans le questionnaire, dérivées du catalogue."""
    catalog = get_recommender().catalog
    # Thèmes proposés en cases à cocher : les plus fréquents du catalogue
    # (les mots-clés techniques TMDB sont déjà retirés par prepare_dataset.py),
    # hors contenu sexuel explicite (OPTION_THEMES_EXCLUDED).
    themes = [
        t for t, _ in catalog.theme_counts.most_common(OPTION_THEMES + len(OPTION_THEMES_EXCLUDED))
        if t not in OPTION_THEMES_EXCLUDED
    ][:OPTION_THEMES]
    return {"genres": catalog.genres, "themes": sorted(themes), "categories": catalog.categories}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(answers: QuestionnaireAnswers) -> RecommendationResponse:
    try:
        return get_recommender().recommend(answers)
    except Exception:  # noqa: BLE001 - on masque l'erreur technique au client
        logger.exception("Échec de la recommandation")
        raise HTTPException(status_code=500, detail="Impossible de calculer les recommandations.")


@app.post("/explain-llm", response_model=LLMExplainResponse)
def explain_with_llm(req: LLMExplainRequest) -> LLMExplainResponse:
    """
    Bonus A : reformulation personnalisée des explications par un LLM.
    Le moteur reste la source de vérité : le LLM reçoit profil, scores,
    recommandations et critères, et ne doit rien inventer.
    """
    llm = get_llm()
    if not llm.enabled:
        raise HTTPException(status_code=503, detail="Aucun LLM configuré (LLM_PROVIDER=none).")
    try:
        raw = llm.chat(llm_explain.SYSTEM_PROMPT, llm_explain.build_user_prompt(req))
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    summary, explanations = llm_explain.parse_llm_output(raw, req)
    return LLMExplainResponse(
        provider=llm.settings.provider, model=llm.settings.model,
        profile_summary=summary, explanations=explanations,
    )

app.include_router(chat_router)
