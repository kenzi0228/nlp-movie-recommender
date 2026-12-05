"""
Schémas Pydantic de l'API : réponses du questionnaire et résultats.

Le questionnaire mélange volontairement plusieurs types de questions
(exigence 1 du sujet) :
  - texte libre        -> analyse sémantique (SBERT)
  - cases à cocher     -> genres et thèmes structurés
  - choix multiple     -> période, durée
  - échelles de Likert -> intensité des préférences (pondération)
  - questions guidées  -> oui/non contextuels
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QuestionnaireAnswers(BaseModel):
    # --- Questions ouvertes (texte libre) : cœur de l'analyse sémantique
    description: str = Field(
        ..., min_length=10,
        description="Décrivez en quelques phrases le film que vous aimeriez voir.",
    )
    favorite_memory: str | None = Field(
        None, description="Un film qui vous a marqué et pourquoi (optionnel).",
    )
    desired_feeling: str | None = Field(
        None, description="Ce que vous voulez ressentir en sortant du film.",
    )

    # --- Cases à cocher
    genres: list[str] = Field(default_factory=list, description="Genres souhaités.")
    themes: list[str] = Field(default_factory=list, description="Thèmes qui vous attirent.")
    excluded_genres: list[str] = Field(default_factory=list, description="Genres à éviter.")

    # --- Choix multiple (simple)
    era: Literal["futur", "contemporain", "historique", "intemporel", "indifferent"] = "indifferent"
    mood: Literal["leger", "emouvant", "sombre", "intense", "contemplatif", "indifferent"] = "indifferent"

    # --- Échelles de Likert (1 = pas du tout, 5 = énormément)
    importance_emotion: int = Field(3, ge=1, le=5, description="Importance de l'émotion.")
    importance_rhythm: int = Field(3, ge=1, le=5, description="Importance du rythme / action.")
    importance_atmosphere: int = Field(3, ge=1, le=5, description="Importance de l'atmosphère.")
    openness_dark: int = Field(3, ge=1, le=5, description="Tolérance aux contenus sombres / violents.")

    # --- Questions guidées (oui / non)
    wants_happy_ending: bool | None = None
    likes_twists: bool | None = None
    open_to_animation: bool = True


class CategoryScore(BaseModel):
    category: str
    score: float = Field(..., description="Affinité sémantique moyenne (0-1) avec la catégorie.")
    normalized: float = Field(..., description="Score normalisé 0-100 pour l'affichage.")


class Contribution(BaseModel):
    criterion: str
    label: str
    score: float
    weight: float


class Recommendation(BaseModel):
    rank: int
    movie: dict
    final_score: float
    semantic_score: float
    structured_score: float
    lexical_baseline: float
    field_scores: dict[str, float]
    matched_themes: list[str]
    matched_genres: list[str]
    contributions: list[Contribution]
    explanation: str


class UserProfileSummary(BaseModel):
    summary: str
    dominant_categories: list[str]
    key_expectations: list[str]


class RecommendationResponse(BaseModel):
    profile: UserProfileSummary
    category_scores: list[CategoryScore]
    recommendations: list[Recommendation]
    ranking: list[dict] = Field(default_factory=list, description="Classement complet (titre, score).")
    scoring_formula: str


# --- Bonus A : explications personnalisées par un LLM (facultatif)

class LLMExplainRequest(BaseModel):
    """Le client renvoie les résultats du moteur ; le LLM ne fait que les reformuler."""
    description: str = Field(..., min_length=10, description="Demande libre de l'utilisateur.")
    profile: UserProfileSummary
    recommendations: list[Recommendation] = Field(..., min_length=1, max_length=5)


class LLMExplanation(BaseModel):
    movie_id: str
    text: str


class LLMExplainResponse(BaseModel):
    provider: str
    model: str | None
    profile_summary: str
    explanations: list[LLMExplanation]


# --- Bonus B : la description peut manquer tant que le dialogue est en cours.
class ChatProfile(QuestionnaireAnswers):
    description: str = Field(default="", max_length=4000)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    answers: ChatProfile = Field(default_factory=ChatProfile)


class ChatResponse(BaseModel):
    reply: str
    answers: ChatProfile
    ready: bool
    mode: Literal["llm", "rules"]
    recommendations: RecommendationResponse | None = None
