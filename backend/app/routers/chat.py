"""Route du bonus B, reliée aux services déjà chargés par FastAPI."""
from fastapi import APIRouter

from app.schemas import ChatRequest, ChatResponse
from app.services.chat import chat_turn

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # L'import différé évite un cycle pendant l'enregistrement du routeur.
    from app.main import get_llm, get_recommender, questionnaire_options

    return chat_turn(req, get_llm(), get_recommender(), questionnaire_options())
