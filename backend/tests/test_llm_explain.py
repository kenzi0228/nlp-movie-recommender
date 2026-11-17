"""
Tests du bonus LLM sans appeler de vrai modèle : le client est remplacé par
un double qui renvoie une réponse canonique, puis une réponse mal formée.
"""
import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.nlp import llm_explain
from app.schemas import Contribution, LLMExplainRequest, Recommendation, UserProfileSummary
from app.services.llm import LLMClient, LLMError, LLMSettings


def _sample_request() -> LLMExplainRequest:
    rec = Recommendation(
        rank=1, movie={"movie_id": "T1", "title": "Her", "year": 2013, "category": "Romance",
                       "genres": ["Romance", "Science-fiction"], "synopsis": "Un écrivain tombe amoureux d'une IA."},
        final_score=0.71, semantic_score=0.66, structured_score=0.8, lexical_baseline=0.0,
        field_scores={"synopsis": 0.5, "themes": 0.9, "mood": 0.3, "keywords": 0.6},
        matched_themes=["artificial intelligence", "love"], matched_genres=["Science-fiction"],
        contributions=[Contribution(criterion="themes", label="les thèmes", score=0.9, weight=0.19)],
        explanation="« Her » arrive en position 1.",
    )
    return LLMExplainRequest(
        description="Un film de science-fiction émouvant sur l'IA et l'amour.",
        profile=UserProfileSummary(summary="Votre demande se rapproche de la Science-fiction.",
                                   dominant_categories=["Science-fiction"], key_expectations=["Thèmes évoqués : IA"]),
        recommendations=[rec],
    )


def test_prompt_contains_scores_and_criteria():
    prompt = llm_explain.build_user_prompt(_sample_request())
    assert "Her" in prompt and "71 %" in prompt and "artificial intelligence" in prompt
    assert "classement du moteur" in prompt


def test_parse_valid_json_with_fences():
    req = _sample_request()
    raw = "```json\n" + json.dumps({"profile_summary": "Vous aimez la SF.",
                                   "explanations": [{"movie_id": "T1", "text": "Her vous touchera."},
                                                    {"movie_id": "INCONNU", "text": "ignoré"}]}) + "\n```"
    summary, expl = llm_explain.parse_llm_output(raw, req)
    assert summary == "Vous aimez la SF."
    assert [e.movie_id for e in expl] == ["T1"]


def test_parse_garbage_falls_back_to_raw_text():
    summary, expl = llm_explain.parse_llm_output("Désolé, je ne peux pas.", _sample_request())
    assert summary.startswith("Désolé") and expl == []


class FakeLLM(LLMClient):
    def __init__(self, reply: str | None):
        super().__init__(LLMSettings(provider="ollama", url="http://fake", model="fake"))
        self.reply = reply

    def available(self) -> bool:
        return True

    def chat(self, system: str, user: str) -> str:
        if self.reply is None:
            raise LLMError("hors ligne")
        return self.reply


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_endpoint_disabled_by_default(client):
    main.state["llm"] = LLMClient(LLMSettings(provider="none"))
    r = client.post("/explain-llm", json=_sample_request().model_dump())
    assert r.status_code == 503
    assert client.get("/health").json()["llm"]["available"] is False


def test_endpoint_with_fake_provider(client):
    main.state["llm"] = FakeLLM(json.dumps({"profile_summary": "Synthèse IA",
                                            "explanations": [{"movie_id": "T1", "text": "Texte IA"}]}))
    r = client.post("/explain-llm", json=_sample_request().model_dump())
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "ollama" and body["profile_summary"] == "Synthèse IA"
    assert body["explanations"][0]["text"] == "Texte IA"


def test_endpoint_provider_failure(client):
    main.state["llm"] = FakeLLM(None)
    r = client.post("/explain-llm", json=_sample_request().model_dump())
    assert r.status_code == 502
    main.state["llm"] = LLMClient(LLMSettings(provider="none"))
