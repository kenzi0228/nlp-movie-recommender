"""Contrat HTTP du chat : aucun téléchargement de modèle pour ces tests."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.schemas import RecommendationResponse, UserProfileSummary
from app.services.chat import QUESTIONS
from app.services.llm import LLMClient, LLMError, LLMSettings


class FakeLLM(LLMClient):
    def __init__(self, output):
        super().__init__(LLMSettings(provider="ollama"))
        self.output = output

    def chat(self, system, user):
        self.context = json.loads(user)
        if self.output is None:
            raise LLMError("hors ligne")
        return self.output


@pytest.fixture
def services(monkeypatch):
    # Le moteur enregistre le profil réellement utilisé pour la sélection.
    result = RecommendationResponse(
        profile=UserProfileSummary(summary="Profil", dominant_categories=[], key_expectations=[]),
        category_scores=[], recommendations=[], scoring_formula="formule du moteur",
    )
    rec = SimpleNamespace(recommend=Mock(return_value=result))
    monkeypatch.setitem(main.state, "recommender", rec)
    monkeypatch.setattr(main, "questionnaire_options", lambda: {
        "genres": ["Comédie", "Horreur", "Drame"], "themes": ["friendship"],
    })
    return TestClient(main.app), rec


def test_valid_updates_and_history(services, monkeypatch):
    client, rec = services
    llm = FakeLLM(json.dumps({"reply": "À quelle époque ?", "updates": {"mood": "leger"}, "ready": False}))
    monkeypatch.setitem(main.state, "llm", llm)
    history = [{"role": "assistant", "content": "Quelle ambiance ?"}]
    res = client.post("/chat", json={"message": "Légère", "history": history, "answers": {"description": "Un voyage entre amis"}})
    assert res.status_code == 200
    assert llm.context["historique"] == history
    assert res.json()["answers"]["mood"] == "leger"
    assert res.json()["answers"]["description"] == "Un voyage entre amis"
    rec.recommend.assert_not_called()


def test_invalid_values_do_not_erase_preferences(services, monkeypatch):
    client, _ = services
    updates = {"mood": "rose", "genres": ["Inconnu"], "importance_rhythm": 8, "ready": True,
               "themes": ["friendship", "inconnu"], "open_to_animation": "non"}
    monkeypatch.setitem(main.state, "llm", FakeLLM(json.dumps({"reply": "Quelle époque ?", "updates": updates, "ready": False})))
    profile = client.post("/chat", json={"message": "Je précise", "answers": {"mood": "sombre", "genres": ["Drame"]}}).json()["answers"]
    assert profile["mood"] == "sombre" and profile["genres"] == ["Drame"]
    assert profile["importance_rhythm"] == 3 and profile["open_to_animation"] is True
    assert profile["themes"] == ["friendship"] and "ready" not in profile


@pytest.mark.parametrize(("ready", "message"), [(True, "Une histoire dans le futur"), (False, "Propose-moi des films")])
def test_semantic_engine_receives_updated_profile(services, monkeypatch, ready, message):
    client, rec = services
    monkeypatch.setitem(main.state, "llm", FakeLLM(json.dumps({"reply": "Très bien.", "updates": {"era": "futur"}, "ready": ready})))
    data = client.post("/chat", json={"message": message, "answers": {"description": "Un voyage en famille"}}).json()
    assert data["ready"] and data["recommendations"]["scoring_formula"] == "formule du moteur"
    assert rec.recommend.call_count == 1
    assert rec.recommend.call_args.args[0].era == "futur"


@pytest.mark.parametrize("llm", [LLMClient(LLMSettings()), FakeLLM(None), FakeLLM("JSON illisible")])
def test_rule_conversation(services, monkeypatch, llm):
    client, rec = services
    monkeypatch.setitem(main.state, "llm", llm)
    history, answers = [], {}
    for message, next_field in [("Une aventure en famille", "mood"), ("Légère", "era"),
                                ("Peu importe", "excluded_genres"), ("Horreur", None)]:
        data = client.post("/chat", json={"message": message, "history": history, "answers": answers}).json()
        assert data["mode"] == "rules"
        if next_field:
            assert data["reply"] == QUESTIONS[next_field]
        answers = data["answers"]
        history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": data["reply"]}])
    assert data["ready"] and answers["excluded_genres"] == ["Horreur"] and answers["mood"] == "leger"
    rec.recommend.assert_called_once()


def test_vague_request_does_not_select_catalog(services, monkeypatch):
    client, rec = services
    llm = FakeLLM(json.dumps({"reply": "Très bien.", "updates": {"genres": ["Drame", "Comédie", "Horreur"]}, "ready": False}))
    monkeypatch.setitem(main.state, "llm", llm)
    data = client.post("/chat", json={"message": "Je ne sais pas trop quoi regarder."}).json()
    assert data["answers"]["genres"] == [] and data["reply"].count("?") == 1
    rec.recommend.assert_not_called()


def test_change_of_mind_remains_possible_after_results(services, monkeypatch):
    client, rec = services
    monkeypatch.setitem(main.state, "llm", LLMClient(LLMSettings()))
    answers = {"description": "Un drame sombre dans le passé", "genres": ["Drame"],
               "era": "historique", "mood": "sombre", "excluded_genres": ["Horreur"]}
    data = client.post("/chat", json={
        "message": "Finalement une comédie légère de nos jours. Propose-moi des films.",
        "answers": answers,
    }).json()
    assert data["ready"] and data["answers"]["genres"] == ["Comédie"]
    assert data["answers"]["excluded_genres"] == ["Horreur"]
    assert data["answers"]["mood"] == "leger" and data["answers"]["era"] == "contemporain"
    rec.recommend.assert_called_once()


def test_revising_an_exclusion_removes_the_hard_filter(services, monkeypatch):
    client, _ = services
    monkeypatch.setitem(main.state, "llm", LLMClient(LLMSettings()))
    data = client.post("/chat", json={
        "message": "Finalement je veux de l’horreur. Propose-moi des films.",
        "answers": {"description": "Un film léger", "genres": ["Comédie"], "excluded_genres": ["Horreur"]},
    }).json()
    assert data["answers"]["genres"] == ["Horreur"] and data["answers"]["excluded_genres"] == []


def test_description_keeps_users_words_when_model_copies_prompt(services, monkeypatch):
    client, _ = services
    monkeypatch.setitem(main.state, "llm", FakeLLM(json.dumps({
        "reply": "Je lance la recherche.", "updates": {"description": "Une comédie sans horreur"}, "ready": True,
    })))
    message = "Un film de science-fiction sur les relations entre humains et robots."
    data = client.post("/chat", json={"message": message}).json()
    assert data["answers"]["description"] == message


def test_model_cannot_invent_hard_filters(services, monkeypatch):
    client, _ = services
    monkeypatch.setitem(main.state, "llm", FakeLLM(json.dumps({
        "reply": "Je lance la recherche.", "updates": {"excluded_genres": ["Comédie"], "open_to_animation": False},
        "ready": True,
    })))
    profile = client.post("/chat", json={"message": "Un drame sombre dans le passé."}).json()["answers"]
    assert profile["excluded_genres"] == [] and profile["open_to_animation"] is True
