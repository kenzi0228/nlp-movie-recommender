"""Un tour de chat affine le questionnaire avant de lancer le classement SBERT."""
import re
import unicodedata
from typing import get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.nlp.chat_prompt import SYSTEM_PROMPT, build_user_prompt
from app.schemas import ChatProfile, ChatRequest, ChatResponse, QuestionnaireAnswers
from app.services.llm import LLMClient, LLMError
from app.services.recommender import Recommender

QUESTIONS = {
    "description": "Quel genre d’histoire aimeriez-vous regarder ce soir ?",
    "mood": "Quelle ambiance préférez-vous : légère, émouvante, sombre, intense ou contemplative ?",
    "era": "Dans quel cadre souhaitez-vous que l’histoire se déroule : passé, présent, futur ou univers imaginaire ?",
    "excluded_genres": "Quels genres voulez-vous éviter ? Vous pouvez répondre « aucun ».",
}
ALIASES = {
    "mood": {
        "leger": r"leger\w*|drole|rire|amusant\w*", "emouvant": r"emouv\w*|touchant\w*",
        "sombre": r"sombre|angoissant\w*", "intense": r"intense|haletant\w*",
        "contemplatif": r"contemplati\w*|poetique",
    },
    "era": {
        "futur": r"futur\w*|avenir", "historique": r"passe|historique|moyen age",
        "contemporain": r"present|contemporain\w*|de nos jours|aujourd hui",
        "intemporel": r"imaginaire|intemporel\w*",
    },
}
REQUEST_MOVIES = re.compile(
    r"\b(?:recommande(?:z)?(?: moi)?|suggere(?:z)?(?: moi)?|propose(?:z)?(?: moi)?|"
    r"donne(?:z)? moi|montre(?:z)? moi|affiche(?:z)?|je veux voir)\b.{0,45}"
    r"\b(?:films?|titres?|suggestions?|recommandations?|resultats?|selection)\b|"
    r"\b(?:des? (?:idees|suggestions) de films?|films? (?:a (?:me )?(?:conseiller|recommander)|me conseill))|"
    r"^(?:des |les )?(?:suggestions|recommandations|resultats)$"
)


def normalize(text: str) -> str:
    # Accents, apostrophes et traits d’union ne doivent pas changer un choix.
    folded = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", plain).split())


class ModelTurn(BaseModel):
    # Le mot « false » sous forme de chaîne n'est pas un booléen JSON.
    model_config = ConfigDict(strict=True)
    reply: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    updates: dict
    ready: bool


def merge(profile: ChatProfile, updates: dict, choices: dict) -> ChatProfile:
    values = profile.model_dump()
    for field, value in updates.items():
        if field not in QuestionnaireAnswers.model_fields:
            continue
        if field in ("genres", "themes", "excluded_genres"):
            if not isinstance(value, list):
                continue
            allowed = {normalize(v): v for v in choices["themes" if field == "themes" else "genres"]}
            valid = [allowed[normalize(v)] for v in value if isinstance(v, str) and normalize(v) in allowed]
            # [] efface un choix ; une liste entièrement invalide conserve l'ancien.
            if value and not valid:
                continue
            value = list(dict.fromkeys(valid))
        if isinstance(value, str):
            value = value.strip()
            if len(value) > 4000 or (field == "description" and len(value) < 10):
                continue
        try:
            candidate = ChatProfile.model_validate({**values, field: value}, strict=True)
        except ValidationError:
            continue
        values = candidate.model_dump()
    return ChatProfile(**values)


def rule_turn(req: ChatRequest, choices: dict) -> ModelTurn:
    msg = req.message.strip()
    words = normalize(msg)
    last = req.history[-1].content if req.history and req.history[-1].role == "assistant" else ""
    stage = next((k for k, q in QUESTIONS.items() if last.endswith(q)), None)
    if not stage and re.search(r"\b(?:eviter|exclure|evitez|detestez)\b", normalize(last)):
        stage = "excluded_genres"
    revision = bool(re.search(r"\b(?:finalement|plutot|je change d avis)\b", words))
    answered = {k for k, q in QUESTIONS.items() if any(
        m.role == "assistant" and m.content.endswith(q) for m in req.history
    )}
    updates = {}
    skip = words in {"aucun", "aucune", "non", "indifferent", "peu importe", "sans preference", "je ne sais pas"}
    for field, aliases in ALIASES.items():
        for key, pattern in aliases.items():
            match = re.search(rf"\b(?:{pattern})\b", words)
            if match and not re.search(r"\b(?:pas|sans) (?:trop |tres )?$", words[:match.start()]):
                updates[field] = key
                break

    # Traiter chaque contraste séparément : « pas de comédie mais un drame ».
    genres, excluded = [], []
    for clause in re.split(r"\bmais\b", words):
        positive, *negative = re.split(r"\b(?:sans|sauf|pas (?:de|d)|a exclure|exclure|deteste|detestez|eviter|evite)\b", clause, maxsplit=1)
        if stage == "excluded_genres" and not revision and not negative:
            negative = [positive]
            positive = ""
        for genre in choices["genres"]:
            name = rf"\b{re.escape(normalize(genre))}\b"
            if re.search(name, positive):
                genres.append(genre)
            if negative and re.search(name, negative[0]):
                excluded.append(genre)
    if genres:
        updates["genres"] = genres
    if excluded or (stage == "excluded_genres" and skip):
        previous = [] if revision or stage == "excluded_genres" else req.answers.excluded_genres
        updates["excluded_genres"] = list(dict.fromkeys([*previous, *excluded]))
    if revision and genres and "excluded_genres" not in updates:
        updates["excluded_genres"] = [g for g in req.answers.excluded_genres if g not in genres]
    if excluded and "genres" not in updates:
        updates["genres"] = [g for g in req.answers.genres if g not in excluded]

    if stage in ALIASES and skip:
        updates[stage] = "indifferent"
    if not skip and (not req.answers.description or revision):
        # Une envie courte reste utilisable comme texte par le moteur.
        updates["description"] = msg if len(msg) >= 10 else f"Envie de {msg}."
    if stage and stage not in updates and not skip:
        answered.discard(stage)
    profile = merge(req.answers, updates, choices)
    for field, question in QUESTIONS.items():
        if field == "description" and len(profile.description.strip()) >= 10:
            continue
        known = field in answered or field in updates or getattr(profile, field) not in ("indifferent", [])
        if field != "description" and known:
            continue
        return ModelTurn(reply=question, updates=updates, ready=False)
    return ModelTurn(reply="Je cherche les films qui correspondent à vos envies.", updates=updates, ready=True)


def chat_turn(req: ChatRequest, llm: LLMClient, rec: Recommender, options: dict) -> ChatResponse:
    choices = {"genres": options["genres"], "themes": options["themes"]}
    for field in ("mood", "era"):
        choices[field] = get_args(QuestionnaireAnswers.model_fields[field].annotation)
    # Le profil renvoyé par le navigateur passe par les mêmes choix que le LLM.
    req = req.model_copy(update={"answers": merge(ChatProfile(), req.answers.model_dump(), choices)})
    baseline = rule_turn(req, choices)
    decision = None
    if llm.enabled:
        try:
            decision = ModelTurn.model_validate_json(llm.chat(SYSTEM_PROMPT, build_user_prompt(req, choices)))
        except (LLMError, ValidationError, TypeError):
            pass
    mode = "llm" if decision is not None else "rules"
    if decision is None:
        decision = baseline
    # Certains modèles 3B recopient tous les choix après « je ne sais pas ».
    # Une hésitation seule ne justifie jamais de nouvelles préférences.
    vague = normalize(req.message) in {
        "je ne sais pas", "je sais pas", "je ne sais pas trop quoi regarder",
        "je ne sais pas quoi regarder", "aucune idee", "pas d idee",
    }
    if vague and not req.answers.description.strip():
        return ChatResponse(reply="Vous hésitez encore. Aimeriez-vous plutôt rire ou ressentir du suspense ?",
                            ready=False, mode=mode, answers=req.answers)
    # Un 3B peut recopier un exemple du prompt dans la description. SBERT doit
    # encoder les mots de l'utilisateur, y compris lors d'un changement d'avis.
    updates = dict(decision.updates)
    # Un genre exclu retire réellement des films. Seule une exclusion exprimée
    # (ou la réponse à la question correspondante) peut modifier ce filtre.
    updates.pop("excluded_genres", None)
    if "open_to_animation" in updates:
        context = f"{req.history[-1].content if req.history else ''} {req.message}"
        if not re.search(r"\b(?:animation|dessins? animes?)\b", normalize(context)):
            updates.pop("open_to_animation")
    proposed_text = updates.pop("description", None)
    if isinstance(proposed_text, str) and proposed_text.strip() and "description" not in baseline.updates:
        if not REQUEST_MOVIES.fullmatch(normalize(req.message)):
            updates["description"] = f"{req.answers.description} {req.message.strip()}".strip()[-4000:]
    updates.update(baseline.updates)
    answers = merge(req.answers, updates, choices)
    ready = decision.ready or bool(REQUEST_MOVIES.search(normalize(req.message)))
    if ready:
        # Si le modèle oublie la description, reprendre les mots de l'utilisateur.
        if len(answers.description.strip()) < 10:
            updates = {"description": f"Envie de cinéma : {req.message.strip()}"}
            answers = merge(answers, updates, choices)
        validated = QuestionnaireAnswers.model_validate(answers.model_dump(), strict=True)
        result = rec.recommend(validated)
        reply = "Voici les films proposés pour votre profil."
        if not result.recommendations:
            reply = "Aucun film ne correspond à ces contraintes. Quel critère souhaitez-vous assouplir ?"
        return ChatResponse(reply=reply, ready=True, mode=mode, answers=answers, recommendations=result)
    # Un 3B peut rendre une affirmation ou plusieurs questions malgré la consigne.
    reply = decision.reply.strip()
    if reply.count("?") != 1:
        reply = baseline.reply if not baseline.ready else QUESTIONS["description"]
    return ChatResponse(reply=reply, ready=False, mode=mode, answers=answers)
