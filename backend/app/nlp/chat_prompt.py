"""Consigne de clarification et contexte compact pour le modèle local 3B."""
import json

from app.schemas import ChatRequest

SYSTEM_PROMPT = """Tu recueilles les envies de cinéma en français. Renvoie exactement un objet JSON.
Si la demande est vague, pose UNE question. Exemple pour « je ne sais pas » :
{"reply":"Voulez-vous plutôt rire ou ressentir du suspense ?","updates":{},"ready":false}
Exemple pour « propose-moi une comédie sans horreur » :
{"reply":"Je lance la recherche.","updates":{"description":"Une comédie sans horreur","genres":["Comédie"],"excluded_genres":["Horreur"]},"ready":true}
Copie les noms de champs du profil à l’identique. Les choix sont un dictionnaire, jamais une sélection.
Ne modifie que les préférences exprimées. Une correction remplace la préférence précédente.
Si la demande est claire ou si des films sont demandés, ready=true. Ne donne aucun titre."""


def build_user_prompt(req: ChatRequest, choices: dict) -> str:
    # Séparer les données de la consigne et limiter le contexte aux derniers échanges.
    return json.dumps({
        "profil": req.answers.model_dump(),
        "choix": choices,
        "historique": [m.model_dump() for m in req.history[-6:]],
        "message": req.message,
    }, ensure_ascii=False, separators=(",", ":"))
