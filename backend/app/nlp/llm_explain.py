"""
Bonus A : explications personnalisées générées par un LLM.

Le LLM reçoit exactement ce que le sujet demande : le profil utilisateur,
les scores de correspondance sémantique, les recommandations retenues et
les critères contributifs. Il doit reformuler, pas décider : les règles du
prompt lui interdisent d'inventer des faits sur les films ou de contredire
le classement, et la réponse est demandée en JSON pour rester exploitable.

Si la sortie n'est pas du JSON valide, on retombe sur le texte brut pour la
synthèse du profil et on conserve les explications par règles.
"""
from __future__ import annotations

import json
import re

from app.schemas import LLMExplainRequest, LLMExplanation, Recommendation

SYSTEM_PROMPT = """Tu es l'assistant d'un système de recommandation de films fondé sur l'analyse sémantique (embeddings SBERT, similarité cosinus).
Ta tâche : rédiger, en français, des explications personnalisées et fidèles aux résultats fournis.

Règles strictes :
1. N'utilise QUE les informations fournies (profil, scores, thèmes reconnus, genres, critères). N'invente ni intrigue, ni acteur, ni récompense, ni détail absent des données.
2. Ne modifie pas le classement et ne remets pas en cause les scores ; tu peux les citer en pourcentage.
3. Adresse-toi à l'utilisateur à la deuxième personne, ton chaleureux mais sobre, 3 à 4 phrases par film.
4. Réponds UNIQUEMENT avec un objet JSON de la forme :
{"profile_summary": "...", "explanations": [{"movie_id": "...", "text": "..."}, ...]}
sans texte avant ni après, sans balises de code."""


def _fmt_pct(x: float) -> str:
    return f"{round(x * 100)} %"


def _describe_recommendation(r: Recommendation) -> str:
    m = r.movie
    contribs = sorted(r.contributions, key=lambda c: -(c.score * c.weight))[:4]
    lines = [
        f"- movie_id: {m['movie_id']}",
        f"  titre: {m['title']} ({m.get('year', '?')}), catégorie {m.get('category')}, genres {', '.join(m.get('genres', []))}",
        f"  synopsis (source officielle, à ne pas déformer): {m.get('synopsis', '')[:400]}",
        f"  rang: {r.rank}, score final {_fmt_pct(r.final_score)}, sémantique {_fmt_pct(r.semantic_score)}, structuré {_fmt_pct(r.structured_score)}",
        f"  similarités par champ: " + ", ".join(f"{k} {_fmt_pct(v)}" for k, v in r.field_scores.items()),
        f"  thèmes du film reconnus dans la demande: {', '.join(r.matched_themes) or 'aucun'}",
        f"  genres cochés présents: {', '.join(r.matched_genres) or 'aucun'}",
        f"  critères les plus contributifs: " + ", ".join(f"{c.label} ({_fmt_pct(c.score)})" for c in contribs),
        f"  explication actuelle (par règles): {r.explanation}",
    ]
    return "\n".join(lines)


def build_user_prompt(req: LLMExplainRequest) -> str:
    parts = [
        "DEMANDE DE L'UTILISATEUR (texte libre) :",
        f"« {req.description.strip()} »",
        "",
        "PROFIL DÉDUIT PAR L'ANALYSE SÉMANTIQUE :",
        req.profile.summary,
        "Catégories dominantes : " + ", ".join(req.profile.dominant_categories),
        *req.profile.key_expectations,
        "",
        "RECOMMANDATIONS (classement du moteur, à respecter) :",
        *[_describe_recommendation(r) for r in req.recommendations],
        "",
        "Rédige maintenant le JSON demandé.",
    ]
    return "\n".join(parts)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_llm_output(text: str, req: LLMExplainRequest) -> tuple[str, list[LLMExplanation]]:
    """
    Extrait (profile_summary, explications) de la réponse du modèle.
    Tolère du texte autour du JSON et des balises ```json ; en cas d'échec,
    renvoie le texte brut comme synthèse et aucune explication par film.
    """
    cleaned = text.strip()
    match = _JSON_RE.search(cleaned)
    if match:
        try:
            data = json.loads(match.group(0))
            known = {r.movie["movie_id"] for r in req.recommendations}
            explanations = [
                LLMExplanation(movie_id=str(e.get("movie_id", "")), text=str(e.get("text", "")).strip())
                for e in data.get("explanations", [])
                if isinstance(e, dict) and str(e.get("movie_id", "")) in known and str(e.get("text", "")).strip()
            ]
            summary = str(data.get("profile_summary", "")).strip()
            if summary or explanations:
                return summary, explanations
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
    return cleaned, []
