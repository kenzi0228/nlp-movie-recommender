"""
Orchestration du pipeline de recommandation :

  questionnaire -> textes utilisateur enrichis -> embeddings SBERT
  -> scores sémantiques par champ -> score structuré -> filtres durs
  -> classement -> top K + explications + couverture par catégorie.
"""
from __future__ import annotations

import numpy as np

from app.config import RANKING_SIZE, THEME_MATCH_THRESHOLD, TOP_K
from app.nlp import explain, scoring
from app.nlp.embeddings import EmbeddingModel
from app.nlp.preprocessing import join_user_texts, normalize_for_lexical
from app.schemas import (
    CategoryScore, Contribution, QuestionnaireAnswers, Recommendation,
    RecommendationResponse, UserProfileSummary,
)
from app.services.catalog import Catalog

# Les réponses fermées sont traduites en phrases pour enrichir le texte
# analysé sémantiquement : c'est ainsi qu'une case cochée ou un Likert
# influence aussi la partie "sens", et pas seulement la partie structurée.
MOOD_PHRASES = {
    "leger": "une ambiance légère, drôle et réconfortante",
    "emouvant": "un film émouvant et touchant qui fait pleurer",
    "sombre": "une atmosphère sombre, pesante et inquiétante",
    "intense": "un film intense, nerveux et haletant",
    "contemplatif": "un film lent, contemplatif et poétique",
}
ERA_PHRASES = {
    "futur": "qui se déroule dans le futur",
    "contemporain": "qui se déroule de nos jours",
    "historique": "qui se déroule dans le passé, à une époque historique",
    "intemporel": "dans un univers imaginaire intemporel",
}


class Recommender:
    def __init__(self, catalog: Catalog, embedder: EmbeddingModel) -> None:
        self.catalog = catalog
        self.embedder = embedder

    # ------------------------------------------------------------------ textes
    def _build_user_texts(self, a: QuestionnaireAnswers) -> dict[str, str]:
        description = join_user_texts([a.description, a.favorite_memory])

        feeling_parts = [a.desired_feeling, MOOD_PHRASES.get(a.mood)]
        if a.importance_emotion >= 4:
            feeling_parts.append("un film très émouvant qui touche profondément")
        if a.wants_happy_ending is True:
            feeling_parts.append("avec une fin heureuse et réconfortante")
        elif a.wants_happy_ending is False:
            feeling_parts.append("avec une fin tragique ou amère")
        feeling = join_user_texts(feeling_parts) or description

        profile_parts = [
            a.description, a.favorite_memory, a.desired_feeling,
            MOOD_PHRASES.get(a.mood), ERA_PHRASES.get(a.era),
            ("un film sur " + ", ".join(a.themes)) if a.themes else None,
            ("de genre " + ", ".join(a.genres)) if a.genres else None,
            "avec des rebondissements et un retournement final" if a.likes_twists else None,
        ]
        profile = join_user_texts(profile_parts)
        return {"description": description, "feeling": feeling, "profile": profile}

    # ---------------------------------------------------------------- pipeline
    def recommend(self, answers: QuestionnaireAnswers, top_k: int = TOP_K) -> RecommendationResponse:
        texts = self._build_user_texts(answers)
        encoded = self.embedder.encode([texts["description"], texts["profile"], texts["feeling"]])
        checked = self.embedder.encode(answers.themes) if answers.themes else np.zeros((0, encoded.shape[1]), dtype=np.float32)
        user = scoring.UserVectors(
            description=encoded[0], profile=encoded[1], feeling=encoded[2], checked_themes=checked,
        )
        prefs = scoring.StructuredPrefs(
            genres=answers.genres, excluded_genres=answers.excluded_genres, era=answers.era,
            importance_rhythm=answers.importance_rhythm,
            importance_atmosphere=answers.importance_atmosphere,
            openness_dark=answers.openness_dark, open_to_animation=answers.open_to_animation,
        )

        # 1. Similarités sémantiques par champ, puis agrégation pondérée.
        weights = scoring.field_weights(prefs)
        fields_raw = scoring.semantic_field_scores(self.catalog, user)
        fields = scoring.calibrated_field_scores(fields_raw)  # cosinus -> [0, 1] par champ
        sem = scoring.semantic_scores(fields, weights)

        # 2. Score structuré et filtres durs.
        struct, struct_detail = scoring.structured_scores(self.catalog, user, prefs)
        allowed = scoring.hard_filter_mask(self.catalog, prefs)

        # 3. Prior de popularité, score final et classement.
        popularity = scoring.popularity_scores(self.catalog)
        final = scoring.final_scores(sem, struct, popularity)
        final_masked = np.where(allowed, final, -1.0)
        order = np.argsort(-final_masked)

        # 4. Baseline lexicale (pour la démonstration pédagogique).
        lexical = scoring.lexical_baseline(self.catalog, normalize_for_lexical(texts["profile"]))

        # 5. Couverture par catégorie (radar).
        coverage = scoring.category_coverage(self.catalog, sem)
        cov_values = np.array(list(coverage.values()))
        cov_min, cov_max = cov_values.min(), cov_values.max()
        category_scores = [
            CategoryScore(
                category=cat, score=round(val, 4),
                normalized=round(100 * (val - cov_min) / (cov_max - cov_min + 1e-9), 1),
            )
            for cat, val in sorted(coverage.items(), key=lambda kv: -kv[1])
        ]
        dominant = [c.category for c in category_scores[:2]]

        # 6. Top K avec explications.
        recommendations: list[Recommendation] = []
        for rank, idx in enumerate(order[:top_k], start=1):
            if not allowed[idx]:
                break
            movie = self.catalog.movies[idx]
            field_cal = {f: float(fields[f][idx]) for f in fields}
            detail = {k: float(v[idx]) for k, v in struct_detail.items()}
            detail["popularity"] = float(popularity[idx])
            themes = explain.matched_themes_for_movie(self.catalog, idx, user.description)
            genres = explain.matched_genres(movie, answers.genres)

            contributions = [
                Contribution(criterion=f, label=explain.FIELD_LABELS[f], score=round(field_cal[f], 4),
                             weight=round(weights[f] / sum(weights.values()) * scoring.SEMANTIC_WEIGHT, 4))
                for f in fields
            ] + [
                Contribution(criterion=f"structured:{k}", label=explain.STRUCTURED_LABELS[k],
                             score=round(detail[k], 4),
                             weight=round(scoring.STRUCTURED_WEIGHTS[k] * scoring.STRUCTURED_WEIGHT, 4))
                for k in scoring.STRUCTURED_WEIGHTS
            ] + [
                Contribution(criterion="popularity", label=explain.STRUCTURED_LABELS["popularity"],
                             score=round(detail["popularity"], 4), weight=scoring.POPULARITY_WEIGHT)
            ]
            contributions.sort(key=lambda c: -(c.score * c.weight))

            recommendations.append(Recommendation(
                rank=rank, movie=movie.to_dict(),
                final_score=round(float(final[idx]), 4),
                semantic_score=round(float(sem[idx]), 4),
                structured_score=round(float(struct[idx]), 4),
                lexical_baseline=round(float(lexical[idx]), 4),
                field_scores=field_cal,
                matched_themes=[t for t, _ in themes],
                matched_genres=genres,
                contributions=contributions,
                explanation=explain.build_explanation(
                    movie, rank, field_cal, detail, themes, genres, answers.era, float(final[idx]),
                ),
            ))

        # 7. Synthèse du profil : thèmes reconnus (cosinus ≥ seuil avec la
        #    description) dans les 10 films les mieux classés, par fréquence.
        theme_hits: dict[str, float] = {}
        for idx in order[:10]:
            if not allowed[idx]:
                continue
            for t, sim in explain.matched_themes_for_movie(self.catalog, idx, user.description, THEME_MATCH_THRESHOLD):
                theme_hits[t] = theme_hits.get(t, 0.0) + sim
        seen = [t for t, _ in sorted(theme_hits.items(), key=lambda kv: -kv[1])[:5]]
        summary, expectations = explain.build_profile_summary(
            texts["description"], dominant, seen, answers.genres, answers.mood, answers.era,
        )

        ranking = [
            {"movie_id": self.catalog.movies[i].movie_id, "title": self.catalog.movies[i].title,
             "category": self.catalog.movies[i].category, "final_score": round(float(final[i]), 4),
             "semantic_score": round(float(sem[i]), 4),
             "lexical_baseline": round(float(lexical[i]), 4)}
            for i in order[:RANKING_SIZE] if allowed[i]
        ]

        return RecommendationResponse(
            profile=UserProfileSummary(summary=summary, dominant_categories=dominant, key_expectations=expectations),
            category_scores=category_scores,
            recommendations=recommendations,
            ranking=ranking,
            scoring_formula=scoring.SCORING_FORMULA,
        )
