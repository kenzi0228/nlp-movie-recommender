"""
Tests des métriques d'évaluation sur de petits exemples calculés à la main,
et contrôle d'intégrité du jeu de requêtes annotées.

Ces tests n'ont pas besoin du modèle SBERT : ils sont rapides.
"""
import csv
import math

import pytest

from app.config import MOVIES_CSV
from app.nlp.evaluation import (
    EvalQuery, evaluate_ranking, load_eval_queries, ndcg_at_k,
    precision_at_k, recall_at_k, reciprocal_rank,
)

# Classement fictif : les films pertinents sont "b" (rang 2) et "d" (rang 4) ;
# "x" est pertinent mais absent du classement.
RANKED = ["a", "b", "c", "d", "e"]
RELEVANT = {"b", "d", "x"}


# ---------------------------------------------------------------- precision
def test_precision_at_k():
    # 2 pertinents (b, d) parmi les 5 premiers -> 2/5
    assert precision_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.4)
    # 1 pertinent (b) parmi les 3 premiers -> 1/3
    assert precision_at_k(RANKED, RELEVANT, 3) == pytest.approx(1 / 3)
    # Liste plus courte que k : on divise quand même par k -> 2/10
    assert precision_at_k(RANKED, RELEVANT, 10) == pytest.approx(0.2)


def test_precision_rejects_k_zero():
    with pytest.raises(ValueError):
        precision_at_k(RANKED, RELEVANT, 0)


# ------------------------------------------------------------------- recall
def test_recall_at_k():
    # 2 des 3 pertinents retrouvés dans le top 5 -> 2/3
    assert recall_at_k(RANKED, RELEVANT, 5) == pytest.approx(2 / 3)
    # Top 1 = "a", non pertinent -> 0
    assert recall_at_k(RANKED, RELEVANT, 1) == 0.0
    # Aucun pertinent défini -> 0 par convention
    assert recall_at_k(RANKED, set(), 5) == 0.0


# ---------------------------------------------------------- reciprocal rank
def test_reciprocal_rank():
    # Premier pertinent au rang 2 -> 1/2
    assert reciprocal_rank(RANKED, RELEVANT) == pytest.approx(0.5)
    # Pertinent en tête -> 1
    assert reciprocal_rank(["d", "a"], RELEVANT) == 1.0
    # Aucun pertinent -> 0
    assert reciprocal_rank(["a", "c"], RELEVANT) == 0.0


# --------------------------------------------------------------------- nDCG
def test_ndcg_at_k_hand_computed():
    # DCG@5  = 1/log2(3) + 1/log2(5)           (pertinents aux rangs 2 et 4)
    # IDCG@5 = 1/log2(2) + 1/log2(3) + 1/log2(4) (3 pertinents aux rangs 1-3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 0.5
    assert ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.4982, abs=1e-4)


def test_ndcg_perfect_and_empty():
    # Classement idéal -> 1
    assert ndcg_at_k(["b", "d", "x", "a"], RELEVANT, 3) == pytest.approx(1.0)
    # k = 2 avec un seul pertinent au rang 1 : IDCG@2 compte 2 pertinents
    # possibles -> 1 / (1 + 1/log2(3))
    assert ndcg_at_k(["b", "a"], RELEVANT, 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    # Aucun pertinent dans la liste -> 0
    assert ndcg_at_k(["a", "c"], RELEVANT, 2) == 0.0


# --------------------------------------------------- évaluation d'une méthode
def test_evaluate_ranking_averages_over_queries():
    queries = [
        EvalQuery("q1", "test", "chat", "cat", ["m1"]),
        EvalQuery("q2", "test", "chien", "dog", ["m9"]),
    ]
    # Méthode fictive : renvoie toujours le même classement.
    # q1 : m1 au rang 1 -> P@2 = 0.5, R@2 = 1, RR = 1, nDCG@2 = 1
    # q2 : m9 absent    -> tout vaut 0
    result = evaluate_ranking(lambda text: ["m1", "m2", "m3"], queries, k=2)
    assert result["precision@2"] == pytest.approx(0.25)
    assert result["recall@2"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["ndcg@2"] == pytest.approx(0.5)
    assert [row["query_id"] for row in result["per_query"]] == ["q1", "q2"]


def test_evaluate_ranking_uses_requested_language():
    queries = [EvalQuery("q1", "test", "chat", "cat", ["m1"])]
    seen = []

    def rank_fn(text):
        seen.append(text)
        return ["m1"]

    evaluate_ranking(rank_fn, queries, k=1, lang="en")
    assert seen == ["cat"]
    with pytest.raises(ValueError):
        evaluate_ranking(rank_fn, queries, k=1, lang="de")


# ------------------------------------------------ intégrité du jeu de requêtes
def test_eval_queries_reference_existing_movies():
    """Chaque MovieID annoté doit exister dans movies.csv (3 à 5 par requête)."""
    with open(MOVIES_CSV, encoding="utf-8", newline="") as f:
        movie_ids = {row["MovieID"] for row in csv.DictReader(f)}
    queries = load_eval_queries()
    assert 25 <= len(queries) <= 30
    assert len({q.query_id for q in queries}) == len(queries)
    for q in queries:
        assert q.query_fr and q.query_en
        assert 3 <= len(q.relevant_ids) <= 5, q.query_id
        missing = [i for i in q.relevant_ids if i not in movie_ids]
        assert not missing, f"{q.query_id} : identifiants inconnus {missing}"
