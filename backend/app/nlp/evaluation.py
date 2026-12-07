"""
Métriques d'évaluation d'un moteur de recherche / recommandation.

On dispose d'un jeu de requêtes annotées (`data/eval_queries.csv`) : pour
chaque requête, une petite liste de films jugés pertinents. Une méthode de
classement (TF-IDF, Word2Vec, SBERT, moteur complet...) renvoie pour chaque
requête une liste ordonnée d'identifiants de films ; ces fonctions mesurent la
qualité de ce classement.

Toutes les métriques utilisent une pertinence binaire (un film est pertinent
ou ne l'est pas) et ne regardent que les k premiers résultats, car
l'utilisateur ne voit que le haut du classement.

  - Precision@k : part des k résultats affichés qui sont pertinents.
  - Recall@k    : part des films pertinents retrouvés dans les k premiers.
  - MRR         : 1 / rang du premier film pertinent, moyenné sur les requêtes.
  - nDCG@k      : récompense les films pertinents d'autant plus qu'ils sont
                  haut placés (gain actualisé par log2 du rang), normalisé par
                  le meilleur classement possible (valeur dans [0, 1]).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from app.config import DATA_DIR

EVAL_QUERIES_CSV = DATA_DIR / "eval_queries.csv"


# --------------------------------------------------------------- métriques
def precision_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """
    Precision@k = |pertinents ∩ k premiers résultats| / k.

    On divise toujours par k (et non par la longueur de la liste) : une
    méthode qui renvoie moins de k résultats n'est pas avantagée.
    """
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    relevant_set = set(relevant)
    hits = sum(1 for item in ranked[:k] if item in relevant_set)
    return hits / k


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """
    Recall@k = |pertinents ∩ k premiers résultats| / |pertinents|.

    Vaut 0 par convention si la requête n'a aucun film pertinent.
    """
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits = sum(1 for item in ranked[:k] if item in relevant_set)
    return hits / len(relevant_set)


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """
    Rang réciproque = 1 / (rang du premier résultat pertinent), rangs comptés
    à partir de 1. Vaut 0 si aucun résultat pertinent n'apparaît.
    La moyenne sur toutes les requêtes donne le MRR (Mean Reciprocal Rank).
    """
    relevant_set = set(relevant)
    for rank, item in enumerate(ranked, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """
    nDCG@k avec pertinence binaire.

      DCG@k  = Σ_{i=1..k} rel_i / log2(i + 1)
      IDCG@k = DCG du classement idéal (tous les pertinents en tête)
      nDCG@k = DCG@k / IDCG@k  ∈ [0, 1]

    Un film pertinent au rang 1 rapporte 1, au rang 3 seulement 0,5 : la
    métrique tient compte de l'ordre, contrairement à Precision@k.
    """
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(ranked[:k], start=1)
        if item in relevant_set
    )
    # Classement idéal : min(k, |pertinents|) films pertinents aux premiers rangs.
    ideal_hits = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


# ---------------------------------------------------------- jeu de requêtes
@dataclass
class EvalQuery:
    """Une requête annotée du jeu d'évaluation."""

    query_id: str
    type: str                 # genre / thème / atmosphère / époque
    query_fr: str             # formulation française (langue du questionnaire)
    query_en: str             # traduction anglaise (langue du catalogue)
    relevant_ids: list[str]   # MovieID des films jugés pertinents


def load_eval_queries(path: Path | str = EVAL_QUERIES_CSV) -> list[EvalQuery]:
    """Charge `eval_queries.csv` (colonnes query_id, type, query_fr, query_en, relevant_ids)."""
    queries: list[EvalQuery] = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            queries.append(EvalQuery(
                query_id=row["query_id"],
                type=row["type"],
                query_fr=row["query_fr"],
                query_en=row["query_en"],
                relevant_ids=[i.strip() for i in row["relevant_ids"].split(";") if i.strip()],
            ))
    return queries


# --------------------------------------------------------------- évaluation
# Une méthode de classement : texte de la requête -> liste ordonnée de MovieID.
RankFn = Callable[[str], Sequence[str]]


def evaluate_ranking(
    rank_fn: RankFn,
    queries: Sequence[EvalQuery],
    k: int = 10,
    lang: str = "fr",
) -> dict:
    """
    Évalue une méthode de classement sur tout le jeu de requêtes.

    Paramètres
    ----------
    rank_fn : fonction qui reçoit le texte d'une requête et renvoie les
              MovieID classés du plus au moins pertinent (au moins k).
    queries : requêtes annotées (voir `load_eval_queries`).
    k       : profondeur d'évaluation (10 par défaut).
    lang    : "fr" pour `query_fr`, "en" pour `query_en`.

    Retour
    ------
    dict avec la moyenne de chaque métrique (`precision@k`, `recall@k`, `mrr`,
    `ndcg@k`) et `per_query`, la liste des scores par requête (utile pour
    repérer les requêtes difficiles).
    """
    if lang not in {"fr", "en"}:
        raise ValueError("lang doit valoir 'fr' ou 'en'")
    if not queries:
        raise ValueError("le jeu de requêtes est vide")

    per_query = []
    for q in queries:
        text = q.query_fr if lang == "fr" else q.query_en
        ranked = list(rank_fn(text))
        per_query.append({
            "query_id": q.query_id,
            f"precision@{k}": precision_at_k(ranked, q.relevant_ids, k),
            f"recall@{k}": recall_at_k(ranked, q.relevant_ids, k),
            "mrr": reciprocal_rank(ranked, q.relevant_ids),
            f"ndcg@{k}": ndcg_at_k(ranked, q.relevant_ids, k),
        })

    # Moyenne arithmétique sur les requêtes (macro-moyenne : chaque requête
    # pèse autant, quel que soit son nombre de films pertinents).
    metric_names = [f"precision@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"]
    summary = {
        name: sum(row[name] for row in per_query) / len(per_query)
        for name in metric_names
    }
    summary["per_query"] = per_query
    return summary
