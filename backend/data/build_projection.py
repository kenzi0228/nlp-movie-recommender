"""
Carte de similarité et clustering sémantique du catalogue.

Ce script produit `data/projection.json`, consommé par la route `GET /map`
et par la vue « Explorer » du frontend. Il ne recalcule aucun embedding :
il réutilise `build_catalog` et `EmbeddingModel`, donc les vecteurs SBERT des
synopsis déjà présents dans le cache disque (`data/cache/`).

Étapes :
  1. Sélection des N films les plus votés (3 000 par défaut) : une carte de
     14 000 points serait illisible, et les films populaires sont ceux que
     l'utilisateur reconnaîtra.
  2. Clustering KMeans sur les embeddings d'origine (dimension 384), pas sur
     la 2D : la projection déforme les distances, les groupes doivent être
     calculés dans l'espace sémantique réel. Le nombre de clusters k est
     choisi par le score de silhouette (distance cosinus) sur une plage.
  3. Nom lisible par cluster : termes les plus caractéristiques du cluster
     (c-TF-IDF sur les thèmes TMDB : un cluster = un document) + catégorie
     majoritaire.
  4. Réduction en 2D pour l'affichage : UMAP (par défaut), PCA ou t-SNE.
     La « trustworthiness » mesure la préservation des voisinages locaux.

Usage, depuis `backend/` avec le venv activé :
    python data/build_projection.py                  # UMAP, k par silhouette
    python data/build_projection.py --method pca --k 12

Les fonctions sont importables (le notebook 03 les réutilise).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Permet `python data/build_projection.py` depuis backend/ : le paquet `app`
# se trouve dans le dossier parent de data/.
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import trustworthiness  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

from app.config import DATA_DIR, OPTION_THEMES_EXCLUDED  # noqa: E402
from app.nlp.embeddings import EmbeddingModel  # noqa: E402
from app.services.catalog import Catalog, Movie, build_catalog  # noqa: E402

logger = logging.getLogger("build_projection")

# Graine unique pour KMeans, UMAP, PCA et t-SNE : même entrée -> même carte.
RANDOM_STATE = 42
DEFAULT_N_MOVIES = 3000
# Plage de k testée. En dessous de 6 les groupes sont trop larges pour être
# nommés (« drames » contre « tout le reste ») ; au-delà de 20 la légende
# devient illisible et les clusters trop petits.
DEFAULT_K_RANGE = (6, 20)
PROJECTION_JSON = DATA_DIR / "projection.json"


@dataclass
class Subset:
    """Sous-ensemble du catalogue : films sélectionnés et leurs embeddings."""

    movies: list[Movie]
    embeddings: np.ndarray  # (n, 384), normalisés L2


# --------------------------------------------------------------------------
# 1. Données
# --------------------------------------------------------------------------
def load_catalog() -> Catalog:
    """Charge le catalogue ; les embeddings viennent du cache disque."""
    return build_catalog(EmbeddingModel())


def select_top_voted(catalog: Catalog, n: int = DEFAULT_N_MOVIES) -> Subset:
    """Garde les `n` films les plus votés, avec leurs embeddings de synopsis."""
    votes = np.array([m.vote_count for m in catalog.movies])
    # Tri stable décroissant : à égalité de votes, l'ordre du CSV départage,
    # ce qui garantit la reproductibilité de la sélection.
    order = np.argsort(-votes, kind="stable")[:n]
    movies = [catalog.movies[i] for i in order]
    embeddings = catalog.embeddings["synopsis"][order]
    return Subset(movies=movies, embeddings=embeddings)


# --------------------------------------------------------------------------
# 2. Clustering sémantique
# --------------------------------------------------------------------------
def fit_kmeans(x: np.ndarray, k: int) -> KMeans:
    """
    KMeans sur les embeddings normalisés.

    Pour des vecteurs de norme 1, ||a - b||² = 2 - 2·cos(a, b) : la distance
    euclidienne de KMeans est donc une fonction monotone du cosinus, et les
    clusters regroupent bien des synopsis de sens proche.
    """
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(x)


def scan_k(x: np.ndarray, k_range: tuple[int, int] = DEFAULT_K_RANGE) -> list[dict]:
    """
    Évalue chaque k de la plage : silhouette (cosinus) et inertie (coude).

    - Silhouette : pour chaque film, (b - a) / max(a, b) avec a la distance
      moyenne à son cluster et b au cluster voisin. Proche de 1 = groupes
      compacts et séparés ; proche de 0 = frontières floues.
    - Inertie : somme des distances au centroïde, décroît toujours avec k ;
      on cherche le « coude » où le gain marginal s'effondre.
    """
    results = []
    for k in range(k_range[0], k_range[1] + 1):
        km = fit_kmeans(x, k)
        sil = float(silhouette_score(x, km.labels_, metric="cosine"))
        results.append({"k": k, "silhouette": sil, "inertia": float(km.inertia_)})
        logger.info("k=%2d  silhouette=%.4f  inertie=%.1f", k, sil, km.inertia_)
    return results


def best_k(scan: list[dict]) -> int:
    """k qui maximise la silhouette (à égalité, le plus petit, plus lisible)."""
    return max(scan, key=lambda r: (round(r["silhouette"], 4), -r["k"]))["k"]


# --------------------------------------------------------------------------
# 3. Nommage des clusters
# --------------------------------------------------------------------------
# Thèmes exclus des noms de clusters : marqueurs techniques TMDB, thèmes trop
# génériques, et mots-clés explicites déjà écartés du questionnaire (config.py).
NAME_STOPWORDS = {
    "woman director", "independent film", "duringcreditsstinger", "aftercreditsstinger",
    "based on novel", "sequel", "remake", "murder", "violence",
} | set(OPTION_THEMES_EXCLUDED)


def cluster_terms(movies: list[Movie], labels: np.ndarray, top_n: int = 3) -> dict[int, list[str]]:
    """
    Thèmes TMDB les plus caractéristiques de chaque cluster (c-TF-IDF).

    Tous les thèmes des films d'un cluster forment un seul « document » c.
    Score d'un thème t (formule c-TF-IDF de BERTopic) :

        score(t, c) = tf(t, c) · log(1 + A / f(t))

    - tf(t, c) : fréquence de t dans le cluster c, divisée par le nombre total de
      thèmes du cluster (comparaison équitable entre clusters de tailles différentes) ;
    - f(t)     : fréquence totale de t dans tous les clusters ;
    - A        : nombre moyen de thèmes par cluster.

    Un thème fréquent dans le cluster ET rare ailleurs ressort (« superhero »),
    un thème présent partout (« friendship ») est pénalisé. Contrairement à un
    TF-IDF classique sur seulement k documents, un thème rare cité deux fois
    ne peut pas dominer, car tf reste faible.
    """
    clusters = sorted(set(labels.tolist()))
    counts = {
        c: Counter(t for m, lab in zip(movies, labels) if lab == c
                   for t in m.themes if t not in NAME_STOPWORDS)
        for c in clusters
    }
    total: Counter = Counter()
    for cnt in counts.values():
        total.update(cnt)
    avg_size = float(np.mean([sum(cnt.values()) for cnt in counts.values()]))
    terms: dict[int, list[str]] = {}
    for c, cnt in counts.items():
        n = sum(cnt.values()) or 1
        scores = {t: (f / n) * np.log(1 + avg_size / total[t]) for t, f in cnt.items()}
        # Tri par score puis alphabétique : ordre déterministe en cas d'égalité.
        terms[c] = sorted(scores, key=lambda t: (-scores[t], t))[:top_n]
    return terms


def describe_clusters(movies: list[Movie], labels: np.ndarray, x: np.ndarray) -> list[dict]:
    """Fiche de chaque cluster : nom, taille, termes, catégorie dominante, exemples."""
    terms = cluster_terms(movies, labels)
    out = []
    for c in sorted(terms):
        idx = np.where(labels == c)[0]
        members = [movies[i] for i in idx]
        cat, cat_n = Counter(m.category for m in members).most_common(1)[0]
        # Exemples représentatifs : les 3 films les plus proches du centre du
        # cluster (cosinus avec le centroïde renormalisé), plutôt que les plus
        # votés, qui peuvent être en bordure du cluster.
        centroid = x[idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        central = idx[np.argsort(-(x[idx] @ centroid))][:3]
        out.append({
            "id": int(c),
            # Nom lisible : catégorie dominante + 2 thèmes les plus caractéristiques.
            "name": f"{cat} · {', '.join(terms[c][:2])}",
            "size": len(members),
            "top_terms": terms[c],
            "top_category": cat,
            "category_share": round(cat_n / len(members), 3),
            "examples": [movies[i].title for i in central],
        })
    return out


# --------------------------------------------------------------------------
# 4. Réduction de dimension
# --------------------------------------------------------------------------
def reduce_2d(x: np.ndarray, method: str = "umap") -> np.ndarray:
    """
    Projette les embeddings (n, 384) en (n, 2) pour l'affichage.

    - PCA : linéaire, rapide, conserve la variance globale mais écrase les
      structures locales (avec 384 dimensions, 2 axes n'expliquent que
      quelques % de la variance).
    - UMAP : non linéaire, préserve les voisinages locaux (films proches
      restent proches) et une partie de la structure globale ; métrique
      cosinus, cohérente avec le reste du moteur.
    - t-SNE : le meilleur sur les voisinages locaux, mais distances et tailles
      des groupes peu interprétables, et pas de `transform` pour placer un
      nouveau point ; proposé en option (voir le notebook 03).
    """
    if method == "pca":
        return PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(x)
    if method == "umap":
        import umap  # import différé : numba compile au premier appel

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=15,   # taille du voisinage local (défaut, bon compromis)
            min_dist=0.1,     # compacité des groupes à l'écran
            metric="cosine",
            random_state=RANDOM_STATE,  # fixe la graine (désactive le parallélisme)
        )
        return reducer.fit_transform(x)
    if method == "tsne":
        from sklearn.manifold import TSNE

        return TSNE(n_components=2, metric="cosine", init="pca", perplexity=30,
                    random_state=RANDOM_STATE).fit_transform(x)
    raise ValueError(f"Méthode inconnue : {method}")


def normalize_coords(xy: np.ndarray) -> np.ndarray:
    """Recentre et met à l'échelle dans [0, 1] (indépendant de la méthode)."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return (xy - lo) / np.where(hi - lo == 0, 1, hi - lo)


def projection_quality(x: np.ndarray, xy: np.ndarray, n_neighbors: int = 10) -> float:
    """
    Trustworthiness (0-1) : part des voisins 2D qui sont aussi de vrais
    voisins dans l'espace d'origine. 1 = aucun « faux voisin » sur la carte.
    """
    return float(trustworthiness(x, xy, n_neighbors=n_neighbors, metric="cosine"))


# --------------------------------------------------------------------------
# 5. Export
# --------------------------------------------------------------------------
def build_payload(subset: Subset, labels: np.ndarray, xy: np.ndarray,
                  clusters: list[dict], meta: dict) -> dict:
    """Assemble le contenu de projection.json (coordonnées arrondies à 3 décimales)."""
    xy = normalize_coords(xy)
    movies = [
        {
            "movie_id": m.movie_id,
            "title": m.title,
            "year": m.year,
            "category": m.category,
            "x": round(float(px), 3),
            "y": round(float(py), 3),
            "cluster": int(lab),
        }
        for m, (px, py), lab in zip(subset.movies, xy, labels)
    ]
    return {"meta": meta, "clusters": clusters, "movies": movies}


def write_json(payload: dict, path: Path = PROJECTION_JSON) -> None:
    """
    Écrit le JSON en gardant un film par ligne : fichier léger (~250 Ko) et
    diffs git lisibles si la carte est régénérée.
    """
    lines = ["{"]
    lines.append(f'"meta": {json.dumps(payload["meta"], ensure_ascii=False)},')
    lines.append('"clusters": [')
    lines.append(",\n".join(json.dumps(c, ensure_ascii=False) for c in payload["clusters"]))
    lines.append("],")
    lines.append('"movies": [')
    lines.append(",\n".join(json.dumps(m, ensure_ascii=False) for m in payload["movies"]))
    lines.append("]")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère data/projection.json (carte + clusters).")
    parser.add_argument("--n", type=int, default=DEFAULT_N_MOVIES, help="nombre de films (les plus votés)")
    parser.add_argument("--method", choices=["umap", "pca", "tsne"], default="umap")
    parser.add_argument("--k", type=int, default=None, help="force k (sinon choisi par silhouette)")
    parser.add_argument("--k-min", type=int, default=DEFAULT_K_RANGE[0])
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_RANGE[1])
    parser.add_argument("--out", type=Path, default=PROJECTION_JSON)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # 1. Données (embeddings lus depuis le cache)
    subset = select_top_voted(load_catalog(), args.n)
    x = subset.embeddings
    logger.info("%d films retenus (votes >= %d)", len(subset.movies), subset.movies[-1].vote_count)

    # 2. Choix de k puis clustering final
    if args.k is None:
        scan = scan_k(x, (args.k_min, args.k_max))
        k = best_k(scan)
        logger.info("k retenu par silhouette : %d", k)
    else:
        scan, k = [], args.k
    km = fit_kmeans(x, k)
    labels = km.labels_
    silhouette = float(silhouette_score(x, labels, metric="cosine"))

    # 3. Noms des clusters
    clusters = describe_clusters(subset.movies, labels, x)
    for c in clusters:
        logger.info("cluster %2d (%3d films) : %s", c["id"], c["size"], c["name"])

    # 4. Projection 2D, comparée à une méthode de référence (PCA, ou UMAP si
    #    la méthode choisie est PCA) : quelques secondes, toujours calculé.
    xy = reduce_2d(x, args.method)
    quality = {args.method: round(projection_quality(x, xy), 4)}
    other = "pca" if args.method != "pca" else "umap"
    quality[other] = round(projection_quality(x, reduce_2d(x, other)), 4)
    logger.info("trustworthiness (10 voisins) : %s", quality)

    # 5. Export
    meta = {
        "n_movies": len(subset.movies),
        "embedding_field": "synopsis",
        "model": EmbeddingModel().model_name,
        "method": args.method,
        "k": k,
        "silhouette": round(silhouette, 4),
        # Inertie arrondie à 0,1 : ses derniers chiffres varient d'une exécution à
        # l'autre (sommes flottantes multithread), ce qui changerait le fichier sans raison.
        "k_scan": [{"k": r["k"], "silhouette": round(r["silhouette"], 4), "inertia": round(r["inertia"], 1)}
                   for r in scan],
        "trustworthiness": quality,
        "random_state": RANDOM_STATE,
    }
    write_json(build_payload(subset, labels, xy, clusters, meta), args.out)
    logger.info("Écrit %s (%.0f Ko)", args.out, args.out.stat().st_size / 1024)


if __name__ == "__main__":
    main()
