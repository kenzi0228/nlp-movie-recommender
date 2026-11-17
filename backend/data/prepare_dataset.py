# -*- coding: utf-8 -*-
"""
Construit `movies.csv`, le jeu de données de référence, à partir des fichiers
bruts Kaggle « The Movies Dataset » (TMDB) téléchargés par `download_kaggle.py`.

Étapes de prétraitement (documentées dans docs/methodologie.md) :
  1. Lecture de movies_metadata.csv (45 466 lignes) et keywords.csv.
  2. Nettoyage : identifiants non numériques, doublons, films adultes,
     synopsis manquants ou trop courts (< 120 caractères).
  3. Filtre de qualité : vote_count >= MIN_VOTES pour écarter les entrées
     obscures ou mal renseignées (environ 14 000 films conservés).
  4. Décodage des colonnes JSON (genres, mots-clés).
  5. Dérivation des champs utilisés par le moteur :
       - Category : genre principal (premier genre TMDB), libellé français
       - Genre    : tous les genres, libellés français, séparés par ";"
       - Era      : cadre temporel déduit des mots-clés (heuristique)
       - Synopsis : overview (+ tagline) — texte principal encodé par SBERT
       - Themes   : mots-clés TMDB (max 10), base des explications
       - Mood     : atmosphère déduite des genres (heuristique documentée)
       - Keywords : tagline + genres (anglais) — vue complémentaire

Le texte reste en anglais (langue des synopsis TMDB) ; le modèle SBERT
multilingue permet de le comparer à des réponses en français.

Usage : python prepare_dataset.py
"""
from __future__ import annotations

import ast
import csv
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "movies.csv"

MIN_VOTES = 20          # seuil de popularité minimale
MIN_OVERVIEW_CHARS = 120
MAX_THEMES = 10

# Mots-clés TMDB "techniques" ou de production, sans valeur sémantique pour
# décrire une histoire : retirés des thèmes.
META_KEYWORDS = {
    "independent film", "duringcreditsstinger", "aftercreditsstinger", "sequel",
    "woman director", "remake", "short", "short film", "silent film", "3d",
    "tv movie", "tv show in film", "based on movie", "based on tv series",
    "based on novel", "based on comic", "based on play or musical", "based on young adult novel",
    "based on video game", "based on manga", "based on cartoon", "based on true story",
    "marvel cinematic universe", "dc comics", "marvel comic", "anthology", "spin off",
    "prequel", "live action and animation", "black and white", "biography", "documentary",
    "mockumentary", "found footage", "direct to video", "film noir", "cult film", "b movie",
    "erotic movie", "softcore", "sex comedy", "parody", "spoof", "satire",
}

# Libellés français des genres TMDB.
GENRE_FR = {
    "Action": "Action", "Adventure": "Aventure", "Animation": "Animation",
    "Comedy": "Comédie", "Crime": "Policier", "Documentary": "Documentaire",
    "Drama": "Drame", "Family": "Famille", "Fantasy": "Fantastique",
    "Foreign": "Étranger", "History": "Historique", "Horror": "Horreur",
    "Music": "Musique", "Mystery": "Mystère", "Romance": "Romance",
    "Science Fiction": "Science-fiction", "TV Movie": "Téléfilm",
    "Thriller": "Thriller", "War": "Guerre", "Western": "Western",
}

# Atmosphère typique par genre (heuristique : TMDB ne fournit pas d'humeur).
MOOD_BY_GENRE = {
    "Action": ["énergique", "spectaculaire"], "Adventure": ["aventureux", "épique"],
    "Animation": ["coloré", "chaleureux"], "Comedy": ["drôle", "léger"],
    "Crime": ["sombre", "tendu"], "Documentary": ["instructif", "sobre"],
    "Drama": ["émouvant", "intense"], "Family": ["tendre", "réconfortant"],
    "Fantasy": ["merveilleux", "onirique"], "History": ["grave", "solennel"],
    "Horror": ["angoissant", "terrifiant"], "Music": ["entraînant", "lumineux"],
    "Mystery": ["mystérieux", "inquiétant"], "Romance": ["romantique", "tendre"],
    "Science Fiction": ["vertigineux", "cérébral"], "Thriller": ["haletant", "tendu"],
    "War": ["poignant", "brutal"], "Western": ["aride", "fataliste"],
}

# Cadre temporel déduit des mots-clés TMDB.
ERA_KEYWORDS = {
    "Futur": {"future", "dystopia", "space", "post-apocalyptic", "cyberpunk", "robot",
              "artificial intelligence", "alien", "space travel", "time travel", "android",
              "outer space", "spaceship", "apocalypse", "mars", "space opera"},
    "Historique": {"based on true story", "world war ii", "world war i", "19th century",
                   "18th century", "17th century", "16th century", "middle ages", "medieval",
                   "ancient rome", "ancient egypt", "victorian england", "period drama",
                   "biography", "1920s", "1930s", "1940s", "1950s", "1960s", "1970s",
                   "civil war", "vietnam war", "nazis", "holocaust", "renaissance",
                   "roman empire", "cold war", "wild west"},
    "Intemporel": {"fairy tale", "magic", "fantasy world", "dragon", "wizard", "mythology",
                   "legend", "fantasy", "talking animal", "kingdom", "witch", "elves"},
}


def parse_names(cell: str) -> list[str]:
    """Décode une colonne TMDB de la forme "[{'id': 1, 'name': 'Drama'}, ...]"."""
    try:
        items = ast.literal_eval(cell) if isinstance(cell, str) else []
    except (ValueError, SyntaxError):
        return []
    return [str(it.get("name", "")).strip() for it in items if isinstance(it, dict) and it.get("name")]


def infer_era(keywords: list[str], year: int) -> str:
    kw = {k.lower() for k in keywords}
    for era, markers in ERA_KEYWORDS.items():
        if kw & markers:
            return era
    return "Historique" if year and year < 1970 else "Contemporain"


def main() -> None:
    meta = pd.read_csv(RAW / "movies_metadata.csv", low_memory=False)
    keywords = pd.read_csv(RAW / "keywords.csv")

    # --- 2. nettoyage
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id", "title", "overview"])
    meta["id"] = meta["id"].astype(int)
    meta = meta.drop_duplicates(subset="id")
    meta = meta[meta["adult"].astype(str).str.lower() != "true"]
    meta["vote_count"] = pd.to_numeric(meta["vote_count"], errors="coerce").fillna(0)
    meta = meta[meta["overview"].str.len() >= MIN_OVERVIEW_CHARS]

    # --- 3. filtre de popularité
    meta = meta[meta["vote_count"] >= MIN_VOTES].copy()

    # --- 4. décodage JSON
    keywords["id"] = pd.to_numeric(keywords["id"], errors="coerce")
    keywords = keywords.dropna(subset=["id"]).drop_duplicates(subset="id")
    keywords["id"] = keywords["id"].astype(int)
    kw_map = dict(zip(keywords["id"], keywords["keywords"].map(parse_names)))

    meta["genres_en"] = meta["genres"].map(parse_names)
    meta = meta[meta["genres_en"].map(len) > 0]
    meta["year"] = pd.to_datetime(meta["release_date"], errors="coerce").dt.year.fillna(0).astype(int)

    # --- 5. champs dérivés
    rows: list[dict] = []
    category_counter: Counter = Counter()
    for r in meta.sort_values("vote_count", ascending=False).itertuples(index=False):
        genres_en: list[str] = r.genres_en
        # Mots-clés éditoriaux, sans les étiquettes techniques (voir META_KEYWORDS).
        # "based on true story" reste utile pour l'ère, on le lit avant filtrage.
        raw_kws: list[str] = kw_map.get(r.id, [])
        kws = [k for k in raw_kws if k.lower() not in META_KEYWORDS]
        tagline = str(r.tagline).strip() if isinstance(r.tagline, str) else ""
        synopsis = str(r.overview).strip()
        if tagline:
            synopsis = f"{synopsis} {tagline}"
        moods: list[str] = []
        for g in genres_en[:2]:
            for m in MOOD_BY_GENRE.get(g, []):
                if m not in moods:
                    moods.append(m)
        category = GENRE_FR.get(genres_en[0], genres_en[0])
        category_counter[category] += 1
        rows.append({
            "MovieID": f"T{r.id}",
            "Title": str(r.title).strip(),
            "Year": r.year,
            "Category": category,
            "Genre": ";".join(GENRE_FR.get(g, g) for g in genres_en),
            "Era": infer_era(raw_kws, r.year),
            "Synopsis": " ".join(synopsis.split()),
            "Themes": ";".join(kws[:MAX_THEMES]),
            "Mood": ";".join(moods) or "neutre",
            "Keywords": ";".join([tagline] * bool(tagline) + genres_en),
            "VoteCount": int(r.vote_count),
            "VoteAverage": float(r.vote_average) if pd.notna(r.vote_average) else 0.0,
            "Language": str(r.original_language),
        })

    fields = list(rows[0].keys())
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} films écrits dans {OUT.name}")
    print("catégories :", dict(category_counter.most_common()))
    print("sans mots-clés :", sum(1 for r in rows if not r["Themes"]))


if __name__ == "__main__":
    main()
