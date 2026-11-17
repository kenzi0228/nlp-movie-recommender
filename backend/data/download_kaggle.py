# -*- coding: utf-8 -*-
"""
Télécharge les fichiers bruts du dataset Kaggle « The Movies Dataset »
(rounakbanik/the-movies-dataset : ~45 000 films TMDB avec synopsis, genres,
mots-clés) dans `backend/data/raw/` (dossier ignoré par git).

Authentification : la variable d'environnement `KAGGLE_API_TOKEN` (token
`KGAT_...`), lue depuis `backend/.env` si présent. Ne jamais committer ce token.

Usage : python download_kaggle.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

DATASET = "rounakbanik/the-movies-dataset"
FILES = ["movies_metadata.csv", "keywords.csv"]
RAW_DIR = Path(__file__).resolve().parent / "raw"


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    if not os.getenv("KAGGLE_API_TOKEN") and not os.getenv("KAGGLE_USERNAME"):
        sys.exit("KAGGLE_API_TOKEN manquant : définissez-le dans backend/.env ou l'environnement.")

    # Import différé : le client lit les identifiants à l'import.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW_DIR / name
        if target.exists():
            print(f"déjà présent : {target.name}")
            continue
        print(f"téléchargement de {name} …")
        api.dataset_download_file(DATASET, name, path=str(RAW_DIR))
        # Le client peut livrer un .zip : on l'extrait puis on le supprime.
        zipped = RAW_DIR / f"{name}.zip"
        if zipped.exists():
            import zipfile

            with zipfile.ZipFile(zipped) as zf:
                zf.extractall(RAW_DIR)
            zipped.unlink()
        print(f"ok : {target} ({target.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
