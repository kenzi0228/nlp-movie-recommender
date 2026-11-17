# NLP Movie Recommender · CinéSens

Projet ECE ING5 Data & IA (2026-27), cours NLP : *Analyse sémantique et systèmes
intelligents de recommandation contextuelle*.
Thème choisi : **recommandation de films fondée sur l'analyse sémantique** (Thème 1).

- Sujet complet : [docs/sujet-projet-nlp.pdf](docs/sujet-projet-nlp.pdf)
- Méthodologie et justification des choix : [docs/methodologie.md](docs/methodologie.md)

## Fonctionnement

1. Un questionnaire web (texte libre, Likert, cases à cocher, choix simples,
   questions guidées) collecte les envies de l'utilisateur.
2. Les réponses libres sont encodées avec **Sentence-BERT multilingue** et comparées
   par **similarité cosinus** aux synopsis, thèmes, atmosphères et mots-clés de 60 films.
3. Un **scoring pondéré et justifié** combine similarité sémantique et préférences
   structurées ; les genres exclus sont filtrés.
4. Le top 3 est renvoyé avec scores, critères contributifs et **explications par
   règles**, plus un radar d'affinité par catégorie et une comparaison avec une
   baseline lexicale TF-IDF.

## Stack

| Couche | Technologies |
|---|---|
| Backend | Python 3.12, FastAPI, sentence-transformers, scikit-learn, pandas |
| Frontend | React 18, TypeScript, Vite, Recharts |
| Données | `backend/data/movies.csv` (60 films, généré par `build_dataset.py`) |

## Lancer le projet

### Backend (port 8000)

```bash
cd backend
py -3.12 -m venv .venv            # ou python3 -m venv .venv
.venv\Scripts\activate            # Windows ; Linux/mac : source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Au premier démarrage le modèle SBERT (~120 Mo) est téléchargé et les embeddings du
catalogue sont mis en cache dans `backend/data/cache/`.

- Documentation interactive : http://localhost:8000/docs
- Tests : `pytest` depuis `backend/`

### Frontend (port 5173)

```bash
cd frontend
npm install
npm run dev
```

Ouvrir http://localhost:5173. En développement, Vite proxifie `/api` vers le backend.

### Exemple d'appel direct

```bash
curl -X POST http://localhost:8000/recommend -H "Content-Type: application/json" \
  -d "{\"description\": \"Un film de science-fiction émouvant sur l'IA et les relations humaines\", \"mood\": \"emouvant\"}"
```

## Structure

```
backend/
  app/
    main.py              # API FastAPI (/health, /movies, /options, /recommend)
    config.py            # poids, seuils, modèle
    schemas.py           # schémas Pydantic (questionnaire, réponses)
    nlp/
      preprocessing.py   # nettoyage léger (SBERT) et fort (TF-IDF)
      embeddings.py      # SBERT + cache disque + cosinus
      scoring.py         # formules de scoring sémantique / structuré / final
      explain.py         # explications par gabarits
    services/
      catalog.py         # chargement CSV, embeddings par champ, TF-IDF
      recommender.py     # orchestration du pipeline
  data/
    build_dataset.py     # génère movies.csv
    movies.csv
  tests/
frontend/
  src/
    components/Questionnaire.tsx   # questionnaire multi-étapes
    components/Results.tsx         # profil, radar, barres, top 3, classement
docs/
```

## Exigences du sujet couvertes

| Exigence | Où |
|---|---|
| 1. Questionnaire mixte | `frontend/src/components/Questionnaire.tsx`, `backend/app/schemas.py` |
| 2. Dataset de référence documenté | `backend/data/`, `docs/methodologie.md` §1 |
| 3. Moteur sémantique (SBERT, cosinus) | `backend/app/nlp/embeddings.py`, `services/catalog.py` |
| 4. Scoring défini et justifié | `backend/app/nlp/scoring.py`, `docs/methodologie.md` §4 |
| 5. Top 3 expliqué | `backend/app/nlp/explain.py`, `services/recommender.py` |
| 6. Visualisation | `frontend/src/components/Results.tsx` |

## Équipe

Groupe ECE ING5 (jusqu'à 6 membres). Ajouter les membres comme collaborateurs du repo.
