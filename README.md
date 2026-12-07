# NLP Movie Recommender · CinéSens

Projet ECE ING5 Data & IA (2026-27), cours NLP : *Analyse sémantique et systèmes
intelligents de recommandation contextuelle*.
Thème choisi : **recommandation de films fondée sur l'analyse sémantique** (Thème 1).

- Sujet complet : [docs/sujet-projet-nlp.pdf](docs/sujet-projet-nlp.pdf)
- Méthodologie et justification des choix : [docs/methodologie.md](docs/methodologie.md)
- Notebooks :
  - reproductibilité (Kaggle → `movies.csv` → embeddings → recommandation) :
    [notebooks/01_preparation_donnees.ipynb](notebooks/01_preparation_donnees.ipynb)
  - comparaison des embeddings (TF-IDF, Word2Vec, fastText, SBERT, moteur complet)
    et évaluation chiffrée sur 30 requêtes annotées :
    [notebooks/02_comparaison_embeddings.ipynb](notebooks/02_comparaison_embeddings.ipynb)
  - clustering sémantique et carte de similarité (choix de k, PCA/UMAP, clusters vs genres) :
    [notebooks/03_clustering_semantique.ipynb](notebooks/03_clustering_semantique.ipynb)

## Fonctionnement

1. Un questionnaire web (texte libre, Likert, cases à cocher, choix simples,
   questions guidées) collecte les envies de l'utilisateur.
2. Les réponses libres sont encodées avec **Sentence-BERT multilingue** et comparées
   par **similarité cosinus** aux synopsis, thèmes, atmosphères et mots-clés de
   **14 008 films TMDB** (dataset Kaggle « The Movies Dataset »).
3. Un **scoring pondéré et justifié** combine similarité sémantique et préférences
   structurées ; les genres exclus sont filtrés.
4. Le top 3 est renvoyé avec scores, critères contributifs et **explications par
   règles**, plus un radar d'affinité par catégorie et une comparaison avec une
   baseline lexicale TF-IDF.
5. L'onglet **Explorer** affiche une **carte de similarité** des 3 000 films les plus
   votés (UMAP sur les embeddings des synopsis, clusters sémantiques KMeans nommés
   automatiquement) ; un clic sur un film liste ses 10 films les plus proches.
   Les 3 recommandations sont aussi placées sur cette carte dans la page de résultats.

## Stack

| Couche | Technologies |
|---|---|
| Backend | Python 3.12, FastAPI, sentence-transformers, scikit-learn, umap-learn, pandas, gensim (notebook) |
| Frontend | React 18, TypeScript, Vite, Recharts |
| Données | `backend/data/movies.csv` (14 008 films TMDB, construit par `prepare_dataset.py` depuis Kaggle) |

## Lancer le projet

### Backend (port 8000)

```bash
cd backend
py -3.12 -m venv .venv            # ou python3 -m venv .venv
.venv\Scripts\activate            # Windows ; Linux/mac : source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Au premier démarrage le modèle SBERT (~120 Mo) est téléchargé et les embeddings des
14 008 films sont calculés (quelques minutes sur CPU) puis mis en cache dans
`backend/data/cache/`. Les démarrages suivants sont immédiats.

### Régénérer le dataset depuis Kaggle (optionnel)

`movies.csv` est versionné, cette étape n'est nécessaire que pour changer les filtres.
Créer un token sur Kaggle (Settings > API), le placer dans `backend/.env`
(`KAGGLE_API_TOKEN=KGAT_...`, fichier ignoré par git), puis :

```bash
python data/download_kaggle.py     # movies_metadata.csv + keywords.csv -> data/raw/
python data/prepare_dataset.py     # filtre, nettoie, dérive les champs -> movies.csv
```

- Documentation interactive : http://localhost:8000/docs
- Tests : `pytest` depuis `backend/`

### Carte de similarité (régénération facultative)

`backend/data/projection.json` est versionné : la carte fonctionne sans cette étape.
Pour la régénérer (après un changement du dataset ou des paramètres), depuis `backend/`
avec le venv activé :

```bash
python data/build_projection.py              # UMAP, k choisi par silhouette (6 à 20), comparé à PCA
python data/build_projection.py --method pca --k 12   # autre projection, k imposé
```

Le script réutilise les embeddings en cache (aucun recalcul) et fixe la graine
aléatoire : deux exécutions donnent le même fichier.

### Bonus A : explications par un LLM (facultatif)

Le moteur fonctionne sans. Pour activer la reformulation des explications,
choisir un fournisseur dans `backend/.env` :

```bash
# Ollama (local, recommandé) : installer Ollama puis
ollama pull llama3.2
```

puis `LLM_PROVIDER=ollama` (modèle `llama3.2` par défaut). Alternatives :
`LLM_PROVIDER=gemini` avec `GEMINI_API_KEY` (offre gratuite Google AI Studio), ou
`LLM_PROVIDER=openai` avec `LLM_URL` vers un serveur compatible (LM Studio, vLLM).
`GET /health` indique si le LLM est disponible ; `POST /explain-llm` reformule les
résultats du moteur, qui restent la source de vérité.

### Bonus B : assistant conversationnel

Dans « Mode conversation », décrivez votre envie, précisez un critère ou écrivez
« Propose-moi des films ». Le chat utilise le même classement que le questionnaire.
Avec la configuration Ollama ci-dessus, le modèle local aide à clarifier le profil.
Avec `LLM_PROVIDER=none`, le dialogue fonctionne par questions prédéfinies.
L’endpoint `POST /chat` reçoit le message, le profil et l’historique récent.

### Notebooks

- `01_preparation_donnees.ipynb` rejoue toutes les transformations de données avec
  leurs effectifs et graphiques, en réutilisant les fonctions du backend.
- `02_comparaison_embeddings.ipynb` entraîne Word2Vec et fastText (gensim) sur le
  catalogue, les compare au TF-IDF, à SBERT et au moteur complet sur le jeu de
  requêtes `backend/data/eval_queries.csv` (Precision@10, Recall@10, MRR, nDCG@10,
  requêtes françaises puis anglaises) et conclut sur le choix du modèle.
  Exécution complète : environ 3 minutes sur CPU une fois les embeddings en cache.
- `03_clustering_semantique.ipynb` détaille le clustering sémantique et la carte de
  similarité (choix de k, PCA/UMAP/t-SNE, clusters comparés aux genres).

Depuis `backend/` avec le venv activé :

```bash
pip install nbformat nbconvert ipykernel matplotlib
python -m ipykernel install --user --name nlp-movie --display-name "Python (nlp-movie)"
jupyter notebook ../notebooks/
```

### Frontend (port 5173)

```bash
cd frontend
npm install
npm run dev
```

Ouvrir http://localhost:5173. En développement, Vite proxifie `/api` vers le backend.

### Routes d'exploration

- `GET /map` : carte de similarité (`projection.json` : films avec x, y, cluster, et liste des clusters).
- `GET /similar/{movie_id}?k=10` : les k films au synopsis le plus proche (cosinus SBERT),
  avec leur score, parmi les 14 008 films. Exemple : `curl "http://localhost:8000/similar/T27205?k=5"`.

### Exemple d'appel direct

```bash
curl -X POST http://localhost:8000/recommend -H "Content-Type: application/json" \
  -d "{\"description\": \"Un film de science-fiction émouvant sur l'IA et les relations humaines\", \"mood\": \"emouvant\"}"
```

## Structure

```
backend/
  app/
    main.py              # API FastAPI (/health, /movies, /options, /recommend, /explain-llm)
    routers/explore.py   # carte de similarité et films similaires (/map, /similar)
    config.py            # poids, seuils, modèle
    schemas.py           # schémas Pydantic (questionnaire, réponses)
    nlp/
      preprocessing.py   # nettoyage léger (SBERT) et fort (TF-IDF)
      embeddings.py      # SBERT + cache disque + cosinus
      scoring.py         # formules de scoring sémantique / structuré / final
      explain.py         # explications par gabarits
      llm_explain.py     # bonus A : prompt et parsing des explications LLM
      evaluation.py      # métriques P@k, R@k, MRR, nDCG@k sur le jeu de requêtes
    services/
      catalog.py         # chargement CSV, embeddings par champ, TF-IDF
      recommender.py     # orchestration du pipeline
      llm.py             # bonus A : client Ollama / Gemini / OpenAI-compatible
  data/
    download_kaggle.py   # télécharge les fichiers bruts TMDB (Kaggle)
    prepare_dataset.py   # filtre et dérive les champs -> movies.csv
    movies.csv           # 14 008 films (versionné)
    eval_queries.csv     # 30 requêtes annotées (FR + EN) pour l'évaluation
    build_projection.py  # UMAP + KMeans + noms de clusters -> projection.json
    projection.json      # carte des 3 000 films les plus votés (versionné)
  tests/
frontend/
  src/
    components/Questionnaire.tsx   # questionnaire multi-étapes
    components/Results.tsx         # profil, radar, barres, top 3, classement, carte
    components/SimilarityMap.tsx   # carte de similarité + panneau des films similaires
    components/Explorer.tsx        # onglet « Explorer »
notebooks/
  01_preparation_donnees.ipynb     # reproductibilité : Kaggle -> movies.csv -> embeddings
  02_comparaison_embeddings.ipynb  # TF-IDF / Word2Vec / fastText / SBERT : évaluation chiffrée
  03_clustering_semantique.ipynb   # choix de k, PCA/UMAP, clusters vs genres
docs/
```

## Exigences du sujet couvertes

| Exigence | Où |
|---|---|
| 1. Questionnaire mixte | `frontend/src/components/Questionnaire.tsx`, `backend/app/schemas.py` |
| 2. Dataset de référence documenté | `backend/data/`, `docs/methodologie.md` §1 |
| 3. Moteur sémantique (SBERT, cosinus) | `backend/app/nlp/embeddings.py`, `services/catalog.py` |
| 3. Embeddings de mots (Word2Vec, fastText) et justification du modèle | `notebooks/02_comparaison_embeddings.ipynb`, `docs/methodologie.md` §9 |
| 4. Scoring défini et justifié | `backend/app/nlp/scoring.py`, `docs/methodologie.md` §4 |
| 5. Top 3 expliqué | `backend/app/nlp/explain.py`, `services/recommender.py` |
| 6. Visualisation | `frontend/src/components/Results.tsx`, carte de similarité `SimilarityMap.tsx` |
| Clustering sémantique | `backend/data/build_projection.py`, `notebooks/03_clustering_semantique.ipynb`, `docs/methodologie.md` §10 |
| Bonus B. Conversation et affinage du profil | `backend/app/services/chat.py`, `frontend/src/components/ChatAssistant.tsx`, `docs/methodologie.md` §8 |
| Bonus A. Explications LLM | `backend/app/services/llm.py`, `nlp/llm_explain.py`, `docs/methodologie.md` §7 |

## Équipe

Kenzi Mohamed LALI
Israa HAMLILI
Yassine SOUEID
Latifa KHLIF
