# CinéSens : recommandation de films par analyse sémantique

Projet de NLP, ECE Paris, ING5 Data & IA, année 2026-2027.
Sujet : *Analyse sémantique et systèmes intelligents de recommandation contextuelle*
(enseignante : Sarah Malaeb). Nous avons choisi le thème 1 de l'annexe, la
recommandation de films.

**Dépôt GitHub : https://github.com/kenzi0228/nlp-movie-recommender**

Groupe : Kenzi Mohamed LALI, Israa HAMLILI, Yassine SOUEID, Latifa KHLIF.

## Le projet en quelques lignes

L'utilisateur décrit avec ses mots le film qu'il a envie de voir, par exemple
« un film de science-fiction émouvant sur l'intelligence artificielle et les
relations humaines ». Il complète ensuite un questionnaire court : genres, thèmes,
atmosphère, époque, quelques échelles de 1 à 5 et des questions oui/non.

Les réponses en texte libre sont transformées en vecteurs avec Sentence-BERT, puis
comparées par similarité cosinus aux synopsis, thèmes, atmosphères et mots-clés de
14 008 films issus de TMDB. Le score final combine cette proximité de sens avec les
préférences cochées et la notoriété du film. L'application renvoie les trois films
les plus proches, chacun avec son score, les critères qui ont compté et une
explication rédigée à partir de ces résultats.

On peut aussi passer par un mode conversation au lieu du questionnaire, ou explorer
le catalogue sur une carte où les films de sujet proche sont regroupés.

## Ce qu'on rend

| Élément | Emplacement |
|---|---|
| Application web (API FastAPI + interface React) | `backend/`, `frontend/` |
| Préparation des données, reproductible de bout en bout | `notebooks/01_preparation_donnees.ipynb` |
| Comparaison TF-IDF, Word2Vec, fastText et SBERT, avec évaluation chiffrée | `notebooks/02_comparaison_embeddings.ipynb` |
| Clustering sémantique et carte de similarité | `notebooks/03_clustering_semantique.ipynb` |
| Justification détaillée des choix (données, modèle, formules) | `docs/methodologie.md` |
| Sujet de l'enseignante | `docs/sujet-projet-nlp.pdf` |

Les notebooks sont committés avec leurs sorties : on peut les lire directement sur
GitHub sans rien installer.

## Lancer l'application

Il faut Python 3.12 (torch n'est pas encore disponible pour 3.14) et Node 18 ou plus.

Backend, depuis `backend/` :

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate          # sous Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Au premier lancement, le modèle SBERT (environ 120 Mo) se télécharge et les
embeddings des 14 008 films sont calculés, ce qui prend quelques minutes sur CPU.
Ils sont ensuite gardés en cache dans `backend/data/cache/` et les lancements
suivants sont rapides. La documentation de l'API est sur http://localhost:8000/docs.

Frontend, depuis `frontend/` :

```bash
npm install
npm run dev
```

L'interface est alors sur http://localhost:5173.

Les tests (40 au total) se lancent avec `pytest` depuis `backend/`.

Pas besoin de compte Kaggle : le fichier `backend/data/movies.csv` est déjà dans le
dépôt. Les scripts `download_kaggle.py` et `prepare_dataset.py` servent seulement à le
reconstruire (voir le notebook 01).

### Partie IA générative (facultative)

L'application fonctionne entièrement sans LLM, comme le demande le sujet. Pour
activer la reformulation des explications et le mode conversation assisté, on a
utilisé Ollama en local :

```bash
ollama pull llama3.2
```

puis, dans `backend/.env` (à créer à partir de `.env.example`) : `LLM_PROVIDER=ollama`.
Sans cette ligne, le bouton « Reformuler avec l'IA » est désactivé et le chat pose des
questions prédéfinies.

## Démarche

**Données.** On est parti du jeu Kaggle *The Movies Dataset* (export TMDB, 45 466
films). On a gardé les films avec un vrai synopsis et au moins 20 votes, soit 14 008
films. Les genres et mots-clés TMDB sont décodés ; l'atmosphère et l'époque, absentes
de TMDB, sont déduites par des règles simples à partir des genres et des mots-clés.
Tout est rejoué dans le notebook 01.

**Modèle.** On utilise `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-BERT). Le
point décisif est la langue : les synopsis sont en anglais et l'utilisateur écrit en
français. Un modèle multilingue place une phrase et sa traduction au même endroit,
ce que ne font ni TF-IDF ni des embeddings de mots entraînés sur le corpus anglais.

**Scoring.** Chaque film reçoit quatre similarités (synopsis, thèmes, atmosphère,
mots-clés), recalées sur [0, 1] champ par champ puis pondérées. On y ajoute un score
structuré (genres cochés, thèmes cochés, époque, rythme, tolérance aux films sombres)
et un léger bonus de notoriété :

```
score final = 0,55 × sémantique + 0,25 × préférences structurées + 0,20 × popularité
```

Les genres « à éviter » ne pénalisent pas le score : ils retirent le film du
classement. Toutes les valeurs sont justifiées dans `docs/methodologie.md`, sections 4
et 9.

**Explications.** Elles sont générées par règles à partir des résultats : champ le plus
proche, thèmes du film retrouvés dans la demande, genres en commun, époque. Le LLM, s'il
est activé, ne fait que reformuler ces éléments et n'a pas le droit de changer le
classement.

## Quelques résultats

On a annoté 30 requêtes en français (avec leur traduction anglaise) et 3 à 5 films
pertinents pour chacune. Sur les requêtes françaises :

| Méthode | Precision@10 | MRR | nDCG@10 |
|---|---|---|---|
| TF-IDF | 0,000 | 0,005 | 0,000 |
| Word2Vec (entraîné sur le catalogue) | 0,007 | 0,017 | 0,015 |
| fastText (entraîné sur le catalogue) | 0,007 | 0,038 | 0,017 |
| SBERT multilingue seul | 0,073 | 0,204 | 0,133 |
| Moteur complet | 0,157 | 0,563 | 0,366 |

Les méthodes lexicales et les embeddings de mots s'effondrent en français, faute de
vocabulaire commun avec les synopsis anglais. En anglais, fastText fait à peu près
jeu égal avec SBERT, ce qui montre que l'écart vient surtout de la langue. Le scoring
complet apporte ensuite un gain net, en partie grâce à la popularité ; ce gain est
sans doute un peu surestimé car les films annotés sont très connus. Détails et
exemples dans le notebook 02.

Le clustering (notebook 03) regroupe les 3 000 films les plus votés en 7 groupes
qui suivent le sujet du synopsis (espionnage, magie, science-fiction, surnaturel…)
plutôt que le genre officiel du film.

## Difficultés rencontrées

- **Saturation des scores.** Au début, une seule échelle de calibrage pour tous les
  champs faisait monter les thèmes et l'atmosphère à 100 % : un texte court donne
  naturellement des cosinus plus élevés qu'un synopsis. On a mesuré la distribution
  des cosinus champ par champ et fixé des bornes propres à chacun.
- **Films obscurs en tête.** Avec 14 000 films, des titres à 20 votes passaient devant
  des classiques parce que leur synopsis collait par hasard à la requête. C'est ce qui
  nous a fait ajouter le critère de popularité.
- **Mots-clés TMDB.** Une partie des mots-clés ne décrit pas l'histoire (« tv movie »,
  « based on novel »…) et d'autres n'avaient pas leur place dans un questionnaire. On
  les a filtrés des thèmes proposés.
- **LLM local.** Le modèle de 3 milliards de paramètres recopiait l'explication qu'on
  lui donnait en exemple, et une génération prenait 90 secondes. On a réécrit le prompt
  (gabarit abstrait, uniquement les faits utiles) et imposé une sortie JSON, ce qui a
  ramené le temps à environ 15 secondes.
- **Travail à quatre.** Chacun a travaillé sur sa branche avec une pull request. Les
  trois PR touchaient les mêmes fichiers (README, méthodologie, `App.tsx`) ; on a
  testé la fusion complète à part avant de l'appliquer sur `master`.

## Limites

L'atmosphère et l'époque des films sont déduites par des règles et peuvent être
fausses (un drame peut être léger). Le catalogue s'arrête en 2017. L'évaluation repose
sur 30 requêtes seulement, donc seuls les gros écarts sont vraiment fiables. Les autres
limites sont listées dans la section 11 de `docs/methodologie.md`.

## Répartition du travail

| Membre | Contribution principale |
|---|---|
| Kenzi Mohamed LALI | Base de l'application, préparation des données Kaggle, moteur sémantique et scoring, interface, notebook 01, explications par LLM (bonus A), intégration finale |
| Israa HAMLILI | Jeu de requêtes annotées, métriques d'évaluation, comparaison TF-IDF / Word2Vec / fastText / SBERT (notebook 02) |
| Yassine SOUEID | Mode conversation : clarification du profil avec ou sans LLM (bonus B), interface du chat |
| Latifa KHLIF | Clustering sémantique, carte de similarité, films similaires, onglet Explorer (notebook 03) |

## Organisation du dépôt

```
backend/
  app/            API FastAPI : moteur NLP (nlp/), services, routes, schémas
  data/           movies.csv, scripts Kaggle et de préparation, requêtes d'évaluation, carte
  tests/
frontend/src/     questionnaire, résultats, mode conversation, carte de similarité
notebooks/        01 préparation des données, 02 comparaison des embeddings, 03 clustering
docs/             méthodologie détaillée, sujet, captures d'écran
```
