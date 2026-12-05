# Méthodologie NLP : recommandation sémantique de films

Ce document justifie les choix de conception demandés par le sujet
(jeu de données, modèle d'embeddings, mesure de similarité, formule de scoring,
explications). Les paramètres cités sont centralisés dans `backend/app/config.py`
et `backend/app/nlp/scoring.py`.

## 1. Jeu de données de référence

**Origine.** Kaggle, « The Movies Dataset » (`rounakbanik/the-movies-dataset`),
export de la base TMDB : 45 466 films avec synopsis (`overview`), genres, mots-clés
éditoriaux (`keywords.csv`), date de sortie, votes. Téléchargé par
`backend/data/download_kaggle.py` (fichiers bruts ignorés par git), transformé par
`backend/data/prepare_dataset.py` en `movies.csv` (versionné, 8 Mo).

**Filtrage.** On ne garde que les films exploitables sémantiquement :
identifiant valide, pas de doublon, non « adulte », synopsis d'au moins 120
caractères, et **au moins 20 votes** (écarte les entrées obscures ou mal
renseignées). Résultat : **14 008 films**, de 1902 à 2017, 20 catégories.

**Structure.** `MovieID | Title | Year | Category | Genre | Era | Synopsis | Themes | Mood | Keywords | VoteCount | VoteAverage | Language`

| Champ | Construction | Rôle dans le pipeline |
|---|---|---|
| `Category` | premier genre TMDB, libellé français | bloc thématique : couverture, radar, filtres durs |
| `Genre` | tous les genres TMDB (`;`), libellés français | correspondance avec les cases cochées |
| `Era` | heuristique sur les mots-clés (« future », « world war ii », « fairy tale »…) puis sur l'année | correspondance avec le choix « cadre temporel » |
| `Synopsis` | `overview` + `tagline` | texte principal encodé par SBERT (poids 0,40) |
| `Themes` | mots-clés TMDB (max 10) | encodés en phrase, et un par un pour les explications |
| `Mood` | heuristique : 2 adjectifs par genre pour les 2 premiers genres | comparés au ressenti souhaité |
| `Keywords` | `tagline` + genres (anglais) | vue complémentaire du synopsis |

Les champs `Mood` et `Era` sont **dérivés** (TMDB ne les fournit pas) ; la règle est
documentée dans `prepare_dataset.py` et c'est une limite connue (§7).

**Langue.** Les synopsis et mots-clés sont en anglais, le questionnaire en français.
C'est précisément ce que permet le modèle SBERT multilingue : l'espace vectoriel est
partagé entre langues, une description française est comparable à un synopsis anglais.
Les adjectifs d'atmosphère sont en français, comme le ressenti saisi par l'utilisateur.

**Déséquilibre des catégories.** Le genre principal TMDB favorise Drame (3 509) et
Comédie (2 927) ; la Science-fiction n'est première que pour 241 films, car elle est
souvent listée après Action ou Aventure. Le score structuré compare donc les genres
cochés à **tous** les genres du film, pas seulement à la catégorie.

**Prétraitement du texte.** Deux niveaux volontairement distincts (`nlp/preprocessing.py`) :

- Pour SBERT : nettoyage léger (espaces, caractères insécables). On conserve la
  casse, les accents et les mots-outils : un modèle contextuel a besoin de la phrase
  entière pour en capturer le sens.
- Pour la baseline TF-IDF : minuscules, suppression des accents et de la ponctuation,
  car on y compare des tokens et non des phrases.
- Les listes `a;b;c` sont transformées en phrases naturelles (« A film about
  artificial intelligence, dystopia. ») avant encodage, pour rester dans le domaine
  d'entraînement du modèle (phrases plutôt que listes).
- Les ~17 000 mots-clés uniques forment un vocabulaire encodé une seule fois ; chaque
  film y référence ses thèmes par indice (`services/catalog.py`).

## 2. Moteur d'analyse sémantique

**Modèle : `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-BERT).**

- *Contextuel* : un transformer encode la phrase entière ; « robot amoureux » et
  « intelligence artificielle et relation sentimentale » sont proches sans mot commun,
  ce qu'un comptage de mots ne peut pas produire.
- *Entraîné pour la similarité* : fine-tuné sur des paires de paraphrases, il produit
  des vecteurs (dimension 384) dont le cosinus reflète la proximité de sens. Un BERT
  brut n'offre pas cette propriété sans fine-tuning.
- *Multilingue* : le questionnaire et le catalogue sont en français ; le modèle couvre
  50+ langues, ce qui le rend aussi robuste à une réponse en anglais.
- *Léger* : ~120 Mo, inférence CPU en quelques millisecondes par phrase ; adapté à une
  API temps réel.

**Pourquoi pas Word2Vec / GloVe / fastText seuls ?** Ils donnent un vecteur par mot
indépendant du contexte ; la moyenne des mots d'une phrase perd l'ordre et la
négation, et les mots rares ou composés (« huis clos », « post-apocalyptique ») sont
mal couverts. Ils restent une bonne référence pédagogique et peuvent être ajoutés en
comparaison dans le notebook.

**Mesure : similarité cosinus.** Les embeddings sont normalisés (norme L2 = 1) à
l'encodage ; le cosinus se réduit à un produit scalaire, invariant à la longueur du
texte (une description courte et un long synopsis restent comparables).

**Baseline lexicale.** Un TF-IDF (unigrammes + bigrammes) sur les mêmes textes fournit,
pour chaque film, un score de « matching de mots-clés ». Il n'entre pas dans le score
final ; il est affiché à côté du score sémantique pour démontrer la différence
(exigence « l'analyse doit aller au-delà de la correspondance de mots-clés »).

## 3. Collecte des réponses (questionnaire)

| Type | Questions | Utilisation |
|---|---|---|
| Texte libre | envie du moment (obligatoire), film marquant, ressenti souhaité | embeddings SBERT |
| Cases à cocher | genres souhaités, thèmes, genres à éviter | score structuré + filtre dur |
| Choix simple | atmosphère, cadre temporel | phrase ajoutée au profil + score structuré |
| Likert 1-5 | émotion, rythme, atmosphère, tolérance au sombre | pondération et score structuré |
| Guidées oui/non | fin heureuse, retournements, animation | phrase ajoutée au profil + filtre |

Les réponses fermées sont **aussi traduites en phrases** (« un film émouvant et
touchant », « avec une fin heureuse ») et ajoutées au texte encodé : une case cochée
influence donc la partie sémantique, pas seulement la partie structurée.

Trois textes utilisateur sont encodés : `description` (envie + film marquant),
`feeling` (ressenti + atmosphère + Likert émotion + fin souhaitée) et `profile`
(tout, y compris thèmes et genres cochés).

## 4. Mécanisme de scoring

### 4.1 Score sémantique par film

Pour chaque film, quatre similarités cosinus :

- `S_synopsis = cos(description, synopsis)`
- `S_themes   = cos(profile, « Un film sur thèmes… »)`
- `S_mood     = cos(feeling, « Une atmosphère … »)`
- `S_keywords = cos(description, mots-clés)`

chacune calibrée (§4.2) puis agrégées par la formule du sujet :

```
S_sem = Σ W_i · cal_i(S_i) / Σ W_i
W = { synopsis 0,30 ; thèmes 0,35 ; atmosphère 0,15 × (Likert_atmosphère / 3) ; mots-clés 0,20 }
```

Les synopsis TMDB sont courts et racontent l'intrigue, alors que les mots-clés
éditoriaux nomment les thèmes ; une demande formulée en thèmes (« l'IA et les
relations humaines ») est mieux captée par le champ thèmes, d'où son poids
légèrement supérieur. L'atmosphère, dérivée des genres, pèse moins ; son poids est
modulé par l'importance déclarée (de 0,05 à 0,25).

### 4.2 Calibrage par champ

Un cosinus SBERT brut n'a pas la même échelle selon la longueur et la forme du texte
comparé : une phrase courte comme « Une atmosphère sombre, tendue » obtient des
cosinus bien plus élevés qu'un synopsis de trois phrases. Nous avons mesuré, pour
8 requêtes variées (dont une hors sujet, « recette de crêpes ») contre les 14 008
films, la distribution des cosinus de chaque champ :

| Champ | médiane | p95 | p99,9 | max | bornes retenues [low, high] |
|---|---|---|---|---|---|
| synopsis | 0,18 | 0,40 | 0,60 | 0,71 | [0,05 ; 0,65] |
| thèmes | 0,38 | 0,58 | 0,77 | 0,83 | [0,20 ; 0,80] |
| atmosphère | 0,43 | 0,79 | 0,93 | 0,95 | [0,25 ; 0,90] |
| mots-clés | 0,32 | 0,57 | 0,77 | 0,79 | [0,10 ; 0,75] |

Chaque champ est recalé linéairement vers [0, 1] avec ses propres bornes :

```
cal_i(x) = clip((x − low_i) / (high_i − low_i), 0, 1)
```

Ainsi un film « quelconque » vaut ~0 sur chaque champ et le meilleur film observé
vaut ~1, sans qu'un champ à cosinus naturellement élevés ne sature à 100 %. Les
thèmes cochés individuellement (phrases d'un ou deux mots) utilisent [0,15 ; 0,70].

**Baseline lexicale et langue.** La baseline TF-IDF tombe à ~0 pour une requête en
français contre des synopsis anglais : aucun mot commun. C'est une illustration
directe de la limite du matching de mots-clés, que l'approche sémantique
multilingue dépasse.

### 4.3 Score structuré

```
S_str = 0,35·genres + 0,25·thèmes cochés + 0,15·période + 0,15·rythme + 0,10·tolérance sombre
```

- *genres* : part des genres cochés présents dans le film (0,5 si rien coché).
- *thèmes cochés* : pour chaque thème coché, meilleure similarité SBERT avec un thème
  du film, moyennée puis calibrée (comparaison sémantique, pas d'égalité stricte).
- *période* : 1 si l'ère du film correspond au choix, 0,3 sinon, 0,5 si indifférent.
- *rythme* : 1 − |Likert_rythme/5 − affinité_rythme(catégorie)|.
- *tolérance sombre* : 1 − max(0, noirceur(catégorie) − Likert_sombre/5).
### 4.4 Prior de popularité

```
S_pop = 0,6 · log(1+votes) / log(1+votes_max) + 0,4 · note/10
```

Sur 14 000 films, la similarité seule fait remonter des titres obscurs dont le
synopsis colle par hasard (un court-métrage à 22 votes devant « Her »). Ce prior,
indépendant de la requête, départage les films de sens proche au profit des plus
vus et mieux notés. Le logarithme évite qu'un blockbuster écrase un film à quelques
centaines de votes. Il ne peut pas renverser un écart sémantique franc : il pèse
20 % contre 55 % pour la sémantique.

### 4.5 Score final et filtres

```
S_final = 0,55 · S_sem + 0,25 · S_str + 0,20 · S_pop
```

Les genres « à éviter » et le refus de l'animation sont des **filtres durs** : le film
est retiré du classement au lieu d'être pénalisé (une contrainte n'est pas une
préférence).

### 4.6 Score de couverture par catégorie

Pour chaque bloc thématique, moyenne des 3 meilleurs `S_sem` de ses films.
C'est l'équivalent du « score de couverture des compétences » du sujet : il mesure à
quel point la demande est couverte par chaque catégorie, et alimente le diagramme
radar.

## 5. Recommandation et explications

Le système renvoie le top 3 (films autorisés, triés par `S_final`), chacun avec :
le score final, les scores sémantique / structuré / lexical, les quatre similarités
par champ, les thèmes du film reconnus dans la description (cosinus ≥ 0,35 entre la
description et chaque thème individuel), les genres en commun, la liste des critères
contributifs (score × poids) et une explication.

Les explications sont générées **par règles et gabarits** (`nlp/explain.py`), sans
IA générative : champ le plus proche, thèmes reconnus, genres cochés présents,
période, atmosphère, avertissement si le film dépasse la tolérance déclarée.

## 6. Visualisation

- Radar : affinité par catégorie (couverture).
- Barres horizontales : top 10 avec score final, sémantique et lexical côte à côte.
- Cartes de recommandation avec barre de score, badges de thèmes/genres reconnus,
  tableau des contributions.
- Classement complet dépliable et formule de scoring affichée.

## 7. Bonus A : explications personnalisées par un LLM (facultatif)

Le moteur fonctionne intégralement sans IA générative ; ce bonus ajoute une
reformulation en langage naturel, conforme au sujet :

- **Entrées du LLM** : la demande libre, le profil déduit, les scores de
  correspondance, les 3 recommandations avec leurs similarités par champ, les thèmes
  reconnus, les genres cochés présents et les critères contributifs, ainsi que
  l'explication par règles existante (`nlp/llm_explain.py`).
- **Contraintes du prompt** : n'utiliser que ces informations, ne rien inventer sur
  les films, ne pas modifier le classement, répondre en JSON
  (`profile_summary` + une explication par `movie_id`). Température 0,2.
- **Robustesse** : si la sortie n'est pas du JSON valide, le texte brut sert de
  synthèse et les explications par règles restent affichées ; si le fournisseur est
  absent ou en panne, l'API répond 503/502 et l'interface le signale sans bloquer.
- **Fournisseurs** (`services/llm.py`, variable `LLM_PROVIDER`) : Ollama en local
  (recommandé par le sujet), Gemini en offre gratuite, ou tout endpoint compatible
  OpenAI (LM Studio, vLLM). Aucune dépendance supplémentaire.
- **Interface** : bouton « Reformuler avec l'IA » sur la page de résultats, actif
  seulement si `/health` indique un LLM disponible ; les textes générés s'affichent
  à côté des explications par règles, jamais à leur place.

## 8. Bonus B : assistant conversationnel

Le chat recueille les mêmes préférences que le questionnaire. À chaque tour,
le navigateur envoie le dernier message, le profil courant et jusqu’à douze
messages précédents à `POST /chat`. L’API ne stocke aucune session. Le prompt
transmet au modèle les six derniers messages, les choix du catalogue et le
profil. Il demande une réponse en français, une seule clarification à la fois
et un objet JSON avec `reply`, `updates` et `ready`.

**Validation.** Le serveur vérifie la structure de cet objet, puis applique
chaque modification valide séparément. Il contrôle les champs du questionnaire,
les valeurs autorisées pour l’atmosphère et la période, les booléens et les
échelles de 1 à 5. Les genres et les thèmes sont comparés aux options du
questionnaire. Une valeur inconnue conserve le choix précédent. Une liste
vide explicite permet d’effacer une préférence. Les exclusions de genres
nécessitent un indice dans le dialogue (« sans horreur », par exemple). Pour
éviter qu’un exemple du prompt se retrouve dans le profil, le texte libre
envoyé à SBERT conserve les mots de l’utilisateur.

**Sans modèle.** Si le fournisseur est désactivé, inaccessible ou renvoie un
objet inutilisable, des règles reprennent le profil disponible. Elles demandent
l’envie libre, l’atmosphère, le cadre temporel et les genres à éviter. Les
synonymes courants et « peu importe » permettent de poursuivre le dialogue.
Une formulation inconnue peut nécessiter un nouvel échange.

**Recommandation.** Quand le profil est prêt ou que l’utilisateur demande
des films, le backend valide le questionnaire complet et appelle
`Recommender.recommend()`. Le composant `Results` affiche ses titres, ses
scores et ses explications. Le dialogue reste disponible pour modifier un
critère et recalculer la sélection.

## 9. Limites et pistes

- `Mood` et `Era` sont déduits par règles (genres, mots-clés) et non annotés : un
  drame peut être léger, un film « futur » peut se passer de nos jours. Piste :
  annoter l'atmosphère par classification zero-shot ou par un LLM local.
- Le dataset s'arrête en 2017 ; environ 1 700 films n'ont aucun mot-clé (leur champ
  `Themes` retombe sur les genres).
- Le pré-calcul des embeddings (14 008 × 4 vues + 17 000 thèmes) prend quelques
  minutes sur CPU au premier démarrage, puis est servi depuis le cache disque.
- Les bornes de calibrage par champ sont empiriques ; à réestimer si le modèle ou
  le format des textes change.
- Bonus possibles : RAG sur les synopsis
  (bonus C), comparaison Word2Vec dans le notebook.
