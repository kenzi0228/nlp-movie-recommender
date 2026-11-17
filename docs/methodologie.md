# Méthodologie NLP : recommandation sémantique de films

Ce document justifie les choix de conception demandés par le sujet
(jeu de données, modèle d'embeddings, mesure de similarité, formule de scoring,
explications). Les paramètres cités sont centralisés dans `backend/app/config.py`
et `backend/app/nlp/scoring.py`.

## 1. Jeu de données de référence

**Origine.** Dataset construit manuellement par l'équipe (`backend/data/build_dataset.py`
génère `movies.csv`). Les synopsis sont des reformulations originales en français de
films largement connus, ce qui garantit des textes homogènes en longueur, en langue et
en registre. Le sujet recommande un minimum de 50 films ; le catalogue en compte 60,
répartis sur 10 catégories (blocs thématiques) : Science-fiction, Drame, Thriller,
Comédie, Animation, Horreur, Action, Aventure, Romance, Historique.

**Structure.** `MovieID | Title | Year | Category | Genre | Era | Synopsis | Themes | Mood | Keywords`

| Champ | Rôle dans le pipeline |
|---|---|
| `Category` | Bloc thématique : agrégation du score de couverture, radar, filtres durs |
| `Genre` | Genres détaillés (`;`) : correspondance avec les cases cochées |
| `Era` | Période : correspondance avec le choix « cadre temporel » |
| `Synopsis` | Texte principal encodé par SBERT (poids 0,40) |
| `Themes` | 5 thèmes courts (`;`) : encodés en phrase, et un par un pour les explications |
| `Mood` | 3 adjectifs d'atmosphère (`;`) : comparés au ressenti souhaité |
| `Keywords` | Expressions descriptives (`;`) : complément du synopsis |

**Prétraitement.** Deux niveaux volontairement distincts (`nlp/preprocessing.py`) :

- Pour SBERT : nettoyage léger (espaces, caractères insécables). On conserve la
  casse, les accents et les mots-outils : un modèle contextuel a besoin de la phrase
  entière pour en capturer le sens.
- Pour la baseline TF-IDF : minuscules, suppression des accents et de la ponctuation,
  car on y compare des tokens et non des phrases.
- Les listes `a;b;c` sont transformées en phrases naturelles (« Un film sur amour,
  solitude, technologie. ») avant encodage, pour rester dans le domaine d'entraînement
  du modèle (phrases plutôt que listes).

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
W = { synopsis 0,40 ; thèmes 0,25 ; atmosphère 0,20 × (Likert_atmosphère / 3) ; mots-clés 0,15 }
```

Le synopsis domine car il porte l'essentiel du sens ; le poids de l'atmosphère est
modulé par l'importance déclarée (de 0,07 à 0,33).

### 4.2 Calibrage par champ

Un cosinus SBERT brut n'a pas la même échelle selon la longueur et la forme du texte
comparé : une phrase courte comme « Une atmosphère sombre, tendue » obtient des
cosinus bien plus élevés qu'un synopsis de trois phrases. Nous avons mesuré, pour
8 requêtes variées (dont une hors sujet, « recette de crêpes ») contre les 60 films,
la médiane et le maximum des cosinus de chaque champ :

| Champ | médiane | p95 | max | bornes retenues [low, high] |
|---|---|---|---|---|
| synopsis | 0,19 | 0,41 | 0,56 | [0,05 ; 0,55] |
| thèmes | 0,48 | 0,63 | 0,77 | [0,20 ; 0,75] |
| atmosphère | 0,44 | 0,75 | 0,95 | [0,25 ; 0,90] |
| mots-clés | 0,26 | 0,50 | 0,68 | [0,10 ; 0,65] |

Chaque champ est recalé linéairement vers [0, 1] avec ses propres bornes :

```
cal_i(x) = clip((x − low_i) / (high_i − low_i), 0, 1)
```

Ainsi un film « quelconque » vaut ~0 sur chaque champ et le meilleur film observé
vaut ~1, sans qu'un champ à cosinus naturellement élevés ne sature à 100 %. Les
thèmes cochés individuellement (phrases d'un ou deux mots) utilisent [0,10 ; 0,60].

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

### 4.4 Score final et filtres

```
S_final = 0,70 · S_sem + 0,30 · S_str
```

Les genres « à éviter » et le refus de l'animation sont des **filtres durs** : le film
est retiré du classement au lieu d'être pénalisé (une contrainte n'est pas une
préférence).

### 4.5 Score de couverture par catégorie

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

## 7. Limites et pistes

- Catalogue de 60 films : suffisant pour la démonstration, mais les scores de
  couverture dépendent de l'équilibre des catégories. Piste : enrichir depuis TMDB
  (Kaggle) en gardant les champs Thèmes/Humeur rédigés à la main.
- Les bornes de calibrage par champ sont empiriques ; à réestimer si le modèle ou
  le format des textes change.
- Bonus possibles : explication reformulée par un LLM local (Ollama) à partir des
  mêmes critères, chatbot de clarification, comparaison Word2Vec dans le notebook.
