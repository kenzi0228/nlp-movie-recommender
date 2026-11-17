# NLP Movie Recommender

Projet ECE ING5 Data & IA (2026-27) - Analyse sémantique et systèmes intelligents de recommandation contextuelle.
Thème choisi : **Thème 1 - Recommandation de films fondée sur l'analyse sémantique**.

Sujet complet : [docs/sujet-projet-nlp.pdf](docs/sujet-projet-nlp.pdf)

## Stack

- Backend : Python, FastAPI, sentence-transformers (SBERT), scikit-learn
- Frontend : React (Vite), questionnaire interactif, visualisations (radar, barres)
- Dataset : >= 50 films (titre, genre, synopsis, thèmes, humeur, mots-clés)

## Exigences du sujet

1. Questionnaire web mixte : texte libre, Likert, questions guidées, choix multiples, cases à cocher
2. Jeu de données de référence structuré et documenté
3. Moteur sémantique : prétraitement, embeddings (SBERT + Word2Vec/fastText), similarité cosinus
4. Mécanisme de scoring justifié (agrégation par catégorie, poids, seuils)
5. Top 3 recommandations avec score, critères contributifs et explication (rules/templates)
6. Visualisation : synthèse profil, scores par catégorie, recommandations classées
7. Bonus facultatifs : LLM pour explications, chatbot, RAG, agent
