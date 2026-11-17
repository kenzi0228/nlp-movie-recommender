"""
Embeddings contextuels avec Sentence-BERT (SBERT).

Pourquoi SBERT plutôt que Word2Vec / TF-IDF ?
  - Word2Vec / fastText donnent un vecteur par mot, indépendant du contexte :
    "film sombre sur l'IA" et "IA sombre dans un film" ont la même moyenne.
  - SBERT encode la phrase entière via un transformer et a été fine-tuné
    pour que deux phrases de même sens soient proches en cosinus, même
    sans mot en commun ("robot amoureux" ~ "intelligence artificielle
    et relation sentimentale").
  - La variante multilingue permet d'écrire le questionnaire en français
    et resterait robuste à des réponses en anglais.

Les vecteurs sont normalisés (norme L2 = 1) à l'encodage : la similarité
cosinus se réduit alors à un simple produit scalaire.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from app.config import CACHE_DIR, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Enveloppe paresseuse autour de SentenceTransformer avec cache disque."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None  # chargé au premier appel (import lourd)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # import différé

            logger.info("Chargement du modèle SBERT %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode une liste de textes -> matrice (n, dim) normalisée L2."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosinus == produit scalaire
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_cached(self, texts: list[str], cache_key: str) -> np.ndarray:
        """
        Encode avec mise en cache sur disque (data/cache/*.npy).

        La clé de cache intègre le nom du modèle et un hash du contenu :
        toute modification du dataset invalide automatiquement le cache.
        """
        digest = hashlib.sha1(
            (self.model_name + "\n" + "\n".join(texts)).encode("utf-8")
        ).hexdigest()[:16]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path: Path = CACHE_DIR / f"{cache_key}_{digest}.npy"
        if path.exists():
            logger.info("Embeddings '%s' chargés depuis le cache", cache_key)
            return np.load(path)
        vectors = self.encode(texts)
        np.save(path, vectors)
        logger.info("Embeddings '%s' calculés et mis en cache (%s)", cache_key, vectors.shape)
        return vectors


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Similarité cosinus entre chaque ligne de `a` (n, d) et de `b` (m, d).

    Les vecteurs sont supposés normalisés ; on re-normalise par sécurité.
    Retourne une matrice (n, m) de valeurs dans [-1, 1].
    """
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    a_norm = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-9, None)
    return a_norm @ b_norm.T
