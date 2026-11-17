"""
Prétraitement et normalisation du texte.

Deux niveaux de nettoyage coexistent volontairement :
  - `clean_text`   : nettoyage léger (espaces, ponctuation parasite) qui
                     préserve la casse et les accents. C'est ce que reçoit
                     SBERT : un modèle contextuel a besoin de la phrase
                     complète, avec ses mots-outils, pour capturer le sens.
  - `normalize_for_lexical` : nettoyage agressif (minuscules, suppression
                     des accents et de la ponctuation) utilisé uniquement
                     par la baseline lexicale TF-IDF, qui compare des mots
                     et non des phrases.
"""
import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s'-]", re.UNICODE)


def clean_text(text: str | None) -> str:
    """Nettoyage léger : trim + espaces multiples. Conserve accents et casse."""
    if not text:
        return ""
    text = text.replace(" ", " ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def strip_accents(text: str) -> str:
    """Supprime les diacritiques (é -> e) via une décomposition Unicode."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_for_lexical(text: str | None) -> str:
    """Normalisation forte pour la comparaison lexicale (TF-IDF)."""
    text = clean_text(text).lower()
    text = strip_accents(text)
    text = _PUNCT_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def split_list_field(value: str | None) -> list[str]:
    """Découpe un champ 'a;b;c' du CSV en liste propre."""
    if not value:
        return []
    return [clean_text(part) for part in str(value).split(";") if clean_text(part)]


def join_user_texts(parts: list[str | None]) -> str:
    """Concatène les réponses libres de l'utilisateur en un seul texte."""
    return " ".join(clean_text(p) for p in parts if clean_text(p))
