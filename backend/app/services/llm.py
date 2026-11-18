"""
Client LLM minimal et interchangeable (Bonus A du sujet, facultatif).

Le moteur de recommandation fonctionne sans ce module : il ne sert qu'à
reformuler, en langage naturel personnalisé, des explications déjà
produites par l'analyse sémantique. Trois fournisseurs gratuits ou locaux
sont pris en charge, choisis par la variable d'environnement LLM_PROVIDER :

  - "ollama"  : modèle local via l'API REST d'Ollama (http://localhost:11434)
  - "gemini"  : Google Gemini API, offre gratuite (clé GEMINI_API_KEY)
  - "openai"  : tout endpoint compatible OpenAI (LM Studio, vLLM, ...)
  - "none"    : désactivé (défaut)

Aucune dépendance supplémentaire : appels HTTP directs avec httpx.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

DEFAULTS = {
    "ollama": {"url": "http://localhost:11434", "model": "llama3.2"},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta", "model": "gemini-2.5-flash"},
    "openai": {"url": "http://localhost:1234/v1", "model": "local-model"},
}


@dataclass
class LLMSettings:
    provider: str = "none"
    url: str = ""
    model: str = ""
    api_key: str = ""
    timeout: float = 90.0
    temperature: float = 0.2

    @classmethod
    def from_env(cls) -> "LLMSettings":
        provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
        if provider not in DEFAULTS:
            return cls(provider="none")
        d = DEFAULTS[provider]
        return cls(
            provider=provider,
            url=os.getenv("LLM_URL", d["url"]).rstrip("/"),
            model=os.getenv("LLM_MODEL", d["model"]),
            api_key=os.getenv("LLM_API_KEY", os.getenv("GEMINI_API_KEY", "")),
            timeout=float(os.getenv("LLM_TIMEOUT", "90")),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )


class LLMError(RuntimeError):
    """Erreur fournisseur, convertie en message utilisateur par l'API."""


class LLMClient:
    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings.from_env()

    @property
    def enabled(self) -> bool:
        return self.settings.provider != "none"

    def describe(self) -> dict:
        return {"provider": self.settings.provider, "model": self.settings.model if self.enabled else None}

    # ----------------------------------------------------------------- ping
    def available(self) -> bool:
        """Vérifie rapidement que le fournisseur répond (sans générer de texte)."""
        if not self.enabled:
            return False
        s = self.settings
        try:
            with httpx.Client(timeout=5.0) as client:
                if s.provider == "ollama":
                    r = client.get(f"{s.url}/api/tags")
                    r.raise_for_status()
                    names = [m.get("name", "") for m in r.json().get("models", [])]
                    return any(n == s.model or n.split(":")[0] == s.model.split(":")[0] for n in names)
                if s.provider == "gemini":
                    return bool(s.api_key)
                if s.provider == "openai":
                    r = client.get(f"{s.url}/models", headers=self._openai_headers())
                    return r.status_code == 200
        except httpx.HTTPError as exc:
            logger.warning("LLM %s injoignable : %s", s.provider, exc)
        return False

    # ----------------------------------------------------------------- chat
    def chat(self, system: str, user: str) -> str:
        """Envoie un prompt (système + utilisateur) et renvoie le texte généré."""
        if not self.enabled:
            raise LLMError("Aucun fournisseur LLM configuré (LLM_PROVIDER=none).")
        s = self.settings
        try:
            with httpx.Client(timeout=s.timeout) as client:
                if s.provider == "ollama":
                    r = client.post(f"{s.url}/api/chat", json={
                        "model": s.model, "stream": False,
                        "format": "json",  # Ollama contraint la sortie à du JSON valide
                        "options": {"temperature": s.temperature, "num_predict": 700},
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    })
                    r.raise_for_status()
                    return r.json()["message"]["content"]
                if s.provider == "gemini":
                    r = client.post(
                        f"{s.url}/models/{s.model}:generateContent",
                        params={"key": s.api_key},
                        json={
                            "system_instruction": {"parts": [{"text": system}]},
                            "contents": [{"role": "user", "parts": [{"text": user}]}],
                            "generationConfig": {"temperature": s.temperature},
                        },
                    )
                    r.raise_for_status()
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                if s.provider == "openai":
                    r = client.post(f"{s.url}/chat/completions", headers=self._openai_headers(), json={
                        "model": s.model, "temperature": s.temperature,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    })
                    r.raise_for_status()
                    return r.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            logger.warning("Échec LLM %s : %s", s.provider, exc)
            raise LLMError(f"Le fournisseur LLM ({s.provider}) n'a pas répondu correctement.") from exc
        raise LLMError("Fournisseur LLM inconnu.")

    def _openai_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.settings.api_key or 'none'}"}
